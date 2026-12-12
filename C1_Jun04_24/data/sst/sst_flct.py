#!/usr/bin/env python3
"""
sst_flct.py -- horizontal photospheric flows from an SST (CRISP/CHROMIS) wideband
time series with pyflct (Fourier Local Correlation Tracking, Fisher & Welsch 2008).

Pipeline
  1. load      : read the SSTRED wideband cube + per-scan times + plate scale
  2. ROI       : cut away the zero/NaN padding SSTRED leaves after derotation
  3. QC        : drop seeing-degraded frames (granulation contrast)
  4. normalise : divide each frame by its mean (transparency changes)
  5. cadence   : resample to a uniform time grid (needed for the k-omega filter)
  6. filter    : subsonic k-omega filter (removes p-modes, |omega|/k > v_cut)
  7. FLCT      : pyflct on image pairs (t_i, t_i + lag)
  8. average   : time-average vx, vy (overall + non-overlapping windows)
  9. derive    : divergence and vertical vorticity; save FITS + PNG

Commands
  python sst_flct.py inspect  CUBE.fits
  python sst_flct.py run      CUBE.fits --roi Y0:Y1,X0:X1 [--fwhm 600 --lag 60 --avg 10]
  python sst_flct.py selftest CUBE.fits --roi Y0:Y1,X0:X1   (FLCT bias on *your* texture)
  python sst_flct.py demo                                   (synthetic cube, known PIL flow)

Requirements: numpy scipy astropy matplotlib pyflct   (pip install pyflct; Linux/macOS)

Conventions
  * arrays are (t, y, x); FLCT's vx is along axis 1 (x), vy along axis 0 (y);
    plot with origin='lower'. Velocities are in km/s in the *image plane*.
  * SSTRED cubes are generally NOT rotated to solar north, and flows are not
    de-projected: for mu < ~0.9, de-project before interpreting shear/convergence.
  * LCT/FLCT underestimates speeds on real granulation; treat absolute values with
    care (calibrate against simulations, e.g. Verma, Steffen & Denker 2013).
  * pyflct 0.3.1 gotcha: with its default order='row', non-square images give
    vy ~ 0. All calls here go through flct_safe(), and check_pyflct() tests the
    orientation with a known shear before every run.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from astropy.io import fits
from scipy import fft as sfft
from scipy.ndimage import (binary_dilation, distance_transform_edt, fourier_shift, gaussian_filter,
                           gaussian_filter1d, map_coordinates, uniform_filter)

ARCSEC = np.pi / 180 / 3600
R_SUN_KM = 695700.0
FWHM_PER_SIGMA = 2 * np.sqrt(np.log(2))   # FLCT window is exp(-r^2/sigma^2)


# ----------------------------------------------------------------------------
# 1. Loading
# ----------------------------------------------------------------------------
def parse_roi(s):
    """'Y0:Y1,X0:X1' -> (slice, slice)."""
    if not s:
        return slice(None), slice(None)
    ys, xs = s.split(",")
    to = lambda p: slice(*[int(v) if v else None for v in p.split(":")])
    return to(ys), to(xs)


def km_per_arcsec(date):
    """km per arcsec on the solar surface at disk centre for the observing date."""
    try:
        from astropy.coordinates import get_sun
        from astropy.time import Time
        d = get_sun(Time(date)).distance.to_value("km")
        return (d - R_SUN_KM) * ARCSEC
    except Exception:
        print("  ! could not compute Sun distance; using 725 km/arcsec")
        return 725.0


def _wcs_tab(hdul, tuning):
    """Times (s since midnight UT) and plate scale from the SSTRED WCS-TAB extension.

    Layout as used by ISPy.io.solarnet: hdul[1].data[0][0] has shape
    (nscan, ntuning, 2, 2, 4), last axis = (HPLN, HPLT, WAVE, TIME); the 2x2 holds
    the coordinates of opposite FOV corners.
    """
    try:
        arr = np.asarray(hdul[1].data[0][0], dtype=float)
        if arr.ndim != 5 or arr.shape[-1] != 4:
            return None, None
    except Exception:
        return None, None
    t = arr[:, tuning, 0, 0, 3]
    p00, p11 = arr[0, tuning, 0, 0, :2], arr[0, tuning, 1, 1, :2]
    ny, nx = hdul[0].data.shape[-2:]
    plate = np.hypot(*(p11 - p00)) / np.hypot(nx - 1, ny - 1)  # rotation-invariant
    return t, plate


def _read_frame(fn):
    if fn.lower().endswith((".fits", ".fit", ".fts")):
        return np.asarray(fits.getdata(fn), np.float32).squeeze()
    from PIL import Image
    im = np.asarray(Image.open(fn))
    im = im[..., 0] if im.ndim == 3 else im
    return np.asarray(im[::-1], np.float32)     # image files store the top row first;
                                                # flip so origin='lower' shows it upright


def image_files(path):
    """A directory or a glob pattern ('frames/*.png') -> sorted list of frame files."""
    import glob
    import os
    if os.path.isdir(path):
        path = os.path.join(path, "*")
    exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".fits", ".fit", ".fts")
    return sorted(f for f in glob.glob(path) if f.lower().endswith(exts))


def load_series(path, frames=None, roi=None, tuning=None, cadence=None, plate=None,
                date=None, verbose=True):
    """Return dict(cube=(nt,ny,nx) float32, t=s, plate=arcsec/px, km_px, date)."""
    ysl, xsl = roi if roi else (slice(None), slice(None))
    tsl = frames if frames is not None else slice(None)

    files = image_files(path) if ("*" in path or not path.lower().endswith(
        (".fits", ".fit", ".fts", ".fcube", ".icube"))) else []
    if files:                                            # sequence of single frames
        if cadence is None or plate is None:
            sys.exit("image sequences carry no times/scale: pass --cadence and --plate")
        sel = files[tsl]
        cube = np.stack([_read_frame(f)[ysl, xsl] for f in sel]).astype(np.float32)
        if verbose and files[0].lower().endswith((".png", ".jpg", ".jpeg")):
            print(f"  ! {len(files)} 8-bit image frames: quantised intensities and "
                  "display scaling degrade tracking -- use the FITS cube if you have it")
        t_all = np.arange(len(files)) * cadence
        t = t_all[tsl]
        date = date or ""
    elif path.endswith((".fcube", ".icube")):            # legacy CRISPRED LP cube
        from ISPy.io import lapalma as lp                # pip install ISPy (ISP-SST)
        full = lp.read(path)                             # CHECK the shape it returns!
        cube = np.asarray(full[tsl, ysl, xsl], np.float32)
        if cadence is None or plate is None:
            sys.exit("LP cubes carry no times/scale: pass --cadence and --plate")
        t_all = np.arange(full.shape[0]) * cadence
        t = t_all[tsl]
        date = date or ""
    else:
        with fits.open(path, memmap=True) as hdul:
            h, d = hdul[0].header, hdul[0].data
            w = 0 if tuning is None else tuning
            if d.ndim == 5:                              # SOLARNET: (scan, stokes, tuning, y, x)
                if d.shape[1] * d.shape[2] > 1 and tuning is None and verbose:
                    print("  ! this looks like a narrowband cube; use the WB cube, "
                          "or pick a continuum point with --tuning")
                cube = np.asarray(d[tsl, 0, w, ysl, xsl], np.float32)
            elif d.ndim == 3:                            # plain (t, y, x)
                cube = np.asarray(d[tsl, ysl, xsl], np.float32)
            else:
                sys.exit(f"unexpected data shape {d.shape}")
            t_tab, plate_tab = _wcs_tab(hdul, w)
            date = date or str(h.get("DATE-BEG", h.get("DATE-OBS", h.get("DATE-AVG", ""))))[:19]
            if t_tab is not None:
                t_all = t_tab
            elif cadence or h.get("CADAVG"):
                cad = cadence or float(h["CADAVG"])
                t_all = np.arange(d.shape[0]) * cad
                if verbose:
                    print(f"  ! no WCS-TAB times; assuming uniform cadence {cad:.2f} s")
            else:
                sys.exit("no times found: pass --cadence")
            t = t_all[tsl]
            if plate is None:
                cd = h.get("CDELT1")
                if plate_tab and 0.005 < plate_tab < 0.5:
                    plate = plate_tab
                elif cd and 0.005 < cd < 0.5 and "TAB" not in str(h.get("CTYPE1", "")):
                    plate = cd
                else:
                    sys.exit("plate scale not found: pass --plate (arcsec/px)")
    if not date and verbose:
        print("  ! no observing date: using 725 km/arcsec (pass --date for the exact value)")
    km_px = plate * (km_per_arcsec(date) if date else 725.0)
    return dict(cube=cube, t=np.asarray(t, float), t_all=np.asarray(t_all, float),
                plate=plate, km_px=km_px, date=date)


# ----------------------------------------------------------------------------
# 2-5. ROI, quality control, normalisation, uniform cadence
# ----------------------------------------------------------------------------
def invalid_mask(img, win=7):
    """Pixels outside the usable field: NaN/zero, or locally constant (padding fill,
    e.g. the white or grey area outside the CRISP/CHROMIS aperture)."""
    bad = ~np.isfinite(img)
    x = np.where(bad, 0.0, img).astype(np.float64)
    m = uniform_filter(x, win)
    var = uniform_filter(x * x, win) - m * m
    ref = np.var(x[~bad]) if (~bad).any() else 1.0
    flat = bad | (img == 0) | (var < 1e-6 * ref)
    return binary_dilation(flat, iterations=win // 2 + 2) if flat.any() else flat  # + rim


def keep_mask(valid, sigma, edge_factor=2.0):
    """Pixels farther than edge_factor*sigma from any invalid pixel or the ROI border:
    there the FLCT window sees only real solar texture."""
    v = valid.copy()
    v[0, :] = v[-1, :] = v[:, 0] = v[:, -1] = False
    return distance_transform_edt(v) > edge_factor * sigma


def aperture_bbox(valid):
    ys, xs = np.where(valid)
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


def suggest_roi(valid):
    """Greedy shrink of the bounding box until no invalid (padding) pixels remain."""
    y0, y1, x0, x1 = 0, valid.shape[0], 0, valid.shape[1]
    while y1 - y0 > 16 and x1 - x0 > 16:
        sub = valid[y0:y1, x0:x1]
        if sub.all():
            break
        bad = {"b": (~sub[0]).sum(), "t": (~sub[-1]).sum(),
               "l": (~sub[:, 0]).sum(), "r": (~sub[:, -1]).sum()}
        side = max(bad, key=bad.get)
        y0, y1 = y0 + (side == "b"), y1 - (side == "t")
        x0, x1 = x0 + (side == "l"), x1 - (side == "r")
    return y0, y1, x0, x1


def granulation_contrast(cube, km_px, region=None):
    """rms/mean of the high-passed image (scales < ~1.5 Mm): a seeing-quality proxy."""
    s = 1500.0 / km_px
    r = np.ones(cube.shape[1:], bool) if region is None else region
    return np.array([np.std((f - gaussian_filter(f, s))[r]) / np.mean(f[r]) for f in cube])


def select_frames(cube, t, km_px, nsig=3.0, region=None):
    c = granulation_contrast(cube, km_px, region)
    med = np.median(c)
    mad = 1.4826 * np.median(np.abs(c - med))
    good = c > med - nsig * mad
    print(f"  contrast median {med:.4f}; dropping {np.sum(~good)} of {len(c)} frames")
    return cube[good], t[good], (t, c, good, med - nsig * mad)


def regularize_cadence(cube, t, max_gap=3.0):
    """Linear interpolation onto a uniform grid (as in Poirier et al. 2025)."""
    dt = np.diff(t)
    cad = float(np.median(dt))
    tg = np.arange(t[0], t[-1] + 0.01 * cad, cad)
    if len(tg) == len(t) and np.allclose(dt, cad, rtol=0.05):
        return cube, t, cad
    big = np.where(dt > max_gap * cad)[0]
    for i in big:
        print(f"  ! gap of {dt[i]:.0f} s after t={t[i]:.0f} s will be interpolated; "
              "consider splitting the series there")
    idx = np.clip(np.searchsorted(t, tg, side="right") - 1, 0, len(t) - 2)
    w = ((tg - t[idx]) / (t[idx + 1] - t[idx])).astype(np.float32)[:, None, None]
    out = (1 - w) * cube[idx] + w * cube[idx + 1]
    print(f"  resampled {len(t)} frames -> {len(tg)} at {cad:.2f} s cadence")
    return out.astype(np.float32), tg, cad


# ----------------------------------------------------------------------------
# 6. Subsonic (k-omega) filter
# ----------------------------------------------------------------------------
def subsonic_filter(cube, cad, km_px, vcut=5.0, order=8, pad_t=8, pad_xy=16):
    """Keep power with phase speed |omega|/k below vcut (km/s); smooth roll-off.

    Literature values for vcut range ~4-7 km/s (e.g. 7 km/s in Poirier et al. 2025).
    Memory ~ 3x the cube size: use an ROI of a few hundred px or --no-filter.
    """
    nt, ny, nx = cube.shape
    m = cube.mean()
    pt = min(pad_t, nt - 1)
    a = np.pad(cube - m, ((pt, pt), (pad_xy, pad_xy), (pad_xy, pad_xy)), mode="reflect")
    F = sfft.rfftn(a.astype(np.float32), workers=-1)
    om = 2 * np.pi * sfft.fftfreq(a.shape[0], d=cad)
    ky = 2 * np.pi * sfft.fftfreq(a.shape[1], d=km_px)
    kx = 2 * np.pi * sfft.rfftfreq(a.shape[2], d=km_px)
    k = np.hypot(ky[:, None], kx[None, :])
    for i, w in enumerate(om):                      # plane by plane: low memory
        if w == 0:
            continue                                # keep the time-average
        with np.errstate(divide="ignore"):
            H = 1.0 / (1.0 + (abs(w) / (vcut * k)) ** order)
        F[i] *= H.astype(np.float32)
    out = sfft.irfftn(F, s=a.shape, workers=-1)
    out = out[pt:pt + nt, pad_xy:pad_xy + ny, pad_xy:pad_xy + nx]
    return (out + m).astype(np.float32)


# ----------------------------------------------------------------------------
# 7-8. FLCT on pairs + time averaging
# ----------------------------------------------------------------------------
def flct_sigma_px(fwhm_km, km_px):
    return fwhm_km / km_px / FWHM_PER_SIGMA


_TMP = {}


def flct_safe(a, b, **kw):
    """pyflct.flct for numpy (row-major) arrays of ANY shape.

    With pyflct 0.3.1 the default order='row' silently returns vy ~ 0 when the
    images are not square (tested here with known shifts). order='column' followed
    by a reshape to the input shape gives correct vx (axis 1) and vy (axis 0) for
    square and non-square arrays. check_pyflct() verifies this at start-up.
    order='column' writes and deletes './temp.dat', so each process runs it inside
    its own temporary directory (otherwise parallel workers collide).
    """
    import os
    import tempfile
    import pyflct
    pid = os.getpid()
    if pid not in _TMP:
        import atexit
        import shutil
        _TMP[pid] = tempfile.mkdtemp(prefix=f"pyflct_{pid}_")
        atexit.register(shutil.rmtree, _TMP[pid], True)
    a = np.ascontiguousarray(a, dtype=np.float64)
    b = np.ascontiguousarray(b, dtype=np.float64)
    cwd = os.getcwd()
    os.chdir(_TMP[pid])
    try:
        vx, vy, vm = pyflct.flct(a, b, order="column", quiet=True, **kw)
    finally:
        os.chdir(cwd)
    return vx.reshape(a.shape), vy.reshape(a.shape), vm.reshape(a.shape)


def check_pyflct():
    """Known shear/shift on a non-square image; abort if the orientation is wrong."""
    rng = np.random.default_rng(0)
    ny, nx = 160, 230
    im = gaussian_filter(rng.standard_normal((ny, nx)), 3)
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    dx = 0.5 * np.tanh((yy - ny / 2) / 15.0)
    dy = 0.3 * np.tanh((xx - nx / 2) / 15.0)
    im2 = map_coordinates(im, [yy - dy, xx - dx], order=5, mode="wrap")
    vx, vy, _ = flct_safe(im, im2, deltat=1.0, deltas=1.0, sigma=8.0, biascor=True)
    got = np.array([vx[ny // 2 + 25:-25, 25:-25].mean(), vx[25:ny // 2 - 25, 25:-25].mean(),
                    vy[25:-25, nx // 2 + 25:-25].mean(), vy[25:-25, 25:nx // 2 - 25].mean()])
    want = np.array([0.5, -0.5, 0.3, -0.3])
    if np.any(np.abs(got - want) > 0.15):
        sys.exit(f"pyflct orientation check FAILED: got {np.round(got, 2)}, want {want}. "
                 "Your pyflct version behaves differently; see flct_safe().")
    print(f"  pyflct orientation check passed (recovered {np.round(got, 2)})")


def _flct_pair(args):
    a, b, dt, km_px, sigma, skip, thresh = args
    vx, vy, vm = flct_safe(a, b, deltat=dt, deltas=km_px, sigma=sigma, biascor=True,
                           thresh=thresh, skip=skip, interp=skip is not None)
    return vx.astype(np.float32), vy.astype(np.float32), vm


def run_flct(cube, t, km_px, fwhm_km=600.0, lag_s=60.0, avg_s=600.0, step=1,
             thresh=0.0, fast=True, nproc=1, valid=None, edge_factor=2.0):
    nt, ny, nx = cube.shape
    cad = float(np.median(np.diff(t)))
    k = max(1, int(round(lag_s / cad)))
    sigma = flct_sigma_px(fwhm_km, km_px)
    skip = max(2, int(sigma // 2)) if fast else None
    pairs = list(range(0, nt - k, step))
    nwin = max(1, int(np.ceil((t[-1] - t[0]) / avg_s)))
    sx = np.zeros((nwin, ny, nx)); sy = np.zeros_like(sx); n = np.zeros_like(sx)
    print(f"  FLCT: {len(pairs)} pairs, lag {k} frames = {k * cad:.1f} s, "
          f"sigma {sigma:.1f} px (FWHM {fwhm_km:.0f} km), skip {skip}, {nwin} window(s)")
    jobs = ((cube[i].astype(np.float64), cube[i + k].astype(np.float64),
             t[i + k] - t[i], km_px, sigma, skip, thresh) for i in pairs)
    t0 = time.time()
    ex = ProcessPoolExecutor(nproc) if nproc > 1 else None
    results = ex.map(_flct_pair, jobs) if ex else map(_flct_pair, jobs)
    for j, (i, (vx, vy, vm)) in enumerate(zip(pairs, results)):
        tm = 0.5 * (t[i] + t[i + k])
        wi = min(int((tm - t[0]) // avg_s), nwin - 1)
        ok = (vm > 0) & np.isfinite(vx) & np.isfinite(vy)     # FLCT can return NaN
        sx[wi][ok] += vx[ok]; sy[wi][ok] += vy[ok]; n[wi][ok] += 1
        if j == 0:
            est = (time.time() - t0) * len(pairs) / max(nproc, 1)
            print(f"  first pair took {time.time() - t0:.1f} s (~{est / 60:.1f} min total)")
    if ex:
        ex.shutdown()
    with np.errstate(invalid="ignore", divide="ignore"):
        vxw, vyw = sx / n, sy / n
        vx_mean, vy_mean = sx.sum(0) / n.sum(0), sy.sum(0) / n.sum(0)
    # blank everything within edge_factor*sigma of the ROI border or of the aperture /
    # padding: there the FLCT window partly sees the flat fill and is biased to zero
    keep = keep_mask(np.ones((ny, nx), bool) if valid is None else valid, sigma, edge_factor)
    for arr in (vxw, vyw):
        arr[:, ~keep] = np.nan
    vx_mean[~keep] = vy_mean[~keep] = np.nan
    win_t = t[0] + avg_s * (np.arange(nwin) + 0.5)
    return dict(vx=vx_mean, vy=vy_mean, vx_win=vxw, vy_win=vyw, t_win=win_t,
                sigma=sigma, lag=k * cad, npairs=len(pairs), keep=keep)


# ----------------------------------------------------------------------------
# 9. Derived quantities, output
# ----------------------------------------------------------------------------
def div_vort(vx, vy, km_px):
    """Horizontal divergence and vertical vorticity in 1/s (grid spacing in km)."""
    dvx_dy, dvx_dx = np.gradient(vx, km_px)
    dvy_dy, dvy_dx = np.gradient(vy, km_px)
    return dvx_dx + dvy_dy, dvy_dx - dvx_dy


def save_fits(path, res, mean_img, meta):
    div, vort = div_vort(res["vx"], res["vy"], meta["km_px"])
    h = fits.Header()
    for key, val in meta.items():
        h[key[:8].upper()] = val
    hdus = [fits.PrimaryHDU(mean_img.astype(np.float32), h)]
    for name, arr in [("VX", res["vx"]), ("VY", res["vy"]), ("DIV", div), ("VORT", vort),
                      ("VX_WIN", res["vx_win"]), ("VY_WIN", res["vy_win"]),
                      ("T_WIN", res["t_win"]), ("KEEP", res["keep"].astype(np.uint8))]:
        hdus.append(fits.ImageHDU(np.asarray(arr, np.float32), name=name))
    fits.HDUList(hdus).writeto(path, overwrite=True)
    return div, vort


def plot_flows(png, mean_img, res, div, vort, km_px, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ny, nx = mean_img.shape
    ext = [0, nx * km_px / 1e3, 0, ny * km_px / 1e3]           # Mm
    st = max(1, int(2 * res["sigma"]))                           # ~1 arrow per window
    yy, xx = np.mgrid[st // 2:ny:st, st // 2:nx:st]
    v95 = float(np.nanpercentile(np.hypot(res["vx"], res["vy"]), 95))
    fig, ax = plt.subplots(2, 2, figsize=(11, 9.5), sharex=True, sharey=True)
    im0 = ax[0, 0].imshow(mean_img, origin="lower", cmap="gray", extent=ext)
    fig.colorbar(im0, ax=ax[0, 0], shrink=0.8, label="mean intensity")
    q = ax[0, 0].quiver(xx * km_px / 1e3, yy * km_px / 1e3, res["vx"][yy, xx], res["vy"][yy, xx],
                        color="tab:orange", angles="xy", scale_units="xy",
                        scale=v95 / (st * km_px / 1e3), width=0.004)
    ax[0, 0].quiverkey(q, 0.85, 1.03, round(v95, 1), f"{round(v95, 1)} km/s", labelpos="E")
    ax[0, 0].set_title("mean intensity + flows", loc="left")
    sp = np.hypot(res["vx"], res["vy"])
    for a, img, lab, cm in [(ax[0, 1], sp, "|v| [km/s]", "viridis"),
                            (ax[1, 0], div * 1e3, "div [10$^{-3}$ s$^{-1}$]", "RdBu_r"),
                            (ax[1, 1], vort * 1e3, "vort [10$^{-3}$ s$^{-1}$]", "PuOr_r")]:
        lim = np.nanpercentile(np.abs(img), 99)
        im = a.imshow(img, origin="lower", cmap=cm, extent=ext,
                      vmin=0 if cm == "viridis" else -lim, vmax=lim)
        fig.colorbar(im, ax=a, shrink=0.8, label=lab)
    for a in ax.flat:
        a.set_xlabel("x [Mm]"); a.set_ylabel("y [Mm]")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    plt.close(fig)


def plot_vectors(png, img, res, km_px, step=None, title=""):
    """One large panel: intensity + arrows on a regular grid (masked area left blank)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ny, nx = img.shape
    st = step or max(2, int(round(res["sigma"])))
    yy, xx = np.mgrid[st // 2:ny:st, st // 2:nx:st]
    vx, vy = res["vx"][yy, xx], res["vy"][yy, xx]
    ok = np.isfinite(vx) & np.isfinite(vy)
    v95 = float(np.nanpercentile(np.hypot(vx, vy), 95))
    s = 1e-3 * km_px                                   # Mm per pixel
    fig, ax = plt.subplots(figsize=(10, 10 * ny / nx + 0.6))
    ax.imshow(img, origin="lower", cmap="gray", extent=[0, nx * s, 0, ny * s],
              vmin=np.nanpercentile(img, 1), vmax=np.nanpercentile(img, 99.5))
    q = ax.quiver(xx[ok] * s, yy[ok] * s, vx[ok], vy[ok], color="darkviolet",
                  angles="xy", scale_units="xy", scale=v95 / (1.5 * st * s), width=0.0022)
    ax.quiverkey(q, 0.88, 1.015, round(v95, 1), f"{round(v95, 1)} km/s", labelpos="E")
    ax.set_xlabel("x [Mm]"); ax.set_ylabel("y [Mm]"); ax.set_title(title, loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(png, dpi=150); plt.close(fig)


def plot_qc(png, t, c, good, cut):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3))
    tm = (t - t[0]) / 60
    ax.plot(tm, c, ".-", ms=3, lw=0.5, label="granulation contrast")
    ax.plot(tm[~good], c[~good], "rx", label="rejected")
    ax.axhline(cut, color="r", lw=0.5, ls="--")
    ax.set_xlabel("minutes"); ax.set_ylabel("rms / mean"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(png, dpi=120); plt.close(fig)


# ----------------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------------
def n_frames(path):
    files = image_files(path) if ("*" in path or not path.lower().endswith(
        (".fits", ".fit", ".fts", ".fcube", ".icube"))) else []
    if files:
        print(f"  {len(files)} image files, first {files[0]}")
        return len(files)
    with fits.open(path) as hdul:
        hdul.info()
        h = hdul[0].header
        for key in ("INSTRUME", "WAVELNTH", "DATE-BEG", "DATE-OBS", "CTYPE1", "CDELT1",
                    "CUNIT1", "CADAVG", "CADMIN", "CADMAX"):
            if key in h:
                print(f"  {key:9s}= {h[key]}")
        return hdul[0].data.shape[0]


def cmd_inspect(a):
    nt = n_frames(a.cube)
    step = max(1, (nt - 1) // 2)                     # first, middle, last frame only
    s = load_series(a.cube, frames=slice(0, None, step), tuning=a.tuning,
                    cadence=a.cadence, plate=a.plate, date=a.date)
    cube, t = s["cube"], s["t_all"]
    print(f"  {nt} frames of {cube.shape[1]} x {cube.shape[2]} px; plate {s['plate']:.4f}\"/px"
          f" = {s['km_px']:.1f} km/px")
    if nt > 1:
        dt = np.diff(t)
        print(f"  duration {t[-1] - t[0]:.0f} s; cadence median {np.median(dt):.2f} s "
              f"(min {dt.min():.2f}, max {dt.max():.2f})")
    valid = ~np.any([invalid_mask(f) for f in cube], axis=0)
    print(f"  usable field: {100 * valid.mean():.1f}% of the frame")
    y0, y1, x0, x1 = aperture_bbox(valid)
    print(f"  whole usable field (masked automatically): --roi {y0}:{y1},{x0}:{x1}")
    y0, y1, x0, x1 = suggest_roi(valid)
    print(f"  largest rectangle with no padding:          --roi {y0}:{y1},{x0}:{x1}")


def preprocess(a, s):
    cube, t, km_px = s["cube"], s["t"], s["km_px"]
    valid = ~np.any([invalid_mask(f) for f in cube], axis=0)   # usable in EVERY frame
    if valid.sum() < 1000:
        sys.exit("almost no usable pixels in this ROI -- check --roi / the frames")
    if not valid.all():
        print(f"  {100 * (1 - valid.mean()):.1f}% of the ROI is outside the usable field "
              "(aperture/padding): filled with the frame mean and masked after FLCT")
        for f in cube:
            f[~valid] = f[valid].mean()
    inner = keep_mask(valid, flct_sigma_px(a.fwhm, km_px), a.edge)
    cube, t, a.qc = select_frames(cube, t, km_px, nsig=a.nsig,
                                  region=inner if inner.sum() > 1000 else valid)
    cube = cube / np.array([f[valid].mean() for f in cube], np.float32)[:, None, None]
    cube, t, cad = regularize_cadence(cube, t)
    if not a.no_filter:
        gb = cube.nbytes * 3 / 1e9
        print(f"  subsonic filter, v_cut = {a.vcut} km/s (~{gb:.1f} GB RAM)")
        cube = subsonic_filter(cube, cad, km_px, vcut=a.vcut)
    return cube, t, valid


def cmd_run(a):
    check_pyflct()
    s = load_series(a.cube, frames=parse_frames(a.frames), roi=parse_roi(a.roi),
                    tuning=a.tuning, cadence=a.cadence, plate=a.plate, date=a.date)
    print(f"  {s['cube'].shape}, {s['km_px']:.1f} km/px, date {s['date'] or '?'}")
    cube, t, valid = preprocess(a, s)
    res = run_flct(cube, t, s["km_px"], fwhm_km=a.fwhm, lag_s=a.lag, avg_s=a.avg * 60,
                   step=a.step, thresh=a.thresh, fast=not a.full_res, nproc=a.nproc,
                   valid=valid, edge_factor=a.edge)
    mean_img = cube.mean(0)
    mean_img[~valid] = np.nan
    meta = dict(km_px=s["km_px"], plate=s["plate"], fwhm_km=a.fwhm, lag_s=res["lag"],
                avg_s=a.avg * 60, vcut=0 if a.no_filter else a.vcut,
                npairs=res["npairs"], roi=a.roi or "full")
    div, vort = save_fits(a.out + ".fits", res, mean_img, meta)
    plot_qc(a.out + "_qc.png", *a.qc)
    title = f"{a.cube.split('/')[-1]}  FWHM={a.fwhm:.0f} km, lag={res['lag']:.0f} s"
    plot_flows(a.out + ".png", mean_img, res, div, vort, s["km_px"], title=title)
    plot_vectors(a.out + "_vectors.png", np.where(valid, cube[0], np.nan), res, s["km_px"],
                 a.arrow_step, title=title)
    sp = np.hypot(res["vx"], res["vy"])
    print(f"  mean |v| = {np.nanmean(sp):.3f} km/s, rms div = {np.nanstd(div):.2e} 1/s")
    print(f"  wrote {a.out}.fits, {a.out}.png, {a.out}_vectors.png, {a.out}_qc.png")
    return res, cube, s


def cmd_selftest(a):
    """Shift a real frame by a known sub-pixel amount and see what FLCT recovers.

    This measures FLCT's bias on *your* image texture (not the extra underestimate
    caused by granule evolution, which needs simulations).
    """
    s = load_series(a.cube, frames=parse_frames(a.frames) or slice(0, 5),
                    roi=parse_roi(a.roi), tuning=a.tuning, cadence=a.cadence,
                    plate=a.plate, date=a.date)
    km_px = s["km_px"]
    img = s["cube"][0].astype(np.float64)
    valid = ~invalid_mask(img)
    img[~valid] = img[valid].mean()
    img /= img[valid].mean()
    sigma = flct_sigma_px(a.fwhm, km_px)
    inner = keep_mask(valid, sigma, 3.0)           # stay clear of edges and wrap-around
    print(f"  sigma {sigma:.1f} px; testing shifts corresponding to v x lag ({a.lag:.0f} s)")
    check_pyflct()
    for v in (0.1, 0.3, 0.5, 1.0):
        d = v * a.lag / km_px                                  # px
        shifted = np.real(np.fft.ifft2(fourier_shift(np.fft.fft2(img), (0.6 * d, 0.8 * d))))
        vx, vy, _ = flct_safe(img, shifted, deltat=a.lag, deltas=km_px, sigma=sigma,
                              biascor=True)
        rx, ry = np.nanmedian(vx[inner]) / (0.8 * v), np.nanmedian(vy[inner]) / (0.6 * v)
        print(f"  v = {v:.1f} km/s (shift {d:.2f} px): recovered {rx * 100:.0f}% (x), "
              f"{ry * 100:.0f}% (y)")


def parse_frames(s):
    return slice(*[int(v) if v else None for v in s.split(":")]) if s else None


# ----------------------------------------------------------------------------
# Demo: synthetic SSTRED-like cube with converging + shearing flow at a "PIL"
# ----------------------------------------------------------------------------
def make_demo_cube(path, n=320, nt=181, cad=10.0, plate=0.059, seed=2):
    """Synthetic CRISP-like WB series: evolving granulation-like texture advected by a
    known flow (shear + convergence across a horizontal 'PIL' at y = n/2), plus a
    p-mode wave, three bad-seeing frames, one missing scan and derotation padding.
    Written in the SSTRED SOLARNET layout (5D primary + WCS-TAB extension)."""
    rng = np.random.default_rng(seed)
    date = "2024-06-01T09:00:00"
    km_px = plate * km_per_arcsec(date)
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    profile = np.tanh((yy - n / 2) / (1500.0 / km_px))
    vx_true, vy_true = 0.4 * profile, -0.3 * profile        # km/s
    pad = 40
    def field():                                             # band-passed random texture
        g = rng.standard_normal((n + 2 * pad, n + 2 * pad))
        g = gaussian_filter(g, 300 / km_px) - gaussian_filter(g, 900 / km_px)
        return g / g.std()
    J = 8                                                    # texture evolves as a mix of
    N = [field() for _ in range(J)]                          # J fields with smooth random
    W = gaussian_filter1d(rng.standard_normal((J, nt)), 120 / cad, axis=1)   # weights
    W /= np.sqrt((W ** 2).sum(0))                            # (corr. ~0.93 at 60 s lag)
    kp = 2 * np.pi / (8000 / km_px)                          # p-mode: 8 Mm, 300 s
    X, Y = xx.copy(), yy.copy()                              # Lagrangian departure points
    shift = [yy - vy_true * cad / km_px, xx - vx_true * cad / km_px]
    times = 9 * 3600 + cad * np.arange(nt) + rng.normal(0, 0.3, nt)
    cube = np.zeros((nt, 1, 1, n, n), np.float32)
    for i in range(nt):
        if i:
            X = map_coordinates(X, shift, order=1, mode="nearest")
            Y = map_coordinates(Y, shift, order=1, mode="nearest")
        c = [Y + pad, X + pad]
        P = sum(W[j, i] * map_coordinates(N[j], c, order=3) for j in range(J))
        img = 1.0 + 0.1 * P + 0.02 * np.sin(kp * (0.8 * xx + 0.6 * yy) - 2 * np.pi * times[i] / 300)
        if i in (30, 31, 95):                                # bad-seeing frames
            img = gaussian_filter(img, 5)
        img[(xx + yy) < 50] = 0                              # derotation padding
        img[(n - xx) + (n - yy) < 50] = 0
        cube[i, 0, 0] = img
    keep = np.ones(nt, bool); keep[140] = False              # a missing scan
    cube, times = cube[keep], times[keep]
    tab = np.zeros((len(times), 1, 2, 2, 4))
    tab[:, 0, 0, 0, :2] = [-100.0, 200.0]
    tab[:, 0, 1, 1, :2] = [-100.0 + (n - 1) * plate, 200.0 + (n - 1) * plate]
    tab[:, 0, :, :, 3] = times[:, None, None]
    col = fits.Column(name="HPLN+HPLT+WAVE+TIME", format=f"{tab.size}D",
                      dim=f"(4,2,2,1,{len(times)})", array=tab[None])
    h = fits.Header(); h["INSTRUME"] = "CRISP (synthetic)"; h["DATE-BEG"] = date
    h["CTYPE1"] = "HPLN-TAB"; h["CTYPE2"] = "HPLT-TAB"
    fits.HDUList([fits.PrimaryHDU(cube, h),
                  fits.BinTableHDU.from_columns([col], name="WCS-TAB")]).writeto(path, overwrite=True)
    return vx_true, vy_true, km_px


def cmd_demo(a):
    path = "demo_sst_wb.fits"
    print("making synthetic SSTRED-like WB cube with a known PIL flow ...")
    vx_true, vy_true, km_px = make_demo_cube(path)
    a.cube = path
    cmd_inspect(a)
    with fits.open(path) as hdul:
        valid = ~invalid_mask(hdul[0].data[0, 0, 0])
    y0, y1, x0, x1 = suggest_roi(valid)
    a.roi = f"{y0}:{y1},{x0}:{x1}"
    res, cube, s = cmd_run(a)
    # truth smoothed with the same window, cropped to the ROI
    sig = res["sigma"] / np.sqrt(2)                          # exp(-r^2/s^2) -> gaussian sd
    tvx = gaussian_filter(vx_true, sig)[y0:y1, x0:x1]
    tvy = gaussian_filter(vy_true, sig)[y0:y1, x0:x1]
    e = int(np.ceil(a.edge * res["sigma"])) + 1              # drop NaN edge band
    inner = (slice(e, -e), slice(e, -e))
    print("  comparison with the (window-smoothed) true flow:")
    prof = {}
    for name, est, tru in (("vx (shear)", res["vx"], tvx), ("vy (convergence)", res["vy"], tvy)):
        E, T = est[inner], tru[inner]
        pe, pt = E.mean(1), T.mean(1)                        # average along the PIL
        prof[name] = (pe, pt)
        print(f"    {name:17s} per pixel: r = {np.corrcoef(E.ravel(), T.ravel())[0, 1]:.2f} | "
              f"along-PIL profile: r = {np.corrcoef(pe, pt)[0, 1]:.2f}, "
              f"recovered/true = {np.sum(pe * pt) / np.sum(pt ** 2):.2f}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    yk = (np.arange(y0, y1)[inner[0]] - 160) * km_px / 1e3
    fig, ax = plt.subplots(figsize=(6, 4))
    for (name, (pe, pt)), c in zip(prof.items(), ("C0", "C3")):
        ax.plot(yk, pe, c, label=name + ", FLCT")
        ax.plot(yk, pt, c + "--", label=name + ", truth")
    ax.axvline(0, color="k", lw=0.5); ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("distance from PIL [Mm]"); ax.set_ylabel("km/s"); ax.legend(fontsize=8)
    ax.set_title("flow averaged along the PIL")
    fig.tight_layout(); fig.savefig(a.out + "_profiles.png", dpi=120)
    print(f"  wrote {a.out}_profiles.png")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["inspect", "run", "selftest", "demo"])
    p.add_argument("cube", nargs="?",
                   help="SSTRED wideband cube (FITS), LP .fcube, or a folder / glob "
                        "of single frames ('frames/*.fits', 'pngs/*.png')")
    p.add_argument("--roi", default=None, help="Y0:Y1,X0:X1 (pixels)")
    p.add_argument("--frames", default=None, help="T0:T1 scan range")
    p.add_argument("--tuning", type=int, default=None, help="tuning index for NB cubes")
    p.add_argument("--cadence", type=float, default=None, help="s, if no times in file")
    p.add_argument("--plate", type=float, default=None, help="arcsec/px override")
    p.add_argument("--fwhm", type=float, default=600.0, help="FLCT window FWHM [km]")
    p.add_argument("--lag", type=float, default=60.0, help="time between paired images [s]")
    p.add_argument("--avg", type=float, default=10.0, help="averaging window [min]")
    p.add_argument("--step", type=int, default=1, help="use every n-th pair start")
    p.add_argument("--thresh", type=float, default=0.0, help="FLCT thresh (skip dark px)")
    p.add_argument("--vcut", type=float, default=5.0, help="subsonic cut-off [km/s]")
    p.add_argument("--no-filter", action="store_true", help="skip the k-omega filter")
    p.add_argument("--nsig", type=float, default=3.0, help="frame rejection threshold")
    p.add_argument("--full-res", action="store_true", help="FLCT at every pixel (slow)")
    p.add_argument("--nproc", type=int, default=1, help="parallel FLCT processes")
    p.add_argument("--date", default=None, help="observing date (YYYY-MM-DD), for km/arcsec")
    p.add_argument("--edge", type=float, default=2.0,
                   help="blank flows within EDGE*sigma of the aperture/ROI edge")
    p.add_argument("--arrow-step", type=int, default=None, help="px between arrows")
    p.add_argument("--out", default="flct_out", help="output file stem")
    a = p.parse_args()
    if a.command != "demo" and not a.cube:
        p.error("this command needs a cube file")
    {"inspect": cmd_inspect, "run": cmd_run, "selftest": cmd_selftest, "demo": cmd_demo}[a.command](a)


if __name__ == "__main__":
    main()
