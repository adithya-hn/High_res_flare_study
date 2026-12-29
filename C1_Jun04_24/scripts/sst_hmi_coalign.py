#!/usr/bin/env python
"""
sst_hmi_coalign.py
==================
Fix the spatial WCS of an SST (CRISP / CHROMIS) frame by fitting it to a
near-simultaneous SDO/HMI image.

It fits four numbers:
    dx, dy  - pointing offset of the SST field centre      [arcsec]
    rot     - residual rotation of the SST frame           [deg, CCW]
    scale   - plate-scale correction factor                [dimensionless]
and writes a new 2-D helioprojective header (CRVAL/CDELT/PC + observer = SST on
La Palma) that sunpy / astropy understand directly.

Method (the usual recipe, done carefully):
  1. Degrade the SST frame to HMI-like resolution (Gaussian, ~1" FWHM) and
     resample it to a coarse grid (default 0.25"/px), masking the blank corners
     SSTRED leaves around the derotated field.
  2. Reproject HMI onto a padded grid centred on the SST header pointing, as
     seen by an observer on La Palma at the SST time. This removes HMI's 180-deg
     roll and the SDO-vs-ground viewpoint difference (~0.3" level), and
     differentially rotates HMI to the SST time.
  3. Coarse search: normalised cross-correlation over a small grid of trial
     rotations -> integer-pixel shift.
  4. Fine fit: Nelder-Mead on (dx, dy, rot, log scale), maximising the Pearson
     correlation between the SST frame and the HMI model.
  5. Build the corrected WCS for the full-resolution SST frame.

Typical use
-----------
    # SSTRED cube (5-D, WCS-TAB pointing), wideband or a continuum tuning:
    python sst_hmi_coalign.py --sst wb_6173_2023-06-10T09:00:00_scans=0-120_corrected_im.fits \
        --scan 40 --hmi hmi.ic_45s.2023.06.10_09_12_00_TAI.continuum.fits \
        --out sst_scan40_wcs.fits --plot sst_scan40_check.png

    # Any 2-D SST image with pointing you know roughly (e.g. old CRISPRED cubes):
    python sst_hmi_coalign.py --sst frame.fits --tx 512.3 --ty -230.1 --scale 0.059 \
        --time 2016-09-03T08:12:30 --hmi hmi_ic.fits

Requires: numpy, scipy, astropy, sunpy (>=5), reproject, scikit-image, matplotlib
"""
from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass, field

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord, EarthLocation
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy import ndimage, optimize
from skimage.feature import match_template

import sunpy.map
from sunpy.coordinates import (Helioprojective, HeliographicStonyhurst,
                               propagate_with_solar_surface)
from sunpy.map.header_helper import make_fitswcs_header

# SST, Roque de los Muchachos, La Palma (approximate; a few hundred metres of
# error changes the reprojected HMI by < 0.01").
SST_LOCATION = EarthLocation.from_geodetic(lon=-17.8806 * u.deg,
                                           lat=28.7597 * u.deg,
                                           height=2360 * u.m)


# --------------------------------------------------------------------------
# Observer / reading helpers
# --------------------------------------------------------------------------
def sst_observer(obstime, header=None):
    """Heliographic Stonyhurst position of the SST at `obstime`."""
    obstime = Time(obstime)
    loc = SST_LOCATION
    if header is not None and all(k in header for k in ("OBSGEO-X", "OBSGEO-Y", "OBSGEO-Z")):
        loc = EarthLocation.from_geocentric(header["OBSGEO-X"], header["OBSGEO-Y"],
                                            header["OBSGEO-Z"], unit=u.m)
    itrs = loc.get_itrs(obstime)
    return SkyCoord(itrs).transform_to(HeliographicStonyhurst(obstime=obstime))


@dataclass
class SSTFrame:
    data: np.ndarray            # 2-D image, numpy order (y, x)
    obstime: Time
    tx: float                   # header pointing of the field centre [arcsec]
    ty: float
    scale: float                # plate scale [arcsec/px]
    rot: float = 0.0            # header rotation of the frame [deg, CCW]
    header: fits.Header | None = None
    note: str = ""


def _axis_roles(hdr):
    """Map role -> FITS axis number (1-based) from CTYPEi: HPLN, HPLT, WAVE, STOKES, TIME."""
    roles = {}
    for i in range(1, hdr["NAXIS"] + 1):
        ct = str(hdr.get(f"CTYPE{i}", "")).upper()
        if ct.startswith("HPLN"):
            roles["HPLN"] = i
        elif ct.startswith("HPLT"):
            roles["HPLT"] = i
        elif ct.startswith(("WAVE", "AWAV", "FREQ")):
            roles["WAVE"] = i
        elif ct.startswith("STOKES"):
            roles["STOKES"] = i
        elif ct.startswith(("UTC", "TIME", "TAI", "TT")):
            roles["TIME"] = i
    return roles


def _sstred_tab_coords(hdul, hdr, scan, tuning):
    """
    Read the SSTRED WCS-TAB extension (FITS -TAB convention) and return the
    corner coordinates for one scan/tuning as
        hpln[2, 2], hplt[2, 2]   (index [j_y, i_x]),  time_value or None, (x_index, y_index)
    Only axes whose CTYPE ends in '-TAB' are looked up in the table; a time axis
    that is an ordinary linear axis is handled by the caller.
    """
    def key(k, default=None):
        return hdr[k] if k in hdr else default

    roles = _axis_roles(hdr)
    tab_axes = {r: i for r, i in roles.items()
                if str(hdr.get(f"CTYPE{i}", "")).upper().endswith("-TAB")}
    if not {"HPLN", "HPLT"} <= tab_axes.keys():
        raise ValueError("HPLN/HPLT are not -TAB axes in this header")
    i_x = tab_axes["HPLN"]
    extname = key(f"PS{i_x}_0", "WCS-TAB")
    colname = key(f"PS{i_x}_1", "HPLN+HPLT+WAVE+TIME")
    tab = hdul[extname].data
    coords = np.asarray(tab[colname][0], dtype=float)  # numpy shape (K_M, ..., K_1, M)
    M = coords.shape[-1]
    if coords.ndim != M + 1:
        raise ValueError(f"WCS-TAB coordinate array has shape {coords.shape}; expected "
                         f"{M} index axes + 1 (is TDIM missing?)")

    # m-index (1-based) of each tabulated axis inside the coordinate array (PVi_3)
    order = sorted(tab_axes.items(), key=lambda kv: kv[1])
    m_of = {name: int(key(f"PV{i}_3", n + 1)) for n, (name, i) in enumerate(order)}
    if len(m_of) != M:
        raise ValueError(f"{len(m_of)} -TAB axes in header but M={M} in the table")

    # numpy dim holding the m-th index axis is (M - m)
    idx = [slice(None)] * coords.ndim
    if "WAVE" in m_of:
        idx[M - m_of["WAVE"]] = tuning
    if "TIME" in m_of:
        idx[M - m_of["TIME"]] = scan
    sub = coords[tuple(idx)]
    fixed = {M - m_of[r] for r in ("WAVE", "TIME") if r in m_of}
    dims_left = [d for d in range(coords.ndim - 1) if d not in fixed]
    if dims_left.index(M - m_of["HPLN"]) < dims_left.index(M - m_of["HPLT"]):
        sub = np.swapaxes(sub, 0, 1)            # make it (y, x, M)
    hpln = sub[..., m_of["HPLN"] - 1]
    hplt = sub[..., m_of["HPLT"] - 1]
    tval = float(sub[0, 0, m_of["TIME"] - 1]) if "TIME" in m_of else None

    def index_vec(name, n_pts, naxis_len):
        col = key(f"PS{tab_axes[name]}_2")
        if col and col in tab.columns.names:
            return np.asarray(tab[col][0], dtype=float)
        return np.linspace(1, naxis_len, n_pts)

    xi = index_vec("HPLN", hpln.shape[1], hdr[f"NAXIS{tab_axes['HPLN']}"])
    yi = index_vec("HPLT", hpln.shape[0], hdr[f"NAXIS{tab_axes['HPLT']}"])

    cunit = u.Unit(str(key(f"CUNIT{i_x}", "arcsec")).strip() or "arcsec")
    hpln = (hpln * cunit).to_value(u.arcsec)
    hplt = (hplt * cunit).to_value(u.arcsec)
    if tval is not None:
        tunit = u.Unit(str(key(f"CUNIT{tab_axes['TIME']}", "s")).strip() or "s")
        tval = tval * tunit
    return hpln, hplt, tval, (xi, yi)


def _time_ref(hdr):
    ref = hdr.get("DATEREF") or hdr.get("DATE-REF")
    if ref is None and "MJDREF" in hdr:
        return Time(hdr["MJDREF"], format="mjd")
    return Time(ref) if ref is not None else None


def _frame_slice(hdr, scan, tuning, stokes):
    """numpy index selecting one 2-D (y, x) frame, worked out from the CTYPEs."""
    n = hdr["NAXIS"]
    roles = _axis_roles(hdr)
    if {"HPLN", "HPLT"} <= roles.keys():
        pick = {roles.get("WAVE"): tuning, roles.get("STOKES"): stokes, roles.get("TIME"): scan}
        idx = []
        for i in range(n, 0, -1):               # numpy order = reversed FITS order
            if i in (roles["HPLN"], roles["HPLT"]):
                idx.append(slice(None))
            else:
                idx.append(pick.get(i, 0))
        return tuple(idx)
    # no usable CTYPEs: SSTRED default order (x, y, tuning, stokes, scan)
    return {5: (scan, stokes, tuning), 4: (scan, tuning), 3: (scan,)}.get(
        n, (slice(None), slice(None)))


def read_sst_frame(path, scan=0, tuning=0, stokes=0, hdu=0):
    """
    Read one 2-D frame + its header pointing from an SST FITS file.

    * SSTRED cubes (x, y, tuning, stokes, scan; WCS-TAB extension): pointing,
      plate scale, rotation and time come from the tabulated corners.
    * Plain 2-D FITS with a normal WCS: read via astropy.
    Only the requested frame is read from disk (works for 50 GB cubes and for
    BSCALE/BZERO-scaled integer cubes). Anything it cannot work out is left as
    NaN; pass --tx/--ty/--scale/--time.
    """
    with fits.open(path) as hdul:
        hdr = hdul[hdu].header
        img = np.asarray(hdul[hdu].section[_frame_slice(hdr, scan, tuning, stokes)], dtype=float)
        if img.ndim != 2:
            raise ValueError(f"Selected frame has shape {img.shape}; check --scan/--tuning/--stokes")
        ny, nx = img.shape

        tx = ty = scale = np.nan
        rot = 0.0
        obstime = None
        note = ""
        roles = _axis_roles(hdr)
        is_tab = any(str(hdr.get(f"CTYPE{i}", "")).upper().endswith("-TAB")
                     for i in range(1, hdr["NAXIS"] + 1))
        if is_tab:
            hpln, hplt, tval, (xi, yi) = _sstred_tab_coords(hdul, hdr, scan, tuning)
            # Bilinear interpolation of the corner table to the frame centre
            xc, yc = (nx + 1) / 2, (ny + 1) / 2          # 1-based centre
            fx = (xc - xi[0]) / (xi[-1] - xi[0])
            fy = (yc - yi[0]) / (yi[-1] - yi[0])

            def bil(a):
                return ((1 - fx) * (1 - fy) * a[0, 0] + fx * (1 - fy) * a[0, -1]
                        + (1 - fx) * fy * a[-1, 0] + fx * fy * a[-1, -1])

            tx, ty = bil(hpln), bil(hplt)
            # plate scale & rotation from the bottom edge (x direction)
            dxw = hpln[0, -1] - hpln[0, 0]
            dyw = hplt[0, -1] - hplt[0, 0]
            scale = np.hypot(dxw, dyw) / (xi[-1] - xi[0])
            rot = np.degrees(np.arctan2(dyw, dxw))
            ref = _time_ref(hdr)
            if tval is None and "TIME" in roles:   # linear (non-tabulated) time axis
                i = roles["TIME"]
                tunit = u.Unit(str(hdr.get(f"CUNIT{i}", "s")).strip() or "s")
                tval = (hdr.get(f"CRVAL{i}", 0.0) + hdr.get(f"CDELT{i}", 1.0)
                        * (scan + 1 - hdr.get(f"CRPIX{i}", 1.0))) * tunit
            if tval is not None and ref is not None:
                obstime = ref + tval
            note = "pointing from WCS-TAB"
        else:
            try:
                w = WCS(hdr).celestial
                c = w.pixel_to_world_values((nx - 1) / 2, (ny - 1) / 2)
                c1 = w.pixel_to_world_values((nx - 1) / 2 + 1, (ny - 1) / 2)
                cu = [u.Unit(x) for x in w.wcs.cunit]
                tx, ty = (c[0] * cu[0]).to_value(u.arcsec), (c[1] * cu[1]).to_value(u.arcsec)
                ddx = ((c1[0] - c[0]) * cu[0]).to_value(u.arcsec)
                ddy = ((c1[1] - c[1]) * cu[1]).to_value(u.arcsec)
                scale = float(np.hypot(ddx, ddy))
                rot = float(np.degrees(np.arctan2(ddy, ddx)))
                note = "pointing from 2-D WCS"
            except Exception as err:  # noqa: BLE001
                note = f"no usable WCS ({err})"

        if obstime is None:
            for k in ("DATE-AVG", "DATE-OBS", "DATE-BEG"):
                if k in hdr:
                    obstime = Time(hdr[k])
                    break
        # sanity check: time inside the header's DATE-BEG/DATE-END window?
        if obstime is not None and "DATE-BEG" in hdr and "DATE-END" in hdr:
            t0, t1 = Time(hdr["DATE-BEG"]), Time(hdr["DATE-END"])
            if not (t0 - 5 * u.min <= obstime <= t1 + 5 * u.min):
                warnings.warn(f"Scan time {obstime.isot} is outside DATE-BEG/END "
                              f"({t0.isot} - {t1.isot}); check it or pass --time.")
        return SSTFrame(img, obstime, tx, ty, scale, rot, hdr, note)


def fetch_hmi(obstime, series="hmi.Ic_45s", email=None, path="."):
    """Download the HMI frame nearest `obstime` from JSOC (needs a registered email)."""
    from sunpy.net import Fido, attrs as a
    t = Time(obstime)
    if email is None:
        raise ValueError("JSOC needs a registered notify email: fetch_hmi(..., email='you@x')")
    res = Fido.search(a.Time(t - 25 * u.s, t + 25 * u.s), a.jsoc.Series(series),
                      a.jsoc.Notify(email))
    files = Fido.fetch(res, path=path)
    maps = [sunpy.map.Map(f) for f in files]
    return min(maps, key=lambda m: abs((m.date - t).to_value(u.s)))


# --------------------------------------------------------------------------
# Core fitting
# --------------------------------------------------------------------------
def _valid_mask(img):
    """Finite pixels, minus the constant fill SSTRED puts outside the derotated FOV."""
    m = np.isfinite(img)
    edge = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    edge = edge[np.isfinite(edge)]
    if edge.size:
        vals, counts = np.unique(edge, return_counts=True)
        if counts.max() > 0.1 * edge.size:
            m &= img != vals[np.argmax(counts)]
    return m


def _degrade(img, p0, p, fwhm):
    """Smooth SST frame to ~HMI resolution and resample to pixel size p (same centre)."""
    mask = _valid_mask(img)
    work = np.where(mask, img, np.nanmedian(img[mask])).astype(float)
    sigma = fwhm / 2.3548 / p0
    work = ndimage.gaussian_filter(work, sigma)
    msk = ndimage.gaussian_filter(mask.astype(float), sigma)
    ny, nx = img.shape
    nxs, nys = int(nx * p0 / p), int(ny * p0 / p)
    ys, xs = np.mgrid[0:nys, 0:nxs].astype(float)
    x0 = (nx - 1) / 2 + (xs - (nxs - 1) / 2) * p / p0
    y0 = (ny - 1) / 2 + (ys - (nys - 1) / 2) * p / p0
    S = ndimage.map_coordinates(work, [y0, x0], order=1, mode="nearest")
    M = ndimage.map_coordinates(msk, [y0, x0], order=1, mode="constant", cval=0) > 0.98
    return S, M


def _grid_header(shape, center, p):
    ny, nx = shape
    return make_fitswcs_header(np.zeros((ny, nx)), center,
                               reference_pixel=[(nx - 1) / 2, (ny - 1) / 2] * u.pix,
                               scale=[p, p] * u.arcsec / u.pix)


def _reproject_hmi(hmi_map, header):
    with propagate_with_solar_surface():
        out = hmi_map.reproject_to(header)
    return np.asarray(out.data, dtype=float)


def _rotmat(rot_deg):
    t = np.deg2rad(rot_deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def _corr(a, b, m):
    m = m & np.isfinite(a) & np.isfinite(b)
    if m.sum() < 50:
        return -1.0
    a = a[m] - a[m].mean()
    b = b[m] - b[m].mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else -1.0


class _Model:
    """Samples the HMI grid H at the positions of the (coarse) SST pixels."""

    def __init__(self, H, s_shape, p):
        self.H = H
        self.p = p
        nys, nxs = s_shape
        ys, xs = np.mgrid[0:nys, 0:nxs].astype(float)
        self.u = xs - (nxs - 1) / 2
        self.v = ys - (nys - 1) / 2
        NY, NX = H.shape
        self.C = ((NX - 1) / 2, (NY - 1) / 2)

    def __call__(self, dx, dy, rot, logs):
        R = _rotmat(rot) * np.exp(logs)
        X = self.C[0] + R[0, 0] * self.u + R[0, 1] * self.v + dx / self.p
        Y = self.C[1] + R[1, 0] * self.u + R[1, 1] * self.v + dy / self.p
        return ndimage.map_coordinates(self.H, [Y, X], order=1, mode="constant", cval=np.nan)


@dataclass
class CoalignResult:
    dx: float                    # arcsec, shift of SST field centre (solar-x)
    dy: float                    # arcsec (solar-y)
    rot: float                   # deg, residual CCW rotation of SST frame
    scale_factor: float          # true plate scale = scale_factor * header plate scale
    corr_before: float
    corr_after: float
    center: SkyCoord             # corrected coordinate of the frame centre
    header: dict                 # corrected 2-D sunpy/FITS header for the full-res frame
    sst_map: sunpy.map.GenericMap
    diagnostics: dict = field(default_factory=dict, repr=False)

    def summary(self):
        return (f"dx = {self.dx:+.2f}\"  dy = {self.dy:+.2f}\"  rot = {self.rot:+.3f} deg  "
                f"scale x {self.scale_factor:.4f}  |  corr {self.corr_before:.3f} -> "
                f"{self.corr_after:.3f}  |  centre = ({self.center.Tx.to_value(u.arcsec):.2f}\", "
                f"{self.center.Ty.to_value(u.arcsec):.2f}\")")


def coalign_sst_to_hmi(frame: SSTFrame, hmi_map, *, fit_res=0.25, sst_fwhm=1.0,
                       pad=60.0, rot_search=(-2.0, 2.0, 0.5), fit_rotation=True,
                       fit_scale=True, negate=False, telescope="SST", instrument=None):
    """
    Fit an SST frame to an HMI map; return a CoalignResult with a corrected header.

    fit_res    : pixel size of the working grid [arcsec]; 0.25 (= HMI/2) is a good default
    sst_fwhm   : Gaussian FWHM used to degrade SST towards HMI resolution [arcsec]
    pad        : search radius around the header pointing [arcsec]; SST pointing can be
                 off by ~10" (calibrated) up to 1-2' (uncalibrated)
    rot_search : (min, max, step) of trial rotations for the coarse search [deg]
    fit_rotation / fit_scale : free the residual rotation / plate-scale factor
    negate     : flip the sign of the SST image (e.g. Stokes V vs HMI Blos with opposite sign)
    """
    p0, p = frame.scale, fit_res
    observer = sst_observer(frame.obstime, frame.header)
    frame_hpc = Helioprojective(observer=observer, obstime=frame.obstime)
    center0 = SkyCoord(frame.tx * u.arcsec, frame.ty * u.arcsec, frame=frame_hpc)

    img = -frame.data if negate else frame.data
    S, M = _degrade(img, p0, p, sst_fwhm)
    nys, nxs = S.shape

    npad = int(np.ceil(pad / p))
    H_hdr = _grid_header((nys + 2 * npad, nxs + 2 * npad), center0, p)
    H = _reproject_hmi(hmi_map, H_hdr)
    H_ok = np.isfinite(H)
    if H_ok.mean() < 0.5:
        raise RuntimeError("HMI does not cover the SST field: check time / pointing / HMI file.")
    Hf = np.where(H_ok, H, np.nanmedian(H))
    model = _Model(H, S.shape, p)
    base_rot = frame.rot

    corr_before = _corr(model(0, 0, base_rot, 0), S, M)

    # ---- coarse: template matching over trial rotations ---------------------
    best = (-np.inf, 0.0, 0.0, base_rot)
    cs = ((nxs - 1) / 2, (nys - 1) / 2)
    ys, xs = np.mgrid[0:nys, 0:nxs].astype(float)
    uu, vv = xs - cs[0], ys - cs[1]
    crop = 0.6
    h2, w2 = int(nys * crop) // 2, int(nxs * crop) // 2
    y1, y2, x1, x2 = int(cs[1]) - h2, int(cs[1]) + h2, int(cs[0]) - w2, int(cs[0]) + w2
    tcx, tcy = (x1 + x2 - 1) / 2 - cs[0], (y1 + y2 - 1) / 2 - cs[1]
    trial = np.arange(rot_search[0], rot_search[1] + 1e-9, rot_search[2]) if fit_rotation else [0.0]
    for dr in trial:
        rot = base_rot + dr
        Ri = _rotmat(-rot)              # SST pixel <- HMI-grid offset
        sx = cs[0] + Ri[0, 0] * uu + Ri[0, 1] * vv
        sy = cs[1] + Ri[1, 0] * uu + Ri[1, 1] * vv
        T = ndimage.map_coordinates(S, [sy, sx], order=1, mode="nearest")[y1:y2, x1:x2]
        cc = match_template(Hf, T)
        iy, ix = np.unravel_index(np.argmax(cc), cc.shape)
        if cc[iy, ix] > best[0]:
            # sub-pixel refinement (parabola)
            def sub(c, i, n):
                if 0 < i < n - 1:
                    a, b, d = c[i - 1], c[i], c[i + 1]
                    den = a - 2 * b + d
                    return i + 0.5 * (a - d) / den if den != 0 else i
                return i
            fx = sub(cc[iy, :], ix, cc.shape[1])
            fy = sub(cc[:, ix], iy, cc.shape[0])
            dxp = fx + (x2 - x1 - 1) / 2 - tcx - model.C[0]
            dyp = fy + (y2 - y1 - 1) / 2 - tcy - model.C[1]
            best = (cc[iy, ix], dxp * p, dyp * p, rot)
    _, dx0, dy0, rot0 = best

    # ---- fine: Nelder-Mead on (dx, dy, rot, log scale) ----------------------
    free = [True, True, fit_rotation, fit_scale]
    x_full0 = np.array([dx0, dy0, rot0, 0.0])
    steps = np.array([0.5, 0.5, 0.3, 0.005])

    def unpack(xf):
        full = x_full0.copy()
        full[np.array(free)] = xf
        return full

    def cost(xf):
        return 1.0 - _corr(model(*unpack(xf)), S, M)

    xf0 = x_full0[np.array(free)]
    simplex = [xf0] + [xf0 + np.eye(len(xf0))[i] * steps[np.array(free)][i]
                       for i in range(len(xf0))]
    res = optimize.minimize(cost, xf0, method="Nelder-Mead",
                            options=dict(initial_simplex=np.array(simplex),
                                         xatol=1e-4, fatol=1e-7, maxiter=4000))
    dx, dy, rot, logs = unpack(res.x)
    corr_after = 1.0 - res.fun
    sfac = float(np.exp(logs))

    # ---- sanity checks -------------------------------------------------------
    if max(abs(dx), abs(dy)) > 0.8 * pad:
        warnings.warn(f"Fitted shift ({dx:+.1f}\", {dy:+.1f}\") is near the search limit "
                      f"(pad={pad}\"); rerun with a larger --pad.")
    if corr_after < 0.5:
        warnings.warn(f"Low correlation after fit (r={corr_after:.2f}): wrong HMI time, wrong "
                      "channel (line core?), no spots/pores in the field, or pointing off by "
                      "more than --pad. Check the diagnostic plot.")
    if fit_scale and abs(sfac - 1) > 0.03:
        warnings.warn(f"Plate-scale factor {sfac:.3f} is >3% from nominal: probably poorly "
                      "constrained (e.g. one compact feature). Consider --no-scale.")
    if fit_rotation and abs(rot - base_rot) > max(abs(rot_search[0]), abs(rot_search[1])) + 0.5:
        warnings.warn(f"Fitted rotation {rot - base_rot:+.2f} deg is outside --rot-search: "
                      "poorly constrained, or widen --rot-search.")

    # ---- corrected WCS for the full-resolution frame ------------------------
    grid_wcs = sunpy.map.Map(np.zeros((2, 2)), H_hdr).wcs   # cheap WCS of the HMI grid
    center = grid_wcs.pixel_to_world(model.C[0] + dx / p, model.C[1] + dy / p)
    center = SkyCoord(center.Tx, center.Ty, frame=frame_hpc)
    ny, nx = frame.data.shape
    hdr = make_fitswcs_header(frame.data, center,
                              reference_pixel=[(nx - 1) / 2, (ny - 1) / 2] * u.pix,
                              scale=[sfac * p0, sfac * p0] * u.arcsec / u.pix,
                              rotation_matrix=_rotmat(rot),
                              telescope=telescope, instrument=instrument)
    hdr["comment"] = (f"WCS fitted to HMI: dx={dx:+.3f} dy={dy:+.3f} arcsec, "
                      f"rot={rot:+.4f} deg, scale x{sfac:.5f}, corr={corr_after:.3f}")
    sst_map = sunpy.map.Map(frame.data, hdr)

    diag = dict(S=S, M=M, H=H, H_header=H_hdr, model_before=model(0, 0, base_rot, 0),
                model_after=model(dx, dy, rot, logs), coarse=(dx0, dy0, rot0),
                fit_res=p, optimizer=res)
    return CoalignResult(dx, dy, rot - base_rot, sfac, corr_before, corr_after,
                         center, hdr, sst_map, diag)


# --------------------------------------------------------------------------
# Time series: fit rotation/scale once, shifts per scan, smooth in time
# --------------------------------------------------------------------------
def coalign_series(frames, hmi_maps, *, step=10, poly_deg=1, **kw):
    """
    frames   : list of SSTFrame (one per scan, e.g. the wideband channel) from a cube
               whose scans are already co-aligned with each other (SSTRED cubes are)
    hmi_maps : list of HMI maps covering the time range (nearest one is used)

    Fits every `step`-th frame. Rotation and scale are fixed to the median of a
    first free fit; then the *corrected field-centre coordinates* (header
    pointing + fitted offset) are fitted with a polynomial of `poly_deg` in time
    and evaluated for every scan. Smoothing the absolute centre (not the offset)
    removes the scan-to-scan jitter of the header pointing as well as the fit
    noise; in a co-aligned cube the true centre only drifts smoothly (solar
    rotation). Returns (per-scan corrected headers, table).
    """
    def nearest_hmi(t):
        return min(hmi_maps, key=lambda m: abs((m.date - t).to_value(u.s)))

    kw2 = {k: v for k, v in kw.items() if k not in ("fit_rotation", "fit_scale")}
    idx = list(range(0, len(frames), step))
    first = [coalign_sst_to_hmi(frames[i], nearest_hmi(frames[i].obstime), **kw)
             for i in idx[: max(3, len(idx) // 4)]]
    rot_med = float(np.median([r.rot for r in first]))
    s_med = float(np.median([r.scale_factor for r in first]))

    t_fit, cxs, cys, cors = [], [], [], []
    for i in idx:
        fr = frames[i]
        fr_fixed = SSTFrame(fr.data, fr.obstime, fr.tx, fr.ty, fr.scale * s_med,
                            fr.rot + rot_med, fr.header)
        r = coalign_sst_to_hmi(fr_fixed, nearest_hmi(fr.obstime), fit_rotation=False,
                               fit_scale=False, **kw2)
        t_fit.append((fr.obstime - frames[0].obstime).to_value(u.s))
        cxs.append(r.center.Tx.to_value(u.arcsec))
        cys.append(r.center.Ty.to_value(u.arcsec))
        cors.append(r.corr_after)
    t_fit, cxs, cys, cors = map(np.asarray, (t_fit, cxs, cys, cors))
    w = np.clip(cors, 0, None) ** 2
    deg = min(poly_deg, len(t_fit) - 1)
    pcx = np.polyfit(t_fit, cxs, deg, w=w)
    pcy = np.polyfit(t_fit, cys, deg, w=w)
    resid = np.hypot(cxs - np.polyval(pcx, t_fit), cys - np.polyval(pcy, t_fit))

    headers = []
    for fr in frames:
        tt = (fr.obstime - frames[0].obstime).to_value(u.s)
        obs = sst_observer(fr.obstime, fr.header)
        hpc = Helioprojective(observer=obs, obstime=fr.obstime)
        c = SkyCoord(np.polyval(pcx, tt) * u.arcsec, np.polyval(pcy, tt) * u.arcsec, frame=hpc)
        ny, nx = fr.data.shape
        headers.append(make_fitswcs_header(
            fr.data, c, reference_pixel=[(nx - 1) / 2, (ny - 1) / 2] * u.pix,
            scale=[s_med * fr.scale] * 2 * u.arcsec / u.pix,
            rotation_matrix=_rotmat(fr.rot + rot_med)))
    table = dict(t=t_fit, cx=cxs, cy=cys, resid=resid, corr=cors, rot=rot_med,
                 scale_factor=s_med, poly_cx=pcx, poly_cy=pcy)
    return headers, table


def corner_coords(header, shape):
    """HPLN/HPLT [arcsec] of the four corner pixels, shape (2, 2, 2) = [j_y, i_x, (Tx, Ty)]."""
    w = sunpy.map.Map(np.zeros(shape), header).wcs
    ny, nx = shape
    out = np.zeros((2, 2, 2))
    for j, y in enumerate([0, ny - 1]):
        for i, x in enumerate([0, nx - 1]):
            c = w.pixel_to_world(x, y)
            out[j, i] = c.Tx.to_value(u.arcsec), c.Ty.to_value(u.arcsec)
    return out


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------
def _norm_large_scale(img, mask, sigma_px):
    """Divide by a masked large-scale smooth (removes CLV gradient and intensity scale)."""
    f = np.where(mask, img, 0.0)
    num = ndimage.gaussian_filter(f, sigma_px)
    den = ndimage.gaussian_filter(mask.astype(float), sigma_px)
    with np.errstate(invalid="ignore", divide="ignore"):
        bg = num / den
        out = img / bg
    return np.where(mask & np.isfinite(out), out, 1.0)


def residual_check(sst_map, hmi_map, *, sst_fwhm=1.0, fit_res=0.25, search=3.0,
                   dark=0.8, min_area=1.5, margin=2.5, min_corr=0.5, smooth=1.5, verbose=True):
    """
    Check the WCS of a full-resolution SST map against HMI around each dark feature
    (umbra, pores) - the features that actually constrain the alignment.

    For every dark feature in the (degraded, CLV-normalised) SST image, a window
    around it is cross-correlated with HMI within +-`search` arcsec. An affine
    model fitted to the feature offsets separates
        uniform offset  -> pointing / biased fit / wrong reference image
        rotation        -> dTx changes with Y, dTy with X
        scale           -> dTx grows with X, dTy with Y
    Offsets are the correction to ADD to the SST WCS (positive dTx = the feature
    is really further west than the SST header says).
    Returns dict(features=[(X, Y, dTx, dTy, corr, area)], shift, rot_deg, scale).
    """
    data = np.asarray(sst_map.data, dtype=float)
    ny, nx = data.shape
    w = sst_map.wcs
    cd = w.wcs.get_pc() * w.wcs.cdelt[:, None]
    p0 = np.sqrt(abs(np.linalg.det(cd))) * u.Unit(w.wcs.cunit[0]).to(u.arcsec)
    p = fit_res
    k = p / p0
    S, M = _degrade(data, p0, p, sst_fwhm)
    nys, nxs = S.shape
    c0 = ((nx - 1) / 2, (ny - 1) / 2)
    cs = ((nxs - 1) / 2, (nys - 1) / 2)
    npad = int(np.ceil(search / p))
    meta = sst_map.meta
    hdr = dict(meta)
    for i, (c0i, csi) in enumerate([(c0[0], cs[0]), (c0[1], cs[1])], start=1):
        hdr[f"cdelt{i}"] = meta[f"cdelt{i}"] * k
        hdr[f"crpix{i}"] = csi + (meta[f"crpix{i}"] - 1 - c0i) / k + 1 + npad
    gmap = sunpy.map.Map(np.zeros((nys + 2 * npad, nxs + 2 * npad)), hdr)
    with propagate_with_solar_surface():
        H = np.asarray(hmi_map.reproject_to(gmap.wcs).data, dtype=float)
    Hm = np.isfinite(H)
    big = 8.0 / p                                   # ~8" large-scale smoothing
    Sd = _norm_large_scale(S, M, big)                # CLV-normalised, for detection only
    # Images for matching: extra smoothing of both, because granulation differs
    # between the two (it evolves in minutes, and 720 s HMI averages it away).
    Sn, Hn = S, np.where(Hm, H, np.nanmedian(H))
    if smooth > 0:
        Sn = ndimage.gaussian_filter(Sn, smooth / 2.3548 / p)
        Hn = ndimage.gaussian_filter(Hn, smooth / 2.3548 / p)
    gw = gmap.wcs

    def world(xp, yp):
        c = gw.pixel_to_world(xp, yp)
        return c.Tx.to_value(u.arcsec), c.Ty.to_value(u.arcsec)

    xcen, ycen = world(cs[0] + npad, cs[1] + npad)
    inner = ndimage.binary_erosion(M, iterations=int(margin / p))
    lab, nlab = ndimage.label((Sd < dark) & M)
    feats = []
    mpx = int(np.ceil(margin / p))
    for sl_i, sl in enumerate(ndimage.find_objects(lab), start=1):
        comp = lab[sl] == sl_i
        area = comp.sum() * p * p
        if area < min_area:
            continue
        cy_, cx_ = ndimage.center_of_mass(1 - Sd[sl], lab[sl], sl_i)
        cy_, cx_ = cy_ + sl[0].start, cx_ + sl[1].start
        if not inner[int(round(cy_)), int(round(cx_))]:
            continue                                  # too close to the FOV edge
        y1, y2 = max(sl[0].start - mpx, 0), min(sl[0].stop + mpx, nys)
        x1, x2 = max(sl[1].start - mpx, 0), min(sl[1].stop + mpx, nxs)
        # Masked correlation: only pixels inside the SST field are compared, at
        # every trial shift (features cut by the FOV edge would otherwise bias it)
        T, Mt = Sn[y1:y2, x1:x2], M[y1:y2, x1:x2]
        R = Hn[y1:y2 + 2 * npad, x1:x2 + 2 * npad]
        th, tw = T.shape
        tv = T[Mt] - T[Mt].mean()
        cc = np.full((2 * npad + 1, 2 * npad + 1), -1.0)
        for oy in range(2 * npad + 1):
            for ox in range(2 * npad + 1):
                rv = R[oy:oy + th, ox:ox + tw][Mt]
                rv = rv - rv.mean()
                den = np.sqrt((tv * tv).sum() * (rv * rv).sum())
                cc[oy, ox] = (tv * rv).sum() / den if den > 0 else -1.0
        iy, ix = np.unravel_index(np.argmax(cc), cc.shape)

        def sub(c, i0, n):
            if 0 < i0 < n - 1:
                a, b, d = c[i0 - 1], c[i0], c[i0 + 1]
                den = a - 2 * b + d
                return i0 + 0.5 * (a - d) / den if den != 0 else float(i0)
            return float(i0)
        fx, fy = sub(cc[iy, :], ix, cc.shape[1]), sub(cc[:, ix], iy, cc.shape[0])
        edge = ix in (0, cc.shape[1] - 1) or iy in (0, cc.shape[0] - 1)
        X0, Y0 = world(cx_ + npad, cy_ + npad)
        X1, Y1 = world(cx_ + npad + fx - npad, cy_ + npad + fy - npad)
        feats.append((X0 - xcen, Y0 - ycen, X1 - X0, Y1 - Y0, float(cc[iy, ix]),
                      float(area), edge))

    good = [f for f in feats if f[4] >= min_corr and not f[6]]
    out = dict(features=feats, shift=(np.nan, np.nan), rot_deg=np.nan, scale=np.nan)
    if good:
        wts = np.array([f[4] * np.sqrt(f[5]) for f in good])
        out["shift"] = (float(np.average([f[2] for f in good], weights=wts)),
                        float(np.average([f[3] for f in good], weights=wts)))
    span = np.ptp([f[0] for f in good]) + np.ptp([f[1] for f in good]) if good else 0
    if len(good) >= 4 and span > 15:
        A = np.array([[1, f[0], f[1]] for f in good]) * wts[:, None]
        a, b, c = np.linalg.lstsq(A, np.array([f[2] for f in good]) * wts, rcond=None)[0]
        d, e, f_ = np.linalg.lstsq(A, np.array([f[3] for f in good]) * wts, rcond=None)[0]
        out.update(shift=(float(a), float(d)), rot_deg=float(np.degrees((e - c) / 2)),
                   scale=float(1 + (b + f_) / 2))
    if verbose:
        print("Residual check vs HMI around dark features (correction to ADD, arcsec)")
        print("   feature at (X, Y)     area     dTx     dTy    corr")
        for f in sorted(feats, key=lambda f: -f[5]):
            flag = "" if (f[4] >= min_corr and not f[6]) else "   (ignored)"
            print(f"   ({f[0]:+6.1f}, {f[1]:+6.1f})  {f[5]:6.1f}   {f[2]:+6.2f}  {f[3]:+6.2f}   "
                  f"{f[4]:.2f}{flag}")
        a, d = out["shift"]
        msg = f"   -> offset ({a:+.2f}, {d:+.2f})\""
        if np.isfinite(out["rot_deg"]):
            msg += f"   rotation {out['rot_deg']:+.3f} deg   scale x{out['scale']:.4f}"
        else:
            msg += "   (too few / too clustered features to fit rotation and scale)"
        if not good:
            msg = (f"   -> no feature matched within +-{search}\": the WCS is off by more than "
                   "that, or the field has no pores/umbra (check the plot)")
        print(msg + f"   [{len(good)} features used]")
    return out


def plot_check(result: CoalignResult, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = result.diagnostics
    S, M = d["S"], d["M"]
    p = d["fit_res"]
    ny, nx = S.shape
    ext = [-(nx - 1) / 2 * p, (nx - 1) / 2 * p, -(ny - 1) / 2 * p, (ny - 1) / 2 * p]
    Sm = np.where(M, S, np.nan)
    fig, axs = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for ax, key, title in [(axs[0], "model_before", f"Header WCS  (r = {result.corr_before:.3f})"),
                           (axs[1], "model_after", f"Fitted WCS  (r = {result.corr_after:.3f})")]:
        ax.imshow(Sm, origin="lower", cmap="gray", extent=ext)
        hm = d[key]
        if np.nanpercentile(hm, 5) < 0 < np.nanpercentile(hm, 95):   # signed (magnetogram)
            t = np.nanpercentile(np.abs(hm), 90)
            lev, cols = [-t, t], ["blue", "red"]
        else:                                                        # intensity: spots/pores
            lev, cols = np.nanpercentile(hm, [8, 25]), ["red", "orange"]
        ax.contour(hm, levels=lev, colors=cols, linewidths=0.8, origin="lower", extent=ext)
        ax.set_title(title + "\nSST (grey) + HMI contours")
        ax.set_xlabel("offset from field centre [arcsec]")
    b = d["model_after"]
    ok = M & np.isfinite(b)
    a = (S - S[ok].mean()) / S[ok].std()
    b = (b - b[ok].mean()) / b[ok].std()
    axs[2].imshow(np.where(ok, a - b, np.nan), origin="lower", cmap="RdBu_r",
                  vmin=-2, vmax=2, extent=ext)
    axs[2].set_title("SST - HMI (normalised), after fit")
    fig.suptitle(result.summary(), fontsize=10)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("Typical use")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sst", required=True, help="SST FITS file (SSTRED cube or 2-D frame)")
    ap.add_argument("--hmi", required=True, help="HMI FITS file (Ic_45s or M_45s), near SST time")
    ap.add_argument("--scan", type=int, default=0)
    ap.add_argument("--tuning", type=int, default=0)
    ap.add_argument("--stokes", type=int, default=0)
    ap.add_argument("--tx", type=float, help="override header pointing, solar-x [arcsec]")
    ap.add_argument("--ty", type=float, help="override header pointing, solar-y [arcsec]")
    ap.add_argument("--scale", type=float, help="override plate scale [arcsec/px]")
    ap.add_argument("--time", help="override frame time (ISO, UTC)")
    ap.add_argument("--pad", type=float, default=60.0, help="search radius [arcsec]")
    ap.add_argument("--fit-res", type=float, default=0.25, help="working pixel [arcsec]")
    ap.add_argument("--fwhm", type=float, default=1.0, help="SST degradation FWHM [arcsec]")
    ap.add_argument("--rot-search", type=float, nargs=3, default=(-2, 2, 0.5),
                    metavar=("MIN", "MAX", "STEP"))
    ap.add_argument("--no-rotation", action="store_true", help="do not fit rotation")
    ap.add_argument("--no-scale", action="store_true", help="do not fit plate scale")
    ap.add_argument("--negate", action="store_true", help="flip SST sign (Stokes V vs Blos)")
    ap.add_argument("--out", help="write the SST frame with corrected header to this FITS")
    ap.add_argument("--plot", help="write a diagnostic PNG")
    ap.add_argument("--check-only", action="store_true",
                    help="--sst is an already-aligned 2-D map: only run the tile residual check")
    args = ap.parse_args(argv)
    if args.check_only:
        residual_check(sunpy.map.Map(args.sst), sunpy.map.Map(args.hmi), sst_fwhm=args.fwhm,
                       fit_res=args.fit_res)
        return

    fr = read_sst_frame(args.sst, args.scan, args.tuning, args.stokes)
    if args.tx is not None:
        fr.tx = args.tx
    if args.ty is not None:
        fr.ty = args.ty
    if args.scale is not None:
        fr.scale = args.scale
    if args.time is not None:
        fr.obstime = Time(args.time)
    print(f"SST frame  : {fr.data.shape}  ({fr.note})")
    print(f"  time     : {fr.obstime.isot if fr.obstime is not None else '??'}")
    print(f"  pointing : ({fr.tx:.2f}\", {fr.ty:.2f}\")   scale {fr.scale:.5f}\"/px   "
          f"rot {fr.rot:+.3f} deg")
    if fr.obstime is None or not np.isfinite([fr.tx, fr.ty, fr.scale]).all():
        ap.error("Pointing/time missing: pass --tx --ty --scale --time")

    hmi = sunpy.map.Map(args.hmi)
    print(f"HMI        : {hmi.measurement} {hmi.date.isot}  "
          f"(dt = {(hmi.date - fr.obstime).to_value(u.s):+.1f} s)")

    res = coalign_sst_to_hmi(fr, hmi, fit_res=args.fit_res, sst_fwhm=args.fwhm,
                             pad=args.pad, rot_search=tuple(args.rot_search),
                             fit_rotation=not args.no_rotation,
                             fit_scale=not args.no_scale, negate=args.negate)
    print("Result     :", res.summary())
    cc = corner_coords(res.header, fr.data.shape)
    print("Corners [Tx, Ty] arcsec (LL, LR / UL, UR):")
    print(np.array2string(cc, precision=2))
    residual_check(res.sst_map, hmi, sst_fwhm=args.fwhm, fit_res=args.fit_res)
    if args.out:
        res.sst_map.save(args.out, overwrite=True)
        print("wrote", args.out)
    if args.plot:
        plot_check(res, args.plot)
        print("wrote", args.plot)


if __name__ == "__main__":
    main()
