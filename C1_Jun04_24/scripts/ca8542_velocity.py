#!/usr/bin/env python3
"""
ca8542_velocity.py
==================
Velocities of chromospheric brightenings in SST/CRISP Ca II 8542 cubes.

WHAT IT MEASURES
----------------
Line-of-sight (Doppler) velocity, in km/s.  Sign convention: v > 0 = redshift =
motion away from the observer (a downflow near disk centre).

  core      Parabola through the 3 scan points around the line-core minimum
            (absorption profiles), the emission peak (emission-core profiles)
            or the central dip (self-reversed emission, like Ca II K3).
  cog       Centre of gravity of the core region, after subtracting a linear
            baseline (window = +-cog_hw around the core; for emission
            profiles, from trough to trough).
  bisector  Bisector of the line at several fractional levels between the core
            and the line "shoulders". Low levels (0.1) sample the line core
            (upper chromosphere); high levels (0.7) sample the inner wings
            (lower chromosphere / upper photosphere).
  asym      Wing asymmetry D(dl) = (I(-dl) - I(+dl)) / (I(-dl) + I(+dl)),
            minus the quiet-Sun value. Qualitative only. For an absorption line,
            D > 0 means a redshift. For enhanced emission wings (Ellerman-bomb-like),
            D > 0 means the blue wing is brighter.

Every velocity is measured relative to a quiet-Sun (QS) reference profile
taken from a box you choose, using the same method, so method-specific
biases cancel. The reference is re-measured in every frame.

Each pixel is classified automatically (--mode auto):
  absorption   normal or raised core, and Ellerman-bomb-like profiles (bright
               wings around a dark core)
  emission     a core peak flanked by troughs, or a broad core above the wings
  self-reversed emission with a central dip (flagged separately)
The maps panel outlines emission pixels in orange. Check the class in
profile.png before trusting a number.

Plane-of-sky (POS) velocity: a time-distance diagram along a slit. The
brightening is tracked frame by frame (a centroid around the slit maximum)
and fitted with a straight line, which gives a speed and a 1-sigma error.

CRISP cavity errors: SSTRED does not resample the narrowband data for them.
It stores a wavelength map in a WCSDVARR extension (header: CWDIS3 = 'Lookup',
DW3 = ... record keywords), and the true wavelength of a pixel is the
tabulated one plus that map (Loefdahl et al. 2021, A&A 653, A68, App. B).
The script finds this extension and adds the map to every measured line
position, to the quiet-Sun reference and to the wing-asymmetry offsets.
Without it, velocities carry a smooth false pattern of up to
CWERR3 x 351 km/s per nm (~4 km/s for CWERR3 = 0.011 nm). The maps panel
shows the shift that was removed. Use --no-cavity only to compare.

Irregular cadence: frame times come from WCS-TAB. Data gaps are shown as gaps
in the time-distance and time-series plots, and speeds are fitted against
the real times. With a known WCS-TAB, the script also prints mu at the kernel.

Optional: chromospheric B_LOS from the weak-field approximation (WFA, needs
Stokes V) and the Alfven speed for a range of hydrogen densities, so you can
compare the outflow speed with v_A.

INPUT
-----
* SSTRED / SOLARNET FITS cube (primary HDU, numpy order (nt, nstokes, nwav, ny, nx)).
  The axis order comes from the CTYPEn keywords. Wavelengths, times and pixel
  scale come from the WCS-TAB extension, in the same layout that
  ISPy.io.solarnet.get_wav / get_time read.
* Any other array (.npy, or a FITS file without WCS-TAB): give --axes
  (e.g. 'twyx' or 'tswyx') and --wav (a .npy or text file of wavelengths,
  either absolute or offsets from line centre; the unit is auto-detected or
  set with --wav-unit). A legacy CRISPEX .fcube/.icube can be read with
  ISPy.io.lapalma and saved with np.save first.

Pixel coordinates are (x, y) = (column, row) in the cube, the same as
imshow(..., origin='lower').

EXAMPLE
-------
  python ca8542_velocity.py nb_8542_..._im.fits \\
      --qs 40 140 40 140 --frame 42 --kernel 612 488 \\
      --slit 580 450 660 520 --track 38 50 --out kernel1

  Outputs in --out: maps.png, profile.png, kernel_timeseries.png,
  time_distance.png, results.npz, summary.json

  Find the pixel numbers first: open the cube in CRISPEX or plot a line-core
  image, choose the kernel, a quiet-Sun box away from plage/spots, and a slit
  along the direction in which the brightening moves or elongates.

  From Python / Jupyter:
      import ca8542_velocity as cv
      cube = cv.Cube('nb_8542_..._im.fits')
      P = cube.get(t=42, s=0)                       # (nw, ny, nx)
      ref = cv.measure_profiles(cv.qs_profile(cube, (40, 140, 40, 140), 42),
                                cube.dl, mode='absorption')
      m = cv.measure_profiles(P.reshape(cube.nw, -1), cube.dl)
      v = cv.to_velocity(m, ref)                    # v['cog'].reshape(ny, nx) ...

CAVEATS (read before you interpret the numbers)
----------------------------------------------
* Ca II 8542 is optically thick. Different methods sample different heights,
  and a velocity gradient along the line of sight distorts the profile.
  For quantitative v(height), invert selected pixels with NICOLE or STiC.
* Ellerman-bomb-type brightenings brighten the WINGS while the core stays in
  absorption. Their core velocity is the overlying canopy, not the bomb.
* CRISP scans one wavelength after another, so one 8542 scan takes several
  seconds. A transient that changes within that time can produce a fake
  asymmetry. Check neighbouring frames.
* The largest velocity you can measure is set by the scan range: about
  (half the scan range - cog_hw) x 35.1 km/s per Angstrom. Faster flows only
  show up as wing enhancements.
* CRISP 8542 scans are usually finely sampled only in the inner core. When
  the core moves into the coarsely sampled part (|v| above ~10 km/s), the
  3-point parabola gets biased (the script prints a note). Trust COG and the
  low/mid bisector levels there, and look at the profile.
* POS speeds are lower limits (projection). Combine them with v_LOS.

Written for the "High resolution flare precursors" project.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import warnings

import numpy as np

C_KMS = 299792.458          # speed of light [km/s]
LAMBDA0 = 8542.091          # Ca II 8542 rest wavelength in air [A]
GEFF = 1.10                 # effective Lande factor of Ca II 8542
C_WFA = 4.6686e-13          # e / (4 pi m_e c^2) [A^-1 G^-1]
VA_CONST = 2.1812e6         # B / sqrt(4 pi m_p n) in km/s for B [G], n [cm^-3]
KMS_PER_A = C_KMS / LAMBDA0  # 35.10 km/s per Angstrom at 8542

_STD_ORDER = "tswyx"
_CTYPE_AXIS = {"HPLN": "x", "HPLT": "y", "WAVE": "w", "STOKES": "s",
               "UTC": "t", "TIME": "t"}


# =============================================================== input / cube
def _load_1d(path):
    if path.endswith(".npy"):
        return np.load(path).astype(float).ravel()
    return np.loadtxt(path, dtype=float).ravel()


def wav_to_offsets(w, unit="auto"):
    """Return wavelength offsets from 8542.091 A, in A."""
    w = np.asarray(w, float)
    if unit == "auto":
        m = np.nanmedian(np.abs(w))
        if 853.0 < m < 855.5:
            unit = "nm"
        elif 8530.0 < m < 8555.0:
            unit = "A"
        elif 5e-7 < m < 9e-7:
            unit = "m"
        elif m < 20.0:
            unit = "offset_A"
        elif m < 5000.0 and w.min() < 0 < w.max():
            unit = "offset_mA"
        else:
            raise ValueError("Cannot infer the wavelength unit; use --wav-unit.")
    conv = {"nm": lambda x: x * 10.0 - LAMBDA0,
            "A": lambda x: x - LAMBDA0,
            "m": lambda x: x * 1e10 - LAMBDA0,
            "offset_A": lambda x: x,
            "offset_mA": lambda x: x / 1000.0}
    if unit not in conv:
        raise ValueError(f"Unknown wavelength unit {unit!r}")
    return conv[unit](w), unit


def km_per_arcsec_on(date_string):
    """km per arcsec at the Sun for an ISO date (Earth-Sun distance, ~0.1 %)."""
    d = _dt.datetime.fromisoformat(date_string.strip()[:19])
    doy = d.timetuple().tm_yday
    r_au = 1.0 - 0.01671 * np.cos(2 * np.pi * (doy - 4) / 365.256)
    return 149597870.7 * r_au * np.pi / (180.0 * 3600.0)


def _wcs_tab(hdul, hdr):
    """SOLARNET WCS-TAB coordinate array (nt, nw, n_hplt, n_hpln, 4) and the
    HPLN index vector. Located through the PSi_0 (extension) and PSi_1
    (column) keywords when present, as SSTRED writes them."""
    ext, col = None, None
    for i in range(1, 6):
        if f"PS{i}_0" in hdr and f"PS{i}_1" in hdr:
            ext, col = str(hdr[f"PS{i}_0"]).strip(), str(hdr[f"PS{i}_1"]).strip()
            break
    hpln_idx = None
    if ext is not None and ext in hdul:
        data = hdul[ext].data
        arr = np.asarray(data[col][0], float)
        names = [n.upper() for n in data.columns.names]
        if "HPLN-INDEX" in names:
            hpln_idx = np.asarray(data[data.columns.names[names.index("HPLN-INDEX")]][0],
                                  float).ravel()
        return arr, hpln_idx
    for h in hdul[1:]:                       # fallback: first matching table
        try:
            arr = np.asarray(h.data[0][0], float)
        except Exception:
            continue
        if arr.ndim == 5 and arr.shape[-1] == 4:
            return arr, None
    return None, None


def _axes_from_header(hdr, ndim):
    letters = []
    for i in range(1, ndim + 1):
        ctype = str(hdr.get(f"CTYPE{i}", "")).upper()
        key = ctype.split("-")[0]
        if key not in _CTYPE_AXIS:
            return None
        letters.append(_CTYPE_AXIS[key])
    axes = "".join(reversed(letters))     # FITS axis 1 is the last numpy axis
    return axes if len(set(axes)) == ndim else None


class Cube:
    """Lazy access to a Ca II 8542 cube with named axes t, s, w, y, x."""

    def __init__(self, path, axes=None, wav=None, wav_unit="auto", times=None,
                 cadence=None, pixscale=None, km_per_arcsec=None):
        self.path = path
        self.header = {}
        tab, hpln_idx = None, None
        self._dv = None
        if path.endswith(".npy"):
            self.raw = np.load(path, mmap_mode="r")
            shape = self.raw.shape
        else:
            from astropy.io import fits
            self._hdul = fits.open(path, memmap=True)
            hdu = next(h for h in self._hdul if h.header.get("NAXIS", 0) >= 3)
            self.header = hdu.header
            self.raw = hdu.section
            shape = tuple(hdu.shape)
            tab, hpln_idx = _wcs_tab(self._hdul, self.header)
            for h in self._hdul[1:]:
                if h.name.upper() == "WCSDVARR" and h.header.get("NAXIS", 0) > 0:
                    self._dv = h                  # cavity-error wavelength distortions
                    break
        ndim = len(shape)
        if axes is None:
            axes = _axes_from_header(self.header, ndim) or \
                {5: "tswyx", 4: "twyx", 3: "wyx"}.get(ndim)
        if axes is None or len(axes) != ndim:
            raise ValueError(f"Cube has {ndim} dims {shape}; give --axes, e.g. 'twyx'.")
        self.axes = axes
        n = dict(zip(axes, shape))
        self.nt, self.ns = n.get("t", 1), n.get("s", 1)
        self.nw, self.ny, self.nx = n["w"], n["y"], n["x"]
        if tab is not None and tab.shape[:2] != (self.nt, self.nw):
            tab = None
        self.tab = tab

        # --- wavelengths
        if wav is not None:
            w = _load_1d(wav)
        elif tab is not None:
            w = tab[0, :, 0, 0, 2]
        else:
            ia = len(axes) - axes.index("w")        # FITS axis number
            if f"CRVAL{ia}" in self.header:
                h = self.header
                w = h[f"CRVAL{ia}"] + (np.arange(self.nw) + 1 - h.get(f"CRPIX{ia}", 1)) \
                    * h.get(f"CDELT{ia}", 1)
            else:
                raise ValueError("No wavelength information: give --wav.")
        if w.size != self.nw:
            raise ValueError(f"{w.size} wavelengths given, cube has {self.nw}.")
        self.dl, self.wav_unit = wav_to_offsets(w, wav_unit)
        order = np.argsort(self.dl)
        self._worder = None if np.all(order == np.arange(self.nw)) else order
        self.dl = self.dl[order]

        # --- times [s]
        self.scan_duration = None
        if times is not None:
            self.t = _load_1d(times)
        elif tab is not None:
            self.t = tab[:, self.nw // 2, 0, 0, 3]
            self.scan_duration = float(np.nanmedian(np.ptp(tab[:, :, 0, 0, 3], axis=1)))
        elif cadence:
            self.t = np.arange(self.nt) * float(cadence)
        elif "CADAVG" in self.header:
            self.t = np.arange(self.nt) * float(self.header["CADAVG"])
        else:
            warnings.warn("No time information: using frame numbers (give --cadence).")
            self.t = np.arange(self.nt, dtype=float)
        self.has_time = not (times is None and tab is None and not cadence
                             and "CADAVG" not in self.header)

        # --- spatial scale
        if pixscale is None and tab is not None:
            # diagonal corners, as ISPy.io.solarnet.get_extent uses them
            dx = abs(tab[0, 0, -1, -1, 0] - tab[0, 0, 0, 0, 0])
            if hpln_idx is not None and hpln_idx.size >= 2:
                pixscale = dx / abs(hpln_idx[-1] - hpln_idx[0])
            else:
                pixscale = dx / max(self.nx - 1, 1)
        if pixscale is None:
            ix = len(axes) - axes.index("x")
            if str(self.header.get(f"CUNIT{ix}", "")).lower().startswith("arcsec"):
                pixscale = abs(float(self.header.get(f"CDELT{ix}", 0))) or None
        self.pixscale = pixscale
        if km_per_arcsec is None:
            for key in ("DATE-AVG", "DATE-BEG", "DATE-OBS", "DATE"):
                if key in self.header:
                    try:
                        km_per_arcsec = km_per_arcsec_on(str(self.header[key]))
                        break
                    except ValueError:
                        pass
        self.km_per_arcsec = km_per_arcsec or 725.27
        self.km_per_px = None if pixscale is None else pixscale * self.km_per_arcsec
        self._hpln_idx = hpln_idx

        # --- cavity-error wavelength distortions (SSTRED WCSDVARR, added to WAVE)
        self.dv_info = None
        if self._dv is not None:
            ia = len(axes) - axes.index("w")
            unit = str(self._dv.header.get("BUNIT", self.header.get(f"CUNIT{ia}", "nm")))
            unit = unit.strip().lower()
            self._dv_fac = {"nm": 10.0, "angstrom": 1.0, "a": 1.0, "m": 1e10}.get(unit, 10.0)
            nd = len(self._dv.shape)
            # table FITS axis k -> cube FITS axis (record-valued DWi.AXIS.k keywords)
            self._dv_axmap = []
            for k in range(1, nd + 1):
                v = self.header.get(f"DW{ia}.AXIS.{k}", k)
                self._dv_axmap.append(int(v))
            self.dv_info = dict(shape=tuple(self._dv.shape), unit=unit,
                                axes=[self.axes[ndim - c] for c in self._dv_axmap])

    # ------------------------------------------------------------------
    def wave_shift(self, t, y=slice(None), x=slice(None)):
        """Cavity-error wavelength shift [A] at frame t over a pixel region,
        array (ny_region, nx_region). The true wavelength of a pixel is the
        tabulated one plus this shift (Loefdahl et al. 2021, App. B).
        Returns 0.0 when the cube carries no WCSDVARR extension."""
        if self._dv is None:
            return 0.0
        from scipy.ndimage import map_coordinates
        ys = np.arange(self.ny)[y]
        xs = np.arange(self.nx)[x]
        h, shp = self._dv.header, self._dv.shape
        nd = len(shp)
        letters = self.dv_info["axes"]            # letter of table FITS axis k=1..nd
        idx = [None] * nd                          # numpy-order index into the table
        coords = {}
        for k in range(1, nd + 1):
            L = shp[nd - k]
            a = letters[k - 1]
            crpix, crval, cdelt = (float(h.get(f"CRPIX{k}", 0.0)), float(h.get(f"CRVAL{k}", 0.0)),
                                   float(h.get(f"CDELT{k}", 1.0)))
            q = lambda p: crpix + (p + 1.0 - crval) / cdelt - 1.0   # 0-based table coord
            if L == 1:
                idx[nd - k] = 0
            elif a == "t":
                idx[nd - k] = int(np.clip(round(q(t)), 0, L - 1))
            elif a == "s":
                idx[nd - k] = 0
            elif a == "w":
                idx[nd - k] = slice(None)          # averaged over tunings below
            else:                                  # x or y
                pos = xs if a == "x" else ys
                sl = x if a == "x" else y
                ncube = self.nx if a == "x" else self.ny
                identity = (L == ncube and crpix == crval and cdelt == 1.0)
                if identity and isinstance(sl, slice) and sl.step in (None, 1) and pos.size:
                    idx[nd - k] = slice(int(pos[0]), int(pos[-1]) + 1)   # read only the region
                    coords[a] = pos - pos[0]
                else:
                    idx[nd - k] = slice(None)
                    coords[a] = q(pos)
        tabl = np.asarray(self._dv.section[tuple(idx)], float)
        kept = [letters[nd - 1 - i] for i in range(nd) if isinstance(idx[i], slice)]
        if "w" in kept:                            # mean over tunings
            iw = kept.index("w")
            self._dv_tun_spread = float(np.nanmax(np.ptp(tabl, axis=iw))) * self._dv_fac
            tabl = tabl.mean(axis=iw)
            kept.remove("w")
        if kept == ["x", "y"]:
            tabl = tabl.T
        if kept == ["y", "x"]:
            qy, qx = coords["y"], coords["x"]
            direct = (np.allclose(qy, np.round(qy)) and np.allclose(qx, np.round(qx))
                      and qy.min() >= 0 and qx.min() >= 0
                      and qy.max() < tabl.shape[0] and qx.max() < tabl.shape[1])
            if direct:
                out = tabl[np.round(qy).astype(int)][:, np.round(qx).astype(int)]
            else:
                gy, gx = np.meshgrid(qy, qx, indexing="ij")
                out = map_coordinates(tabl, [gy, gx], order=1, mode="nearest")
        else:                                      # no spatial dependence
            out = np.full((ys.size, xs.size), float(np.mean(tabl)))
        return out * self._dv_fac

    def arcsec_xy(self, px, py, t=0):
        """Helioprojective (x, y) [arcsec] of pixel (px, py), from the WCS-TAB corners."""
        if self.tab is None or self.pixscale is None:
            return None
        tb = self.tab[t, 0]
        i0 = (self._hpln_idx[0] - 1.0) if self._hpln_idx is not None else 0.0
        x = tb[0, 0, 0] + (px - i0) * np.sign(tb[-1, -1, 0] - tb[0, 0, 0]) * self.pixscale
        y = tb[0, 0, 1] + (py - i0) * np.sign(tb[-1, -1, 1] - tb[0, 0, 1]) * self.pixscale
        return float(x), float(y)

    def mu_at(self, px, py, t=0):
        xy = self.arcsec_xy(px, py, t)
        if xy is None:
            return None
        r_sun = 959.63 * 725.27 / self.km_per_arcsec    # apparent solar radius [arcsec]
        rho = np.hypot(*xy) / r_sun
        return float(np.sqrt(max(0.0, 1 - rho ** 2)))

    def get(self, t=None, s=0, w=None, y=None, x=None):
        """Read a sub-array. Integers drop an axis; slices keep it.
        Returned axes follow the order t, s, w, y, x (missing ones skipped).
        The wavelength axis is returned sorted by wavelength."""
        sel = {"t": t, "s": s, "w": w, "y": y, "x": x}
        if "s" not in self.axes and s not in (0, None):
            raise ValueError("Cube has no Stokes axis.")
        idx, kept = [], []
        for a in self.axes:
            v = sel[a]
            if v is None:
                v = slice(None)
            if a == "w" and isinstance(v, (int, np.integer)) and self._worder is not None:
                v = int(self._worder[v])
            if a == "w" and isinstance(v, slice) and v != slice(None):
                raise ValueError("Wavelength selection must be an index or None.")
            idx.append(v)
            if not isinstance(v, (int, np.integer)):
                kept.append(a)
        arr = np.asarray(self.raw[tuple(idx)], dtype=np.float64)
        std = [a for a in _STD_ORDER if a in kept]
        arr = np.transpose(arr, [kept.index(a) for a in std])
        if "w" in std and self._worder is not None:
            arr = np.take(arr, self._worder, axis=std.index("w"))
        return arr

    def nearest_w(self, offset):
        return int(np.argmin(np.abs(self.dl - offset)))


# ======================================================= profile measurements
def _interp_at(P, dl, x):
    """Linear interpolation of profiles P (nw, n) at one offset x."""
    k = int(np.clip(np.searchsorted(dl, x) - 1, 0, len(dl) - 2))
    f = (x - dl[k]) / (dl[k + 1] - dl[k])
    return P[k] * (1 - f) + P[k + 1] * f


def _interp_at_vec(P, dl, x):
    """Linear interpolation of profiles P (nw, n) at one offset per profile x (n,)."""
    n = P.shape[1]
    k = np.clip(np.searchsorted(dl, x) - 1, 0, len(dl) - 2)
    f = (x - dl[k]) / (dl[k + 1] - dl[k])
    i = np.arange(n)
    return P[k, i] * (1 - f) + P[k + 1, i] * f


def _interp_matrix(dl, grid):
    k = np.clip(np.searchsorted(dl, grid) - 1, 0, dl.size - 2)
    f = (grid - dl[k]) / (dl[k + 1] - dl[k])
    M = np.zeros((grid.size, dl.size))
    r = np.arange(grid.size)
    M[r, k] = 1 - f
    M[r, k + 1] = f
    return M


def _classify(Pfull, sel, mode, emis_prom):
    """Decide per profile whether the core is in emission.

    Emission = a prominent local maximum inside the search window that is
    either flanked by troughs on both sides (emission inside the absorption
    trough, or a self-reversed core), or has no absorption dip beside it
    (a broad emission core). An Ellerman-bomb-like profile (bright wing peaks
    around a deep central minimum) stays 'absorption'.
    Returns emis, reversal flag, indices of the peak, dip and troughs (in dl),
    and the line contrast."""
    Ps = Pfull[sel]
    m_, n = Ps.shape
    idx = np.arange(n)
    im = np.arange(m_)[:, None]
    lm = np.zeros_like(Ps, bool)
    lm[1:-1] = (Ps[1:-1] > Ps[:-2]) & (Ps[1:-1] >= Ps[2:])
    cand = np.where(lm, Ps, -np.inf)
    jm = np.argmax(cand, 0)
    has = np.isfinite(cand.max(0))
    Pm = Ps[jm, idx]
    left = np.where(im < jm, Ps, np.inf)
    right = np.where(im > jm, Ps, np.inf)
    jl, jr = np.argmin(left, 0), np.argmin(right, 0)
    thr = emis_prom * np.abs(Ps.mean(0))           # emission peak prominence
    thr_s = 0.03 * np.abs(Ps.mean(0))              # small features: humps, reversal dips
    has_peak = has & (Pm - np.maximum(left.min(0), right.min(0)) > thr)
    troughs_inside = (jl > 0) & (jr < m_ - 1)
    jmin = np.argmin(Ps, 0)
    Pmin = Ps[jmin, idx]
    # Ellerman-bomb type: the deepest point has a hump on BOTH sides. Humps are
    # local maxima of the FULL scan, so a hump just outside the window counts,
    # but a scan end point does not.
    nwf = Pfull.shape[0]
    imf = np.arange(nwf)[:, None]
    lmf = np.zeros_like(Pfull, bool)
    lmf[1:-1] = (Pfull[1:-1] > Pfull[:-2]) & (Pfull[1:-1] >= Pfull[2:])
    kmin = sel[jmin]
    lhump = np.where(lmf & (imf < kmin), Pfull, -np.inf).max(0)
    rhump = np.where(lmf & (imf > kmin), Pfull, -np.inf).max(0)
    eb_type = (jmin > 0) & (jmin < m_ - 1) & (lhump - Pmin > thr_s) & (rhump - Pmin > thr_s)
    if mode == "auto":
        emis = has_peak & (troughs_inside | ~eb_type)
    elif mode == "emission":
        emis = has
    else:
        emis = np.zeros(n, bool)

    # self-reversal: a prominent local minimum between the two troughs
    lmin = np.zeros_like(Ps, bool)
    lmin[1:-1] = (Ps[1:-1] < Ps[:-2]) & (Ps[1:-1] <= Ps[2:])
    lmin &= (im > jl) & (im < jr)
    dcand = np.where(lmin, -np.abs(im - jm), -np.inf)      # the dip closest to the peak
    jd = np.argmax(dcand, 0)
    has_d = np.isfinite(dcand.max(0))
    lpk = np.where((im >= jl) & (im < jd), Ps, -np.inf).max(0)
    rpk = np.where((im > jd) & (im <= jr), Ps, -np.inf).max(0)
    reversed_ = emis & has_d & (np.minimum(lpk, rpk) - Ps[jd, idx] > thr_s)

    # line contrast: emission peak above its troughs, or absorption depth
    # below the lower of the two sides, relative to the mean intensity
    prom = Pm - np.maximum(left.min(0), right.min(0))
    lside = np.where(im < jmin, Ps, -np.inf).max(0)
    rside = np.where(im > jmin, Ps, -np.inf).max(0)
    depth = np.where((jmin > 0) & (jmin < m_ - 1), np.minimum(lside, rside) - Pmin, 0.0)
    contrast = np.where(emis, prom, depth) / np.abs(Ps.mean(0))
    return emis, reversed_, sel[jm], sel[jd], sel[jl], sel[jr], contrast


def _measure_chunk(P, dl, grid, M, mode, search_hw, cog_hw, levels, bis_hw, asym,
                   emis_prom=0.10, shift=None, min_contrast=0.15):
    nw, n = P.shape
    idx = np.arange(n)
    good = np.all(np.isfinite(P), 0) & (np.max(np.nan_to_num(P), 0) > 0)
    P = np.where(good, P, 1.0)

    # ---- profile type
    sel = np.where(np.abs(dl) <= search_hw)[0]
    emis, rev, kpk, kdip, ktl, ktr, contrast = _classify(P, sel, mode, emis_prom)
    flat = good & (contrast < min_contrast)     # no measurable line: velocities -> NaN
    S = np.where(emis, -P, P)               # emission features become minima of S

    # ---- core: parabola through 3 scan points around the line-core extremum.
    # absorption: the minimum; emission: the peak; self-reversed: the central dip
    j = np.argmin(P[sel], 0)
    k = np.where(rev, kdip, np.where(emis, kpk, sel[j]))
    want_min = ~emis | rev
    edge = ~emis & ((j == 0) | (j == sel.size - 1))
    edge |= (k == 0) | (k == nw - 1)
    kc = np.clip(k, 1, nw - 2)
    x0, x1, x2 = dl[kc - 1], dl[kc], dl[kc + 1]
    y0, y1, y2 = P[kc - 1, idx], P[kc, idx], P[kc + 1, idx]
    den = (x0 - x1) * (x0 - x2) * (x1 - x2)
    A = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
    B = (x2 ** 2 * (y0 - y1) + x1 ** 2 * (y2 - y0) + x0 ** 2 * (y1 - y2)) / den
    with np.errstate(divide="ignore", invalid="ignore"):
        xv = -B / (2 * A)
    Cq = y1 - A * x1 ** 2 - B * x1
    ok = good & ~edge & np.where(want_min, A > 0, A < 0) & (xv >= x0) & (xv <= x2)
    core = np.where(ok, xv, np.nan)
    iext = np.where(ok, A * xv ** 2 + B * xv + Cq, np.nan)

    # ---- fine grid (linear interpolant of the scan) for COG and bisectors
    Sf = M @ S
    nf = grid.size
    step = grid[1] - grid[0]
    kk = np.arange(nf)[:, None]
    fi = lambda kidx: np.clip(np.round((dl[kidx] - grid[0]) / step).astype(int), 0, nf - 1)
    tmp = np.where((np.abs(grid) <= search_hw)[:, None], Sf, np.inf)
    kmin = np.argmin(tmp, 0)
    kcore = np.clip(np.round((np.nan_to_num(core, nan=0.0) - grid[0]) / step).astype(int), 0, nf - 1)
    kmin = np.where(np.isfinite(core), kcore, kmin)       # centre the window on the parabola
    kf = np.where(rev, fi(kdip), np.where(emis, fi(kpk), kmin))

    # COG window: +-cog_hw around the minimum (absorption) or trough to trough (emission)
    hw = int(round(cog_hw / step))
    lo = np.where(emis, fi(ktl), kf - hw)
    hi = np.where(emis, fi(ktr), kf + hw)
    okc = (lo >= 0) & (hi <= nf - 1) & (hi > lo)
    lo_c, hi_c = np.clip(lo, 0, nf - 1), np.clip(hi, 0, nf - 1)
    Slo, Shi = Sf[lo_c, idx], Sf[hi_c, idx]
    base = Slo + (Shi - Slo) * (kk - lo_c) / np.maximum(hi_c - lo_c, 1)
    wgt = np.clip(base - Sf, 0, None) * ((kk >= lo_c) & (kk <= hi_c))
    sw = wgt.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cog = (wgt * grid[:, None]).sum(0) / sw
    cog = np.where(good & okc & (sw > 0), cog, np.nan)

    # bisector window: +-bis_hw (absorption) or trough to trough (emission)
    Kw = int(round(bis_hw / step))
    blo = np.where(emis, fi(ktl), kf - Kw)
    bhi = np.where(emis, fi(ktr), kf + Kw)
    bwin = (kk >= blo) & (kk < kf)
    rwin = (kk > kf) & (kk <= bhi)
    Smin = Sf[kf, idx]
    Sref = np.minimum(np.where(bwin, Sf, -np.inf).max(0), np.where(rwin, Sf, -np.inf).max(0))
    bis = np.full((len(levels), n), np.nan)
    bis_I = np.full((len(levels), n), np.nan)
    for i, f in enumerate(levels):
        L = Smin + f * (Sref - Smin)
        bis_I[i] = np.where(emis, -L, L)
        above = Sf >= L
        kb = np.where(above & bwin, kk, -1).max(0)
        kr = np.where(above & rwin, kk, nf).min(0)
        okb = good & (kb >= 0) & (kr < nf) & np.isfinite(Sref) & (Sref > Smin)
        kb0, kr1 = np.clip(kb, 0, nf - 2), np.clip(kr, 1, nf - 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ya, yb = Sf[kb0, idx], Sf[kb0 + 1, idx]
            xb = grid[kb0] + (ya - L) / (ya - yb) * step
            ya, yb = Sf[kr1 - 1, idx], Sf[kr1, idx]
            xr = grid[kr1 - 1] + (L - ya) / (yb - ya) * step
        bis[i] = np.where(okb, 0.5 * (xb + xr), np.nan)

    asy = np.full((len(asym), n), np.nan)
    for i, a in enumerate(asym):
        if shift is None:
            Ib, Ir = _interp_at(P, dl, -a), _interp_at(P, dl, a)
        else:                      # true offset +-a sits at tabulated offset +-a - shift
            Ib = _interp_at_vec(P, dl, np.clip(-a - shift, dl[0], dl[-1]))
            Ir = _interp_at_vec(P, dl, np.clip(a - shift, dl[0], dl[-1]))
        asy[i] = np.where(good, (Ib - Ir) / (Ib + Ir), np.nan)

    core, cog = np.where(flat, np.nan, core), np.where(flat, np.nan, cog)
    bis = np.where(flat, np.nan, bis)
    # no line inside the scan but one scan end much brighter than the other:
    # emission shifted beyond the scan (+1 = red end, -1 = blue end)
    edge_asym = (P[-1] - P[0]) / np.abs(P.mean(0))
    beyond = np.where(flat & (np.abs(edge_asym) > 2 * min_contrast),
                      np.sign(edge_asym), 0).astype(int)
    return dict(core=core, cog=cog, bis=bis, bis_I=bis_I, asym=asy, Iext=iext,
                emission=emis & good, reversed=rev & good, flat=flat & (beyond == 0),
                beyond=beyond, contrast=np.where(good, contrast, np.nan))


def measure_profiles(P, dl, mode="auto", search_hw=0.8, cog_hw=0.3,
                     bis_levels=(0.1, 0.3, 0.5, 0.7), bis_hw=1.0,
                     asym=(0.3, 0.6, 1.0), emis_prom=0.10, step=0.01, chunk=6000,
                     shift=None, min_contrast=0.15):
    """Measure line positions [A offsets] for profiles P of shape (nw,) or (nw, n).

    shift: optional wavelength shift [A] per profile (cavity map). It is used
    here only for the wing asymmetry; add it to the positions with
    shift_positions().
    Returns a dict with core, cog (n,), bis (nlev, n), asym (nasym, n),
    Iext (intensity at the core extremum), emission (bool), and the levels and
    offsets used.
    """
    P = np.asarray(P, float)
    single = P.ndim == 1
    if single:
        P = P[:, None]
    dl = np.asarray(dl, float)
    asym = [a for a in asym if -a >= dl[0] and a <= dl[-1]]
    grid = np.arange(dl[0], dl[-1] + 1e-9, step)
    M = _interp_matrix(dl, grid)
    n = P.shape[1]
    if shift is not None:
        shift = np.broadcast_to(np.asarray(shift, float), (n,))
    out = dict(core=np.full(n, np.nan), cog=np.full(n, np.nan),
               Iext=np.full(n, np.nan), emission=np.zeros(n, bool),
               reversed=np.zeros(n, bool), flat=np.zeros(n, bool),
               beyond=np.zeros(n, int),
               contrast=np.full(n, np.nan),
               bis=np.full((len(bis_levels), n), np.nan),
               bis_I=np.full((len(bis_levels), n), np.nan),
               asym=np.full((len(asym), n), np.nan))
    for i0 in range(0, n, chunk):
        sl = slice(i0, min(n, i0 + chunk))
        r = _measure_chunk(P[:, sl], dl, grid, M, mode, search_hw, cog_hw,
                           bis_levels, bis_hw, asym, emis_prom,
                           None if shift is None else shift[sl], min_contrast)
        for key, val in r.items():
            out[key][..., sl] = val
    if single:
        out = {k: (v[..., 0] if isinstance(v, np.ndarray) else v) for k, v in out.items()}
    out["bis_levels"] = np.asarray(bis_levels, float)
    out["asym_offsets"] = np.asarray(asym, float)
    return out


def to_velocity(m, ref):
    """LOS velocities [km/s] of measurement m relative to reference ref.
    ref may be a single profile measurement or one per column of m."""
    def rel(a, b):
        b = np.asarray(b)
        if b.ndim < a.ndim:
            b = b.reshape(b.shape + (1,) * (a.ndim - b.ndim))
        return a - b
    v = {k: rel(m[k], ref[k]) * KMS_PER_A for k in ("core", "cog", "bis")}
    v["asym"] = rel(m["asym"], ref["asym"])
    v["emission"] = m["emission"]
    v["reversed"] = m["reversed"]
    v["flat"], v["contrast"], v["beyond"] = m["flat"], m["contrast"], m["beyond"]
    return v


# ============================================================ magnetic field
def wfa_blos(I, V, dl, hw=0.3):
    """Weak-field-approximation B_LOS [G] from the core |dl| <= hw.
    I, V: arrays (nw, ...). The sign follows the Stokes V calibration of the
    data, so check the polarity against HMI or the photospheric field.
    dI/dlambda comes from a cubic spline, which is less biased than finite
    differences on the 0.07 A CRISP core sampling (tested: ~1 % vs ~6 %)."""
    from scipy.interpolate import CubicSpline
    bad = ~(np.all(np.isfinite(I), 0) & np.all(np.isfinite(V), 0))   # NaN padding
    I = np.where(bad, 0.0, I)
    V = np.where(bad, 0.0, V)
    dI = CubicSpline(dl, I, axis=0).derivative()(dl)
    m = np.abs(dl) <= hw
    with np.errstate(divide="ignore", invalid="ignore"):
        B = -(V[m] * dI[m]).sum(0) / (C_WFA * LAMBDA0 ** 2 * GEFF * (dI[m] ** 2).sum(0))
    return np.where(bad, np.nan, B)


def alfven_speed(B_gauss, n_H, mu=1.4):
    """Alfven speed [km/s]. n_H = hydrogen number density [cm^-3]; mu = 1.4
    includes helium. In the partly ionised chromosphere with ions and neutrals
    coupled, use the total hydrogen density."""
    return VA_CONST * np.abs(B_gauss) / np.sqrt(mu * np.asarray(n_H, float))


# ============================================================ time-distance
def slit_points(x0, y0, x1, y1):
    L = float(np.hypot(x1 - x0, y1 - y0))
    s = np.arange(int(np.floor(L)) + 1, dtype=float)
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    return x0 + s * ux, y0 + s * uy, s, (ux, uy)


def time_distance(cube, slit, w_index, width=1, stokes=0):
    """Intensity along a slit for every frame -> array (nt, n_s), distance [px]."""
    from scipy.ndimage import map_coordinates
    xs, ys, sd, (ux, uy) = slit_points(*slit)
    offs = np.arange(width) - (width - 1) / 2.0
    X = xs[None, :] - offs[:, None] * uy
    Y = ys[None, :] + offs[:, None] * ux
    xb0, xb1 = int(max(0, np.floor(X.min()) - 1)), int(min(cube.nx, np.ceil(X.max()) + 2))
    yb0, yb1 = int(max(0, np.floor(Y.min()) - 1)), int(min(cube.ny, np.ceil(Y.max()) + 2))
    td = np.full((cube.nt, sd.size), np.nan)
    for it in range(cube.nt):
        img = cube.get(t=it, s=stokes, w=w_index, y=slice(yb0, yb1), x=slice(xb0, xb1))
        if not np.all(np.isfinite(img)):
            img = np.where(np.isfinite(img), img, np.nanmedian(img))
        td[it] = map_coordinates(img, [Y - yb0, X - xb0], order=1, mode="nearest").mean(0)
    return td, sd


def track_feature(td, times, f0, f1, s_range=None, follow=None, halfwin=3):
    """Track the brightest feature on the slit from frame f0 to f1 (inclusive)
    and fit position = a + b t. Returns positions [px] and speed b [px/s]."""
    frames = np.arange(f0, f1 + 1)
    lo0, hi0 = (0, td.shape[1]) if s_range is None else (int(s_range[0]), int(s_range[1]) + 1)
    pos, prev = [], None
    for f in frames:
        row = td[f]
        lo, hi = lo0, hi0
        if follow is not None and prev is not None:
            lo, hi = max(lo0, int(prev - follow)), min(hi0, int(prev + follow) + 1)
        k = lo + int(np.nanargmax(row[lo:hi]))
        a, b = max(lo, k - halfwin), min(hi, k + halfwin + 1)
        w = np.clip(row[a:b] - np.nanmedian(row), 0, None)
        p = float(np.sum(w * np.arange(a, b)) / np.sum(w)) if np.sum(w) > 0 else float(k)
        pos.append(p)
        prev = p
    pos = np.array(pos)
    tt = np.asarray(times, float)[frames]
    if frames.size >= 4:
        coef, cov = np.polyfit(tt, pos, 1, cov=True)
        err = float(np.sqrt(cov[0, 0]))
    else:
        coef, err = np.polyfit(tt, pos, 1), float("nan")
        warnings.warn("Fewer than 4 tracked frames: no error on the POS speed.")
    return dict(frames=frames, t=tt, pos=pos, slope=float(coef[0]),
                slope_err=err, intercept=float(coef[1]))


# ================================================================= helpers
def qs_profile(cube, box, it):
    if box is None:
        sub = cube.get(t=it, s=0)
    else:
        x0, x1, y0, y1 = box
        sub = cube.get(t=it, s=0, y=slice(y0, y1), x=slice(x0, x1))
    return np.nanmean(sub.reshape(cube.nw, -1), 1)


def kernel_profile(cube, x, y, r, it, stokes=0):
    sub = cube.get(t=it, s=stokes, y=slice(max(0, y - r), y + r + 1),
                   x=slice(max(0, x - r), x + r + 1))
    return np.nanmean(sub.reshape(cube.nw, -1), 1)


def shift_positions(m, d):
    """Add a wavelength shift d [A] (scalar, or one value per profile) to the
    measured line positions (core, cog, bisectors). Used for the cavity map."""
    out = dict(m)
    for k in ("core", "cog", "bis"):
        out[k] = m[k] + d
    return out


def _box_slices(box):
    if box is None:
        return slice(None), slice(None)
    x0, x1, y0, y1 = box
    return slice(y0, y1), slice(x0, x1)


def _time_edges(t, nominal):
    """Column edges for a time axis with gaps: each frame spans at most one
    nominal cadence on each side; longer gaps become empty (NaN) columns. Returns edges and, per
    column, the frame index (-1 for a gap)."""
    h = nominal
    edges, cols = [], []
    for i, ti in enumerate(t):
        left = ti - h if i == 0 else max(ti - h, 0.5 * (t[i - 1] + ti))
        right = ti + h if i == len(t) - 1 else min(ti + h, 0.5 * (ti + t[i + 1]))
        if not edges:
            edges.append(left)
        elif left > edges[-1] + 1e-9:
            edges.append(left)
            cols.append(-1)
        cols.append(i)
        edges.append(right)
    return np.array(edges), np.array(cols)


def _gapped(t, y, nominal):
    """Insert NaN between samples separated by more than 2 cadences, so
    plotted lines do not bridge data gaps."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    gaps = np.where(np.diff(t) > 2 * nominal)[0]
    return np.insert(t, gaps + 1, np.nan), np.insert(y, gaps + 1, np.nan)


def _ptype(v, i):
    if v.get("beyond") is not None and v["beyond"][i]:
        return f"emission beyond the {'red' if v['beyond'][i] > 0 else 'blue'} end of the scan"
    if v.get("flat") is not None and v["flat"][i]:
        return "flat (no measurable line)"
    if v["reversed"][i]:
        return "self-reversed emission"
    return "emission" if v["emission"][i] else "absorption"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "font.size": 9,
        "text.color": "#1f1f1f", "axes.labelcolor": "#1f1f1f",
        "xtick.color": "#4a4a4a", "ytick.color": "#4a4a4a",
        "axes.edgecolor": "#c2c2c2", "axes.grid": False, "grid.color": "#e7e7e7",
        "lines.linewidth": 1.5, "legend.frameon": False,
    })
    return plt


SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def _diverging():
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list(
        "doppler", ["#0e3d7e", "#338ced", "#efefef", "#eb6263", "#9e1c1d"])
    cm.set_bad("#bdbdbd")
    return cm


def _halo(lw=3):
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=lw, foreground="white")]


def _robust_lim(*arrays, cap=None, floor=1.0):
    vals = np.concatenate([np.abs(a[np.isfinite(a)]).ravel() for a in arrays] or [np.array([floor])])
    lim = max(floor, float(np.percentile(vals, 99))) if vals.size else floor
    return min(lim, cap) if cap else lim


# ===================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("WHAT IT")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cube")
    g = ap.add_argument_group("input")
    g.add_argument("--axes", help="numpy axis order, e.g. tswyx, twyx, wyx")
    g.add_argument("--wav", help=".npy/.txt wavelengths (absolute or offsets)")
    g.add_argument("--wav-unit", default="auto",
                   choices=["auto", "nm", "A", "m", "offset_A", "offset_mA"])
    g.add_argument("--times", help=".npy/.txt frame times [s]")
    g.add_argument("--cadence", type=float, help="cadence [s] if no time info")
    g.add_argument("--pixscale", type=float, help="arcsec per pixel")
    g.add_argument("--km-per-arcsec", type=float, help="default: from DATE-OBS, else 725.27")
    g = ap.add_argument_group("regions (pixel coordinates x=column, y=row)")
    g.add_argument("--qs", type=int, nargs=4, metavar=("X0", "X1", "Y0", "Y1"),
                   help="quiet-Sun box for the zero point (strongly recommended)")
    g.add_argument("--frame", type=int, help="frame for the maps (default: middle)")
    g.add_argument("--roi", type=int, nargs=4, metavar=("X0", "X1", "Y0", "Y1"),
                   help="region for the maps (default: full FOV)")
    g.add_argument("--kernel", type=int, nargs=2, metavar=("X", "Y"),
                   help="brightening pixel for the profile and time series")
    g.add_argument("--kernel-r", type=int, default=1, help="box half-size [px] (1 = 3x3)")
    g.add_argument("--slit", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                   help="slit end points for the time-distance diagram")
    g.add_argument("--slit-width", type=int, default=3, help="pixels averaged across the slit")
    g.add_argument("--td-wav", type=float, default=0.0,
                   help="offset [A] of the time-distance image (nearest scan point)")
    g.add_argument("--track", type=int, nargs=2, metavar=("F0", "F1"),
                   help="frames over which to track the brightening along the slit")
    g.add_argument("--track-s", type=int, nargs=2, metavar=("S0", "S1"),
                   help="restrict tracking to this slit range [px]")
    g.add_argument("--track-follow", type=float,
                   help="search only +- this many px around the previous position")
    g = ap.add_argument_group("method")
    g.add_argument("--mode", default="auto", choices=["auto", "absorption", "emission"])
    g.add_argument("--emis-prom", type=float, default=0.10,
                   help="min. prominence of an emission peak, as a fraction of the "
                        "mean intensity in the search window")
    g.add_argument("--min-contrast", type=float, default=0.15,
                   help="profiles whose line contrast (emission peak or absorption "
                        "depth / mean intensity) is below this get no velocity")
    g.add_argument("--core-search", type=float, default=0.8, help="core search half-width [A]")
    g.add_argument("--cog-hw", type=float, default=0.3, help="COG half-window [A]")
    g.add_argument("--bis-levels", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.7])
    g.add_argument("--bis-hw", type=float, default=1.0, help="bisector half-window [A]")
    g.add_argument("--asym", type=float, nargs="+", default=[0.3, 0.6, 1.0])
    g.add_argument("--wfa-hw", type=float, default=0.3, help="WFA core half-window [A]")
    g.add_argument("--no-cavity", action="store_true",
                   help="do NOT apply the WCSDVARR cavity-map wavelength correction "
                        "(only for comparison)")
    g.add_argument("--density", type=float, nargs="+", default=[1e11, 1e12, 1e13, 1e14],
                   help="hydrogen densities [cm^-3] for the Alfven speed")
    ap.add_argument("--out", default="ca8542_velocity_out")
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    plt = _style()
    cube = Cube(a.cube, axes=a.axes, wav=a.wav, wav_unit=a.wav_unit, times=a.times,
                cadence=a.cadence, pixscale=a.pixscale, km_per_arcsec=a.km_per_arcsec)
    if a.no_cavity:
        cube._dv, cube.dv_info = None, None
    dl = cube.dl
    meas_kw = dict(mode=a.mode, search_hw=a.core_search, cog_hw=a.cog_hw,
                   bis_levels=tuple(a.bis_levels), bis_hw=a.bis_hw, asym=tuple(a.asym),
                   emis_prom=a.emis_prom, min_contrast=a.min_contrast)
    ref_kw = dict(meas_kw, mode="absorption")
    vmax_meas = (min(-dl[0], dl[-1]) - a.cog_hw) * KMS_PER_A
    t_min = (cube.t - cube.t[0]) / 60.0 if cube.has_time else cube.t
    t_label = "time since first frame [min]" if cube.has_time else "frame"
    summary = {"cube": os.path.basename(a.cube), "axes": cube.axes,
               "shape": dict(nt=cube.nt, ns=cube.ns, nw=cube.nw, ny=cube.ny, nx=cube.nx),
               "wavelength_unit_read": cube.wav_unit,
               "scan_offsets_A": np.round(dl, 4).tolist(),
               "max_measurable_v_kms": round(vmax_meas, 1),
               "pixscale_arcsec": cube.pixscale, "km_per_arcsec": round(cube.km_per_arcsec, 2),
               "scan_duration_s": cube.scan_duration,
               "sign_convention": "v > 0 = redshift (away from observer)"}

    print(f"[cube] {cube.axes} nt={cube.nt} ns={cube.ns} nw={cube.nw} ny={cube.ny} nx={cube.nx}")
    print(f"[wav ] offsets {dl[0]:+.3f} .. {dl[-1]:+.3f} A ({cube.wav_unit}); "
          f"core step {np.min(np.diff(dl)):.3f} A = {np.min(np.diff(dl)) * KMS_PER_A:.2f} km/s; "
          f"|v| measurable up to ~{vmax_meas:.0f} km/s")
    if cube.scan_duration:
        print(f"[time] one scan takes ~{cube.scan_duration:.1f} s; "
              f"cadence {np.nanmedian(np.diff(cube.t)) if cube.nt > 1 else float('nan'):.1f} s")
    if cube.km_per_px:
        print(f"[xy  ] {cube.pixscale:.4f} arcsec/px = {cube.km_per_px:.1f} km/px")
    if cube.dv_info:
        print(f"[cav ] cavity-map wavelength distortions found (WCSDVARR {cube.dv_info['shape']}, "
              f"axes {''.join(cube.dv_info['axes'])}, unit {cube.dv_info['unit']}): applied")
    elif not a.no_cavity and any(str(k).startswith("CWDIS") for k in cube.header.keys()):
        warnings.warn("Header mentions WAVE distortions but no WCSDVARR extension was found: "
                      "velocities are NOT corrected for cavity errors.")
    nominal = float(np.nanmedian(np.diff(cube.t))) if cube.nt > 1 else 1.0
    nominal_min = nominal / 60.0 if cube.has_time else nominal
    if cube.nt > 2 and np.nanmax(np.diff(cube.t)) > 2 * nominal:
        big = np.where(np.diff(cube.t) > 2 * nominal)[0]
        print(f"[time] {big.size} gap(s) longer than 2 cadences, after frame(s) "
              + ", ".join(str(int(b)) for b in big[:8]))
    if a.qs is None:
        warnings.warn("No --qs box: the zero point is the mean over the whole FOV, "
                      "which is biased in active regions.")

    frame = cube.nt // 2 if a.frame is None else a.frame
    results = {"dl": dl, "t": cube.t}

    # ------------------------------------------------------------ maps
    ref_f = measure_profiles(qs_profile(cube, a.qs, frame), dl, **ref_kw)
    rx0, rx1, ry0, ry1 = a.roi if a.roi else (0, cube.nx, 0, cube.ny)
    P = cube.get(t=frame, s=0, y=slice(ry0, ry1), x=slice(rx0, rx1))
    ny, nx = P.shape[1:]
    shp = (ny, nx)
    cav_map = None
    if cube.dv_info:
        cav_map = cube.wave_shift(frame, y=slice(ry0, ry1), x=slice(rx0, rx1))
        m = measure_profiles(P.reshape(cube.nw, -1), dl, shift=cav_map.ravel(), **meas_kw)
        m = shift_positions(m, cav_map.ravel())
        qy, qx = _box_slices(a.qs)
        dq0 = float(np.nanmean(cube.wave_shift(frame, y=qy, x=qx)))
        ref_f = measure_profiles(qs_profile(cube, a.qs, frame), dl, shift=dq0, **ref_kw)
        ref_f = shift_positions(ref_f, dq0)
        cv_kms = cav_map * KMS_PER_A
        spread = getattr(cube, "_dv_tun_spread", 0.0) * KMS_PER_A
        if spread > 0.3:
            warnings.warn(f"Cavity map differs between tunings by up to {spread:.2f} km/s; "
                          "the script uses the mean over tunings.")
        print(f"[cav ] frame {frame}: cavity shift over the map {np.nanmin(cv_kms):+.2f} .. "
              f"{np.nanmax(cv_kms):+.2f} km/s (removed)")
        summary["cavity_shift_range_kms"] = [round(float(np.nanmin(cv_kms)), 2),
                                             round(float(np.nanmax(cv_kms)), 2)]
    else:
        m = measure_profiles(P.reshape(cube.nw, -1), dl, **meas_kw)
    v = to_velocity(m, ref_f)
    print(f"[map ] frame {frame}: emission-core {100 * np.mean(v['emission']):.1f} %, "
          f"no measurable line {100 * np.mean(v['flat']):.1f} % of pixels")
    maps = {"v_core": v["core"].reshape(shp), "v_cog": v["cog"].reshape(shp),
            "v_bis": v["bis"].reshape((-1,) + shp), "asym": v["asym"].reshape((-1,) + shp),
            "emission": v["emission"].reshape(shp), "reversed": v["reversed"].reshape(shp)}
    i0, iw = cube.nearest_w(0.0), cube.nearest_w(-1.0)
    maps["I_core"], maps["I_wing"] = P[i0], P[iw]
    if cav_map is not None:
        maps["cavity_shift_kms"] = cav_map * KMS_PER_A
    blos = None
    if cube.ns >= 4:
        V = cube.get(t=frame, s=3, y=slice(ry0, ry1), x=slice(rx0, rx1))
        blos = wfa_blos(P, V, dl, a.wfa_hw)
        maps["B_los_wfa"] = blos
    results.update({f"map_{k}": val for k, val in maps.items()})

    ext = [rx0 - 0.5, rx0 + nx - 0.5, ry0 - 0.5, ry0 + ny - 0.5]
    lim = _robust_lim(maps["v_core"], maps["v_cog"], cap=vmax_meas)
    mid = len(a.bis_levels) // 2
    ia = int(np.argmin(np.abs(m["asym_offsets"] - 0.6))) if m["asym_offsets"].size else None
    panels = [("I_core", f"Line core ({dl[i0]:+.2f} A)", "gray", None),
              ("I_wing", f"Wing ({dl[iw]:+.2f} A)", "gray", None),
              ("v_core", "v core parabola [km/s]", "div", lim),
              ("v_cog", "v COG [km/s]", "div", lim),
              ("v_bis", f"v bisector level {a.bis_levels[mid]} [km/s]", "div", lim)]
    if ia is not None:
        panels.append(("asym", f"wing asymmetry D(+-{m['asym_offsets'][ia]:.2f} A)", "div", None))
    if blos is not None:
        panels.append(("B_los_wfa", "B_LOS WFA core [G]", "div", None))
    if "cavity_shift_kms" in maps:
        panels.append(("cavity_shift_kms", "cavity shift removed [km/s]", "div", None))
    ncol = 4 if len(panels) > 6 else 3
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.6 * nrow), squeeze=False)
    for ax in axs.ravel()[len(panels):]:
        ax.set_visible(False)
    for ax, (key, title, cmap, vl) in zip(axs.ravel(), panels):
        img = maps[key]
        if key == "v_bis":
            img = img[mid]
        if key == "asym":
            img = img[ia]
        if cmap == "gray":
            lo, hi = np.nanpercentile(img, [1, 99.5])
            im = ax.imshow(img, origin="lower", cmap="gray", vmin=lo, vmax=hi, extent=ext)
        else:
            vv = vl if vl else _robust_lim(img, floor=0.01 if key == "asym" else 1.0)
            im = ax.imshow(img, origin="lower", cmap=_diverging(), vmin=-vv, vmax=vv, extent=ext)
        if key == "I_core" and maps["emission"].any():
            ax.contour(maps["emission"].astype(float), levels=[0.5], colors=SERIES[1],
                       linewidths=1.0, extent=ext, origin="lower")
            title += "\norange: emission-core pixels"
        if a.qs:
            x0, x1, y0, y1 = a.qs
            ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], ls=":", color="#1f1f1f",
                    lw=1.2, path_effects=_halo())
        if a.slit:
            ax.plot(a.slit[0::2], a.slit[1::2], ls="--", color="#1f1f1f", lw=1.2,
                    path_effects=_halo())
        if a.kernel:
            ax.plot(*a.kernel, marker="o", ms=8, mfc="none", mec="#1f1f1f", mew=1.5,
                    path_effects=_halo(4))
        ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:])
        ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle(f"Ca II 8542, frame {frame}   (red = redshift / away from observer; "
                 f"dotted = QS box, dashed = slit, circle = kernel)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "maps.png"))
    plt.close(fig)

    # ------------------------------------------------------------ kernel
    if a.kernel:
        kx, ky, r = a.kernel[0], a.kernel[1], a.kernel_r
        Pk = np.array([kernel_profile(cube, kx, ky, r, it) for it in range(cube.nt)]).T
        Pq = np.array([qs_profile(cube, a.qs, it) for it in range(cube.nt)]).T
        if cube.dv_info:
            ksl = (slice(max(0, ky - r), ky + r + 1), slice(max(0, kx - r), kx + r + 1))
            qy, qx = _box_slices(a.qs)
            dk = np.array([np.nanmean(cube.wave_shift(it, y=ksl[0], x=ksl[1]))
                           for it in range(cube.nt)])
            dq = np.array([np.nanmean(cube.wave_shift(it, y=qy, x=qx)) for it in range(cube.nt)])
            mk = shift_positions(measure_profiles(Pk, dl, shift=dk, **meas_kw), dk)
            mq = shift_positions(measure_profiles(Pq, dl, shift=dq, **ref_kw), dq)
            results["kernel_cavity_rel_kms"] = (dk - dq) * KMS_PER_A
        else:
            mk = measure_profiles(Pk, dl, **meas_kw)
            mq = measure_profiles(Pq, dl, **ref_kw)
        vk = to_velocity(mk, mq)
        results.update(kernel_profiles=Pk, qs_profiles=Pq, kernel_v_core=vk["core"],
                       kernel_v_cog=vk["cog"], kernel_v_bis=vk["bis"],
                       kernel_asym=vk["asym"], kernel_emission=vk["emission"],
                       kernel_reversed=vk["reversed"], kernel_flat=vk["flat"],
                       kernel_contrast=vk["contrast"], kernel_beyond=vk["beyond"])
        if np.any(vk["beyond"]):
            print("[kern] emission beyond the scan (flow faster than the scan reaches) in frame(s): "
                  + ", ".join(f"{int(i)}{'(red)' if vk['beyond'][i] > 0 else '(blue)'}"
                              for i in np.where(vk["beyond"])[0][:20]))
        if vk["flat"].any():
            print(f"[kern] {int(vk['flat'].sum())} frame(s) with no measurable line "
                  f"(contrast < {a.min_contrast}): " + ", ".join(
                      str(int(i)) for i in np.where(vk["flat"])[0][:20]))
        Ik_rel = Pk[i0] / Pq[i0]
        bk = None
        if cube.ns >= 4:
            Vk = np.array([kernel_profile(cube, kx, ky, r, it, stokes=3)
                           for it in range(cube.nt)]).T
            bk = wfa_blos(Pk, Vk, dl, a.wfa_hw)
            results["kernel_B_los_wfa"] = bk

        # profile at the map frame
        fig, ax = plt.subplots(figsize=(8.6, 4.2))
        ax.plot(dl, Pq[:, frame], "-o", ms=4, color=SERIES[0], label="quiet-Sun reference")
        ax.plot(dl, Pk[:, frame], "-o", ms=4, color=SERIES[1],
                label=f"kernel ({kx},{ky}), {_ptype(vk, frame)} core")
        for key, ls, name in (("core", "-", "core"), ("cog", "--", "COG")):
            if np.isfinite(mk[key][frame]):
                ax.axvline(mk[key][frame], color="#1f1f1f", ls=ls, lw=1,
                           label=f"{name}: {vk[key][frame]:+.1f} km/s")
        lv = np.isfinite(mk["bis"][:, frame])
        if lv.any():
            ax.plot(mk["bis"][lv, frame], mk["bis_I"][lv, frame], "s-", color="#4a4a4a",
                    ms=4, lw=1, label="bisector")
        ax.set_xlabel("wavelength offset from 8542.091 A [A]")
        ax.set_ylabel("intensity (data units)")
        sec = ax.secondary_xaxis("top", functions=(lambda x: x * KMS_PER_A,
                                                   lambda v_: v_ / KMS_PER_A))
        sec.set_xlabel("Doppler velocity [km/s]")
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        ax.set_title(f"frame {frame}", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "profile.png"))
        plt.close(fig)

        # time series (separate panels, one shared time axis)
        npan = 4 if bk is not None else 3
        fig, axs = plt.subplots(npan, 1, figsize=(9.0, 2.0 * npan + 0.6), sharex=True)
        G = lambda y_: _gapped(t_min, y_, nominal_min)
        mk_ = dict(marker="o", ms=3)
        axs[0].plot(*G(vk["core"]), color=SERIES[0], label="core parabola", **mk_)
        axs[0].plot(*G(vk["cog"]), color=SERIES[1], label="COG", **mk_)
        axs[0].set_ylabel("v_LOS [km/s]")
        for sgn, mkr in ((1, "^"), (-1, "v")):
            sel_b = vk["beyond"] == sgn
            if sel_b.any():
                axs[0].plot(t_min[sel_b], np.full(sel_b.sum(), sgn * vmax_meas), mkr,
                            color="#1f1f1f", ms=7, ls="none",
                            label="beyond red end" if sgn > 0 else "beyond blue end")
        axs[0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        for i, lev in enumerate(a.bis_levels[:len(SERIES)]):
            axs[1].plot(*G(vk["bis"][i]), color=SERIES[i], label=f"level {lev}", **mk_)
        axs[1].set_ylabel("v bisector [km/s]")
        axs[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        axs[2].plot(*G(Ik_rel), color=SERIES[0], **mk_)
        axs[2].set_ylabel("I(core) / I_QS(core)")
        if bk is not None:
            axs[3].plot(*G(bk), color=SERIES[0], **mk_)
            axs[3].set_ylabel("B_LOS WFA [G]")
        for ax in axs:
            ax.axhline(0 if ax is not axs[2] else 1, color="#c2c2c2", lw=0.8)
            ax.axvline(t_min[frame], color="#4a4a4a", lw=0.8, ls=":")
            for it in np.where(vk["emission"])[0]:
                half = 0.5 * nominal_min
                ax.axvspan(t_min[it] - half, t_min[it] + half, color="#efefef", lw=0, zorder=0)
            ax.grid(True, axis="y")
        axs[-1].set_xlabel(t_label)
        axs[0].set_title(f"kernel ({kx},{ky}) {2 * r + 1}x{2 * r + 1} px; grey bands = "
                         f"emission-core frames; dotted = map frame", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "kernel_timeseries.png"))
        plt.close(fig)

        mu_k = cube.mu_at(kx, ky, frame) if cube.tab is not None else None
        if mu_k is not None:
            print(f"[mu  ] kernel at {cube.arcsec_xy(kx, ky, frame)} arcsec: mu = {mu_k:.3f} "
                  f"(line of sight {np.degrees(np.arccos(mu_k)):.0f} deg from vertical)")
        summary["kernel"] = {
            "xy": [kx, ky], "box": 2 * r + 1, "map_frame": frame, "mu": mu_k,
            "profile_type_at_map_frame": _ptype(vk, frame),
            "v_core_kms": round(float(vk["core"][frame]), 2),
            "v_cog_kms": round(float(vk["cog"][frame]), 2),
            "v_bisector_kms": {str(l): round(float(x), 2) for l, x in
                               zip(a.bis_levels, vk["bis"][:, frame])},
            "I_core_over_QS": round(float(Ik_rel[frame]), 3)}
        if bk is not None:
            summary["kernel"]["B_los_wfa_G"] = round(float(bk[frame]), 1)
        dmin = np.min(np.diff(dl))
        dense = np.r_[np.diff(dl) <= 1.5 * dmin, False] | np.r_[False, np.diff(dl) <= 1.5 * dmin]
        fine_hw = min(-dl[dense].min(), dl[dense].max())
        if np.isfinite(mk["core"][frame]) and abs(mk["core"][frame]) > fine_hw - dmin:
            note = (f"core at {mk['core'][frame]:+.2f} A is near the edge of the finely sampled "
                    f"core (+-{fine_hw:.2f} A): the parabola uses unevenly spaced points, "
                    f"trust COG / bisectors more")
            summary["kernel"]["note"] = note
            print("[note] " + note)
        print(f"[kern] frame {frame}: v_core {vk['core'][frame]:+.2f}  v_cog {vk['cog'][frame]:+.2f}"
              f"  bisectors " + " ".join(f"{x:+.2f}" for x in vk["bis"][:, frame]) + " km/s"
              f"  ({summary['kernel']['profile_type_at_map_frame']} core)")

    # ------------------------------------------------------------ time-distance
    if a.slit:
        iwt = cube.nearest_w(a.td_wav)
        td, sd = time_distance(cube, a.slit, iwt, width=a.slit_width)
        results.update(td=td, td_dist_px=sd)
        scale = cube.pixscale if cube.pixscale else 1.0
        sunit = "arcsec" if cube.pixscale else "px"
        fig, ax = plt.subplots(figsize=(7.5, 4.0))
        lo, hi = np.nanpercentile(td, [1, 99.5])
        tedge, tcol = _time_edges(t_min, nominal_min)
        img = np.where((tcol >= 0)[None, :], td[np.clip(tcol, 0, None)].T, np.nan)
        sedge = (np.arange(sd.size + 1) - 0.5) * scale
        cmg = plt.get_cmap("gray").copy()
        cmg.set_bad("#efefef")
        ax.pcolormesh(tedge, sedge, np.ma.masked_invalid(img), cmap=cmg, vmin=lo, vmax=hi,
                      shading="flat")
        ax.set_xlabel(t_label)
        ax.set_ylabel(f"distance along slit [{sunit}]")
        title = f"time-distance at {dl[iwt]:+.2f} A, slit width {a.slit_width} px"
        if a.track:
            tr = track_feature(td, cube.t, a.track[0], a.track[1], s_range=a.track_s,
                               follow=a.track_follow)
            ttr = t_min[tr["frames"]]
            ax.plot(ttr, tr["pos"] * scale, "o", ms=6, mfc=SERIES[1], mec="white", mew=1)
            fit = tr["intercept"] + tr["slope"] * cube.t[tr["frames"]]
            ax.plot(ttr, fit * scale, color=SERIES[1], lw=2)
            results.update(track_frames=tr["frames"], track_pos_px=tr["pos"])
            tsum = {"frames": [int(tr["frames"][0]), int(tr["frames"][-1])],
                    "speed_px_per_s": tr["slope"], "speed_err_px_per_s": tr["slope_err"]}
            if cube.km_per_px and cube.has_time:
                vpos, epos = tr["slope"] * cube.km_per_px, tr["slope_err"] * cube.km_per_px
                tsum.update(v_pos_kms=round(vpos, 2), v_pos_err_kms=round(epos, 2))
                title += f"\nPOS speed {vpos:+.1f} +- {epos:.1f} km/s (+ = away from slit start)"
                print(f"[pos ] POS speed {vpos:+.2f} +- {epos:.2f} km/s over frames "
                      f"{tr['frames'][0]}-{tr['frames'][-1]}")
                if a.kernel:
                    vl = np.nanmedian(vk["cog"][tr["frames"]])
                    tsum["v_los_cog_median_kms"] = round(float(vl), 2)
                    tsum["v_3d_kms"] = round(float(np.hypot(vpos, vl)), 2)
                    tsum["inclination_from_los_deg"] = round(float(np.degrees(
                        np.arctan2(abs(vpos), abs(vl)))), 1)
            summary["track"] = tsum
        ax.set_title(title, fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "time_distance.png"))
        plt.close(fig)

    # ------------------------------------------------------------ Alfven speed
    if a.kernel and cube.ns >= 4:
        B = abs(summary["kernel"]["B_los_wfa_G"])
        va = {f"{n:.0e}": round(float(alfven_speed(B, n)), 1) for n in a.density}
        summary["alfven"] = {"B_used_G": B, "note": "|B_LOS| is a lower limit to |B|; "
                             "mu=1.4 (with helium)", "v_A_kms_by_nH": va}
        print(f"[v_A ] |B_LOS| = {B:.0f} G -> v_A " +
              ", ".join(f"{v_} km/s @ n_H={k}" for k, v_ in va.items()))

    np.savez_compressed(os.path.join(a.out, "results.npz"), **results)
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    print(f"[done] outputs in {a.out}/")
    return summary


if __name__ == "__main__":
    main()
