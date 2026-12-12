"""
Export one 2D frame (one scan, one Stokes, one tuning) of an SSTRED CRISP/CHROMIS
cube to a plain helioprojective FITS file that JHelioviewer / sunpy can open.

Pointing, plate scale, rotation and time are taken from the cube's WCS-TAB
(already aligned to HMI by SSTRED, ~5" accuracy).

Examples
  # line core (tuning 7), Stokes I, scan 20
  python export_sst_frame.py cube.fits --scan 20 --tuning 7

  # several tunings of the same scan
  python export_sst_frame.py cube.fits --scan 20 --tuning 0 7 14

  # Stokes V at the core
  python export_sst_frame.py cube.fits --scan 20 --tuning 7 --stokes 3
"""
import argparse, os
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.time import Time
import astropy.units as u
from sunpy.coordinates import get_earth

p = argparse.ArgumentParser()
p.add_argument("cube")
p.add_argument("--scan", type=int, required=True)
p.add_argument("--tuning", type=int, nargs="+", required=True)
p.add_argument("--stokes", type=int, default=0, help="0=I 1=Q 2=U 3=V")
p.add_argument("--outdir", default="sst_frames")
p.add_argument("--int16", action="store_true",
               help="save scaled 16-bit integers instead of float32")
args = p.parse_args()
os.makedirs(args.outdir, exist_ok=True)

hdul = fits.open(args.cube, memmap=True)
h0 = hdul[0].header
data = hdul[0].data                       # (scan, stokes, tuning, y, x)
nscan, nstk, ntun, ny, nx = data.shape
w = WCS(h0, fobj=hdul)
cx, cy = (nx - 1) / 2, (ny - 1) / 2
s, k = args.scan, args.stokes
inst = h0.get("INSTRUME", "CRISP").strip()
line = h0.get("WAVEBAND", "").replace(" ", "")

for t in args.tuning:
    img = np.array(data[s, k, t], dtype=np.float32)

    # --- world coords: centre, one step in x, one step in y ------------
    wd = w.wcs_pix2world(np.array([[cx,     cy,     t, k, s],
                                   [cx + 1, cy,     t, k, s],
                                   [cx,     cy + 1, t, k, s]]), 0)
    xc, yc = wd[0, 0], wd[0, 1]                       # arcsec
    lam_nm, tsec = wd[0, 2], wd[0, 4]
    lon_x, lat_x = wd[1, :2] - wd[0, :2]
    lon_y, lat_y = wd[2, :2] - wd[0, :2]
    sx, sy = np.hypot(lon_x, lat_x), np.hypot(lon_y, lat_y)
    pc = np.array([[lon_x / sx, lon_y / sy],
                   [lat_x / sx, lat_y / sy]])
    det = np.linalg.det(pc)
    crota = np.degrees(np.arctan2(lat_x, lon_x))      # rotation, deg
    obstime = Time(h0["DATEREF"]) + tsec * u.s

    # --- observer (Earth; La Palma offset is negligible) ----------------
    earth = get_earth(obstime)

    # --- data: NaN padding -> 0, optional int16 -------------------------
    good = np.isfinite(img)
    if args.int16:
        lo, hi = np.percentile(img[good], [0.1, 99.9])
        img = np.clip((img - lo) / (hi - lo), 0, 1)
        img = np.where(good, img * 32000, 0).astype(np.int16)
    else:
        img = np.where(good, img, 0).astype(np.float32)

    # --- clean 2D header -------------------------------------------------
    h = fits.Header()
    h["DATE-OBS"] = obstime.isot
    h["DATE-AVG"] = obstime.isot
    h["TELESCOP"] = "SST"
    h["INSTRUME"] = inst
    h["DETECTOR"] = inst
    h["OBSRVTRY"] = "SST"
    h["WAVELNTH"] = (round(lam_nm * 10, 3), "[Angstrom] tuning wavelength")
    h["WAVEUNIT"] = "angstrom"
    h["WAVEBAND"] = line
    h["CTYPE1"], h["CTYPE2"] = "HPLN-TAN", "HPLT-TAN"
    h["CUNIT1"], h["CUNIT2"] = "arcsec", "arcsec"
    h["CRPIX1"], h["CRPIX2"] = cx + 1, cy + 1           # FITS is 1-based
    h["CRVAL1"], h["CRVAL2"] = xc, yc
    h["CDELT1"], h["CDELT2"] = sx, sy
    if det > 0:
        # pure rotation: write CROTA2 (JHelioviewer reads this best)
        h["CROTA2"] = (crota, "[deg]")
    else:
        # mirrored image: rotation alone cannot describe it, write PC matrix
        h["PC1_1"], h["PC1_2"] = pc[0]
        h["PC2_1"], h["PC2_2"] = pc[1]
    h["HGLN_OBS"] = earth.lon.to_value(u.deg)
    h["HGLT_OBS"] = earth.lat.to_value(u.deg)
    h["DSUN_OBS"] = earth.radius.to_value(u.m)
    h["RSUN_REF"] = 695700000.0
    h["STOKES"] = "IQUV"[k]
    h["SCANNUM"] = s
    h["TUNING"] = t
    h["BUNIT"] = "scaled" if args.int16 else h0.get("BUNIT", "")
    h["HISTORY"] = f"Exported from {os.path.basename(args.cube)}"

    name = (f"sst_{inst}_{line}_{obstime.strftime('%Y%m%dT%H%M%S')}"
            f"_{'IQUV'[k]}_t{t:02d}_{lam_nm*10:.2f}.fits")
    out = os.path.join(args.outdir, name)
    fits.writeto(out, img, h, overwrite=True)
    print(f"{out}\n   {obstime.isot}  centre=({xc:.1f}\", {yc:.1f}\")  "
          f"scale={sx:.4f}/{sy:.4f}\"/px  rot={crota:.2f} deg  det={det:+.2f}")
