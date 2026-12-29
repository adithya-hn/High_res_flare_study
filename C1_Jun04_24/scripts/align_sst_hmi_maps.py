"""
read_sst.py  (reviewed version)

Read one SST/CRISP frame from an SSTRED cube, build a proper 2-D helioprojective
map from the WCS-TAB pointing, find the pointing offset against the nearest HMI
continuum image, and save the FULL-RESOLUTION SST map with the corrected WCS.

Changes vs. the original are marked  # FIX
"""
import glob

import numpy as np
import astropy.units as u
from astropy.io import fits
from astropy.wcs import WCS
from astropy.time import Time
from astropy.coordinates import SkyCoord
import sunpy.map
from sunpy.map import Map
from sunpy.coordinates import frames
from sst_hmi_coalign import SSTFrame, coalign_sst_to_hmi, residual_check, plot_check  # same folder
import os
import pandas as pd

HMI_DIR = '../data/hmi/sharp_45/'
SST_FILE = '../data/sst/nb_6173_2024_06_04T07_45.fits'
OUT_DIR = '../data/sst/aligned_sst'
# scan, stokes, tun = 0, 0, 1          # use a continuum / far-wing tuning to match HMI Ic
HMI_FWHM = 1.0                       # arcsec, SST is blurred to this before fitting

os.makedirs(OUT_DIR,exist_ok=True)
# ---------------------------------------------------------------- HMI ------
cfname = sorted(glob.glob(HMI_DIR + '*.continuum.fits'))
c_map_sq = Map(cfname, sequence=True)
c_dates = Time([cmap.date for cmap in c_map_sq.maps])

# ---------------------------------------------------------------- SST ------

shift_log=[]

def read_sst_chunk(SST_FILE,scan,stokes,tun):
    with fits.open(SST_FILE) as hdul:
        hdr = hdul[0].header
        w = WCS(hdr, fobj=hdul)                                     # fobj needed for -TAB
        nscan, ntun = hdr['NAXIS5'], hdr['NAXIS3']                  # FIX: not hard-coded 81, 13
        # FIX: .section reads only this frame (.data can pull the whole cube into RAM)
        img = np.asarray(hdul[0].section[scan, stokes, tun], dtype=float)
        ny, nx = img.shape

        units = w.world_axis_units
        world = w.wcs_pix2world(np.array([
            [(nx - 1) / 2,     (ny - 1) / 2,     tun, stokes, scan],
            [(nx - 1) / 2 + 1, (ny - 1) / 2,     tun, stokes, scan],
            [(nx - 1) / 2,     (ny - 1) / 2 + 1, tun, stokes, scan]]), 0)

        def to_as(v, i):                                            # FIX: convert everywhere
            return (v * u.Unit(units[i])).to_value(u.arcsec)

        xc, yc = to_as(world[0, 0], 0), to_as(world[0, 1], 1)
        # Jacobian: arcsec per one-pixel step; columns = pixel x step, pixel y step
        J = np.array([[to_as(world[1, 0] - world[0, 0], 0), to_as(world[2, 0] - world[0, 0], 0)],
                    [to_as(world[1, 1] - world[0, 1], 1), to_as(world[2, 1] - world[0, 1], 1)]])
        s = np.sqrt(abs(np.linalg.det(J)))                          # plate scale, arcsec/px
        pc = J / s                                                  # FIX: CDELT1=CDELT2=s, PC=J/s
        rot = np.degrees(np.arctan2(J[1, 0], J[0, 0]))
        wave = world[0, 2] * u.Unit(units[2])
        print(f"SST pointing ({xc:.2f}\", {yc:.2f}\")  scale {s:.5f}\"/px  rot {rot:+.3f} deg  "
            f"tuning {tun}: {wave.to(u.nm):.4f}")

        dates = np.asarray(hdul["VAR-EXT-DATE-AVG"].data[0][0])
        if dates.dtype.kind == 'S':
            dates = np.char.decode(dates)
        dates = Time(dates.ravel()).reshape(nscan, ntun)
        # FIX: check the (scan, tuning) order: tunings in a scan are seconds apart,
        # scans are a cadence apart. If this warns, use .reshape(ntun, nscan).T instead.
        if nscan > 1 and ntun > 1:
            dt_tun = np.median(np.diff(dates[0].unix))
            dt_scan = np.median(np.diff(dates[:, 0].unix))
            print(f"date grid: {dt_tun:.2f} s between tunings, {dt_scan:.1f} s between scans")
            if not (0 < dt_tun < dt_scan):
                print("WARNING: DATE-AVG order looks wrong; check the reshape")
        obstime = dates[scan, tun]
        return img,obstime,xc,yc,nx,ny,s,pc,rot,hdr,wave

for i in range (81):
        for j in range (13):
            scan=i
            tun=j
            img,obstime,xc,yc,nx,ny,s,pc,rot,hdr,wave=read_sst_chunk(SST_FILE,i,0,j)
            ref = SkyCoord(xc * u.arcsec, yc * u.arcsec, obstime=obstime,
                        observer="earth", frame=frames.Helioprojective)
            new_hdr = sunpy.map.make_fitswcs_header(
                img, ref,
                reference_pixel=[(nx - 1) / 2, (ny - 1) / 2] * u.pix,
                scale=[s, s] * u.arcsec / u.pix,
                rotation_matrix=pc,
                instrument="CRISP", observatory="SST", wavelength=wave.to(u.nm))
            m = Map(img, new_hdr)

            # ---------------------------------------------------- nearest HMI frame -----
            time_diff = np.abs((c_dates - m.date).to_value('s'))
            closest_idx = np.argmin(time_diff)
            hmi_map = c_map_sq.maps[closest_idx]
            # print(f"HMI {hmi_map.date.isot}: {time_diff[closest_idx]:.1f} s from SST")

            # ------------------------------------------- fit SST to HMI (4 parameters) --
            # FIX (v2): phase correlation can lock onto the wrong peak or leave ~1" biases on
            # real data (granulation differs between SST and HMI, features cut by the FOV
            # edge, periodic boundaries). Fit shift + rotation + plate scale by normalised
            # correlation instead, comparing only pixels inside the SST field.
            frame = SSTFrame(img, obstime, xc, yc, s, rot, hdr)
            res = coalign_sst_to_hmi(frame, hmi_map, sst_fwhm=HMI_FWHM, instrument="CRISP")
            print("fit:", res.summary())

            m_aligned = res.sst_map
            m_aligned.meta["wavelnth"] = wave.to_value(u.nm)
            m_aligned.meta["waveunit"] = "nm"
            out = f"{OUT_DIR}/nb_6173_t{tun}_s{scan}_{m.date.datetime:%Y%m%d_%H%M%S}_hmialigned.fits"
            m_aligned.save(out, overwrite=True)
            # print("wrote", out)

            # ------------------------------------------------------------- check -------
            # Independent check: offset vs HMI measured around each pore / umbra separately.
            # A good alignment gives offsets of ~0.1-0.2" for every feature.
            residual_check(m_aligned, hmi_map)
            plot_check(res, out.replace('.fits', '_check.png'))
            print('========================> [ ',i ,j ,' ] <=====================================' )
            shift_log.append({
                 'obs_date':obstime,
                 'scan': i,
                 'tun':j,
                 'wave':wave.value,
                 'dx':res.dx,
                 'dy':res.dy,
                 'rot':res.rot,
                 'scale':res.scale_factor,
                 'corr':res.corr_after,
                 'CentreTx':res.center.Tx.value,
                 'CentreTy':res.center.Ty.value})

            cat = pd.DataFrame(shift_log)
            cat.to_csv(os.path.join(OUT_DIR, "shift_log.csv"), index=False)
