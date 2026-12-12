"""
Photospheric non-potentiality maps from HMI SHARP CEA vector data
(hmi.sharp_cea_720s Br, Bt, Bp segments):

  * B_np = |B_h,obs - B_h,pot| and HiFER = B_np > 1000 G (Kusano et al. 2020, Science 369, 587)
  * 3D shear angle map (Hagyard et al. 1984): angle between B_obs and B_pot
  * horizontal / azimuthal shear angle map (Wang et al. 1994): angle between B_h,obs and B_h,pot

The potential field is computed from Br alone with the FFT (Fourier) method
(Alissandrakis 1981; Gary 1989), zero-padded to suppress periodic wrap-around.
At z = 0 the operator Bz -> B_h,pot is dimensionless (-i k/|k|), so no pixel-size
conversion is needed. At z = 0 the potential field's vertical component equals the
observed Bz (that is the boundary condition), so B_pot = (bpx, bpy, Bz).

Component convention (same as Bobra's calculate_sharpkeys.py): Bx = Bp, By = -Bt, Bz = Br.
"""
import numpy as np
from scipy import ndimage
import sunpy.map
import sys
import math
import argparse
from skimage.measure import block_reduce
from astropy.io import fits
import matplotlib.pyplot as plt
import os
from datetime import datetime, timedelta

def potential_bh(bz, pad=2):
    """Horizontal potential field (bpx, bpy) at z=0 from bz (2D array, NaNs -> 0)."""
    bz = np.nan_to_num(np.asarray(bz, dtype=float))
    ny, nx = bz.shape
    P = np.zeros((ny * pad, nx * pad))
    P[:ny, :nx] = bz
    ky = 2 * np.pi * np.fft.fftfreq(P.shape[0])
    kx = 2 * np.pi * np.fft.fftfreq(P.shape[1])
    KX, KY = np.meshgrid(kx, ky)
    K = np.hypot(KX, KY)
    K[0, 0] = 1.0
    F = np.fft.fft2(P)
    F[0, 0] = 0.0  # drop net-flux (k=0) term
    bpx = np.real(np.fft.ifft2(-1j * KX / K * F))[:ny, :nx]
    bpy = np.real(np.fft.ifft2(-1j * KY / K * F))[:ny, :nx]
    return bpx, bpy


def _xyz(br, bt, bp):
    return np.asarray(bp, float), -np.asarray(bt, float), np.asarray(br, float)


def nonpotential_field(br, bt, bp, pad=2):
    """B_np map (G) from SHARP CEA segments."""
    bx, by, bz = _xyz(br, bt, bp)
    bpx, bpy = potential_bh(bz, pad=pad)
    return np.hypot(bx - bpx, by - bpy)


def hifer_mask(bnp, threshold=1000.0):
    """Labelled HiFER islands, ranked by area (label 1 = largest), as in Kusano et al. 2020."""
    lab, n = ndimage.label(np.nan_to_num(bnp) > threshold, structure=np.ones((3, 3)))
    if n == 0:
        return lab, n
    areas = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    order = np.argsort(areas)[::-1]                # largest first
    remap = np.zeros(n + 1, dtype=int)
    remap[order + 1] = np.arange(1, n + 1)
    return remap[lab], n


def shear_maps(br, bt, bp, bh_min=300.0, valid=None, pad=2):
    """
    Pixel-by-pixel shear-angle maps (degrees) from SHARP CEA segments.

    Returns a dict:
      shear_3d        3D shear (Hagyard et al. 1984), arccos(B_obs . B_pot / |B_obs||B_pot|), 0..180
      shear_h         horizontal/azimuthal shear (Wang et al. 1994), angle between B_h,obs and B_h,pot, 0..180
      shear_h_signed  same, signed: + means B_h,obs is rotated counter-clockwise from B_h,pot
                      in the array's x-y frame (x = +phi/west, y = +lat/north for SHARP CEA)
      bnp             |B_h,obs - B_h,pot| (G)
      mask            pixels used: |B_h,obs| >= bh_min, finite data, and `valid` if given

    Pixels outside `mask` are NaN. The azimuth (and therefore the shear) is only
    meaningful where the transverse field is well above the noise, hence bh_min.
    `valid` is an optional boolean array, e.g. (conf_disambig >= 70) & (bitmap >= 30)
    to reproduce the SHARP pixel selection.
    """
    bx, by, bz = _xyz(br, bt, bp)
    bpx, bpy = potential_bh(bz, pad=pad)

    bh = np.hypot(bx, by)
    bph = np.hypot(bpx, bpy)
    mask = np.isfinite(bx) & np.isfinite(by) & np.isfinite(bz) & (bh >= bh_min) & (bph > 1.0)
    if valid is not None:
        mask &= np.asarray(valid, bool)

    # 3D shear: B_pot = (bpx, bpy, bz)
    dot3 = bx * bpx + by * bpy + bz * bz
    norm3 = np.sqrt(bx**2 + by**2 + bz**2) * np.sqrt(bpx**2 + bpy**2 + bz**2)
    with np.errstate(invalid="ignore", divide="ignore"):
        shear_3d = np.degrees(np.arccos(np.clip(dot3 / norm3, -1.0, 1.0)))

    # horizontal shear, signed via atan2(cross, dot)
    cross = bpx * by - bpy * bx
    doth = bpx * bx + bpy * by
    shear_h_signed = np.degrees(np.arctan2(cross, doth))
    shear_h = np.abs(shear_h_signed)

    out = {"shear_3d": shear_3d, "shear_h": shear_h, "shear_h_signed": shear_h_signed,
           "bnp": np.hypot(bx - bpx, by - bpy)}
    for k in ("shear_3d", "shear_h", "shear_h_signed"):
        out[k] = np.where(mask, out[k], np.nan)
    out["mask"] = mask
    return out


def shear_summary(shear, weight=None, region=None, cut=45.0):
    """
    Scalars from a shear map: plain mean, field-weighted mean (Wang 1992: weight = |B| or |B_h|),
    and the percentage of used pixels with shear > cut (cf. SHARP SHRGT45).
    `region` is an optional boolean mask (e.g. a PIL mask or one HiFER island).
    """
    m = np.isfinite(shear)
    if region is not None:
        m &= np.asarray(region, bool)
    s = shear[m]
    res = {"n_pix": int(m.sum()), "mean": float(np.mean(s)) if s.size else np.nan,
           f"pct_gt_{cut:g}": float(100 * np.mean(s > cut)) if s.size else np.nan}
    if weight is not None and s.size:
        w = np.asarray(weight, float)[m]
        res["weighted_mean"] = float(np.sum(w * s) / np.sum(w))
    return res


def get_data(file_bz, file_by, file_bx, file_conf_disambig, file_bitmap):

    """function: get_data

    This function reads the appropriate data and metadata.
    """
    radsindeg = np.pi/180.
    munaught  = 0.0000012566370614
    try:
        bz_map = sunpy.map.Map(file_bz)
        # bz_map.peek()
    except:
        print("Could not open the bz fits file")
        sys.exit(1)

    try:
        by_map = sunpy.map.Map(file_by)
        # by_map.peek()
    except:
        print("Could not open the by fits file")
        sys.exit(1)

    try:
        bx_map = sunpy.map.Map(file_bx)
        # bx_map.peek()   
    except:
        print("Could not open the bx fits file")
        sys.exit(1)

    try:
        conf_disambig_map = sunpy.map.Map(file_conf_disambig)
    except:
        print("Could not open the conf_disambig fits file")
        sys.exit(1)

    try:
        bitmap_map = sunpy.map.Map(file_bitmap)
    except:
        print("Could not open the bitmap fits file")
        sys.exit(1)

    
    # get array data
    bz                = bz_map.data
    by                = by_map.data
    bx                = bx_map.data
    conf_disambig     = conf_disambig_map.data
    bitmap            = bitmap_map.data

    # get metadata
    header = bz_map.meta
    
    # get fits header key information
    rsun_ref = header['rsun_ref']
    dsun_obs = header['dsun_obs']
    rsun_obs = header['rsun_obs']
    cdelt1   = header['cdelt1']

    # Note that the value of CDELT1 in hmi.sharp_cea_720s is in units of degrees per pixel.
    # The following calculation converts CDELT1 into arcseconds.
    # Therefore the variable cdelt1_arcseconds is in units of arseconds per pixel.
    # For an explanation of this formula, see cdelt1_arcsec.pdf in this same directory.
    cdelt1_arcsec = (math.atan((rsun_ref*cdelt1*radsindeg)/(dsun_obs)))*(1/radsindeg)*(3600.)

    # get dimensions
    nx     = bz.shape[1]
    ny     = bz.shape[0]

    # Create an error array to calculate uncertainties in the keywords dervied from 
    # line-of-sight data. Liu et al. (2012) [DOI: 10.1007/s11207-012-9976-x] determined
    # the median noise in the HMI full-disk magnetic field maps is 6.4 Mx cm^(−2) 
    # (see Figure 2). We will assume this noise value is homogeneous throughout the disk to
    # estimate the error in the keyword quantities. Here, 1 Gauss = 1 Mx cm^(−2).
    los_err = np.ndarray(shape=(ny,nx), dtype=float)
    los_err.fill(6.4)

    # flip the sign of by
    by_flipped = -1.0*(np.array(by))

    # return [bz, by_flipped, bx] 
    return [bz, by, bx, conf_disambig, bitmap] 

def read_sharp(path): #using this as astropy version has some issue with NAN values in the data
    """Data (float, missing -> NaN) and header of one SHARP segment."""
    with fits.open(path, uint=False) as hdul:
        for h in hdul:
            if h.data is not None:
                return np.asarray(h.data, dtype=float), h.header.copy()

            
if __name__ == "__main__":
    
    # sharp_data_dir = "../data/hmi/sharp"

    # sharp_br_file = "/media/adi/Adi_hdd5/High_res_flare_study/C1_Jun04_24/test_hifer/hmi.sharp_cea_720s.10976.20240319_232400_TAI.Br.fits"
    # sharp_bp_file =  "/media/adi/Adi_hdd5/High_res_flare_study/C1_Jun04_24/test_hifer/hmi.sharp_cea_720s.10976.20240319_232400_TAI.Bp.fits"
    # sharp_bt_file =  "/media/adi/Adi_hdd5/High_res_flare_study/C1_Jun04_24/test_hifer/hmi.sharp_cea_720s.10976.20240319_232400_TAI.Bt.fits"
    # sharp_conf_file =  "/media/adi/Adi_hdd5/High_res_flare_study/C1_Jun04_24/test_hifer/hmi.sharp_cea_720s.10976.20240319_232400_TAI.conf_disambig.fits"
    # sharp_bitmap_file =  "/media/adi/Adi_hdd5/High_res_flare_study/C1_Jun04_24/test_hifer/hmi.sharp_cea_720s.10976.20240319_232400_TAI.bitmap.fits"

    # # br, bt, bp,conf,bitmap = get_data(sharp_br_file, sharp_bt_file, sharp_bp_file, sharp_conf_file, sharp_bitmap_file)

    # br, header = read_sharp(sharp_br_file)          # header['rsun_ref'], header['cdelt1'] etc. still work
    # bt, _      = read_sharp(sharp_bt_file)
    # bp, _      = read_sharp(sharp_bp_file)
    # conf = np.nan_to_num(read_sharp(sharp_conf_file)[0], nan=0)
    # bitmap        = np.nan_to_num(read_sharp(sharp_bitmap_file)[0], nan=0)
  
    # valid  = (conf >= 70) & (bitmap >= 30)

    # bnp      = nonpotential_field(br, bt, bp)                 # B_np map (G)
    # hifer, n = hifer_mask(np.where(valid, bnp, np.nan))       # HiFER islands, 1 = largest
    # sm       = shear_maps(br, bt, bp, valid=valid)   

    # hifer_map = sunpy.map.Map(hifer, header)
    # shearmap = sunpy.map.Map(sm["shear_h"], header)
    # br_map = sunpy.map.Map(br, header)
    # hifer_map.save("sharp_hifer.fits", overwrite=True)
    # shearmap.save("sharp_shear.fits", overwrite=True)

    # fig = plt.figure(figsize=(12, 4))
    # ax1 = fig.add_subplot(1, 3, 1, projection=hifer_map)
    # ax2 = fig.add_subplot(1, 3, 2, projection=br_map,sharex=ax1, sharey=ax1)
    # ax3 = fig.add_subplot(1, 3, 3, projection=shearmap,sharex=ax1, sharey=ax1)

    # hifer_map.plot(axes=ax1,vmax=1)
    # ax1.set_title(f"HiFER mask, n={n}")
    # br_map.plot(axes=ax2, cmap="gray", vmin=-2000, vmax=2000)
    # ax2.set_title("B_r map")
    # shearmap.plot(axes=ax3, cmap="twilight", vmin=0, vmax=180)
    # ax3.set_title("Horizontal shear map")
    # plt.tight_layout()
    # plt.savefig("context_hifer_bnp.png", dpi=150)
    # plt.show()
    base_folder = "../data/hmi/SHARP"
    out_folder = "../results/sharp_hifer_bnp"
    os.makedirs(out_folder, exist_ok=True)


    def read(path):
        # uint=False is needed for conf_disambig and bitmap (signed bytes with BLANK)
        with fits.open(path, uint=False) as hdul:
            return np.asarray(hdul[-1].data, dtype=float), hdul[-1].header


    # 1. every bitmap file marks one frame; strip "bitmap.fits" to get the frame's prefix
    names = sorted(f for f in os.listdir(base_folder) if f.endswith("bitmap.fits"))
    prefixes = [os.path.join(base_folder, f[:-len("bitmap.fits")]) for f in names]
    print(len(prefixes), "frames found")

    # 2. loop over frames: prefix + segment name = file of that segment
    rows = []
    for p in prefixes:
        try:
            br, hdr = read(p + "Br.fits")
            bt, _ = read(p + "Bt.fits")
            bp, _ = read(p + "Bp.fits")
            conf, _ = read(p + "conf_disambig.fits")
            bitmap, _ = read(p + "bitmap.fits")
        except Exception as e:
            print("skip", os.path.basename(p), "->", e)
            continue

        valid = (np.nan_to_num(conf) >= 70) & (np.nan_to_num(bitmap) >= 30)
        bnp = nonpotential_field(br, bt, bp)                    # G
        hifer, n_hifer = hifer_mask(np.where(valid, bnp, np.nan))
        shear = shear_maps(br, bt, bp, valid=valid)["shear_h"]  # deg

        # time: file name holds T_REC in TAI; UTC = TAI - 37 s
        trec = os.path.basename(p).split(".")[3]                # e.g. 20240604_070000_TAI
        t_utc = datetime.strptime(trec[:15], "%Y%m%d_%H%M%S") - timedelta(seconds=37)

        pix_Mm = np.radians(abs(hdr["CDELT1"])) * hdr["RSUN_REF"] / 1e6
        in_h = hifer > 0
        area = in_h.sum() * pix_Mm**2                            # Mm^2
        bnp_max = np.nanmax(np.where(valid, bnp, np.nan))
        shear_mean = np.nanmean(shear[in_h]) if in_h.any() else np.nan
        rows.append((t_utc, n_hifer, area, bnp_max, shear_mean))
        print(f"{t_utc:%Y-%m-%d %H:%M:%S}  HiFERs {n_hifer}  area {area:6.1f} Mm2  "
            f"max B_np {bnp_max:5.0f} G  shear in HiFER {shear_mean:5.1f} deg")

        # maps of this frame, for later overlays
        np.savez_compressed(os.path.join(out_folder, trec + "_maps.npz"),
                            bnp=bnp.astype(np.float32), hifer=hifer.astype(np.int16),
                            shear=shear.astype(np.float32), valid=valid)
        
        hifer_map = sunpy.map.Map(hifer, hdr)
        shearmap = sunpy.map.Map(shear, hdr)
        br_map = sunpy.map.Map(br, hdr)
        hifer_map.save(f"{out_folder}/_sharp_hifer_{trec}.fits", overwrite=True)
        shearmap.save(f"{out_folder}/_sharp_shear_{trec}.fits", overwrite=True)

        fig = plt.figure(figsize=(12, 4))
        ax1 = fig.add_subplot(1, 3, 1, projection=hifer_map)
        ax2 = fig.add_subplot(1, 3, 2, projection=br_map,sharex=ax1, sharey=ax1)
        ax3 = fig.add_subplot(1, 3, 3, projection=shearmap,sharex=ax1, sharey=ax1)

        hifer_map.plot(axes=ax1,vmax=1)
        ax1.set_title(f"HiFER mask")
        br_map.plot(axes=ax2, cmap="gray", vmin=-2000, vmax=2000)
        ax2.set_title("B_r map")
        shearmap.plot(axes=ax3, cmap="twilight", vmin=0, vmax=180)
        ax3.set_title("Horizontal shear map")
        plt.tight_layout()
        plt.savefig(f"{out_folder}/_context_hifer_bnp_{trec}.png", dpi=150)
        plt.close()

    # 3. table and plot
    with open(os.path.join(out_folder, "timeseries.csv"), "w") as f:
        f.write("t_utc,n_hifer,hifer_area_Mm2,bnp_max_G,shear_hifer_deg\n")
        for t, n, a, b, s in rows:
            f.write(f"{t:%Y-%m-%dT%H:%M:%S},{n},{a:.2f},{b:.1f},{s:.2f}\n")

    t = [r[0] for r in rows]
    fig, ax = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    ax[0].plot(t, [r[2] for r in rows], "o-"); ax[0].set_ylabel("HiFER area (Mm²)")
    ax[1].plot(t, [r[3] for r in rows], "o-"); ax[1].set_ylabel("max B_np (G)")
    ax[2].plot(t, [r[4] for r in rows], "o-"); ax[2].set_ylabel("shear in HiFER (deg)")
    ax[2].set_xlabel("time (UTC)")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(os.path.join(out_folder, "timeseries.png"), dpi=120)
    print("results in", out_folder)


