"""
@Author      : Adithya H N
@Created On  : 2026-10-10
@Last Updated: 2026-10-12
@Project     : AIA 1600 Transient event detection
@Version     : 2.0

@Description
-----------
Full-disk detection of bright transient events in AIA 1600 Å images, to study
their spatial clustering in the pre-flare phase versus quiet periods.

Changes from v1:
  * Disc radius converted from arcsec to pixels (v1 compared arcsec to pixels).
  * Detection runs on the native (un-interpolated) frame; only the detected
    pixels/centroids are rotated to the reference time. This is much faster
    than reprojecting every 4096x4096 frame and keeps thresholds unbiased by
    interpolation.
  * Exposure normalisation (DN/s), NaN-safe statistics, QUALITY-flag skipping.
  * Vectorised small-object filtering (no per-region full-image loop).
  * Per-event catalogue written to CSV (time, centroid in HPC at the reference
    time, area, intensities) for the clustering analysis.
  * Plots optional and throttled; output directories created automatically.
"""
import os
import glob
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # must be set before pyplot is imported
import matplotlib.pyplot as plt
import scipy.stats as stats

import astropy.units as u
from astropy.coordinates import SkyCoord
from skimage import measure
from sunpy.map import Map
from sunpy.coordinates import propagate_with_solar_surface
from aiapy.calibrate import register, update_pointing

import warnings
from aiapy.utils.exceptions import AIApyUserWarning
# warnings.filterwarnings("ignore", category=UserWarning, module="sunpy.map")
# warnings.filterwarnings("ignore", category=UserWarning, module="aiapy.calibrate")
warnings.filterwarnings("ignore", category=AIApyUserWarning)
# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

THRESH_FACTOR = 5.0      # threshold = THRESH_FACTOR * median(disc intensity)
MIN_AREA_PIX = 10        # minimum event area in pixels (~3.6 arcsec^2 at 0.6"/px)
DISK_FRACTION = 0.7     # ignore the outer 2% of the radius (limb artefacts)
CONNECTIVITY = 2         # 8-connectivity for labelling

MAKE_FRAME_PLOTS = True
# PLOT_EVERY = 1          # plot every Nth frame
PLOT_XLIM = (1900, 2400) # pixel window for the diagnostic plots
PLOT_YLIM = (1150, 1550)

HIFER_DIR='../results/sharp_hifer_bnp'
HMI_MAG_DIR= '../data/hmi/sharp_45'
DATA_DIR = '../data/aia/1600'               
OUT_DIR  = '../results/aia_1600'             
CONTOUR_DIR = '../results/aia_1600/contours'
# HMI_Masks='../results/pydelta_tracker/contours'

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def disk_mask(smap, fraction=DISK_FRACTION):
    """Boolean mask of on-disc pixels, with the radius correctly in pixels."""
    centre = SkyCoord(0 * u.arcsec, 0 * u.arcsec, frame=smap.coordinate_frame)
    cx, cy = smap.wcs.world_to_pixel(centre)
    r_pix = (smap.rsun_obs / smap.scale.axis1).to_value(u.pix)
    ny, nx = smap.data.shape
    yy, xx = np.ogrid[:ny, :nx]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= (fraction * r_pix) ** 2


def normalise_exposure(smap):
    """Return data in DN/s (AIA 1600 exposure varies, esp. under AEC)."""
    return smap.data.astype(np.float64) / smap.exposure_time.to_value(u.s)


def detect_events(data, on_disk, factor=THRESH_FACTOR, min_area=MIN_AREA_PIX):
    """Threshold + label. Returns (labels, threshold, median)."""
    valid = on_disk & np.isfinite(data)
    med = np.median(data[valid])
    disc_data=((data[valid]).flatten()).astype(int)
    mode=stats.mode(disc_data)
    # print(f"Mode >>>>>: {mode}")
    thr = factor * mode[0]

    labels = measure.label(valid & (data > thr), connectivity=CONNECTIVITY)
    # Vectorised area filter: one pass instead of a full-image loop per region
    areas = np.bincount(labels.ravel())
    keep = areas >= min_area
    keep[0] = False
    labels = measure.label(keep[labels], connectivity=CONNECTIVITY)
    return labels, thr, mode[0]


def rotate_pixels_to_ref(smap, ref_map, x_pix, y_pix):
    """Rotate pixel positions in `smap` to the reference map's pixel grid."""
    coords = smap.pixel_to_world(x_pix * u.pix, y_pix * u.pix)
    with propagate_with_solar_surface():
        coords_ref = coords.transform_to(ref_map.coordinate_frame)
    xr, yr = ref_map.wcs.world_to_pixel(coords_ref)
    return coords_ref, np.asarray(xr), np.asarray(yr)


def plot_frame(smap, labels, thr, filename, ref_map,hifer_map):
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection=smap)
    if ref_map=='AIA':
        smap.plot(axes=ax, vmin=0, vmax=2 * thr * smap.exposure_time.to_value(u.s))
    if ref_map=='HMI_MAG':
        smap.plot(axes=ax)#, vmin=2000, vmax=2000)
    
    ax.contour(abs(hifer_map.data), levels=[0.5],colors="r",linewidths=0.8,transform=ax.get_transform(smap.wcs))#,alpha=0.8)
    ax.contour(labels > 0, levels=[0.5], colors="cyan", linewidths=0.6, alpha=0.8)
    # ax.contour(hmi_maps.data, levels=[0.5],colors="k",linewidths=1,transform=ax.get_transform(smap.wcs))

    ax.set_xlim(*PLOT_XLIM)
    ax.set_ylim(*PLOT_YLIM)
    fig.tight_layout()
    # fig.savefig(f"/media/adithya/Adi_disk4/High_res_flare/C1_Jun04_24/results/aia_1600/contours/{filename}_contours.png", dpi=150)
    fig.savefig(os.path.join(CONTOUR_DIR, f"{filename}_contours.png"), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    os.makedirs(CONTOUR_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.fits")))
    hifer_fls=sorted(glob.glob(os.path.join(HIFER_DIR, "*hifer*.fits")))
    # hmi_mask_fls=sorted(glob.glob(os.path.join(HMI_Masks, "*umbra_mask*.fits")))
    hmi_mag_fls=sorted(glob.glob(os.path.join(HMI_MAG_DIR, "*magnetogram.fits")))
    print(f"Number of AIA 1600 files: {len(files)}")
    print(f"Number of HIFER files: {len(hifer_fls)}")
    if not files:
        return

    if not hifer_fls:
        return

    ref_map = Map(files[0])
    heat_map = np.zeros(ref_map.data.shape, dtype=np.int32)
    hifer_cea_sq=Map(hifer_fls,sequence=True)
    hifer_time_array = np.array([m.date for m in hifer_cea_sq])
    hmi_mag_sq=Map(hmi_mag_fls,sequence=True)
    hmi_time_array = np.array([m.date for m in hmi_mag_sq])
    # hmi_mask_sq=Map(hmi_mask_fls,sequence=True)
    # hmi_time_array = np.array([m.date for m in hmi_mask_sq])
 
    ny, nx = heat_map.shape

    records = []
    n_used = 0
    frame_times = []  # ISO times of frames actually used; index = frame id
    cube_parts = {k: [] for k in
                  ("frame", "y_nat", "x_nat", "y_ref", "x_ref", "label", "dn_s")}
    
    for i, f in enumerate(files):
        if i < 150:
            continue
        smap__ = Map(f)
        smap_ = update_pointing(smap__)
        smap = register(smap_)    
        filename = os.path.basename(f)
        
        # Calculate time differences
        time_diff = np.array([abs((t - smap.date).to_value(u.s)) for t in hifer_time_array])
        hmi_time_diff = np.array([abs((t - smap.date).to_value(u.s)) for t in hmi_time_array])
        # hmi_time_diff = np.array([abs((t - smap.date).to_value(u.s)) for t in hmi_time_array])
        # Index of closest frame
        closest_idx = np.argmin(time_diff)
        closest_hmi_idx=np.argmin(hmi_time_diff)

        # Closest map
        hifer_cea_map = hifer_cea_sq[closest_idx]
        hifer_map = hifer_cea_map.reproject_to(smap.wcs)

        hmi_mag_map_  = hmi_mag_sq[closest_hmi_idx]
        hmi_mag_map=hmi_mag_map_.reproject_to(smap.wcs)

        # hmi_mask_map_  = hmi_mask_sq[closest_hmi_idx]
        # hmi_mask_map=hmi_mask_map_.reproject_to(smap.wcs)

        # print(closest_map.date,smap.date)
        # sys.exit()

        # Skip frames flagged as bad (eclipse, calibration, missing data, ...)
        if smap.meta.get("quality", 0) != 0:
            print(f"[{i + 1}/{len(files)}] skip {filename}: QUALITY={smap.meta['quality']}")
            continue

        data = normalise_exposure(smap)
        on_disk = disk_mask(smap)
        labels, thr, mode = detect_events(data, on_disk)
        n_used += 1

        # ---- event catalogue (centroids rotated to reference time) --------
        props = measure.regionprops(labels, intensity_image=data)
        if props:
            cy = np.array([p.centroid[0] for p in props])
            cx = np.array([p.centroid[1] for p in props])
            c_ref, _, _ = rotate_pixels_to_ref(smap, ref_map, cx, cy)
            for p, c in zip(props, c_ref):
                records.append({
                    "time": smap.date.isot,
                    "frame": len(frame_times),  # same frame id as the mask cube
                    "label": p.label,
                    "area_pix": p.area,
                    "area_arcsec2": p.area * (smap.scale.axis1 * smap.scale.axis2 * u.pix**2).to_value(u.arcsec**2),
                    "x_pix_native": p.centroid[1],
                    "y_pix_native": p.centroid[0],
                    "hpc_x_ref_arcsec": c.Tx.to_value(u.arcsec),
                    "hpc_y_ref_arcsec": c.Ty.to_value(u.arcsec),
                    "mean_dn_s": p.intensity_mean,
                    "max_dn_s": p.intensity_max,
                    "total_dn_s": p.intensity_mean * p.area,
                    "threshold_dn_s": thr,
                    "disc_median_dn_s": mode,
                })

        frame_times.append(smap.date.isot)
        fid = len(frame_times) - 1

        # ---- heat map + sparse mask cube: rotate only the event pixels ----
        yy, xx = np.nonzero(labels)
        if yy.size:
            _, xr, yr = rotate_pixels_to_ref(smap, ref_map, xx, yy)
            ok = np.isfinite(xr) & np.isfinite(yr)  # NaN if rotated behind limb
            xi = np.full(xx.shape, -1, dtype=np.int64)
            yi = np.full(yy.shape, -1, dtype=np.int64)
            xi[ok] = np.rint(xr[ok])
            yi[ok] = np.rint(yr[ok])
            inside = ok & (xi >= 0) & (xi < nx) & (yi >= 0) & (yi < ny)
            xi[~inside] = -1
            yi[~inside] = -1

            flat = np.unique(yi[inside] * nx + xi[inside])  # count each pixel once per frame
            heat_map.ravel()[flat] += 1

            cube_parts["frame"].append(np.full(yy.size, fid, dtype=np.int32))
            cube_parts["y_nat"].append(yy.astype(np.int16))
            cube_parts["x_nat"].append(xx.astype(np.int16))
            cube_parts["y_ref"].append(yi.astype(np.int16))   # -1 = not visible at ref time
            cube_parts["x_ref"].append(xi.astype(np.int16))
            cube_parts["label"].append(labels[yy, xx].astype(np.int32))
            cube_parts["dn_s"].append(data[yy, xx].astype(np.float32))

        if MAKE_FRAME_PLOTS:# and i % PLOT_EVERY == 0:
            plot_frame(smap, labels, thr, filename,'AIA',hifer_map) #
            fname2='Mag_'+filename
            plot_frame(hmi_mag_map, labels, thr, fname2,'HMI_MAG',hifer_map)


        print(f"[{i + 1}/{len(files)}] {filename} | mode(QS)={mode:.2f} DN/s | "
              f"thr={thr:.2f} DN/s | events={labels.max()}")

    # ---- outputs ---------------------------------------------------------
    cat = pd.DataFrame(records)
    cat.to_csv(os.path.join(OUT_DIR, "event_catalogue.csv"), index=False)
    print(f"Saved {len(cat)} detections from {n_used} frames")

    # Sparse event-mask cube: one row per event pixel per frame
    empty = {"frame": np.int32, "y_nat": np.int16, "x_nat": np.int16,
             "y_ref": np.int16, "x_ref": np.int16, "label": np.int32,
             "dn_s": np.float32}
    cube = {k: (np.concatenate(v) if v else np.empty(0, dtype=empty[k]))
            for k, v in cube_parts.items()}
    np.savez_compressed(
        os.path.join(OUT_DIR, "event_mask_cube.npz"),
        times=np.array(frame_times),
        shape=np.array(heat_map.shape),
        ref_time=np.array(ref_map.date.isot),
        **cube,
    )
    print(f"Saved sparse mask cube: {cube['frame'].size} event pixels")

    meta = ref_map.meta.copy()
    meta["bunit"] = "count"
    meta["nframes"] = n_used
    hmap = Map(heat_map.astype(np.float32), meta)
    hmap.save(os.path.join(OUT_DIR, "heat_map.fits"), overwrite=True)

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection=hmap)
    im = hmap.plot(axes=ax, cmap="rainbow", vmin=0, vmax=max(n_used, 1))
    fig.colorbar(im, ax=ax, label="Frames with detection")
    ax.set_title(f"AIA 1600 bright-event occurrence | {n_used} frames")
    fig.savefig(os.path.join(OUT_DIR, "heat_map.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
