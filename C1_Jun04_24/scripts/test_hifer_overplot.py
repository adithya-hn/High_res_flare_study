import sunpy.map
import matplotlib.pyplot as plt
import numpy as np

# Read SHARP CEA region map
region_map = sunpy.map.Map("/media/adi/Adi_hdd5/High_res_flare_study/C1_Jun04_24/results/pydelta_tracker/contours/hmi.ic_45s.20240604_070045_TAI.2._neg_umbra_mask.fits")
target_map = sunpy.map.Map("/media/adi/Adi_hdd5/High_res_flare_study/C1_Jun04_24/data/hmi/sharp_45/hmi.ic_45s.20240604_070045_TAI.2.continuum.fits")#"/media/adi/Adi_hdd5/High_res_flare_study/C1_Jun04_24/data/aia/1600/aia.lev1_uv_24s.2024-06-04T065952Z.1600.image_lev1.fits")
# aia_map
# Reproject region map to target map WCS
region_reprojected = region_map.reproject_to(
    target_map.wcs)

# Plot target map
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(projection=target_map)

target_map.plot(axes=ax, cmap="gray")

# Draw region boundary
ax.contour(
    region_reprojected.data,
    levels=[0.5],
    colors="red",
    linewidths=1.5,
    transform=ax.get_transform(target_map.wcs)
)

plt.show()