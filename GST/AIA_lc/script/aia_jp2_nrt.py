
"""
@Author      : Adithya H N
@Created On  : 2026-04-29
@Last Updated: 2026-04-29
@Project     : Hi_res_pre_flare_study
@Version     : 1.0

@Description
-----------
Brief description: To make light curev of NRT images, in a fastest and high cadence way.
Downloading jp2 images and making sunpy fit, 

Current status:
It can make maps, fits and save, and derote to coalign.

Next plan:
Mark the region of interest in the first frame, make a cutout of region ethoir track the rectangle or derotate later.
Make a live light curve along with GOES.


"""

import sunpy.map
from sunpy.io._file_tools import read_file   # FIXED import
from astropy.time import Time
import astropy.units as u
from sunpy.coordinates import get_earth
import  matplotlib.pyplot as plt
import glob
import os
from sunpy.map import MapSequence
from sunpy.net import Fido, attrs as a
from sunpy.coordinates import frames
import matplotlib.animation as animation
from astropy.coordinates import SkyCoord
import astropy.units as u
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from sunpy.coordinates import Helioprojective, SphericalScreen, propagate_with_solar_surface
from matplotlib.widgets import RectangleSelector
fl_list=sorted(glob.glob('/Analysis/Research_Projects/Flare_studies/Hi_res_flares/GST/AIA_lc/script/aia_1600_jp2/*.jp2'))
print('Number of images found: ',len(fl_list))


#---------------------

def select_roi_with_mouse(sunpy_map, cmap=None, norm=None):
    """
    DESCRIPTION: To select RoI template.
    INPUT: Sunpy map.
    RETURNS: Sunpy submap. 
    """
    fig = plt.figure()
    ax = fig.add_subplot(111, projection=sunpy_map)
    ax.set_title("Select ROI (click and drag) then close the window")
    sunpy_map.plot(axes=ax)
    coords = []
    def onselect(eclick, erelease):
        coords.append((eclick.xdata, eclick.ydata, erelease.xdata, erelease.ydata))

    toggle_selector = RectangleSelector(ax, onselect, useblit=True,
                      button=[1], minspanx=5, minspany=5, spancoords='pixels',
                      interactive=True)
    plt.show()

    if not coords:
        raise RuntimeError("ROI selection cancelled or failed.")

    x1, y1, x2, y2 = coords[0]
    
    bottom_left = (min(x1, x2), min(y1, y2)) * u.pix
    top_right = (max(x1, x2), max(y1, y2)) * u.pix

    submap = sunpy_map.submap(bottom_left=bottom_left, top_right=top_right)
    return submap,bottom_left,top_right





maps=[]
i=0
bottom_left=0
top_right=0
for f in fl_list:
    # Load JP2
    data, _ = read_file(f)[0]
    fname=os.path.basename(f)[:-4]+'.fits'
    # print(data.shape)
    # Observation time (extract from filename ideally)
    dt_str=os.path.basename(f)[:24]
    
    date_obs = f"{dt_str[0:4]}-{dt_str[5:7]}-{dt_str[8:10]}T{dt_str[12:14]}:{dt_str[15:17]}:{dt_str[18:20]}" #"2025-11-10T08:02:20"
    print(date_obs)
    # Get observer info (Earth for AIA)
    observer = get_earth(Time(date_obs))

    meta = {
        "telescop": "SDO",
        "instrume": "AIA",
        "detector": "AIA",
        "wavelnth": 1600,
        "waveunit": "Angstrom",

        "date-obs": date_obs,

        # Reference pixel (center)
        "crpix1": data.shape[1] / 2,
        "crpix2": data.shape[0] / 2,
        "crval1": 0.0,
        "crval2": 0.0,

        # Plate scale
        "cdelt1": 0.6,
        "cdelt2": 0.6,
        "cunit1": "arcsec",
        "cunit2": "arcsec",
        "ctype1": "HPLN-TAN",
        "ctype2": "HPLT-TAN",

        "rsun_ref": 695700000.0,
        "rsun_obs": observer.radius.to_value(u.m),
        "dsun_obs": observer.radius.to_value(u.m),
        # "dsun_obs": observer.distance.to_value(u.m),
        "hgln_obs": observer.lon.to_value(u.deg),
        "hglt_obs": observer.lat.to_value(u.deg),
        "F_NAME":fname,
    }

    m = sunpy.map.Map(data, meta)
    
    # if i==0:
    #     m,bottom_left,top_right=select_roi_with_mouse(m)
    # else:
    #     m=m.submap(bottom_left=bottom_left, top_right=top_right)
    maps.append(m)
    i+=1
    # m.save(fname)
    # m.plot();plt.show()

rois = []   # store SkyCoord corners

fig = plt.figure()
ax = fig.add_subplot(projection=maps[0])
maps[0].plot(axes=ax, annotate=True)

def onselect(eclick, erelease):
    x1, y1 = eclick.xdata, eclick.ydata
    x2, y2 = erelease.xdata, erelease.ydata

    # bl = SkyCoord(x1*u.arcsec, y1*u.arcsec, frame=maps[0].coordinate_frame)
    # tr = SkyCoord(x2*u.arcsec, y2*u.arcsec, frame=maps[0].coordinate_frame)
    bl = (min(x1, x2), min(y1, y2)) * u.pix
    tr = (max(x1, x2), max(y1, y2)) * u.pix

    rois.append((bl, tr))

    # draw rectangle
    ax.plot([x1,x2,x2,x1,x1], [y1,y1,y2,y2,y1], color='red')
    plt.draw()

toggle_selector = RectangleSelector(
    ax, onselect,
    useblit=True,
    button=[1],   # left click
    interactive=True
)

plt.title("Draw multiple ROIs, close window when done")
plt.show()
print(f"Total ROIs selected: {len(rois)}")
from sunpy.coordinates import propagate_with_solar_surface
import numpy as np

n_maps = len(maps)
n_rois = len(rois)

lightcurves = np.zeros((n_rois, n_maps))
times = [m.date.datetime for m in maps]

import os

os.makedirs("roi_outputs", exist_ok=True)

with propagate_with_solar_surface():
    maps=sunpy.map.Map([m.reproject_to(maps[0].wcs) for m in maps], sequence=True)
    for i, m in enumerate(maps):
        for r, (bl, tr) in enumerate(rois):

            sub = m.submap(bottom_left=bl, top_right=tr)

            # Light curve (mean intensity)
            lightcurves[r, i] = np.nanmean(sub.data)

            # Save image
            fig = plt.figure()
            ax = fig.add_subplot(projection=sub)
            sub.plot(axes=ax, annotate=False)
            plt.title(f"ROI {r} | {m.date.isot}")
            plt.axis('off')

            fname = f"roi_outputs/roi{r}_frame{i}.jpg"
            plt.savefig(fname, bbox_inches='tight', pad_inches=0)
            plt.close()

plt.figure(figsize=(8,5))

for r in range(n_rois):
    plt.plot(times, lightcurves[r], label=f'ROI {r}')

plt.xlabel("Time")
plt.ylabel("Mean Intensity")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

import pandas as pd

df = pd.DataFrame(lightcurves.T, columns=[f'ROI_{i}' for i in range(n_rois)])
df['time'] = times

df.to_csv("roi_lightcurves.csv", index=False)


# seq = MapSequence(maps)
# # aligned_maps=seq
# print(len(maps))
# # seq.peek();plt.show()
# # with propagate_with_solar_surface():
# #     aligned_maps = [m.rotate() for m in maps] #faster, not accurate

# # with propagate_with_solar_surface():
# #     aligned_maps = sunpy.map.Map([m.reproject_to(seq[0].wcs) for m in maps], sequence=True)

# for i, amap in enumerate(aligned_maps):
#     fig = plt.figure()
#     ax = fig.add_subplot(projection=amap)
#     amap.plot(axes=ax, annotate=False,vmin=10,vmax=300)
#     plt.title(f'Time: {amap.date}')
#     plt.axis('off')
#     jpeg_filename = f'aligned_image_{i}.jpg'
#     plt.savefig(jpeg_filename, format='jpeg', bbox_inches='tight', pad_inches=0)
#     plt.close()