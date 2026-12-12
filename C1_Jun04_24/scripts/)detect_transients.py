"""
@Author      : Adithya H N
@Created On  : 2026-10-10
@Last Updated: 2026-10-10
@Project     : AIA 1600 Transient event detection
@Version     : 1.0

@Description
-----------
This module contains the functions for the detection of transient events in the AIA 1600, 
not just focusion on the ROI, here we are trying to detect the transient events in the full disk of the sun. 
The main function of this module is to detect the transient events and study the clustering in the pre-flare phase and quiet phase.

"""
import os
import numpy as np
import matplotlib.pyplot as plt
import glob
import seaborn as sns
import pandas as pd
import scipy.stats as stats
import matplotlib
matplotlib.use('Agg')
from skimage import measure
from skimage.morphology import remove_small_objects
from astropy.io import fits
from astropy.time import Time
from astropy import units as u
from sunpy.time import parse_time
from sunpy.map import Map
from astropy.coordinates import SkyCoord
from astropy.time import Time
from sunpy.physics.differential_rotation import solar_rotate_coordinate
from astropy.visualization import ImageNormalize, SqrtStretch
from sunpy.coordinates import Helioprojective, SphericalScreen, propagate_with_solar_surface


#####Paths and params
project_path = '/media/adithya/Adi_disk4/High_res_flare'
case_study = 'C1_Jun04_24'



##Load the data
aia_1600_path = os.path.join(project_path,case_study ,'data', 'aia', '1600')
aia_1600_files = glob.glob(os.path.join(aia_1600_path, '*.fits'))

print(f"Number of AIA 1600 files: {len(aia_1600_files)}")
heat_map = np.zeros((4096,4096))

for i in range(6): #len(aia_1600_files)
    aia_map_ = Map(aia_1600_files[i])
    if i!=0:
      with propagate_with_solar_surface():
        aia_map=aia_map_.reproject_to(ref_c_map.wcs,algorithm="interpolation",parallel=True,dask_method='memmap')
    else:
      ref_c_map=aia_map_
      aia_map=aia_map_
    
    filename = os.path.basename(aia_1600_files[i])
    dob = aia_map.date
    # print(f"scal: {aia_map.scale[0]}")
    radius = aia_map.rsun_obs.value*0.6*0.9  # 0.6 plate scale x 90% of the solar radius in pixels
    mesh_x, mesh_y = np.meshgrid(np.arange(aia_map.data.shape[1]), np.arange(aia_map.data.shape[0]))
    center_x, center_y = aia_map.reference_pixel.x.value, aia_map.reference_pixel.y.value
    distance_from_center = np.sqrt((mesh_x - center_x) ** 2 + (mesh_y - center_y) ** 2)
    mask = distance_from_center > radius
    disc = distance_from_center <= radius
    image= np.copy(aia_map.data)
    image[mask] = 0
    # calculate the median of the disc intensity and use it as a threshold to mask the rest of the image
    median = np.nanmedian(image[disc])
    disc_data=((image[disc]).flatten()).astype(int)
    mode=stats.mode(disc_data)
    print(f"Mode: {mode}")

    # bin_width = 1

    # # Define bin edges from the minimum value to slightly past the maximum value
    # bins = np.arange(min(disc_data), max(disc_data) + bin_width, bin_width)
    # hist, bin_edges = np.histogram(disc_data, bins=bins)
    # peak_bin_index = np.argmax(hist)
    # peak_count = hist[peak_bin_index] 
    # print(f"Peak count: {peak_count} at bin: {bin_edges[peak_bin_index]}")

    # plt.figure(figsize=(10, 6))
    # plt.bar(bin_edges[:-1], hist, width=bin_width, color='blue', alpha=0.7, edgecolor='black')
    # plt.title(f"Histogram of AIA 1600 Disc Intensity Values | {dob}")
    # plt.xlabel("Intensity Value")
    # plt.ylabel("Frequency")
    # plt.xlim(min(disc_data), 300)
    # plt.grid(axis='y', alpha=0.75)
    # plt.savefig( f"{filename}_histogram.png",dpi=200)
    # plt.close()

    threshold = mode[0] * 3.5 #median*4 #
    image[image < threshold] = 0

    # plt.imshow(image, cmap='sdoaia1600', origin='lower')
    # plt.show()
    
    # plt.imshow(image,vmax=threshold, cmap='sdoaia1600', origin='lower')
    # plt.title(f"{dob} with threshold applied")
    # plt.savefig(os.path.join(project_path,case_study ,'results','aia_1600', f"{filename}.png"),dpi=200)
    # plt.close()
    # print('pixels above threshold:', np.sum(image > 0))
    events_cont=measure.find_contours(image,level=threshold)
    evt_label= remove_small_objects(measure.label(image>threshold), min_size=9)
    evt_props=measure.regionprops(evt_label,intensity_image=aia_map.data)#Getting properties of umbras 
    filtered_mask = np.zeros_like(evt_label, dtype=bool)

    # fig,ax=plt.subplots()
    # ax.imshow(aia_map.data,cmap='sdoaia1600', origin='lower')
    # for contour in events_cont:
    #     ax.plot(contour[:, 1], contour[:, 0],'tab:orange' , linewidth=0.3)
    # plt.title(f"{dob} with contours of bright regions")
    # plt.savefig(os.path.join(project_path,case_study ,'results','aia_1600','contours_2', f"{filename}_contours.png"),dpi=200)
    # plt.close()
    count_evts=0
    for prop in evt_props:
        if prop.area >= 10:
            filtered_mask[evt_label == prop.label] = True
            count_evts+=1
            # print(f"Region {prop.label}: Area = {prop.area}, Centroid = {prop.centroid}, Mean Intensity = {prop.mean_intensity}")
            # print(f"Region {prop.label}: Area = {prop.area}, Centroid = {prop.centroid}, Mean Intensity = {prop.mean_intensity}")
            # print(f"Region {prop.label}: Area = {prop.area}, Centroid = {prop.centroid}, Mean Intensity = {prop.mean_intensity}")

    # fig, ax = plt.subplots()
    # ax.imshow(aia_map.data, cmap='sdoaia1600', origin='lower',vmax=threshold*2, vmin=0)
    # ax.contour(filtered_mask, levels=[0.5], colors='cyan', linewidths=1,alpha=0.7)
    # plt.xlim(1000,3000)
    # plt.ylim(1000,3000)
    # plt.tight_layout()
    # plt.savefig(os.path.join(project_path,case_study ,'results','aia_1600','contours', f"{filename}_contours.png"),dpi=200)
    # plt.close()

    fig=plt.figure()
    ax=fig.add_subplot(111,projection=ref_c_map)
    aia_map.plot(axes=ax)
    ax.contour(filtered_mask, levels=[0.5], colors='cyan', linewidths=1,alpha=0.7)
    plt.xlim(1000,3000)
    plt.ylim(1000,3000)
    plt.tight_layout()
    plt.savefig(os.path.join(project_path,case_study ,'results','aia_1600','contours', f"{filename}_contours.png"),dpi=200)
    plt.close()



    print(f"Mode of the disc intensity: {mode[0]} | Threshold: {threshold} | Number of evts detected: {count_evts}")
    print(f"[{i}/{len(aia_1600_files)}]  Processing AIA 1600 file: {filename}")
    event_mask=np.where(filtered_mask,1,0)
    heat_map+=event_mask
plt.imshow(heat_map, cmap='rainbow', origin='lower')
plt.colorbar()
plt.savefig('heat_map.png',dpi=200)
plt.close()
heat_map=Map(heat_map,ref_c_map.meta)
heat_map.save(os.path.join(project_path,case_study ,'results','aia_1600','heat_map.fits'),overwrite=True)
fig=plt.figure()
ax=fig.add_subplot(111,projection=ref_c_map)
heat_map.plot(axes=ax,cmap='rainbow',vmin=0,vmax=len(aia_1600_files))
plt.title(f"Heat map of bright regions detected in AIA 1600 images | Total frames: {len(aia_1600_files)}")
plt.savefig(os.path.join(project_path,case_study ,'results','aia_1600','heat_map__.png'),dpi=200)
plt.close()

    # y_pix, x_pix =np.nonzero(filtered_mask)
    # coords = aia_map.pixel_to_world(x_pix * u.pixel, y_pix * u.pixel)
    
    # if i!=0:
    #   with propagate_with_solar_surface():
    #     drot_map=aia_map.reproject_to(ref_c_map.wcs)
    #     fig=plt.figure()
    #     ax=fig.add_subplot(111,projection=ref_c_map)
    #     drot_map.plot(axes=ax)
    #     rotated_coord = solar_rotate_coordinate(coords, time=aia_map.date)
    #     ax.set_title(f'{aia_map.date}')
    # else:
    #   ref_c_map=aia_map
    # plt.savefig(os.path.join(project_path,case_study ,'results','aia_1600','contours', f"{filename}_contours_rotated.png"),dpi=200)
    # plt.close()

    # Make a list of the bright regions and their coordinates and draw contours on the image

    # Save the image with the bright regions highlighted on it

    # Save the list of bright regions and their coordinates to a file
#