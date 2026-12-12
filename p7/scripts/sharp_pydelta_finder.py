"""
@Author      : Adithya H N
@Created On  : 2026-06-10
@Last Updated: 2026-06-10
@Project     : High_res_flare_trigger
@Version     : 2.0

@Description
-----------
Delta spot finder, Dr. Sreejith's IDL delta finder inspired/python translated script fro finding delta spots in any images, provided
with continum and magnetic field images.
umb_centroid
### Requirements:
1. pore condition should be added: Done
2. Trec or name matching should be looked: Done 
3. Delta second condition to be added: Done (17-Aug-2026)
4. need to make a log file for each file summarising the analysis
4. Penumbral region number should be marked on the image if possible for umbra too: Done for umbra (22-Aug-2026)
5. Another cropped frame of the delta spot should be saved for each delta spot found with the umbra and penumbra contours marked on it. : done (18-7-26)
6. Need to track path of the commnon delta spots
    - Need to derotate the images and derotate the coordinates of the umbras and penumbras to track them in time series. 
    - Need to track the path of the delta spots in time series and plot on the first image
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sunpy.map import Map
from astropy.io import fits
import datetime as dt
import astropy.units as u
from astropy.coordinates import SkyCoord
from scipy import stats
from skimage import measure
import pandas as pd
import glob
import os
from sunpy.coordinates import frames
import drms
from skimage.color import label2rgb
import itertools
from skimage.morphology import remove_small_objects
import matplotlib.patches as patches
from sunpy.coordinates import RotatedSunFrame
from sunpy.coordinates import Helioprojective, SphericalScreen, propagate_with_solar_surface
from sunpy.physics.differential_rotation import differential_rotate
from sunpy.physics.differential_rotation import solar_rotate_coordinate


Folder_path='/media/adithya/Adi_disk4/High_res_flare/F2_Jun17_24/data/hmi/sharp_45/'
results_path='/media/adithya/Adi_disk4/High_res_flare/F2_Jun17_24/results/hmi/sharp_45'

os.makedirs(results_path+'/SHARP/continuum',exist_ok=True)
os.makedirs(results_path+'/SHARP/magnetogram',exist_ok=True)
sharp_num='11297'
cfname=sorted(glob.glob(Folder_path+'*.continuum.fits'))
mfname=sorted(glob.glob(Folder_path+'*.magnetogram.fits'))
print('Continuum files:', len(cfname))
print('Magnetogram files:', len(mfname))
# roi_coords=[-418,203,100,100] #heliographic roi cen tx, ty and width and height of the roi to be expolored in arc-sec
c_map_sq=Map(cfname,sequence=True)
m_map_sq=Map(mfname,sequence=True)
bottom_left = SkyCoord(-80 * u.arcsec, -480 * u.arcsec, frame=c_map_sq[0].coordinate_frame)
top_right = SkyCoord(140 * u.arcsec, -365 * u.arcsec, frame=c_map_sq[0].coordinate_frame)

ref_c_map=c_map_sq[0].submap(bottom_left,top_right=top_right)
# ref_c_map.peek()
#-----Params-----------
distdeg  = 2.0      # max separation between opposite-polarity umbrae to call it delta (degrees)
minusize = 10       # minimum umbra size in pixels
expdndelta = 30     # max number of delta spots expected
uilevel  = [0, 0.6] # continuum intensity range for umbra
umlevel  = [500, 7000] # |B| range for umbra (Gauss)
pilevel  = [0.6, 0.9]  # continuum intensity range for penumbra
pmlevel  = [50, 7000]  # |B| range for penumbra
pfr      = 0.5      # penumbra fraction threshold (observed/expected)
pshare   = 5        # minimum shared penumbra pixels for delta condition
pesz     = 10       # smoothing kernel size for expected penumbra estimation


colors_set = [
    "red", "blue", "green", "yellow", "white","khaki","gold", 
    "purple", "pink", "brown", "lime", "black"]
tot_colors = len(colors_set)
c_pool=itertools.cycle(colors_set)  # Create an infinite cycle of colors
centroid_track=[]
for i in range(len(cfname)):
    print('Processing file: [ {}/{} ]  '.format(i+1, len(cfname)),os.path.basename(cfname[i]))
    try:
        c_patch=c_map_sq[i]
        c_trec=c_patch.meta['T_REC']
        m_patch_str='hmi.m_45s.'+c_trec[0:4]+c_trec[5:7]+c_trec[8:10]+'_'+c_trec[11:13]+c_trec[14:16]+c_trec[17:19]+'_TAI.2.magnetogram.fits'
        # print('Magnetogram file:', m_patch_str)
        m_patch=Map(Folder_path+m_patch_str) #m_map_sq[i]
    except:
        print(f"Index error for file: {cfname[i]}")
        continue
    

    qs_val=stats.mode((c_patch.data.astype(int)).flatten())[0] #mode basically histgram peak with out binning
    c_patch_norm=c_patch.data/qs_val
    pum_mask=np.where((c_patch.data>pilevel[0]) & (c_patch_norm<pilevel[1])& (abs(m_patch.data)>pmlevel[0])& (abs(m_patch.data)<pmlevel[1]),1,0)#penumbra mask
    umb_mask=np.where((c_patch_norm>uilevel[0]) & (c_patch_norm<uilevel[1])& (abs(m_patch.data)>umlevel[0])& (abs(m_patch.data)<umlevel[1]),1,0)#umbra mask
    pm_ump_mask=np.where((pum_mask>0.5)& (c_patch_norm>uilevel[0]) & (c_patch_norm<uilevel[1])&(m_patch.data>umlevel[0])& (m_patch.data<umlevel[1]),1,0)#positive umbra mask
    pm_umn_mask=np.where((pum_mask>0.5)& (c_patch_norm>uilevel[0]) & (c_patch_norm<uilevel[1])&(m_patch.data<-umlevel[0])& (m_patch.data>-umlevel[1]),1,0)
    umb_pos_mask=np.where((umb_mask>0.3)&(m_patch.data>1),1,0)
    umb_neg_mask=np.where((umb_mask>0.3)&(m_patch.data<1),1,0)
    

    # umb_label_img=measure.label(umb_mask)
    pum_label_img=measure.label(pum_mask)
    umb_pos_label=measure.label(umb_pos_mask)
    umb_neg_label=measure.label(umb_neg_mask)

    n_pos = umb_pos_label.max()  # number of positive regions

    # offset negative labels so they don't collide with positive ones
    labeled_neg_offset = np.where(umb_neg_label > 0, umb_neg_label + n_pos, 0)

    # combine — safe because pos and neg masks don't overlap by construction
    umb_label_img_raw = umb_pos_label + labeled_neg_offset #combined umbra label image
    umb_label_img = remove_small_objects(umb_label_img_raw, min_size=minusize)

    umb_pos_contours=measure.find_contours(umb_pos_mask,0.8)
    umb_neg_contours=measure.find_contours(umb_neg_mask,0.8)
    pm_contours = measure.find_contours(pum_mask, 0.8)
    um_contours = measure.find_contours(umb_mask, 0.8)

    def region_contains(region_outer, region_inner):
        outer_pixels = set(map(tuple, region_outer.coords))
        inner_pixels = set(map(tuple, region_inner.coords))

        return inner_pixels.issubset(outer_pixels)

    umb_reg_props=measure.regionprops(umb_label_img,intensity_image=m_patch.data)#Getting properties of umbras 
    pum_reg_props=measure.regionprops(pum_label_img,intensity_image=m_patch.data)#Getting properties of penumbras 

    print('Number penumbras detected: ', np.max(pum_label_img))
    print('Number umbras detected: ', np.max(umb_label_img))
    sel_um=[]
    umb_id=[]
    pmb_id=[]
    umb_centroid=[]
    pmb_centroid=[]
    umb_hstony_coords=[]
    pmb_hstony_coords=[]
    um_label=[]
    ump=[] #positive umbra
    umn=[] #negative umbra
    umb_pol=[]
    pmb_pol=[] #penumbral polarity
    umb_area=[] #area of umbra
    pmb_area=[]
    corner_box_x=[]
    corner_box_y=[]
    delta_companions=[]#number of delta companions for each umbra
    condition_1=[]
    condition_2=[] #opposit polarity angular sepration of 2 deg with in same penumbra
    condition_3=[] #opposite polarity angular separation of less than 2deg with out sharing same penumbra
    delta_count=0
    umb_drot_centroid=[]
    #checking each umbra region for its area and polarity and if it is inside any penumbra and making catalogue (csv) of umbras and penumbras
    center_coord = c_patch.center
    p1=center_coord.transform_to('heliographic_stonyhurst')
    p2=SkyCoord(p1.lon + 2 * u.deg, p1.lat,frame=frames.HeliographicStonyhurst,obstime=c_patch.date,observer=c_patch.observer_coordinate)
    # Transform to the map's coordinate frame
    pix1 = p1.transform_to(c_patch.coordinate_frame)
    pix2 = p2.transform_to(c_patch.coordinate_frame)

    # World → pixel
    x1, y1 = c_patch.world_to_pixel(pix1)
    x2, y2 = c_patch.world_to_pixel(pix2)

    # Pixel distance
    pixel_length = ((x2 - x1)**2 + (y2 - y1)**2)**0.5

    overlay = label2rgb(umb_label_img, image=c_patch_norm, bg_label=0, alpha=0.4)

    print('2deg FOV in pix: ',pixel_length)
    fig,ax=plt.subplots()
    ax.imshow(c_patch_norm,origin='lower',cmap='gray')
    ax.imshow(overlay, origin='lower',alpha=0.5)
    for reg in umb_reg_props:
        reg_area=reg.area
        if reg_area>=10:
            y, x = reg.centroid
            ax.text(x, y, str(reg.label), color='white', fontsize=3, ha='center')
            umb_area.append(reg_area)
            sel_um.append(reg)
            umb_centroid.append(reg.centroid_weighted)
            um_x_pix, um_y_pix = reg.centroid_weighted[1]*u.pixel, reg.centroid_weighted[0]*u.pixel #col, row
            umb_hproj_coords=c_patch.pixel_to_world(um_x_pix, um_y_pix)
            umb_stony_coords=umb_hproj_coords.transform_to('heliographic_stonyhurst')
            umb_hstony_coords.append((umb_stony_coords.lon.to('deg').value, umb_stony_coords.lat.to('deg').value))
            umb_drot_centroid.append(umb_hproj_coords)
            # x_ref,y_r
            # print(umb_hstony_coords[-1])
            # print('Centroid: ',umb_centroid[-1])
            # polarity check
            if reg.intensity_mean>0:
                ump.append(reg)
                umb_pol.append(1)

            else:
                umn.append(reg)
                umb_pol.append(-1)
            #corners from umbra
            corner_box_x.append(um_x_pix)
            corner_box_y.append(um_y_pix)

            #check if the umbra is inside any penumbra  
            penumbra_found=0    
            for pum in pum_reg_props:
                if region_contains(pum, reg):
                    penumbra_found=1
                    if pum.intensity_mean>0:
                        pmb_pol.append(1)
                    else:
                        pmb_pol.append(-1)
                    # print('Umbral region {} is inside penumbral region {}'.format(reg.label, pum.label))
                    pmb_id.append(f'P{pum.label:03}')
                    umb_id.append(f'U{reg.label:03}')
                    pmb_centroid.append(pum.centroid_weighted)
                    pmb_area.append(pum.area)
                    pm_x_pix, pm_y_pix = pum.centroid_weighted[1]*u.pixel, pum.centroid_weighted[0]*u.pixel #col, row
                    pmb_hproj_coords=c_patch.pixel_to_world(pm_x_pix, pm_y_pix)
                    pmb_stony_coords=pmb_hproj_coords.transform_to('heliographic_stonyhurst')
                    pmb_hstony_coords.append((pmb_stony_coords.lon.to('deg').value, pmb_stony_coords.lat.to('deg').value))
                    umbra_in_penumbra=0#count of umbras in penumbra
                    if pmb_pol[-1]*umb_pol[-1]<0:
                        condition_1.append(True)
                        # now look for other umbra same polarity as penumbra in the same penumbra and search
                        ang_sep=[]
                        for um_ in umb_reg_props:
                          if um_.intensity_mean*pmb_pol[-1]>0: # same polarity as penumbra
                            # print('Umbra in penumbra')
                            if region_contains(pum,um_):
                              um_x_pix_, um_y_pix_ = um_.centroid_weighted[1]*u.pixel, um_.centroid_weighted[0]*u.pixel #col, row
                              #calculate stonyhurts coordiante of centrod of all opposite polarity umbras in the same penumbra and calculate the angular separation between them
                              umb_stony_coords_=c_patch.pixel_to_world(um_x_pix_, um_y_pix_).transform_to('heliographic_stonyhurst')
                              umb_hstony_coords_=(umb_stony_coords_.lon.to('deg').value, umb_stony_coords_.lat.to('deg').value)
                              ang_dist=np.sqrt((umb_hstony_coords[-1][0]-umb_hstony_coords_[0])**2+(umb_hstony_coords[-1][1]-umb_hstony_coords_[1])**2)
                              #print('angular separation: ',ang_dist)
                              ang_sep.append(ang_dist)
                              delta_count += 1
                              if ang_dist<=2:
                                col_idx = delta_count % tot_colors
                                #draw a line between the two umbras in the same penumbra with opposite polarity and mark a circle around them with radius of 2 deg in pixel length
                                d1=[um_x_pix.value,um_y_pix.value]
                                d2=[um_x_pix_.value,um_y_pix_.value]
                                ax.plot([d1[0],d2[0]],[d1[1],d2[1]],colors_set[col_idx],linewidth=0.5)
                                # ax.plot(um_x_pix.value,um_y_pix.value,'ro',markersize=2)
                                # ax.plot(um_x_pix_.value,um_y_pix_.value,'bo',markersize=2)
                                # ax.plot([um_x_pix.value,um_y_pix.value],[um_x_pix_.value,um_y_pix_.value])
                                circle = plt.Circle((int((um_x_pix.value+um_x_pix_.value)/2), int((um_y_pix.value+um_y_pix_.value)/2)), pixel_length.value/2, color=colors_set[col_idx], fill=False, linewidth=0.5)
                                ax.add_patch(circle)
                        ang_sep=np.array(ang_sep)
                        ang_sep.sort()
                        if len(ang_sep[ang_sep<=2])>0:
                            # print('Delta spot found: Umbra {} and Umbra {} in Penumbra {}'.format(umb_id[-1], um_.label, pmb_id[-1]))
                            delta_companions.append(len(ang_sep[ang_sep<=2]))
                            condition_2.append(True)
                        else:
                            condition_2.append(False)
                            delta_companions.append(0)
                    else:
                        condition_1.append(False)
                        condition_2.append(False)
                        delta_companions.append(0)
            if penumbra_found==0: #no penumbra, pores
                # print('Umbral region {} is not inside any penumbral region'.format(reg.label))
                umb_id.append(f'U{reg.label:03}')
                umb_pol.append(1 if reg.intensity_mean>0 else -1)
                # umb_hstony_coords.append((c_patch.pixel_to_world(reg.centroid_weighted[1]*u.pixel, reg.centroid_weighted[0]*u.pixel).Lon.to(u.arcsec).value, c_patch.pixel_to_world(reg.centroid_weighted[1]*u.pixel, reg.centroid_weighted[0]*u.pixel).Lat.to(u.arcsec).value))
                umb_area.append(reg.area)
                pmb_pol.append(np.nan)
                pmb_id.append(np.nan)
                pmb_centroid.append((np.nan, np.nan))
                pmb_area.append(np.nan)
                x_pix, y_pix = reg.centroid_weighted[1]*u.pixel, reg.centroid_weighted[0]*u.pixel #col, row
                
                pmb_hstony_coords.append((np.nan, np.nan))
                condition_1.append(False)
                condition_2.append(False)
                delta_companions.append(0)
            #distance between all opposite polarity umbra (which may not share the same penumbra) and check if they are within 2 deg angular separation
            for um_ in umb_reg_props:
                if um_.intensity_mean*umb_pol[-1]<0: # opposite polarity
                    um_x_pix_, um_y_pix_ = um_.centroid_weighted[1]*u.pixel, um_.centroid_weighted[0]*u.pixel #col, row
                    umb_stony_coords_=c_patch.pixel_to_world(um_x_pix_, um_y_pix_).transform_to('heliographic_stonyhurst')
                    umb_hstony_coords_=(umb_stony_coords_.lon.to('deg').value, umb_stony_coords_.lat.to('deg').value)
                    ang_dist=np.sqrt((umb_hstony_coords[-1][0]-umb_hstony_coords_[0])**2+(umb_hstony_coords[-1][1]-umb_hstony_coords_[1])**2)
                    if ang_dist<=2:
                        # print('Opposite polarity umbras {} and {} are within 2 deg angular separation'.format(umb_id[-1], um_.label))
                        col_idx_ = um_.label % tot_colors
                        condition_3.append(True)    
                        u1=[um_x_pix.value,um_y_pix.value] #umbra 1
                        u2=[um_x_pix_.value,um_y_pix_.value]# umbra 2
                        mid_u_x=(u1[0]+u2[0])/2
                        mid_u_y=(u1[1]+u2[1])/2
                        ax.plot([u1[0],u2[0]],[u1[1],u2[1]],colors_set[col_idx_],linewidth=2,alpha=0.5)
                        ax.text(mid_u_x,mid_u_y,round(ang_dist,1),color='k',fontsize=3)

                        # rect = patches.Rectangle((d1[0],d1[1]), abs(d1[0]-d2[0]), abs(d1[1]-d2[1]), linewidth=0.5, edgecolor='r', facecolor='none')
                        # ax.add_patch(rect)
                   

                    # print('Umbara:',umb_id[-1],', Penumbra:', pmb_id[-1],', Area:', reg_area,', Polarity:', umb_pol[-1],umb_hstony_coords[-1])
    # print(len(umb_id), len(umb_pol), len(umb_hstony_coords), len(umb_area), len(pmb_id), len(pmb_pol), len(pmb_hstony_coords), len(pmb_area), len(umb_area), len(umb_centroid), len(pmb_area), len(pmb_centroid))
            centroid_track.append({"world_coord":umb_hproj_coords})
    np.savetxt(results_path+f'/SHARP/umbra_catalogue_{os.path.basename(cfname[i])[:36]}.csv', np.column_stack(
        [umb_id, umb_pol, umb_hstony_coords,umb_area,pmb_id,pmb_pol,pmb_hstony_coords,pmb_area,condition_1,condition_2,umb_area,umb_centroid,pmb_area,pmb_centroid, delta_companions]),
    header='Umbra_ID,Umbra_Polarity,Umbra_HSTONY_Coords_Tx,Umbra_HSTONY_Coords_Ty,Umbra_Area,Penumbra_ID,Penumbra_Polarity,Penumbra_HSTONY_Coords_Tx,Penumbra_HSTONY_Coords_Ty,Penumbra_Area,Condition_1,Condition_2,Umbra_Area,Umbra_Centroid_x,Umbra_Centroid_y,Penumbra_Area,Penumbra_Centroid_x,Penumbra_Centroid_y,Delta_Companions',comments='', delimiter=',', fmt='%s')
    # np.savetxt('umbra_catalogue.csv', np.c_[umb_id, umb_pol,umb_area,pmb_id,pmb_pol,pmb_area,umb_area,pmb_area,pmb_centroid], delimiter=',', fmt='%s')
    
    nonzero_umbralmask=np.argwhere(umb_mask>0.5)
    ymin, xmin = nonzero_umbralmask.min(axis=0) # Get bounding box
    ymax, xmax = nonzero_umbralmask.max(axis=0)
    # nonzero_pumbralmask=np.argwhere(pum_mask>0.5)
    # ymin, xmin = nonzero_pumbralmask.min(axis=0) # Get bounding box
    # ymax, xmax = nonzero_pumbralmask.max(axis=0)

    # print('----->',ll_corner[0].value,ll_corner[1].value)
    
    for contour in pm_contours:
        ax.plot(contour[:, 1], contour[:, 0],'tab:orange' , linewidth=0.3)
    for contour in umb_pos_contours:
        ax.plot(contour[:, 1], contour[:, 0],'magenta' , linewidth=0.5)
    for contour in umb_neg_contours:
        ax.plot(contour[:, 1], contour[:, 0],'cyan' , linewidth=0.5)
  
    # ax.scatter(xmin,ymin,s=8,color='green')
    # ax.scatter(xmax,ymax,s=8,color='green')
    plt.xlim(xmin-50,xmax+50)
    plt.ylim(ymin-50,ymax+70)
    # plt.xlim(150,750)
    # plt.ylim(70,320)
    plt.title(f'{c_patch.date}')
    plt.savefig(results_path+f'/SHARP/continuum/{os.path.basename(cfname[i])[:-4]}.png', dpi=300, bbox_inches='tight')
    plt.close()

    fig,ax=plt.subplots()
    ax.imshow(m_patch.data,origin='lower',cmap='gray')
    for contour in pm_contours:
         ax.plot(contour[:, 1], contour[:, 0],'white' , linewidth=0.5)
    for contour in um_contours:     
        ax.plot(contour[:, 1], contour[:, 0],'blue' , linewidth=0.5)
    # ax.text(xmin+20,ymax-20, )
    plt.title(f'{c_patch.date}')
    plt.savefig(results_path+f'/SHARP/magnetogram/{os.path.basename(mfname[i])[:-4]}.png', dpi=300, bbox_inches='tight')
    plt.close()

    fig=plt.figure()
    ax=fig.add_subplot(111,projection=ref_c_map)
    ref_c_map.plot(axes=ax)
    ax.set_title(f'{c_patch.date}')
    
    if i==0:
        first_pm_contours=pm_contours
        first_umb_pos_contours=umb_pos_contours
        first_umb_neg_contours=umb_neg_contours
        rotated_umb_pos_cont=[]
        rotated_umb_neg_cont=[]
        for contour in first_umb_pos_contours:
            y_pix, x_pix = contour[:, 0], contour[:, 1]  # skimage gives (row, col)
            # pixel -> world using the ORIGINAL map (contours were detected on original pixel grid)
            world_coord = c_patch.pixel_to_world(x_pix * u.pix, y_pix * u.pix)
            # rotate forward to the derotated map's target time
            # rotated_coord = solar_rotate_coordinate(world_coord, time=ref_c_map.date)
            rotated_umb_pos_cont.append(world_coord)
        for contour in first_umb_neg_contours:
            y_pix, x_pix = contour[:, 0], contour[:, 1]  # skimage gives (  
            world_coord  = c_patch.pixel_to_world(x_pix * u.pix, y_pix * u.pix)
            rotated_umb_neg_cont.append(world_coord)
        
    if i%10==0: #if i is divisible by 5, plot, time optimise
        print('<--->')
    #     for contour in first_pm_contours:
    #         ax.plot(contour[:, 1], contour[:, 0],'tab:orange' , linewidth=0.3)
        for cont in rotated_umb_pos_cont:
            ax.plot_coord(cont, color='magenta', linewidth=0.5)
        for cont in rotated_umb_neg_cont: 
            ax.plot_coord(cont, color='cyan', linewidth=0.5)
        tracked_coord_set = [p["world_coord"] for p in centroid_track]
        for k in range (len(tracked_coord_set)):
            rotated_coord = solar_rotate_coordinate(tracked_coord_set[k], time=ref_c_map.date)
            ax.plot_coord(rotated_coord,'x',color='r',markersize=1)
        ax.set_xlim(ref_c_map.world_to_pixel(bottom_left)[0].value,ref_c_map.world_to_pixel(top_right)[0].value)
        ax.set_ylim(ref_c_map.world_to_pixel(bottom_left)[1].value,ref_c_map.world_to_pixel(top_right)[1].value)
        plt.savefig(results_path+f'/SHARP/magnetogram/drot_track_path.png', dpi=300,) 
        plt.close()

    # if i!=0:
    #   with propagate_with_solar_surface():
    #     drot_map=c_patch.reproject_to(ref_c_map.wcs)
    #     fig=plt.figure()
    #     ax=fig.add_subplot(111,projection=ref_c_map)
    #     drot_map.plot(axes=ax)
    #     # print('Date test',drot_map.date,c_patch.date,c_map_sq[0].date)
    #     ax.set_title(f'{c_patch.date}')
    #     for contour in umb_pos_contours:
    #         y_pix, x_pix = contour[:, 0], contour[:, 1]  # skimage gives (row, col)
    #         # pixel -> world using the ORIGINAL map (contours were detected on original pixel grid)
    #         world_coord = c_patch.pixel_to_world(x_pix * u.pix, y_pix * u.pix)
    #         # rotate forward to the derotated map's target time
    #         rotated_coord = solar_rotate_coordinate(world_coord, time=c_patch.date)
    #         # plot directly in world coords on the derotated map's WCS axes
    #         ax.plot_coord(rotated_coord, color='magenta', linewidth=0.5)
    #     for contour in umb_neg_contours:
    #         y_pix, x_pix = contour[:, 0], contour[:, 1]  # skimage gives (  
    #         world_coord  = c_patch.pixel_to_world(x_pix * u.pix, y_pix * u.pix)
    #         # rotated_coord = solar_rotate_coordinate(world_coord,time=c_patch.date)
    #         ax.plot_coord(world_coord, color='cyan', linewidth=0.5)
    #     # print('Coord wcs',world_coord)
    #     for k in range (len(umb_drot_centroid)):
    #         ax.plot_coord(umb_drot_centroid[k],'x',color='r',markersize=1)
    #     ax.set_xlim(ref_c_map.world_to_pixel(bottom_left)[0].value,ref_c_map.world_to_pixel(top_right)[0].value)
    #     ax.set_ylim(ref_c_map.world_to_pixel(bottom_left)[1].value,ref_c_map.world_to_pixel(top_right)[1].value)
    #     # plt.savefig(results_path+f'/SHARP/magnetogram/drot_{os.path.basename(mfname[i])[:-4]}.png', dpi=300,)   
    #     plt.savefig(results_path+f'/SHARP/magnetogram/drot_track_path.png', dpi=300,) 
    #     plt.close()


    print('==========================::::=============================')
# save this as .txt file



'''
    # sorted_umbras = sorted(props, key=lambda r: r.area, reverse=True)
    # umbsel=sorted_umbras[sorted_umbras>10]

    #-Sanity check point
    # print('Number of ubmbral contour detected', len(um_contours))
    # print('Labeled regions: ',np.max(label_image))
    fig,ax=plt.subplots(1,4,figsize=(14,5),sharex=True,sharey=True)
    # ax[0].imshow(pum_label_img,origin='lower')
    ax[0].imshow(umb_label_img,origin='lower',cmap='gray')
    ax[1].imshow(c_patch_norm,origin='lower',cmap='gray')
    ax[2].imshow(m_patch.data,origin='lower')
    ax[3].imshow(pum_label_img,origin='lower',cmap='gray')
    # ax[2].imshow(filt_um_mask, cmap='nipy_spectral',origin='lower')
    # ax[1].plot(largest_contour[:,1],largest_contour[:,0],'w',linewidth=1)
    # ax[2].plot(largest_contour[:,1],largest_contour[:,0],'w',linewidth=1)
    ax[3].set_title('Penumbra mask')
    ax[1].set_title('Continuum')
    ax[2].set_title('Magnetogram')
    ax[0].set_title('Umbra mask')

    for contour in um_contours:
        ax[1].plot(contour[:, 1], contour[:, 0],'cyan' , linewidth=1)
        ax[2].plot(contour[:, 1], contour[:, 0],'blue' ,linewidth=1)
        ax[3].plot(contour[:, 1], contour[:, 0],'cyan' , linewidth=1)

    for contour in pm_contours:
        ax[1].plot(contour[:, 1], contour[:, 0],'red' , linewidth=1)
        ax[2].plot(contour[:, 1], contour[:, 0],'white' ,linewidth=1)

    plt.show()'''


