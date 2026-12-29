"""
@Author      : Adithya H N
@Created On  : 2026-06-10
@Last Updated: 2026-12-16
@Project     : High_res_flare_trigger
@Version     : 2.0

@Description
-----------
Delta spot finder, Dr. Sreejith's IDL delta finder inspired/python translated script for finding opposite spots with in 2deg of any images, provided
with continum and magnetic field images.

#requirements
- Gradient accross the oppposit Pol
- Trackig the pairs; Generate seprate movie/image sequence for them
- convert to CEA?
- Slight morph closing operation and keep them connected?

@Edit history


"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sunpy.map import Map
from astropy.io import fits
from datetime import datetime, timedelta
from astropy.time import Time
import astropy.units as u
from astropy.coordinates import SkyCoord
from scipy import stats
from skimage import measure
from skimage import morphology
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
from sunpy.sun.models import differential_rotation as diff_rot  # (old name: sunpy.physics.differential_rotation.diff_rot)
from scipy.optimize import linear_sum_assignment

import transient_contours as tc # for saving contours

Folder_path='../data/hmi/fig_data/'
results_path='../results/pydelta_tracker/fig'

os.makedirs(results_path+'/continuum',exist_ok=True)
os.makedirs(results_path+'/magnetogram',exist_ok=True)
os.makedirs(results_path+'/contours',exist_ok=True)
cfname=sorted(glob.glob(Folder_path+'*.continuum.fits'))
mfname=sorted(glob.glob(Folder_path+'*.magnetogram.fits'))
print('Continuum files:', len(cfname))
print('Magnetogram files:', len(mfname))
# roi_coords=[-418,203,100,100] #heliographic roi cen tx, ty and width and height of the roi to be expolored in arc-sec
c_map_sq=Map(cfname,sequence=True)
m_map_sq=Map(mfname,sequence=True)
bottom_left = SkyCoord(90 * u.arcsec, -360 * u.arcsec, frame=c_map_sq[0].coordinate_frame)
top_right = SkyCoord(230 * u.arcsec, -248 * u.arcsec, frame=c_map_sq[0].coordinate_frame)

ref_c_map=c_map_sq[0].submap(bottom_left,top_right=top_right)
# ref_c_map.peek()
#-----Params-----------
distdeg  = 2.0      # max separation between opposite-polarity umbrae to call it delta (degrees)
minsize = 10       # minimum umbra size in pixels
expdndelta = 30     # max number of delta spots expected
uilevel  = [0, 0.6] # continuum intensity range for umbra
umlevel  = [500, 7000] # |B| range for umbra (Gauss)
pilevel  = [0.6, 0.9]  # continuum intensity range for penumbra
pmlevel  = [50, 7000]  # |B| range for penumbra
pfr      = 0.5      # penumbra fraction threshold (observed/expected)
pshare   = 5        # minimum shared penumbra pixels for delta condition
pesz     = 10       # smoothing kernel size for expected penumbra estimation

save_magnetogram=True
save_continuum=True
save_cropped_region=False

#-----Tracking params-----------
max_track_sep = 0.3  # deg; max distance between predicted (diff-rotated) and observed centroid to be the same umbra
max_gap       = 3    # frames an umbra may go undetected before its ID is retired
#-------------------------------

tracks = {}          # track_id -> dict(lon, lat, pol, area, time, missed) : last known state of each umbra
next_track_id = 1

def match_umbrae(det_lon, det_lat, det_pol, t_now):
    """
    Assign persistent track IDs to the umbrae detected in the current frame.
    1. every live track (umbra seen in previous frames) is differentially rotated
       from its last-seen time to t_now (Stonyhurst lon shift, synodic rate)
    2. cost = heliographic distance between predicted and observed centroid;
       pairs with different polarity or distance > max_track_sep are forbidden
    3. optimal one-to-one assignment (Hungarian algorithm)
    4. matched -> keep old ID, unmatched detection -> new ID,
       unmatched track -> kept for up to max_gap frames, then dropped
    Returns an array of track IDs, one per detection.
    """
    global next_track_id
    n_det = len(det_lon)
    ids = np.full(n_det, -1, dtype=int)
    tids = list(tracks.keys())
    BIG = 1e6

    if tids and n_det:
        tr = [tracks[k] for k in tids]
        dt = np.array([(t_now - p['time']).total_seconds() for p in tr]) * u.s
        tr_lat = np.array([p['lat'] for p in tr])
        tr_lon = np.array([p['lon'] for p in tr])
        tr_pol = np.array([p['pol'] for p in tr])
        # predicted position at t_now (Stonyhurst is Earth-fixed -> synodic rotation)
        pred_lon = tr_lon + diff_rot(dt, tr_lat * u.deg, frame_time='synodic').to_value(u.deg)

        dlon = (det_lon[None, :] - pred_lon[:, None]) * np.cos(np.deg2rad(det_lat[None, :]))
        dlat = det_lat[None, :] - tr_lat[:, None]
        cost = np.hypot(dlon, dlat)                                  # shape (n_tracks, n_det)
        cost[tr_pol[:, None] != det_pol[None, :]] = BIG              # polarity must match
        cost[~np.isfinite(cost) | (cost > max_track_sep)] = BIG     # too far / off-disk

        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols):
            if cost[r, c] < BIG:
                ids[c] = tids[r]

    # update matched tracks / age unmatched ones
    matched = set(ids[ids > 0].tolist())
    for k in tids:
        if k not in matched:
            tracks[k]['missed'] += 1
            if tracks[k]['missed'] > max_gap:
                del tracks[k]
    # new IDs for unmatched detections, then store the current state
    for j in range(n_det):
        if ids[j] < 0:
            ids[j] = next_track_id
            next_track_id += 1
        tracks[ids[j]] = dict(lon=det_lon[j], lat=det_lat[j], pol=det_pol[j], time=t_now, missed=0)
    return ids


colors_set = [ "red", "blue", "green", "yellow", "white","khaki","gold", "purple", "pink", "brown", "lime", "black"]
tot_colors = len(colors_set)
c_pool=itertools.cycle(colors_set)  # Create an infinite cycle of colors
centroid_track=[]
t1=0
t2=0
for i in range(len(cfname)):
    print('Processing file: [ {}/{} ]  '.format(i+1, len(cfname)),os.path.basename(cfname[i]))
    try:
        c_patch=c_map_sq[i]
        c_trec=c_patch.meta['T_REC']
        m_patch_str='hmi.m_45s.'+c_trec[0:4]+c_trec[5:7]+c_trec[8:10]+'_'+c_trec[11:13]+c_trec[14:16]+c_trec[17:19]+'_TAI.2.magnetogram.fits'
        # print('Magnetogram file:', m_patch_str)
        m_patch=Map(Folder_path+m_patch_str) #m_map_sq[i]
        t1=datetime.strptime(c_trec, "%Y.%m.%d_%H:%M:%S.%f_TAI")
        
    except:
        print(f"Index error for file: {cfname[i]}")
        continue
    
    try:
        qs_val=stats.mode((c_patch.data.astype(int)).flatten())[0] #mode basically histgram peak with out binning
        c_patch_norm=c_patch.data/qs_val
        pum_mask=np.where((c_patch.data>pilevel[0]) & (c_patch_norm<pilevel[1])& (abs(m_patch.data)>pmlevel[0])& (abs(m_patch.data)<pmlevel[1]),1,0)#penumbra mask
        umb_mask=np.where((c_patch_norm>uilevel[0]) & (c_patch_norm<uilevel[1])& (abs(m_patch.data)>umlevel[0])& (abs(m_patch.data)<umlevel[1]),1,0)#umbra mask
        # pm_ump_mask=np.where((pum_mask>0.5)& (c_patch_norm>uilevel[0]) & (c_patch_norm<uilevel[1])&(m_patch.data>umlevel[0])& (m_patch.data<umlevel[1]),1,0)#positive umbra mask
        # pm_umn_mask=np.where((pum_mask>0.5)& (c_patch_norm>uilevel[0]) & (c_patch_norm<uilevel[1])&(m_patch.data<-umlevel[0])& (m_patch.data>-umlevel[1]),1,0)
        umb_pos_mask=np.where((umb_mask>0.3)&(m_patch.data>1),1,0)
        umb_neg_mask=np.where((umb_mask>0.3)&(m_patch.data<1),1,0)
    except Exception as e:
        print(f"Error processing file {cfname[i]}: {e}")
        continue
    # # umb_label_img=measure.label(umb_mask)
    # footprint = morphology.disk(radius=1)
    # pum_mask = morphology.binary_closing(pum_mask, footprint=footprint)
    # umb_pos_mask = morphology.binary_closing(umb_pos_mask, footprint=footprint)
    # umb_neg_mask = morphology.binary_closing(umb_neg_mask, footprint=footprint)
    pum_label_img=measure.label(pum_mask,connectivity=2)
    umb_pos_label=measure.label(umb_pos_mask,connectivity=2)
    umb_neg_label=measure.label(umb_neg_mask,connectivity=2)

    tab_pum  = tc.mask_to_contours(pum_label_img, m_patch)
    tab_um_pos=tc.mask_to_contours(umb_pos_label,m_patch)
    tab_um_neg=tc.mask_to_contours(umb_neg_label,m_patch)
    f_name=os.path.basename(cfname[i])[:33]
    tc.save_contours(tab_pum,    results_path+f"/contours/{f_name}_peneumbral_contours.ecsv")
    tc.save_contours(tab_um_pos, results_path+f"/contours/{f_name}_pos_umbral_contours.ecsv")
    tc.save_contours(tab_um_neg, results_path+f"/contours/{f_name}_neg_umbral_contours.ecsv")

    tc.mask_to_map(pum_label_img, m_patch).save(results_path+f"/contours/{f_name}_penumbra_mask.fits", overwrite=True)
    tc.mask_to_map(umb_pos_label, m_patch).save(results_path+f"/contours/{f_name}_pos_umbra_mask.fits", overwrite=True)
    tc.mask_to_map(umb_neg_label, m_patch).save(results_path+f"/contours/{f_name}_neg_umbra_mask.fits", overwrite=True)

    n_pos = umb_pos_label.max()  # number of positive regions

    # offset negative labels so they don't collide with positive ones
    labeled_neg_offset = np.where(umb_neg_label > 0, umb_neg_label + n_pos, 0)

    # combine — safe because pos and neg masks don't overlap by construction
    umb_label_img_raw = umb_pos_label + labeled_neg_offset #combined umbra label image
    umb_label_img = remove_small_objects(umb_label_img_raw, max_size=minsize+1)

    umb_pos_contours=measure.find_contours(umb_pos_mask,0.8)
    umb_neg_contours=measure.find_contours(umb_neg_mask,0.8)
    pm_contours = measure.find_contours(pum_mask, 0.8)
    um_contours = measure.find_contours(umb_mask, 0.8)

    def region_contains(region_outer, region_inner):
        # umbra and penumbra masks never share pixels (I<0.6 vs 0.6<I<0.9), so test against
        # the penumbra with its holes filled: an umbra sits in the hole of the penumbral ring, colliding umbra with out having an penumbra may be an exception case 
        minr, minc, maxr, maxc = region_outer.bbox
        r, c = region_inner.coords[:, 0], region_inner.coords[:, 1]
        if r.min() < minr or r.max() >= maxr or c.min() < minc or c.max() >= maxc:
            return False
        return bool(region_outer.image_filled[r - minr, c - minc].all())

    def region_polarity(region):
        # sign of the mean signed field inside the region (regionprops intensity is abs(B), so it can't give polarity)
        return 1 if np.mean(m_patch.data[region.coords[:, 0], region.coords[:, 1]]) > 0 else -1

    umb_reg_props=measure.regionprops(umb_label_img,intensity_image=m_patch.data)#Getting properties of umbras
    pum_reg_props=measure.regionprops(pum_label_img,intensity_image=m_patch.data)#Getting properties of penumbras

    # ---- tracking: give each umbra the ID it had in the previous frame(s) ----
    trk_regs = [r for r in umb_reg_props if r.area >= minsize]
    label2track = {}
    if trk_regs:
        cy, cx = np.array([r.centroid_weighted for r in trk_regs]).T
        hgs = c_patch.pixel_to_world(cx*u.pix, cy*u.pix).transform_to('heliographic_stonyhurst')
        trk_ids = match_umbrae(hgs.lon.to_value(u.deg), hgs.lat.to_value(u.deg),
                               np.array([region_polarity(r) for r in trk_regs]), t1)
        label2track = {r.label: int(tid) for r, tid in zip(trk_regs, trk_ids)}
    else:
        match_umbrae(np.array([]), np.array([]), np.array([]), t1)  # still age the tracks

    print('Number penumbras detected: ', np.max(pum_label_img))
    print('Number umbras detected: ', np.max(umb_label_img))
    sel_um=[]
    umb_id=[]
    pmb_id=[]
    umb_centroid=[]
    pmb_centroid=[]
    umb_hstony_coords=[]
    pmb_hstony_coords=[]
    umb_drot_coords=[]
    um_label=[]
    ump=[] #positive umbra
    umn=[] #negative umbra
    umb_pol=[]
    pmb_pol=[] #penumbral polarity
    umb_area=[] #area of umbra
    pmb_area=[]
    umb_B=[] #total count inside the umbral contour
    pmb_B=[]
    corner_box_x=[]
    corner_box_y=[]
    delta_companions=[]#number of delta companions for each umbra
    condition_1=[]
    condition_2=[] #opposit polarity angular sepration of 2 deg with in same penumbra
    condition_3=[] #opposite polarity angular separation of less than 2deg with out sharing same penumbra
    c_companians=[]#all umbras with in less than 2 deg for umbra 
    delta_count=0
    umb_drot_centroid=[]
    umb_com_hstony=[] # geometric centre of mass (all umbral pixels equal weight), Stonyhurst lon/lat
    umb_com_pix=[]    # same, pixel (row, col)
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
        if reg_area>=minsize:
            y, x = reg.centroid
            ax.text(x, y, str(label2track[reg.label]), color='white', fontsize=3, ha='center', clip_on=True)
            umb_area.append(reg_area)
            sel_um.append(reg)
            umb_centroid.append(reg.centroid_weighted)
            um_x_pix, um_y_pix = reg.centroid_weighted[1]*u.pixel, reg.centroid_weighted[0]*u.pixel #col, row
            umb_hproj_coords=c_patch.pixel_to_world(um_x_pix, um_y_pix)
            umb_stony_coords=umb_hproj_coords.transform_to('heliographic_stonyhurst')
            umb_hstony_coords.append((umb_stony_coords.lon.to('deg').value, umb_stony_coords.lat.to('deg').value))
            com_r, com_c = reg.centroid  # centre of mass (unweighted) -> used by korsos_gradient.py
            umb_com = c_patch.pixel_to_world(com_c*u.pixel, com_r*u.pixel).transform_to('heliographic_stonyhurst')
            umb_com_hstony.append((umb_com.lon.to_value(u.deg), umb_com.lat.to_value(u.deg)))
            umb_com_pix.append((com_r, com_c))
            # umb_drot_centroid.append(umb_hproj_coords)
            umb_B.append(np.sum(reg.image_intensity)) #total count inside the umbra
            trk_id = label2track[reg.label]  # persistent ID across frames
            umb_drot=solar_rotate_coordinate(umb_stony_coords, time=ref_c_map.date)
            umb_drot_coords.append((umb_drot.lon.to('deg').value,umb_drot.lat.to('deg').value))
            # print(umb_drot_coords[-1],umb_hstony_coords[-1])



            if region_polarity(reg)>0:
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
                    # print('-----Entering loop')
                    penumbra_found=1
                    if region_polarity(pum)>0:
                        pmb_pol.append(1)
                    else:
                        pmb_pol.append(-1)
                        
                    # print('Umbral region {} is inside penumbral region {}'.format(reg.label, pum.label))
                    pmb_id.append(f'P{pum.label:03}')
                    umb_id.append(f'U{trk_id:04}')
                    pmb_centroid.append(pum.centroid_weighted)
                    pmb_area.append(pum.area)
                    pmb_B.append(np.sum(pum.image_intensity))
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
                          if region_polarity(um_)*pmb_pol[-1]>0: # same polarity as penumbra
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
                                # ax.plot([d1[0],d2[0]],[d1[1],d2[1]],colors_set[col_idx],linewidth=0.5)
                                circle = plt.Circle((int((um_x_pix.value+um_x_pix_.value)/2), int((um_y_pix.value+um_y_pix_.value)/2)), pixel_length.value/2, color=colors_set[col_idx], fill=False, linewidth=0.5,alpha=0.3)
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
                umb_id.append(f'U{trk_id:04}')
                # umb_hstony_coords.append((c_patch.pixel_to_world(reg.centroid_weighted[1]*u.pixel, reg.centroid_weighted[0]*u.pixel).Lon.to(u.arcsec).value, c_patch.pixel_to_world(reg.centroid_weighted[1]*u.pixel, reg.centroid_weighted[0]*u.pixel).Lat.to(u.arcsec).value))
                pmb_pol.append(np.nan)
                pmb_id.append(np.nan)
                pmb_centroid.append((np.nan, np.nan))
                pmb_area.append(np.nan)
                pmb_B.append(np.nan)
                x_pix, y_pix = reg.centroid_weighted[1]*u.pixel, reg.centroid_weighted[0]*u.pixel #col, row
                
                pmb_hstony_coords.append((np.nan, np.nan))
                condition_1.append(False)
                condition_2.append(False)
                delta_companions.append(0)
            #distance between all opposite polarity umbra (which may not share the same penumbra) and check if they are within 2 deg angular separation
            for um_ in umb_reg_props:
                if region_polarity(um_)*umb_pol[-1]<0: # opposite polarity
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
                        # ax.plot([u1[0],u2[0]],[u1[1],u2[1]],colors_set[col_idx_],linewidth=1.5,alpha=0.2)
                        # ax.text(mid_u_x,mid_u_y,round(ang_dist,1),color='k',fontsize=3, clip_on=True)
                        # ax.add_patch(plt.Circle((mid_u_x, mid_u_y), pixel_length.value/2, color=colors_set[col_idx_], fill=False, linewidth=0.5))
                        
                   

            centroid_track.append({"world_coord":umb_hproj_coords})
    np.savetxt(results_path+f'/umbra_catalogue_{os.path.basename(cfname[i])[:36]}.csv', np.column_stack(
        [umb_id, umb_pol, umb_hstony_coords,umb_drot_coords,umb_area,umb_B,pmb_id,pmb_pol,pmb_hstony_coords,pmb_area,pmb_B,condition_1,condition_2,umb_centroid,pmb_area,pmb_centroid, delta_companions, umb_com_hstony, umb_com_pix]),
    header='Umbra_ID,Umbra_Polarity,Umbra_HSTONY_Coords_Tx,Umbra_HSTONY_Coords_Ty,Umbra_Drot_Coord_Lon,Umbra_Drot_Coord_Lat,Umbra_Area,Umbra_BzTot,Penumbra_ID,Penumbra_Polarity,Penumbra_HSTONY_Coords_Tx,Penumbra_HSTONY_Coords_Ty,Penumbra_Area,Penumbra_bzTot,Condition_1,Condition_2,Umbra_Centroid_x,Umbra_Centroid_y,Penumbra_Area,Penumbra_Centroid_x,Penumbra_Centroid_y,Delta_Companions,Umbra_CoM_Lon,Umbra_CoM_Lat,Umbra_CoM_row,Umbra_CoM_col',comments='', delimiter=',', fmt='%s')
   
    # nonzero_umbralmask=np.argwhere(umb_mask>0.5)
    # ymin, xmin = nonzero_umbralmask.min(axis=0) # Get bounding box
    # ymax, xmax = nonzero_umbralmask.max(axis=0)
    # plt.xlim(xmin-50,xmax+50)
    # plt.ylim(ymin-50,ymax+70)

    count_min=np.where(c_patch.data==np.nanmin(np.array(c_patch.data)))
    ymin, xmin = count_min[0][0]-100,count_min[1][0]-200
    ymax, xmax = count_min[0][0]+120,count_min[1][0]+200

    for contour in pm_contours:
        ax.plot(contour[:, 1], contour[:, 0],'tab:orange' , linewidth=0.5)
    for contour in umb_pos_contours:
        ax.plot(contour[:, 1], contour[:, 0],'magenta' , linewidth=0.7)
    for contour in umb_neg_contours:
        ax.plot(contour[:, 1], contour[:, 0],'cyan' , linewidth=0.7)
    ax.set_xlim(xmin,xmax)
    ax.set_ylim(ymin,ymax)
    plt.title(f'{c_patch.date}')
    plt.savefig(results_path+f'/continuum/{os.path.basename(cfname[i])[:-4]}.png', dpi=300, bbox_inches='tight')
    plt.close()
    fig.clear()

    if save_magnetogram:
        fig,ax=plt.subplots()
        ax.imshow(m_patch.data,origin='lower',cmap='gray')
        for contour in pm_contours:
            ax.plot(contour[:, 1], contour[:, 0],'white' , linewidth=0.5)
        for contour in um_contours:     
            ax.plot(contour[:, 1], contour[:, 0],'blue' , linewidth=0.5)
        # ax.text(xmin+20,ymax-20, )
        plt.title(f'{c_patch.date}')
        plt.savefig(results_path+f'/magnetogram/{os.path.basename(mfname[i])[:-4]}.png', dpi=300, bbox_inches='tight')
        plt.close()
        fig.clear()

    fig=plt.figure()
    # ref_c_map=c_patch
    ax=fig.add_subplot(111,projection=ref_c_map)
    ref_c_map.plot(axes=ax)
    ax.set_title(f'{c_patch.date}')
    
    # if i==0:
    first_pm_contours=pm_contours
    first_umb_pos_contours=umb_pos_contours
    first_umb_neg_contours=umb_neg_contours
    rotated_umb_pos_cont=[]
    rotated_umb_neg_cont=[]
    rotated_pum_cont=[]
    for contour in first_umb_pos_contours:
        y_pix, x_pix = contour[:, 0], contour[:, 1]  # skimage gives (row, col)
        # pixel -> world using the ORIGINAL map (contours were detected on original pixel grid)
        world_coord = c_patch.pixel_to_world(x_pix * u.pix, y_pix * u.pix)
        # rotate forward to the derotated map's target time
        rotated_umb_pos_coord = solar_rotate_coordinate(world_coord, time=ref_c_map.date)
        rotated_umb_pos_cont.append(world_coord)
    for contour in first_umb_neg_contours:
        y_pix, x_pix = contour[:, 0], contour[:, 1]  # skimage gives (  
        world_coord  = c_patch.pixel_to_world(x_pix * u.pix, y_pix * u.pix)
        rotated_umb_neg_cont.append(world_coord)

    for contour in first_pm_contours:
        y_pix, x_pix = contour[:, 0], contour[:, 1]  # skimage gives (  
        world_coord  = c_patch.pixel_to_world(x_pix * u.pix, y_pix * u.pix)
        rotated_pum_cont.append(world_coord)
        
        
    # if i%10==0: #if i is divisible by 5, plot, time optimise
    # print('<--->')
    
        # x_pix, y_pix = ref_c_map.world_to_pixel(cont)
        # ax.fill(
        # x_pix.value,
        # y_pix.value,
        # facecolor="cyan",
        # edgecolor="blue",
        # alpha=0.4,
        # linewidth=2,)

    
    tracked_coord_set = [p["world_coord"] for p in centroid_track]
    cmap = plt.cm.rainbow
    norm = plt.Normalize(vmin=0, vmax=len(tracked_coord_set)- 1)
    for k in range (len(tracked_coord_set)):
        rotated_coord = solar_rotate_coordinate(tracked_coord_set[k], time=ref_c_map.date)
        for cont in rotated_pum_cont:
            ax.plot_coord(cont, 'tab:orange' , linewidth=0.8)
        for cont in rotated_umb_pos_cont:
            ax.plot_coord(cont, color='magenta', linewidth=0.8)
        for cont in rotated_umb_neg_cont: 
            ax.plot_coord(cont, color='cyan', linewidth=0.8)
        # ax.plot_coord(rotated_coord,'x',color=cmap(norm(k)),markersize=1)
    ax.set_xlim(ref_c_map.world_to_pixel(bottom_left)[0].value,ref_c_map.world_to_pixel(top_right)[0].value)
    ax.set_ylim(ref_c_map.world_to_pixel(bottom_left)[1].value,ref_c_map.world_to_pixel(top_right)[1].value)
    ax.coords.grid(False)
    plt.savefig(results_path+f'/drot_track_path_{i}.png', dpi=300,) 
    plt.close()

    print('==========================::::=============================')
# save this as .txt file


