"""
@Author      : Adithya H N
@Created On  : 2026-08-14
@Last Updated: 2026-08-14
@Project     : High res flare precursor
@Version     : 1.0

@Description
-----------
Downloading the SHARP 12 min gap images
"""
import os
import matplotlib.pyplot as plt
import astropy.units as u
import sunpy.map
from sunpy.net import Fido
from sunpy.net import attrs as a
import numpy as np
import pandas as pd
import glob
from datetime import datetime
from astropy.coordinates import SkyCoord

SHARP_dir = '/media/adithya/Adi_disk4/High_res_flare/C4_May13_22/data/hmi/sharp'  #source path
sharp_files = sorted(glob.glob(SHARP_dir+'/*.continuum.fits'))
print('Number of SHARP files:', len(sharp_files))
dwld_fpath='/media/adithya/Adi_disk4/High_res_flare/C4_May13_22/data/hmi/sharp_45' #target path
os.makedirs(dwld_fpath,exist_ok=True)

for i in range(len(sharp_files)-1):
    sharp_map = sunpy.map.Map(sharp_files[i])
    if sharp_map.meta['crota2']>3:
        sharp_map = sharp_map.rotate(order=3)
    # sharp_map.peek()
    hpc_frame = sunpy.coordinates.Helioprojective(obstime=sharp_map.date, observer=sharp_map.observer_coordinate)
    
    bottom_left = sharp_map.bottom_left_coord.transform_to(hpc_frame)
    top_right = sharp_map.top_right_coord.transform_to(hpc_frame)
    
    sharp_num = os.path.basename(sharp_files[i]).split('.')[2]
    ctime=datetime.strptime(os.path.basename(sharp_files[i]).split('.')[3][:-4], '%Y%m%d_%H%M%S')
    ntime = datetime.strptime(os.path.basename(sharp_files[i+1]).split('.')[3][:-4], '%Y%m%d_%H%M%S')
    # print('-----------------------------')
    
    # print()
    cutout = a.jsoc.Cutout(bottom_left=bottom_left, top_right=top_right, tracking=False)
    result = Fido.search(
        a.Time(ctime, ntime),
        a.jsoc.Series('hmi.M_45s'),#| a.jsoc.Series('hmi.ic_45s'),
        a.jsoc.Notify("adithya1@atulbhats.com"),cutout,)
    print(result)
    dwld_fl= Fido.fetch(result,path=dwld_fpath,overwrite=True)
print('=====================================================================')

sharp_files = sorted(glob.glob(SHARP_dir+'/*.magnetogram.fits'))
print('Number of SHARP files:', len(sharp_files))
for i in range(len(sharp_files)-1):
    sharp_map = sunpy.map.Map(sharp_files[i])
    if sharp_map.meta['crota2']>3:
        sharp_map = sharp_map.rotate(order=3)
    # sharp_map.peek()
    hpc_frame = sunpy.coordinates.Helioprojective(obstime=sharp_map.date, observer=sharp_map.observer_coordinate)
    
    bottom_left = sharp_map.bottom_left_coord.transform_to(hpc_frame)
    top_right = sharp_map.top_right_coord.transform_to(hpc_frame)
    
    sharp_num = os.path.basename(sharp_files[i]).split('.')[2]
    ctime=datetime.strptime(os.path.basename(sharp_files[i]).split('.')[3][:-4], '%Y%m%d_%H%M%S')
    ntime = datetime.strptime(os.path.basename(sharp_files[i+1]).split('.')[3][:-4], '%Y%m%d_%H%M%S')
    print('-----------------------------')
    # print()
    cutout = a.jsoc.Cutout(bottom_left=bottom_left, top_right=top_right, tracking=False) 
    result = Fido.search(
            a.Time(ctime, ntime),
            a.jsoc.Series('hmi.ic_45s'),
            a.jsoc.Notify("adithyabhattsringeri@gmail.com"),cutout,)
    print(result)
    dwld_fl= Fido.fetch(result,path=dwld_fpath,overwrite=True)


