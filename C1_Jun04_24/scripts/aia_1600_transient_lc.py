"""
@Author      : Adithya H N
@Created On  : 2026-12-18
@Last Updated: 2026-12-18
@Project     : High res flare study
@Version     : 1.0

@Description
-----------
Brief description
This is to make a light curve and sub catalogue of transients occuring in region 

"""


import numpy as np
from astropy.time import Time
from sunpy.map import Map
import matplotlib.pyplot as plt
import numpy.ma as ma
import os
import pandas as pd
import scienceplots

plt.style.use(["science"])

catalogue_file='/media/adi/Adi_hdd5/High_res_flare_study/C1_Jun04_24/results/aia_1600/event_catalogue.csv'
ref_file=''

box_bl=[150,-350]
box_tr=[250,-250]

data=pd.read_csv(catalogue_file)
# print(data['hpc_x_ref_arcsec'])
hpc_x=data['hpc_x_ref_arcsec']
hpc_y=data['hpc_y_ref_arcsec']
frame=data['frame']
# print(box_tr,hpc_x)
filter1=data[(hpc_x >box_bl[0]) & (hpc_x<box_tr[0])]
filter2=filter1[(filter1['hpc_y_ref_arcsec']>box_bl[1]) & (filter1['hpc_y_ref_arcsec']<box_tr[1])]
area_array=[]
int_array=[]


in_box = (data['hpc_x_ref_arcsec'].between(box_bl[0], box_tr[0], inclusive='neither') &data['hpc_y_ref_arcsec'].between(box_bl[1], box_tr[1], inclusive='neither'))
sub = data[in_box]

# one row per frame, including frames with no events in the box
frame_times = data.groupby('frame')['time'].first()
lc = (sub.groupby('frame')
         .agg(n_events=('label', 'size'),
              area_arcsec2=('area_arcsec2', 'sum'),
              total_dn_s=('total_dn_s', 'sum'))
         .reindex(frame_times.index, fill_value=0))
lc['time'] = Time(list(frame_times)).datetime
lc.to_csv('../results/aiaLC_1600_fl_reg_1600.csv')
fig=plt.figure(figsize=(6,3))
plt.plot(lc['time'],lc['total_dn_s'])
plt.title('AIA Transients light curve')
plt.yscale('log')
plt.savefig('../results/1600_lc.png',dpi=300)
plt.show()
# print(lc)
