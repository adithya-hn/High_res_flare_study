

"""
@Author      : Adithya H N
@Created On  : 2026-12-22
@Last Updated: 2026-12-22
@Project     : High res flare precursor
@Version     : 1.0

@Description
-----------
Brief description
Using combined catalogue for making the light curve of the umbra and their distance etc

"""


import glob
import os
import re
import glob
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt
import scienceplots
import matplotlib.dates as mdates
import datetime 
plt.style.use(["science"])
# plt.style()

# all_csv=glob.glob('/media/adi/Adi_hdd5/High_res_flare_study/C1_Jun04_24/results/pydelta_tracker/*.csv')
all_csv = sorted(Path("/media/adi/Adi_hdd5/High_res_flare_study/C1_Jun04_24/results/pydelta_tracker").glob("*.csv"))
# print(all_csv)
# df_ = pd.concat((pd.read_csv(f) for f in all_csv), ignore_index=True)
df_ = pd.concat((pd.read_csv(f).assign(source_file=f.name) for f in all_csv),ignore_index=True)
aialc=pd.read_csv('/media/adi/Adi_hdd5/High_res_flare_study/C1_Jun04_24/results/aiaLC_1600_fl_reg_1600.csv')
print(aialc.head)

umb1_id='U0010'
umb2_id='U0003'
umb3_id='U0004'
print(df_.keys())
df1=df_[df_['Umbra_ID']==umb1_id]
df2=df_[df_['Umbra_ID']==umb2_id]
df3=df_[df_['Umbra_ID']==umb3_id]

# print(df1['source_file'].str[27:42])
# print(pd.to_datetime(df1['source_file'].str[27:42], format="%Y%m%d_%H%M%S"))    
df1["datetime"]=pd.to_datetime(df1['source_file'].str[27:42], format="%Y%m%d_%H%M%S")
df2["datetime"]=pd.to_datetime(df2['source_file'].str[27:42], format="%Y%m%d_%H%M%S")
df3["datetime"]=pd.to_datetime(df3['source_file'].str[27:42], format="%Y%m%d_%H%M%S")

df1 = df1.sort_values(by="datetime", ascending=True, ignore_index=True)
df2 = df2.sort_values(by="datetime", ascending=True, ignore_index=True)
df3 = df3.sort_values(by="datetime", ascending=True, ignore_index=True)
# print(df1.head)
# ang_dist=np.sqrt((umb_hstony_coords[-1][0]-umb_hstony_coords_[0])**2+(umb_hstony_coords[-1][1]-umb_hstony_coords_[1])**2)

def umbra_distance(lon1, lat1, lon2, lat2):
    phi = np.radians((lat1 + lat2) / 2)
    return 12.142 * np.hypot((lon2 - lon1) * np.cos(phi), lat2 - lat1)  # Mm

#sep distance
dist=umbra_distance(df1['Umbra_Drot_Coord_Lon'],df1['Umbra_Drot_Coord_Lat'],df2['Umbra_Drot_Coord_Lon'],df2['Umbra_Drot_Coord_Lat'])
flux1=df1['Umbra_BzTot']*df1['Umbra_Area']
flux2=df2['Umbra_BzTot']*df2['Umbra_Area']
#gradient
wg=abs((flux2-flux1)/dist)
def sm(y):
    return y.rolling(9, center=True, min_periods=1).median() if 9> 1 else y


fig,ax=plt.subplots(3,1,figsize=(6,8),sharex=True,  gridspec_kw={'hspace': 0})
for i in range(len(ax)):  # all but bottom panel
    ax[i].ticklabel_format(style='plain', axis='y', scilimits=(0,0))
    ax[i].tick_params(axis="x", which="both", bottom=True, top=True) 

ax11=ax[0].twinx()

ax[0].plot(df1['datetime'],wg/10000,".",color='k',alpha=0.7,markersize=1)
ax[0].plot(df1['datetime'],sm(wg/10000),color='k')
ax[2].plot(df1['datetime'],abs(flux1)/100000,label='Negative Polarity Umbra')
ax[2].plot(df1['datetime'],abs(flux2)/100000,label='Positive Polarity Umbra')
ax[1].plot(df1['datetime'],dist)
ax11.plot(pd.to_datetime(aialc['time']),aialc['total_dn_s'],color='b',label='AIA 1600A events intensity')

ax[0].axvline(datetime.datetime(2024,6,4,9,4),linestyle='--',color='r')
ax[1].axvline(datetime.datetime(2024,6,4,9,4),linestyle='--',color='r')
ax[2].axvline(datetime.datetime(2024,6,4,9,4),linestyle='--',color='r')

ax11.set_yscale('log')
ax[0].set_title('Weighted gradient (SOL2024-06-04T09:04)')
ax[2].set_ylabel('Magnetic flux (Mx)')
ax[1].set_ylabel('Distance (Mm)')
ax[0].set_ylabel('Gradient flux')
ax[-1].set_xlabel('Time (in UT)')
ax11.set_ylabel('AIA 1600A event intensity total',color='b')
time_formatter = mdates.DateFormatter('%H:%M')  # Format as HH:MM
plt.gca().xaxis.set_major_formatter(time_formatter)

ax[0].legend()
ax[1].legend()
ax[2].legend()

plt.tight_layout()
plt.savefig('../results/case1_wg.pdf',dpi=300)
plt.show()