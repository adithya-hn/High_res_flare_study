"""
@Author      : Adithya H N
@Created On  : 2026-12-25
@Last Updated: 2026-12-25
@Project     : High res flare precursor
@Version     : 1.0

@Description
-----------
Brief description
In corporate hifer maps contours to aia 1600 to visualise the HiFER region 
with AIA transient event region
"""
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
from sunpy.map import Map
# from pathlib import path


source_dir='../results/sharp_hifer_bnp'
aia_dir=''
hifers_fls=glob.glob(source_dir+'/*_sharp_hifer*.fits')
# print(hifers_fls)
for i in range (len(hifers_fls)):
    hifer_map=Map(hifers_fls[i])
    # hifer_map.peek()
    fig=plt.figure()
    ax=fig.add_subplot(projection=hifer_map)
    hifer_map.plot(axes=ax, vmax=1)
    plt.savefig(f'../results/sharp_hifer_bnp/hifer_pngs/{os.path.basename(hifers_fls[i])[:-3]}.png')
    plt.close()
