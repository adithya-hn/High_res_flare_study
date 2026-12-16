
from astropy.io import fits
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from astropy.time import Time
from matplotlib.dates import DateFormatter
import scienceplots
plt.style.use('science')


lc_folder = "../data/sst/lc"
data_cube = fits.open("/media/adi/Adi_hdd5/High_res_flare_study/C1_Jun04_24/results/sst_events_lc/box1_lc.fits")[0].data
t_scan, t_tun, t_y, t_x = data_cube.shape
print(f"Data cube shape: {data_cube.shape} (t_scan, t_tun, t_y, t_x)")


csv_file = "/media/adi/Adi_hdd5/High_res_flare_study/C1_Jun04_24/results/sst_events_lc/box1/box1_lc.csv"
df = pd.read_csv(csv_file)
# dt =df['Time'].values
dates = pd.to_datetime(df['Time'])  #Time(dt, format='isot', scale='utc')
# for t in range(t_scan):
#     for w in range(t_tun):
#         print(f"Time: {dates[t]}, Wavelength index: {w}, Box sum: {data_cube[t, w].sum()}")

fig,ax=plt.subplots(figsize=(10, 5))
for t in range(t_tun):
    ax.plot(dates, data_cube[:, t].sum(axis=(1, 2)),marker='.', linestyle='-', label=f'w{t}')
# Apply DateFormatter to the x-axis
date_form = DateFormatter("%H:%M ")  # hour and minute
ax.xaxis.set_major_formatter(date_form)
ax.set_xlabel('Time')
ax.set_ylabel('Box Sum')
ax.set_title('Light Curves for Different Wavelengths: Box 1')
ax.legend(loc='upper right')
ax.set_yscale('log')
plt.savefig(f'Box1_light_curves.png', dpi=300)
# plt.show()

 
