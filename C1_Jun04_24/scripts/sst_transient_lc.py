
from astropy.io import fits
from astropy.wcs import WCS
import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from sunpy.coordinates import frames
import sunpy.map
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use a non-interactive backend for plotting
import os
import pandas as pd

hdul = fits.open("../data/sst/nb_8542_2024_06_04T07_45.fits")
hdr = hdul[0].header
w = WCS(hdr, fobj=hdul)          # fobj needed for -TAB
print(w)                          # check axis types
d_cube = hdul[0].data
t_scan, t_stokes, t_tun,t_y,t_x = d_cube.shape

scan, stokes, tun = 0, 0, 7
img = d_cube[scan, stokes, tun]
ny, nx = img.shape

# world coords of image centre and one pixel step in x/y
pix = np.array([[(nx-1)/2, (ny-1)/2, tun, stokes, scan],
                [(nx-1)/2 + 1, (ny-1)/2, tun, stokes, scan],
                [(nx-1)/2, (ny-1)/2 + 1, tun, stokes, scan]])
world = w.wcs_pix2world(pix, 0)
units = w.world_axis_units

xc, yc = world[0, 0], world[0, 1]            # CUNIT = arcsec already
lon_x, lat_x = world[1, :2] - world[0, :2]   # one step in x
lon_y, lat_y = world[2, :2] - world[0, :2]   # one step in y
sx, sy = np.hypot(lon_x, lat_x), np.hypot(lon_y, lat_y)
dx = ((world[1, 0] - world[0, 0]) * u.Unit(units[0])).to(u.arcsec).value
dy = ((world[2, 1] - world[0, 1]) * u.Unit(units[1])).to(u.arcsec).value
scale = np.hypot(dx, dy)          # arcsec/pixel

dates = hdul["VAR-EXT-DATE-AVG"].data[0][0]   # check shape; 1053 = 13 × 81 strings
# pick the entry for (scan, tun) once you see the layout
dates = np.array(dates).reshape(t_scan, t_tun)      # verify order: print(dates[:2])
obstime = dates[scan, tun]

ref = SkyCoord(xc*u.arcsec, yc*u.arcsec, obstime=obstime,
               observer="earth", frame=frames.Helioprojective)
new_hdr = sunpy.map.make_fitswcs_header(
    img, ref,
    reference_pixel=[(nx-1)/2, (ny-1)/2]*u.pix,
    scale=[sx, sy]*u.arcsec/u.pix,
    instrument="CRISP", observatory="SST")
m = sunpy.map.Map(img, new_hdr)
# m.save("nb_8542_2024_06_04T07_4_scan1.fits", overwrite=True)
# m.peek()

box1=710,1594,105,93 #cx,cy,w,h kernel
box2=810,1700,80,63  #above kernel
box3=920,1590,75,60  #right to kernel
box4=992,1655,57,60  #right above kernel
box5=700,140,144,125 # qs
box6=300,1130,157,150# plage

# draw boxes on the image
plt.imshow(img, cmap='gray',origin='lower')
plt.plot([box1[0]-int(box1[2]/2), box1[0]+int(box1[2]/2), box1[0]+int(box1[2]/2), box1[0]-int(box1[2]/2), box1[0]-int(box1[2]/2)],
         [box1[1]-int(box1[3]/2), box1[1]-int(box1[3]/2), box1[1]+int(box1[3]/2), box1[1]+int(box1[3]/2), box1[1]-int(box1[3]/2)], color='red')
plt.plot([box2[0]-int(box2[2]/2), box2[0]+int(box2[2]/2), box2[0]+int(box2[2]/2), box2[0]-int(box2[2]/2), box2[0]-int(box2[2]/2)],
         [box2[1]-int(box2[3]/2), box2[1]-int(box2[3]/2), box2[1]+int(box2[3]/2), box2[1]+int(box2[3]/2), box2[1]-int(box2[3]/2)], color='green')
plt.plot([box3[0]-int(box3[2]/2), box3[0]+int(box3[2]/2), box3[0]+int(box3[2]/2), box3[0]-int(box3[2]/2), box3[0]-int(box3[2]/2)],
         [box3[1]-int(box3[3]/2), box3[1]-int(box3[3]/2), box3[1]+int(box3[3]/2), box3[1]+int(box3[3]/2), box3[1]-int(box3[3]/2)], color='blue')
plt.plot([box4[0]-int(box4[2]/2), box4[0]+int(box4[2]/2), box4[0]+int(box4[2]/2), box4[0]-int(box4[2]/2), box4[0]-int(box4[2]/2)], 
         [box4[1]-int(box4[3]/2), box4[1]-int(box4[3]/2), box4[1]+int(box4[3]/2), box4[1]+int(box4[3]/2), box4[1]-int(box4[3]/2)], color='yellow')
plt.plot([box5[0]-int(box5[2]/2), box5[0]+int(box5[2]/2), box5[0]+int(box5[2]/2), box5[0]-int(box5[2]/2), box5[0]-int(box5[2]/2)],
         [box5[1]-int(box5[3]/2), box5[1]-int(box5[3]/2), box5[1]+int(box5[3]/2), box5[1]+int(box5[3]/2), box5[1]-int(box5[3]/2)], color='cyan')
plt.plot([box6[0]-int(box6[2]/2), box6[0]+int(box6[2]/2), box6[0]+int(box6[2]/2), box6[0]-int(box6[2]/2), box6[0]-int(box6[2]/2)],
         [box6[1]-int(box6[3]/2), box6[1]-int(box6[3]/2), box6[1]+int(box6[3]/2), box6[1]+int(box6[3]/2), box6[1]-int(box6[3]/2)], color='magenta')
plt.savefig('boxes.png',dpi=300)
plt.close()

# cut out the boxes and save them as separate FITS files over a time andw wavlegnth

box1_img = img[box1[1]-int(box1[3]/2):box1[1]+int(box1[3]/2), box1[0]-int(box1[2]/2):box1[0]+int(box1[2]/2)]
bx1=d_cube[scan, stokes, tun, box1[1]-int(box1[3]/2):box1[1]+int(box1[3]/2), box1[0]-int(box1[2]/2):box1[0]+int(box1[2]/2)]
plt.imshow(bx1, cmap='gray',origin='lower')
plt.savefig('box1.png',dpi=300)
plt.close()

lc_folder='../results/sst_events_lc'
sum_box1=[]

# for box, name in zip([box1, box2, box3, box4, box5, box6], ['box1', 'box2', 'box3', 'box4', 'box5', 'box6']):
#     bx=d_cube[:, stokes, :, box[1]-int(box[3]/2):box[1]+int(box[3]/2), box[0]-int(box[2]/2):box[0]+int(box[2]/2)]
#     # save the light curve as a FITS file
#     hdu = fits.PrimaryHDU(bx)
#     hdu.header['BOX'] = name
#     hdu.header['XC'] = box[0]
#     hdu.header['YC'] = box[1]
#     hdu.header['W'] = box[2]
#     hdu.header['H'] = box[3]
#     hdu.writeto(f'{lc_folder}/{name}_lc.fits', overwrite=True)
#     print(f'Saved light curve for {name} to {lc_folder}/{name}_lc.fits')

for box, name in zip([box1, box2, box3, box4, box5, box6], ['box1', 'box2', 'box3', 'box4', 'box5', 'box6']):
    box_lc = []
    for t in range(t_scan):
        w_lc=[]
        w_lc.append(dates[t, 0])  # append the observation time for the first wavelength
        for w in range(t_tun):
            box_img = d_cube[t, stokes, w, box[1]-int(box[3]/2):box[1]+int(box[3]/2), box[0]-int(box[2]/2):box[0]+int(box[2]/2)]
            obstime = dates[t, w]
            box_total = np.sum(box_img)
            w_lc.append(box_total)
            # os.makedirs(f'{lc_folder}/{name}/{w}', exist_ok=True)
            # fig=plt.figure(figsize=(5, 5))
            # plt.imshow(box_img, cmap='gray',origin='lower')
            # plt.title(f'{name}: {obstime}')
            # plt.savefig(f'{lc_folder}/{name}/{w}/{name}_t{t}_w{w}_img.png', dpi=300)
            # plt.close()
            # fig.clear()
        box_lc.append(w_lc)
        print(f'Light curve done for {name} at time {t} / {t_scan}')
    columns = ['Time'] + [f'w{w}' for w in range(t_tun)]
    pd.DataFrame(box_lc, columns=columns).to_csv(f'{lc_folder}/{name}/{name}_lc.csv', index=False)

            