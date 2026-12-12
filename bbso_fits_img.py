"""
@Author      : Adithya H N
@Created On  : 2026-05-05
@Last Updated: 2026-05-05
@Project     : Hi_res_pre_flare_study
@Version     : 1.0

@Description
-----------
Brief description: Make image of GST VIS images.

"""

import sunpy.map as smap
import glob
from astropy.io import fits
import numpy as np
import matplotlib.pyplot as plt
import os
from sunpy.coordinates import get_earth
from astropy.time import Time
import astropy.units as u
from sunpy.map import MapSequence


#---------------------------
data_dir='/media/adi/Seagate Backup Plus Drive/Adithya_HN/High_res_flare_study/tio_gst_20260824_1640_2250_TWCUBA/ja4/2026/08/24/26aug24_pcosr'
#---------------------------
os.makedirs('imgs',exist_ok=True)
fls=glob.glob(data_dir+'/*.fts')

print('Total number of fils found: ', len(fls))

for i in range(len(fls)):
    data=fits.open(fls[i])
    img=data[0].data
    head=data[0].header
    fname=os.path.basename(fls[i])
    # plt.imshow(img,cmap='gray',origin='lower')
    # plt.colorbar()

    # plt.savefig(f'Tio_imgs/{i}.png',bbox_inches='tight', pad_inches=0,dpi=300)
    # plt.close()

    if fname[7:8]=='b':
        dl=-int(fname[9:10])/1e1
    if fname[7:8]=='r':
        dl=int(fname[9:10])/1e1
    # print(fname[7:8],fname[8:11],dl)

    # dl=-0.8
    dt=head['DATE-OBS']
    tm=head['TIME-OBS']
    date_obs=f'{dt}T{tm}'
    print(date_obs)
    
    observer = get_earth(Time(date_obs))

    meta = {
        "telescop": head['telescop'],
        "instrume": head['instrume'],
        "origin": head['origin'],
        # "wavelnth": 6563+dl,
        # "waveunit": "Angstrom",

        "date-obs": date_obs,

        # Reference pixel (center)
        "crpix1": head['crpix1'],
        "crpix2": head['crpix2'],
        "crval1": head['crval1'],
        "crval2": head['crval2'],
        "exposure": head['exposure'],
        # Plate scale
        "cdelt1": head['cdelt1'],
        "cdelt2": head['cdelt2'],
        "cunit1": "arcsec",
        "cunit2": "arcsec",
        "ctype1": head['ctype1'],
        "ctype2": head['ctype2'],#"HPLT-TAN",
        "crota1": head['crota1'],
        "crota2": head['crota2'],
        "solar_p": head['solar_p'],
        "o_bzero":  head['o_bzero'],

        "rsun_ref": 695700000.0,
        "rsun_obs": observer.radius.to_value(u.m),
        "dsun_obs": observer.radius.to_value(u.m),
        # "dsun_obs": observer.distance.to_value(u.m),
        "hgln_obs": observer.lon.to_value(u.deg),
        "hglt_obs": observer.lat.to_value(u.deg),
        "F_NAME":fname,
    }
    m = smap.Map(img, meta)
    m.save(f'fits_maps/{fname}.fits', overwrite=True)
    m.plot(vmin=0,vmax=55000)
    plt.colorbar()
    plt.savefig(f'imgs/{fname}.png',dpi=300)
    plt.close()
    # map=smap.Map(fls[i])
