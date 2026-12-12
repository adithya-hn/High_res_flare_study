import os

import matplotlib.pyplot as plt
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.visualization import ImageNormalize, SqrtStretch
import sunpy.coordinates  # NOQA
import sunpy.map
from sunpy.net import Fido
from sunpy.net import attrs as a
import drms
client = drms.Client()

Path='/media/adi/Adi_hdd5/High_res_flare_study/C3_Sep30_24/data/hmi/sharp_45'

star_time=Time('2024-09-30T08:00:00', scale='utc', format='isot')
end_time=Time('2024-09-30T11:00:00', scale='utc', format='isot')

x1=-250
y1=-300
x2=-100
y2=-200

bottom_left = SkyCoord(x1*u.arcsec, y1*u.arcsec, obstime=star_time, observer="earth", frame="helioprojective")
top_right = SkyCoord(x2*u.arcsec, y2 *u.arcsec, obstime=star_time, observer="earth", frame="helioprojective")

cutout = a.jsoc.Cutout(bottom_left, top_right=top_right, tracking=True)
series = a.jsoc.Series('hmi.ic_45s') |  a.jsoc.Series('hmi.M_45s')

query = Fido.search(a.Time(star_time,end_time),series,a.jsoc.Notify("adithyabhattsringeri@gmail.com"),cutout,) #a.
# query = Fido.search(a.Time(star_time,end_time),series,a.jsoc.Notify("adithyabhattsringeri@gmail.com")) #FD image
print(query)

files = Fido.fetch(query,path=Path,overwrite=True)

