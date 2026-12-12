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

Path='/media/adithya/Adi_disk4/High_res_flare/Event2/data/hmi/cont'
#Path='/media/adithya/Adi_disk4/SUIT_flare_work/case4_jul10/data/aia/cut_outs/1700_cutouts'


star_time=Time('2024-06-04T07:00:00', scale='utc', format='isot')
end_time=Time('2024-06-04T09:30:00', scale='utc', format='isot')


# xc=-429
# yc=-307

x1=-70
y1=-425
x2=306
y2=-211

bottom_left = SkyCoord(x1*u.arcsec, y1*u.arcsec, obstime=star_time, observer="earth", frame="helioprojective")
top_right = SkyCoord(x2*u.arcsec, y2 *u.arcsec, obstime=star_time, observer="earth", frame="helioprojective")

#start_time = Time('2012-09-24T14:56:03', scale='utc', format='isot')
#bottom_left = SkyCoord(-300*u.arcsec, -175*u.arcsec, obstime=start_time, observer="earth", frame="helioprojective")
#top_right = SkyCoord(50*u.arcsec, 200*u.arcsec, obstime=start_time, observer="earth", frame="helioprojective")

cutout = a.jsoc.Cutout(bottom_left, top_right=top_right, tracking=True)

#jsoc_email =["adithyabhattsringeri@gmail.com"]#adithya1@atulbhats.com

# series = a.jsoc.Series('aia.lev1_uv_24s')# 
# wvlth  = a.Wavelength(1700 * u.angstrom)

series = a.jsoc.Series('hmi.ic_45s')
# series = a.jsoc.Series('hmi.M_45s')

query = Fido.search(a.Time(star_time,end_time),series,a.jsoc.Notify("adithyabhattsringeri@gmail.com"),cutout,) #a.
# query = Fido.search(a.Time(star_time,end_time),series,a.jsoc.Notify("adithyabhattsringeri@gmail.com")) #FD image
print(query)

files = Fido.fetch(query,path=Path)

# files.sort()
# sequence = sunpy.map.Map(files, sequence=True)

# fig = plt.figure()
# ax = fig.add_subplot(projection=sequence.maps[0])
# ani = sequence.plot(axes=ax, norm=ImageNormalize(vmin=0, vmax=5e3, stretch=SqrtStretch()))
# #plt.savefig('movie.gif')
# plt.show()