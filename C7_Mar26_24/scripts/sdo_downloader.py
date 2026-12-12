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

Path='../data/aia/1600'


star_time=Time('2024-03-26T16:30:00', scale='utc', format='isot')
end_time= Time('2024-03-26T19:15:00', scale='utc', format='isot')


series = a.jsoc.Series('aia.lev1_uv_24s')
wvlth  = a.Wavelength(1600 * u.angstrom)
query = Fido.search(a.Time(star_time,end_time),wvlth,series,a.jsoc.Notify("adithyabhattsringeri@gmail.com")) #a. "adithya1@atulbhats.com"
print(query)
files = Fido.fetch(query,path=Path)
