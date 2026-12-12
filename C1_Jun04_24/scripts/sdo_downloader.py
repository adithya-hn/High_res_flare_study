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

Path='/media/adithya/Adi_disk4/High_res_flare/C1_Jun04_24/data/hmi/mag_FD'


star_time=Time('2024-06-04T07:00:00', scale='utc', format='isot')
end_time= Time('2024-06-04T09:30:00', scale='utc', format='isot')


series = a.jsoc.Series('aia.lev1_uv_24s')
# wvlth  = a.Wavelength(6173 * u.angstrom)
query = Fido.search(a.Time(star_time,end_time),series,a.jsoc.Notify("adithya1@atulbhats.com")) #a. "adithya1@atulbhats.com"
print(query)
files = Fido.fetch(query,path=Path)
