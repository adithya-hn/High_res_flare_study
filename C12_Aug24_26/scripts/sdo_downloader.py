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
os.makedirs(Path, exist_ok=True)

star_time=Time('2026-08-24T16:00:00', scale='utc', format='isot')
end_time= Time('2026-08-24T20:00:00', scale='utc', format='isot')


series = a.jsoc.Series('aia.lev1_uv_24s')
wvlth  = a.Wavelength(1600 * u.angstrom)
query = Fido.search(a.Time(star_time,end_time),wvlth,series,a.jsoc.Notify("adithya.mcnsmpl2023@learner.manipal.edu")) #a. "adithya1@atulbhats.com"
print(query)
files = Fido.fetch(query,path=Path)
