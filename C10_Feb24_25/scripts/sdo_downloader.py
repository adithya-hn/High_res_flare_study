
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
import pandas as pd
client = drms.Client()

Path='../data/aia/1600'

case_id=10
df_=pd.read_csv('../../case_details.csv')
df=df_.loc[df_['case']==case_id]

star_time=Time(df['obs_start'].values[0], scale='utc', format='isot')
end_time= Time(df['obs_end'].values[0], scale='utc', format='isot')


series = a.jsoc.Series('aia.lev1_uv_24s')
wvlth  = a.Wavelength(1600 * u.angstrom)
query = Fido.search(a.Time(star_time,end_time),wvlth,series,a.jsoc.Notify("adithya.mcnsmpl2023@learner.manipal.edu")) #adithyabhattsringeri@gmail.com adithya1@atulbhats.com
print(query)
files = Fido.fetch(query,path=Path)
