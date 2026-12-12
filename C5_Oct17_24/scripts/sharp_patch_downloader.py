"""
@Author      : Adithya H N
@Created On  : 2026-08-13
@Last Updated: 2026-08-13
@Project     : High res flare precursors
@Submodule    : Delta spot detector; SHARP data downloader
@Version     : 1.0

@Description
-----------

"""

import os
import matplotlib.pyplot as plt
import astropy.units as u
import sunpy.map
from sunpy.net import Fido
from sunpy.net import attrs as a
dwld_fpath='../C5_Oct17_24/data/hmi/sharp'
os.makedirs(dwld_fpath,exist_ok=True)
result = Fido.search(
    a.Time("2024-10-17 18:30:00", "2024-10-17 21:30:00"),
    # a.Sample(1*u.hour),
    a.jsoc.Series("hmi.sharp_720s"),#| a.jsoc.Series("aia.lev1_uv_24s"),
    a.jsoc.PrimeKey("HARPNUM", 12071),
    a.jsoc.Notify('adithyabhattsringeri@gmail.com'),
    a.jsoc.Segment('magnetogram') | a.jsoc.Segment("continuum") | a.jsoc.Segment("image"),)
print(result)
dwld_fl= Fido.fetch(result,path=dwld_fpath,overwrite=False)


