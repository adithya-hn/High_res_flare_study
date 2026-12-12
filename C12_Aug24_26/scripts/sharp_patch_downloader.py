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
dwld_fpath='../data/hmi/sharp'
result = Fido.search(
    a.Time("2026-08-24 16:00:00", "2026-08-24 20:00:00"),
    # a.Sample(1*u.hour),
    a.jsoc.Series("hmi.sharp_720s"),
    a.jsoc.PrimeKey("HARPNUM", 15039),
    a.jsoc.Notify('hnadithyasringeri@gmail.com'),
    a.jsoc.Segment('magnetogram') | a.jsoc.Segment("continuum"),)
print(result)
dwld_fl= Fido.fetch(result,path=dwld_fpath,overwrite=False)


