"""
@Author      : Adithya H N
@Created On  : 2026-12-18
@Last Updated: 2026-12-18
@Project     : High res flare study
@Version     : 1.0

@Description
-----------
Brief description

Trying open HMI sharp maps
"""

from sunpy.map import Map



fmap=Map('/media/adi/Adi_hdd5/High_res_flare_study/C1_Jun04_24/data/hmi/sharp/hmi.sharp_720s.11297.20240601_002400_TAI.magnetogram.fits')
fmap.peek()