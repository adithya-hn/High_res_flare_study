

"""
@Author      : Adithya H N
@Created On  : 2026-12-22
@Last Updated: 2026-12-22
@Project     : High_res_flare_precursor
@Version     : 2.0

@Description
-----------
Brief description:
Script to download the SHARP data for the any case from master case log file
automated to downlaod for any case data download with the case ID
"""


import os
import timeit
import numpy as np
import shutil
import matplotlib.pyplot as plt
import drms
import sunpy.map
from sunpy.net import attrs as a  
from datetime import datetime, timedelta
import requests
import re
from sunpy.net import Fido
from astropy import units as u
import sunpy.net.jsoc as jsoc
from sunpy.net import attrs as a
from itertools import repeat
import pandas as pd
from tqdm import tqdm
import requests
from bs4 import BeautifulSoup
import platform
from tqdm import tqdm
from astropy.time import Time
import pathlib

client = drms.Client()

case_id=10
df_=pd.read_csv('../../case_details.csv')

df=df_.loc[df_['case']==case_id]
dwld_fpath = '../data/hmi/sharp'
os.makedirs(dwld_fpath, exist_ok=True)
email_id =df_.loc[2,'email'] #'adithyabhattsringeri@gmail.com'

t1 = Time(df['obs_start'].values[0], scale='utc', format='isot')
t2 = Time(df['obs_end'].values[0], scale='utc', format='isot')
Harp_num=df['harp'].values[0]
except_fl=[]
series = a.jsoc.Series('hmi.sharp_cea_720s')
print(f'Downloading SHARP data for case #:{case_id} between {t1} - {t2} ||  HARP: {Harp_num}')

try:
    result = Fido.search(a.Time(t1, t2),series,a.jsoc.PrimeKey("HARPNUM", Harp_num),a.jsoc.Notify(email_id))
    dwld_fl= Fido.fetch(result,path=dwld_fpath,overwrite=True)
except:
    # except_fl.append(time)
    print('----')
    print("==> Exception: ")
    pass

print(f"Task Completed")
