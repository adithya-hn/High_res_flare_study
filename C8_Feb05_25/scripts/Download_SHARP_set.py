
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

dwld_fpath = '../data/hmi/sharp'

os.makedirs(dwld_fpath, exist_ok=True)
email_id = 'adithya.mcnsmpl2023@learner.manipal.edu'

start_time = '2025-02-05 14:00:00'
end_time =   '2025-02-05 16:45:00'
Harp_num=12667
except_fl=[]

series = a.jsoc.Series('hmi.sharp_cea_720s')
t1=Time(start_time)  #ts_str-timedelta(hours=6.5)
t2=Time(end_time)    #ts_str-timedelta(hours=1)


try:
    result = Fido.search(a.Time(t1, t2),series,a.jsoc.PrimeKey("HARPNUM", Harp_num),a.jsoc.Notify(email_id))
    dwld_fl= Fido.fetch(result,path=dwld_fpath,overwrite=True)
except:
    # except_fl.append(time)
    print('----')
    print("==> Exception: ")
    pass

print(f"Task Completed")
