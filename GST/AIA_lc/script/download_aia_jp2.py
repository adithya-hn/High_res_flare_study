
"""
@Author      : Adithya H N
@Created On  : 2026-04-29
@Last Updated: 2026-04-29
@Project     : Hi_res_pre_flare_study
@Version     : 1.0

@Description
-----------
Brief description: Downlaod jp2 version image from AIA, high resolution 4k images, later it is converted to sunpy maps, 
quick and high cadence, high quality images are available here.
"""

from datetime import datetime

start = datetime(2026, 4, 28, 8, 2, 20)
end   = datetime(2026, 4, 28, 8, 7, 39)

import requests
from bs4 import BeautifulSoup

base_url = "https://jsoc1.stanford.edu/data/aia/images/2026/04/28/1600/"

r = requests.get(base_url)
soup = BeautifulSoup(r.text, "html.parser")

files = []

for link in soup.find_all("a"):
    href = link.get("href")
    if href and href.endswith(".jp2"):
        files.append(href)

print(f"Total files: {len(files)}")

from datetime import datetime

selected_files = []

for f in files:
    try:
        # extract datetime
        dt = datetime.strptime(f[:19], "%Y_%m_%d__%H_%M_%S")

        if start <= dt <= end:
            selected_files.append(f)

    except:
        continue

print(f"Selected files: {len(selected_files)}")

import os

outdir = "aia_1600_jp2"
os.makedirs(outdir, exist_ok=True)

for f in selected_files:
    url = base_url + f
    path = os.path.join(outdir, f)

    r = requests.get(url, stream=True)

    if r.status_code == 200:
        with open(path, "wb") as fp:
            for chunk in r.iter_content(1024):
                fp.write(chunk)
        print("Downloaded:", f)
    else:
        print("Failed:", f)