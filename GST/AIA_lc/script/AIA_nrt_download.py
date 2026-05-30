import requests
import os
from datetime import datetime, timedelta
import wget

start = datetime(2026, 4, 29, 18, 0, 0)
end   = datetime(2026, 4, 29, 18, 15, 0)

outdir = "aia_data"
os.makedirs(outdir, exist_ok=True)

def build_url(t, wavelength=171):
    base = "http://jsoc.stanford.edu/data/aia/synoptic/nrt" #AIA20110713_0600_0094.fits

    return (
        f"{base}/"
        f"{t.year}/{t.month:02d}/{t.day:02d}/"
        f"H{t.hour:02d}00/"
        f"aia.lev1_uv_12s."
        f"{t.strftime('%Y-%m-%dT%H_%M_%SZ')}."
        f"{wavelength}.image_lev1.fits"
    )
times = []
t = start
while t <= end:
    times.append(t)
    t += timedelta(seconds=24)

for t in times:
    url = build_url(t, wavelength=1600)
    print(url)
    fname = url.split("/")[-1]

    try:
        r = requests.get(url, timeout=10)
        # filename = wget.download(aia_fname, out=fl_dir)

        if r.status_code == 200:
            with open(os.path.join(outdir, fname), "wb") as f:
                f.write(r.content)
            print("Downloaded:", fname)
        else:
            print("Missing:", fname)

    except Exception as e:
        print("Error:", fname, e)