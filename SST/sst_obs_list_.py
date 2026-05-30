


import requests
from bs4 import BeautifulSoup
import pandas as pd
import re
from astropy.io import fits
import requests
from io import BytesIO

base_url = "https://dubshen.astro.su.se/sst_archive/observations/{}"

results = []


def get_crval_from_fits(fits_url):
    try:
        r = requests.get(fits_url, timeout=15)
        hdul = fits.open(BytesIO(r.content))

        hdr = hdul[0].header

        crval1 = hdr.get("CRVAL1A")
        crval2 = hdr.get("CRVAL2A")

        return crval1, crval2

    except:
        return None, None

# Loop backward from highest ID
for obs_id in range(710, 708, -1):
    url = base_url.format(obs_id)

    try:
        r = requests.get(url, timeout=10)

        if r.status_code != 200:
            continue

        soup = BeautifulSoup(r.text, "html.parser")
        text = soup.get_text("\n")

        def extract(pattern):
            m = re.search(pattern, text)
            return m.group(1).strip() if m else None
        
        # Find FITS or header link
        fits_link = None

        for a in soup.find_all("a"):
            href = a.get("href")
            if href and (".fits" in href.lower() or "header" in href.lower()):
                fits_link = href
                break

        # Make absolute URL if needed
        if fits_link and not fits_link.startswith("http"):
            fits_link = "https://dubshen.astro.su.se" + fits_link

        # Extract CRVALs
        crval1, crval2 = get_crval_from_fits(fits_link) if fits_link else (None, None)
        print(crval1,crval2)
        # --- TIME ---
        start = extract(r'Started\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})')
        end   = extract(r'Ended\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})')
        duration = extract(r'Total duration:\s*([^\n]+)')

        # --- OTHER FIELDS ---
        instrument = extract(r'Instrument:\s*([^\n]+)')
        spectral   = extract(r'Spectral line\(s\):\s*([^\n]+)')
        observer   = extract(r'Observer\(s\):\s*([^\n]+)')
        scans      = extract(r'Scans:\s*(\d+)')
        polar      = extract(r'Polarimetric:\s*([^\n]+)')
        cadence    = extract(r'Average cadence:\s*([^\n]+)')
        status     = extract(r'Release status:\s*([^\n]+)')

        results.append([
        obs_id,
        start,
        end,
        duration,
        instrument,
        spectral,
        observer,
        int(scans) if scans else None,
        polar,
        cadence,
        status, #
        url,
        crval1,  
        crval2
        
        ])

        print(f"Done {obs_id}")

    except Exception as e:
        print(f"Skipping {obs_id}: {e}")

# Create dataframe
columns = [
    "Obs_ID",
    "Start_time",
    "End_time",
    "Duration",
    "Instrument",
    "Spectral_line",
    "Observer",
    "Scans",
    "Polarimetric",
    "Cadence",
    "Release_status",
    "URL",
    "CRVAL1A",
    "CRVAL2A"
]

df = pd.DataFrame(results, columns=columns)

df.to_csv("sst_observations_.csv", index=False)