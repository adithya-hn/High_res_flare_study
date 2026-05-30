import requests
from bs4 import BeautifulSoup
import pandas as pd
import re
from tqdm import tqdm
from astropy.time import Time

base_url = "https://www.prl.res.in/~usodataarchive/mast_folders"

# -------------------------
# Step 1: Get all dates
# -------------------------
response = requests.get("https://www.prl.res.in/~usodataarchive/")
soup = BeautifulSoup(response.text, "html.parser")

date_links = []

for link in soup.find_all("a"):
    href = link.get("href")

    if href and re.search(r'\d{8}\.html', href):
        date = re.search(r'(\d{8})', href).group(1)
        date_links.append(date)

date_links = sorted(set(date_links))

print(f"Found {len(date_links)} dates")

# -------------------------
# Step 2: Parser function
# -------------------------
def parse_date(date):
    url = f"{base_url}/{date}/{date}.html"
    # print(url)

    try:
        response = requests.get(url, timeout=10)
        soup = BeautifulSoup(response.text, "html.parser")
        text = soup.get_text("\n")

        set_blocks = re.split(r'Set-\s*\d+', text)
        set_numbers = re.findall(r'Set-\s*(\d+)', text)

        results = []

        for i, block in enumerate(set_blocks[1:]):
            set_no = set_numbers[i]

            def extract(pattern):
                m = re.search(pattern, block)
                return m.group(1) if m else None

            def extract_two(pattern):
                m = re.search(pattern, block)
                return (m.group(1), m.group(2)) if m else (None, None)

            start = extract(r'Starting time.*?(\d{2}:\d{2}:\d{2})')
            end = extract(r'Ending time.*?(\d{2}:\d{2}:\d{2})')
            nimg = extract(r'Number of images\s*(\d+)')

            g_exp = extract(r'Gband exposure time.*?(\d+)')
            h_exp = extract(r'Halpha exposure time.*?(\d+)')

            loc_x, loc_y = extract_two(r'Location on disk.*?([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)')
            date_iso = f"{date[:4]}-{date[4:6]}-{date[6:]}"
            t_start=Time(f"{date_iso} {start}", format="iso")
            t_end= Time(f"{date_iso} {end}", format="iso")
            results.append([
                date, set_no, t_start.isot, t_end.isot,
                int(nimg) if nimg else None,
                int(g_exp) if g_exp else None,
                int(h_exp) if h_exp else None,
                float(loc_x) if loc_x else None,
                float(loc_y) if loc_y else None,
                url
            ])

        return results

    except Exception as e:
        print(f"Skipping {date}: {e}")
        return []

# -------------------------
# Step 3: Loop all dates
# -------------------------
all_data = []

for d in tqdm(date_links):
    all_data.extend(parse_date(d))

# -------------------------
# Step 4: Save
# -------------------------
columns = [
    "Date", "Set",
    "Start_time", "End_time",
    "N_images",
    "Gband_exp_ms", "Halpha_exp_ms",
    "Loc_X_arcsec", "Loc_Y_arcsec","URL"
]

df = pd.DataFrame(all_data, columns=columns)

df.to_csv("mast_full_archive.csv", index=False)

print("Saved: mast_full_archive.csv")

