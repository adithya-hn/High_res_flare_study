
import requests
from bs4 import BeautifulSoup
import pandas as pd
import re

url = "https://www.prl.res.in/~usodataarchive/mast_folders/20251110/20251110.html"

response = requests.get(url)
soup = BeautifulSoup(response.text, "html.parser")

text = soup.get_text("\n")

# Split into sets
set_blocks = re.split(r'Set-\s*\d+', text)
set_numbers = re.findall(r'Set-\s*(\d+)', text)

results = []

for i, block in enumerate(set_blocks[1:]):
    set_no = set_numbers[i]

    def extract(pattern):
        match = re.search(pattern, block)
        return match.group(1) if match else None

    def extract_two(pattern):
        match = re.search(pattern, block)
        return (match.group(1), match.group(2)) if match else (None, None)

    start = extract(r'Starting time.*?(\d{2}:\d{2}:\d{2})')
    end = extract(r'Ending time.*?(\d{2}:\d{2}:\d{2})')
    nimg = extract(r'Number of images\s*(\d+)')

    g_exp = extract(r'Gband exposure time.*?(\d+)')
    h_exp = extract(r'Halpha exposure time.*?(\d+)')

    loc_x, loc_y = extract_two(r'Location on disk.*?([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)')

    g_size_x, g_size_y = extract_two(r'Gband Image Size.*?(\d+)\s+(\d+)')
    h_size_x, h_size_y = extract_two(r'Halpha Image Size.*?(\d+)\s+(\d+)')

    plate_x, plate_y = extract_two(r'Plate Scale.*?([\d\.]+)\s+([\d\.]+)')

    observer = extract(r'Observers\s*-\s*(.*)')

    results.append([
        "20251110",
        set_no,
        start,
        end,
        int(nimg) if nimg else None,
        int(g_exp) if g_exp else None,
        int(h_exp) if h_exp else None,
        float(loc_x) if loc_x else None,
        float(loc_y) if loc_y else None,
        int(g_size_x) if g_size_x else None,
        int(g_size_y) if g_size_y else None,
        int(h_size_x) if h_size_x else None,
        int(h_size_y) if h_size_y else None,
        float(plate_x) if plate_x else None,
        float(plate_y) if plate_y else None,
        observer
    ])

columns = [
    "Date", "Set",
    "Start_time", "End_time", "N_images",
    "Gband_exp_ms", "Halpha_exp_ms",
    "Loc_X_arcsec", "Loc_Y_arcsec",
    "Gband_Nx", "Gband_Ny",
    "Halpha_Nx", "Halpha_Ny",
    "Plate_X", "Plate_Y",
    "Observer"
]

df = pd.DataFrame(results, columns=columns)

print(df)
df.to_csv("mast_full_observation_table.csv", index=False)

# import requests
# from bs4 import BeautifulSoup
# import pandas as pd
# import re

# url = "https://www.prl.res.in/~usodataarchive/mast_folders/20251110/20251110.html"

# response = requests.get(url)
# soup = BeautifulSoup(response.text, "html.parser")

# text = soup.get_text("\n")  # get full page text

# # Split by sets
# sets = re.split(r'Set-\s*\d+', text)

# results = []

# # Find all set numbers
# set_numbers = re.findall(r'Set-\s*(\d+)', text)

# for i, block in enumerate(sets[1:]):  # skip first empty split
#     set_no = set_numbers[i]

#     start = re.search(r'Starting time.*?(\d{2}:\d{2}:\d{2})', block)
#     end = re.search(r'Ending time.*?(\d{2}:\d{2}:\d{2})', block)
#     nimg = re.search(r'Number of images\s*(\d+)', block)

#     results.append([
#         "20251110",
#         set_no,
#         start.group(1) if start else None,
#         end.group(1) if end else None,
#         int(nimg.group(1)) if nimg else None
#     ])

# df = pd.DataFrame(results, columns=[
#     "Date", "Set", "Start_time", "End_time", "N_images"
# ])

# print(df)
# df.to_csv("mast_correct_obs.csv", index=False)

# df.columns = ["Start", "End", "Images", "Filter", "Other"]

# # Example cleaning
# df["Start"] = pd.to_datetime(df["Start"], errors='coerce')
# df["End"] = pd.to_datetime(df["End"], errors='coerce')
# df["Images"] = pd.to_numeric(df["Images"], errors='coerce')

# dates = ["20251110", "20251111", "20251107"]

# all_data = []

# for d in dates:
#     url = f"https://www.prl.res.in/~usodataarchive/mast_folders/{d}/{d}.html"
#     try:
#         response = requests.get(url)
#         soup = BeautifulSoup(response.text, "html.parser")

#         table = soup.find("table")
#         rows = table.find_all("tr")

#         for row in rows:
#             cols = [col.get_text(strip=True) for col in row.find_all("td")]
#             if cols:
#                 cols.insert(0, d)  # add date
#                 all_data.append(cols)

#     except:
#         print(f"Skipping {d}")

# df = pd.DataFrame(all_data)
# df.to_csv("mast_all_observations.csv", index=False)