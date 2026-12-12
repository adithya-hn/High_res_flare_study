from sunpy.net import Fido, attrs as a
import drms

# Create a JSOC client
client = drms.Client()

# 1. Define your query variables
series = 'hmi.sharp_cea_720s'
harpnum = 11297                # Replace with your target HARP ID
time_range = '2024.01.00_00:00:00_TAI/3d' # 1-day range

# 2. Query the metadata for USFLUX along with indexing keys
# The '[3770][2014.03.10_00:00:00_TAI/1d]' matches the JSOC record naming convention
query_string = f"{series}[{harpnum}][{time_range}]"
keys = ['T_REC', 'HARPNUM', 'USFLUX']

# 3. Fetch the metadata table
df, segments = client.query(query_string, key=keys)

print(df.head())
df.to_csv('usflux_data.csv', index=False)