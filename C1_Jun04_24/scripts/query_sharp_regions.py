import drms
from datetime import datetime, timedelta
import pandas as pd

def sharps_at_time(dt, window_min=10, series='hmi.sharp_720s'):
    """
    List all SHARP regions (HARPNUM) present near a given datetime,
    with their location and basic properties.
    """
    c = drms.Client()

    t0 = (dt - timedelta(minutes=window_min)).strftime('%Y.%m.%d_%H:%M:%S_TAI')
    t1 = (dt + timedelta(minutes=window_min)).strftime('%Y.%m.%d_%H:%M:%S_TAI')

    # $ means "all HARPNUMs" in that time range
    query = f'{series}[][{t0}-{t1}]'

    keys = c.query(query, key=[
        'HARPNUM', 'T_REC', 'NOAA_AR', 'NOAA_ARS',
        'LAT_FWT', 'LON_FWT',      # flux-weighted centroid, heliographic (Stonyhurst)
        'AREA_ACR',                # area of strong-field pixels (Mm^2)
        'USFLUX'                   # total unsigned flux
    ])

    if keys.empty:
        print("No SHARP regions found in this window.")
        return keys

    # keep only the record nearest to dt for each HARPNUM (dedupe across the window)
    keys['T_REC_dt'] = pd.to_datetime(keys['T_REC'].str.replace('_TAI', ''),
                                       format='%Y.%m.%d_%H:%M:%S')
    keys['dt_diff'] = (keys['T_REC_dt'] - dt).abs()
    nearest = keys.loc[keys.groupby('HARPNUM')['dt_diff'].idxmin()]
    nearest = nearest.sort_values('HARPNUM').reset_index(drop=True)

    return nearest[['HARPNUM', 'NOAA_AR', 'NOAA_ARS', 'T_REC',
                     'LAT_FWT', 'LON_FWT', 'AREA_ACR', 'USFLUX']]


if __name__ == '__main__':
    dt = datetime(2024, 6, 4, 0, 0, 0)
    df = sharps_at_time(dt)
    print(f"{len(df)} SHARP region(s) found:\n")
    print(df.to_string(index=False))