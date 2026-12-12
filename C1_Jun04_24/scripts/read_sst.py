from astropy.io import fits
import sunpy.map
import matplotlib.pyplot as plt
import astropy.units as u
from astropy.coordinates import SkyCoord
from sunpy.coordinates import frames
from astropy.wcs import WCS
import numpy as np

hdul = fits.open("/media/adi/Adi_hdd5/High_res_flare_study/C1_Jun04_24/data/sst/nb_6173_2024_06_04T07_45.fits")
hdr = hdul[0].header
w = WCS(hdr, fobj=hdul)          # fobj needed for -TAB
# print(w)                         # check axis types

scan, stokes, tun = 0, 0, 1
img = hdul[0].data[scan, stokes, tun]
ny, nx = img.shape
units = w.world_axis_units

world = w.wcs_pix2world(np.array([
    [(nx-1)/2,     (ny-1)/2,     tun, stokes, scan],
    [(nx-1)/2 + 1, (ny-1)/2,     tun, stokes, scan],
    [(nx-1)/2,     (ny-1)/2 + 1, tun, stokes, scan]]), 0)

xc, yc = world[0, 0], world[0, 1]            # CUNIT = arcsec already
lon_x, lat_x = world[1, :2] - world[0, :2]   # one step in x
lon_y, lat_y = world[2, :2] - world[0, :2]   # one step in y
sx, sy = np.hypot(lon_x, lat_x), np.hypot(lon_y, lat_y)
print(xc, yc, sx, sy, np.degrees(np.arctan2(lat_x, lon_x)))

dx = ((world[1, 0] - world[0, 0]) * u.Unit(units[0])).to(u.arcsec).value
dy = ((world[2, 1] - world[0, 1]) * u.Unit(units[1])).to(u.arcsec).value
scale = np.hypot(dx, dy)          # arcsec/pixel
print(xc, yc, scale)

to_as = lambda v, i: (v * u.Unit(units[i])).to_value(u.arcsec)

pc = np.array([[lon_x/sx, lon_y/sy],
               [lat_x/sx, lat_y/sy]])
print(pc, np.degrees(np.arctan2(lat_x, lon_x)))   # rotation angle, deg
dates = hdul["VAR-EXT-DATE-AVG"].data[0][0]
print(dates,'----')
dates = np.array(dates).reshape(81, 13)      # verify order: print(dates[:2])
obstime = dates[scan, tun]
print(obstime)
ref = SkyCoord(xc*u.arcsec, yc*u.arcsec, obstime=obstime,
               observer="earth", frame=frames.Helioprojective)
new_hdr = sunpy.map.make_fitswcs_header(
    img, ref,
    reference_pixel=[(nx-1)/2, (ny-1)/2]*u.pix,
    scale=[sx, sy]*u.arcsec/u.pix,
    rotation_matrix=pc,
    instrument="CRISP", observatory="SST",
)
m = sunpy.map.Map(img, new_hdr) 
# m.save("/media/adi/Adi_hdd5/High_res_flare_study/C1_Jun04_24/data/sst/nb_6173_2024_06_04T07_45_w1_t1.fits", overwrite=True)
m.peek()
