from astropy.io import fits
import sunpy.map
import matplotlib.pyplot as plt
import astropy.units as u
from astropy.coordinates import SkyCoord
from sunpy.coordinates import frames
from astropy.wcs import WCS
import numpy as np
from astropy.time import Time

hdul = fits.open("../data/sst/nb_8542_2024_06_17.fits", memmap=True)
hdr = hdul[0].header
w = WCS(hdr, fobj=hdul)          # fobj needed for -TAB
# print(hdul.info())                         # check axis types
t_scan, t_stokes, t_tun, t_y, t_x = hdul[0].data.shape #total scan,stockes,and wavelengnths and the image size
scan, stokes, tun = 0, 0, 1

img = hdul[0].data[scan, stokes, tun] # order: (scan, stokes, tun, y, x) filipped compared to header due to numpy
ny, nx = img.shape
units = w.world_axis_units

world = w.wcs_pix2world(np.array([
    [(nx-1)/2,     (ny-1)/2,     tun, stokes, scan],
    [(nx-1)/2 + 1, (ny-1)/2,     tun, stokes, scan],
    [(nx-1)/2,     (ny-1)/2 + 1, tun, stokes, scan]]), 0)


xc, yc = world[0, 0], world[0, 1]            # CUNIT = arcsec already
print('Reference pixel:', xc, yc)
lon_x, lat_x = world[1, :2] - world[0, :2]   # one step in x
lon_y, lat_y = world[2, :2] - world[0, :2]   # one step in y
sx, sy = np.hypot(lon_x, lat_x), np.hypot(lon_y, lat_y)
# print('Scale:', sx, sy)
# print(xc, yc, sx, sy, np.degrees(np.arctan2(lat_x, lon_x)))
dates = hdul["VAR-EXT-DATE-AVG"].data[0][0]
dates = np.array(dates).reshape(t_scan, t_tun)      # verify order: print(dates[:2])
obstime = dates[scan, tun]
print(obstime)
obstime = Time(obstime)
ref = SkyCoord(xc*u.arcsec, yc*u.arcsec, obstime=obstime,observer="earth", frame=frames.Helioprojective)
new_hdr = sunpy.map.make_fitswcs_header(
    img, ref,
    reference_pixel=[(nx-1)/2, (ny-1)/2]*u.pix,
    scale=[sx, sy]*u.arcsec/u.pix,
    instrument="CRISP", observatory="SST")
m = sunpy.map.Map(img, new_hdr) 
m.save("nb_8542_2024_06_17_w1_t1.fits", overwrite=True)
m.peek()
