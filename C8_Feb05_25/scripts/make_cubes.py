from pathlib import Path

import numpy as np
from astropy.io import fits
import astropy.units as u

import sunpy.map
from sunpy.coordinates import Helioprojective, SphericalScreen, propagate_with_solar_surface

# Folder containing HMI FITS files
input_dir = Path("../data/hmi/sharp_45/")
files = sorted(input_dir.glob("*.continuum.fits"))
# files = sorted(input_dir.glob("*.magnetogram.fits"))
print(f"Found {len(files)} FITS files in {input_dir}")
# Read maps
maps = [sunpy.map.Map(f) for f in files]
# Reference map (first image)
reference = maps[0]
aligned_maps = []

for m in maps:
    # Differentially derotate onto reference observation time
    with propagate_with_solar_surface():
        aligned = m.reproject_to(reference.wcs)
    aligned_maps.append(aligned)
# Make cube
cube = np.stack([m.data.astype(np.float32) for m in aligned_maps])

# Save cube
hdu = fits.PrimaryHDU(cube)
hdu.header["NAXIS"] = 3
hdu.header["NAXIS1"] = cube.shape[2]
hdu.header["NAXIS2"] = cube.shape[1]
hdu.header["NAXIS3"] = cube.shape[0]
hdu.writeto("../results/HMI_cont_derotated_cube.fits", overwrite=True)

# files = sorted(input_dir.glob("*.continuum.fits"))
files = sorted(input_dir.glob("*.magnetogram.fits"))
print(f"Found {len(files)} FITS files in {input_dir}")
# Read maps
maps = [sunpy.map.Map(f) for f in files]

# Reference map (first image)
reference = maps[0]

aligned_maps = []
for m in maps:
    # Differentially derotate onto reference observation time
    with propagate_with_solar_surface():
        aligned = m.reproject_to(reference.wcs)
    aligned_maps.append(aligned)

# Make cube
cube = np.stack([m.data.astype(np.float32) for m in aligned_maps])

# Save cube
hdu = fits.PrimaryHDU(cube)
hdu.header["NAXIS"] = 3
hdu.header["NAXIS1"] = cube.shape[2]
hdu.header["NAXIS2"] = cube.shape[1]
hdu.header["NAXIS3"] = cube.shape[0]
hdu.writeto("../results/HMI_mag_derotated_cube.fits", overwrite=True)