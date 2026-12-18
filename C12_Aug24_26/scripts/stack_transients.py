"""
Stack the sparse AIA 1600 event-mask cube written by detect_transients_v2.py
over an arbitrary time range.

    from stack_transients import load_cube, stack, dense_cube
    cube = load_cube(".../results/aia_1600/event_mask_cube.npz")
    occ  = stack(cube, "2024-06-17T10:00", "2024-06-17T11:00")             # occurrence count
    frac = stack(cube, "2024-06-17T10:00", "2024-06-17T11:00", normalise=True)  # fraction of frames
    flux = stack(cube, "2024-06-17T10:00", "2024-06-17T11:00", weight="dn_s")   # summed DN/s
"""
import numpy as np
from astropy.time import Time
from sunpy.map import Map
import matplotlib.pyplot as plt
import numpy.ma as ma
import os
import astropy.units as u

def load_cube(path):
    d = np.load(path)
    print(d.items())
    cube = {k: d[k] for k in d.files}
    cube["times"] = Time(cube["times"].astype(str))
    cube["shape"] = tuple(int(s) for s in cube["shape"])
    return cube


def _select(cube, t0, t1, frame="ref"):
    """Frame ids in [t0, t1] and the matching pixel rows."""
    t0, t1 = Time(t0), Time(t1)
    fids = np.flatnonzero((cube["times"] >= t0) & (cube["times"] <= t1))
    rows = np.isin(cube["frame"], fids)
    y = cube[f"y_{frame}"].astype(np.int64)
    x = cube[f"x_{frame}"].astype(np.int64)
    rows &= y >= 0  # drop pixels not visible at the reference time
    return fids, rows, y, x


def stack(cube, t0, t1, frame="ref", weight=None, normalise=False):
    """
    2-D stack over [t0, t1].

    frame     : "ref" (co-rotated to the reference time, use this for stacking)
                or "nat" (native pixel grid; only meaningful for short ranges).
    weight    : None -> number of frames each pixel was in an event
                "dn_s" -> summed intensity of event pixels
    normalise : divide by the number of frames in the range (occurrence
                fraction for counts, time-averaged intensity for dn_s).
    """
    ny, nx = cube["shape"]
    fids, rows, y, x = _select(cube, t0, t1, frame)
    f = cube["frame"][rows].astype(np.int64)
    pix = y[rows] * nx + x[rows]

    # Several native pixels can land on one ref pixel: keep one per frame
    _, first = np.unique(f * (ny * nx) + pix, return_index=True)
    pix = pix[first]
    w = None if weight is None else cube[weight][rows][first].astype(np.float64)

    out = np.bincount(pix, weights=w, minlength=ny * nx).reshape(ny, nx)
    if normalise and fids.size:
        out = out / fids.size
    return out


def dense_cube(cube, t0, t1, frame="ref", ylim=None, xlim=None):
    """
    Boolean (t, y, x) cube for a time range, optionally cropped
    (e.g. ylim=(1000, 3000)). Keep it cropped: full-disc 4096^2 costs
    ~16 MB per frame. Useful for 3-D labelling / event lifetimes.
    """
    ny, nx = cube["shape"]
    y0, y1 = ylim or (0, ny)
    x0, x1 = xlim or (0, nx)
    fids, rows, y, x = _select(cube, t0, t1, frame)
    rows &= (y >= y0) & (y < y1) & (x >= x0) & (x < x1)
    t_idx = np.searchsorted(fids, cube["frame"][rows])
    out = np.zeros((fids.size, y1 - y0, x1 - x0), dtype=bool)
    out[t_idx, y[rows] - y0, x[rows] - x0] = True
    return out, cube["times"][fids]


def to_map(array, ref_fits):
    """Wrap a ref-frame stack as a sunpy Map using the reference file's WCS."""
    ref = Map(ref_fits)
    return Map(array.astype(np.float32), ref.meta)


if __name__ == "__main__":

    cube = load_cube('../results/aia_1600/event_mask_cube.npz')
    occ = stack(cube, "2026-08-24T16:38", "2026-08-24T18:51")
    ref_file='/media/adi/Adi_hdd5/High_res_flare_study/C12_Aug24_26/data/aia/1600/aia.lev1_uv_24s.2026-08-24T155952Z.1600.image_lev1.fits'
    m = to_map(occ, ref_file)
    m.save(f'../results/aia_1600/stack_occ_{os.path.basename(ref_file).split(".")[0]}.fits', overwrite=True)
    # m.peek()
    ref_map = Map(ref_file)
    fig=plt.figure(figsize=(8, 8))
    ax=fig.add_subplot(projection=ref_map)
    ref_map.plot(vmin=0, vmax=1000)
    ax.set_title('Reference Map')
    mask_events = np.ma.masked_invalid(np.ma.masked_less_equal(occ, 0))
    im=ax.imshow(mask_events, origin='lower', cmap='rainbow', alpha=0.5)
    fig.colorbar(im, ax=ax)
    ax.set_title('Stacked Occurrence Mask') 
    plt.savefig(f'../results/aia_1600/stack_occ_{os.path.basename(ref_file).split(".")[0]}.png', dpi=400)
    plt.show()
        #---------------
    ref_map = Map(ref_file)
    fig=plt.figure(figsize=(8, 8))
    ax=fig.add_subplot(projection=ref_map)
    ref_map.plot(clip_interval=(0.5, 99.999) * u.percent)
    ax.set_title('Reference Map')
    mask_events = np.ma.masked_invalid(np.ma.masked_less_equal(occ, 0))
    im=ax.imshow(mask_events, origin='lower', cmap='rainbow', alpha=0.5)
    fig.colorbar(im, ax=ax)
    ax.set_title('Stacked Occurrence Mask') 
    ax.set_xlim(1300, 2000)
    ax.set_ylim(1800, 2200)
    plt.savefig(f'../results/aia_1600/stack_occ_{os.path.basename(ref_file).split(".")[0]}_roi.png', dpi=300)
    plt.show()


