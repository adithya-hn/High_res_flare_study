"""
transient_contours.py
=====================

Store AIA 1600 transient detections in solar *world* coordinates and
overplot / reproject them onto any sunpy Map: HMI (LOS or vector), other AIA
channels, IRIS SJI, Solar Orbiter/EUI, or SST/GST/DST maps once those are
co-aligned to HMI/AIA.

Two complementary representations
---------------------------------
1. Contours (vector) -> ECSV table
   Every outline vertex is stored as Heliographic Stonyhurst lon/lat/radius
   plus the time those coordinates refer to.  HGS does not depend on the
   observer, so the same file can be drawn on a map from any instrument and,
   with differential rotation, at any time.  Best for overplotting.

2. Mask (raster) -> FITS with the source map's own WCS header
   The labelled detection mask (0 = background, 1..N = event IDs) is saved as
   a sunpy Map.  Reproject it onto another map's pixel grid with
   nearest-neighbour sampling when you need pixel-wise work (flux inside a
   transient, distance to the PIL, overlap with a delta-spot mask, ...).

Typical use
-----------
    import sunpy.map
    import matplotlib.pyplot as plt
    import transient_contours as tc

    aia = sunpy.map.Map("aia_1600_lev15.fits")     # the frame you detected on
    labels = ...                                   # your int label image (same shape)

    tab = tc.mask_to_contours(labels, aia, meta={"threshold": "4 x median",
                                                 "min_area_px": 10})
    tc.save_contours(tab, "transients_contours.ecsv")
    tc.mask_to_map(labels, aia).save("transients_mask.fits", overwrite=True)

    # later / elsewhere
    hmi = sunpy.map.Map("hmi_m_45s.fits")
    tab = tc.load_contours("transients_contours.ecsv")
    fig = plt.figure(); ax = fig.add_subplot(projection=hmi)
    hmi.plot(axes=ax, vmin=-1000, vmax=1000)
    tc.overplot_contours(ax, hmi, tab, color="lime", lw=0.8)

    # raster version on the HMI pixel grid
    mask = tc.mask_to_map(labels, aia)               # or sunpy.map.Map("transients_mask.fits")
    mask_on_hmi = tc.reproject_mask(mask, hmi)       # integer labels on HMI pixels

Notes
-----
* Use a level-1.5 AIA map (aiapy update_pointing + register) for detection.
* Coordinates are assumed to lie on the solar surface (radius = R_sun).  Vertices
  that fall off the limb cannot be placed on the surface and are stored as NaN.
* rotate=True (default) applies solar differential rotation between the
  coordinate time and the target map's time (sunpy propagate_with_solar_surface).
* Rows of a contour table are grouped by contour: a contour starts where
  vertex == 0.  Selecting whole contours with a boolean mask
  (e.g. tab[tab["label"] == 7]) is safe; re-sorting rows is not.

Requires: sunpy>=5, astropy, reproject, scikit-image, scipy, matplotlib.
Run ``python transient_contours.py`` for a self-test on synthetic maps.
"""
from contextlib import nullcontext
import warnings

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.table import QTable
from astropy.time import Time
from scipy import ndimage
from skimage import measure
import sunpy.map
from sunpy.coordinates import frames, propagate_with_solar_surface

__all__ = [
    "mask_to_contours",
    "save_contours",
    "load_contours",
    "iter_contours",
    "contour_pixels",
    "overplot_contours",
    "mask_to_map",
    "reproject_mask",
]

# Header keywords describing the source image's data values, not its geometry.
_DATA_KEYS = (
    "bscale", "bzero", "blank", "bunit", "datamin", "datamax", "datamean",
    "datamedn", "datarms", "dataskew", "datakurt", "datavals", "missvals",
    "totvals", "percentd", "datap01", "datap10", "datap25", "datap75",
    "datap90", "datap95", "datap98", "datap99", "nsatpix", "satvals",
)


def _rotation(rotate):
    return propagate_with_solar_surface() if rotate else nullcontext()


# --------------------------------------------------------------------------
# Vector representation: contours
# --------------------------------------------------------------------------
def mask_to_contours(mask, src_map, labels=None, event_time=None,
                     min_vertices=4, meta=None):
    """Trace the outline of every detected region and return a vertex table.

    Parameters
    ----------
    mask : 2-D array, same shape as ``src_map.data``
        Boolean (True = transient) or integer labels (0 = background,
        1..N = event IDs, e.g. from ``scipy.ndimage.label``).
    src_map : sunpy.map.GenericMap
        The map the detection was made on.  Its WCS, time and observer define
        where the pixels are on the Sun.  If you detected on frames that were
        derotated to a reference time, pass the *derotated* map here: the
        coordinates then refer to the reference time, and you should give the
        real observation time as ``event_time``.
    labels : iterable of int, optional
        Only trace these label values (default: all non-zero labels).
    event_time : str or `~astropy.time.Time`, optional
        Time of the brightening itself.  Defaults to ``src_map.date``.
    min_vertices : int
        Drop outline pieces with fewer vertices than this.
    meta : dict, optional
        Extra metadata (detection settings, event list name, ...) saved in the
        file header.

    Returns
    -------
    `~astropy.table.QTable`
        One row per vertex with columns
        label, part, vertex, x_pix, y_pix, Tx, Ty (source-map helioprojective),
        lon, lat, radius (Heliographic Stonyhurst), obstime (time the
        coordinates refer to), event_time.
    """
    mask = np.asarray(mask)
    if mask.shape != src_map.data.shape:
        raise ValueError(f"mask shape {mask.shape} != map shape {src_map.data.shape}")
    lab_img = mask.astype(np.int32)  # bool -> single label 1

    wanted = set(np.unique(lab_img)) - {0} if labels is None else set(labels)
    slices = ndimage.find_objects(lab_img)

    rows_lab, rows_part, rows_vert, xs, ys = [], [], [], [], []
    for lab in sorted(wanted):
        if lab < 1 or lab > len(slices) or slices[lab - 1] is None:
            continue
        sl = slices[lab - 1]
        cut = (lab_img[sl] == lab).astype(float)
        cut = np.pad(cut, 1)  # closes outlines that touch the cutout edge
        # fully_connected="high" matches 8-connected detection regions
        pieces = measure.find_contours(cut, 0.5, fully_connected="high")
        part = 0
        for pc in pieces:
            if len(pc) < min_vertices:
                continue
            y = pc[:, 0] - 1 + sl[0].start
            x = pc[:, 1] - 1 + sl[1].start
            n = len(x)
            rows_lab.append(np.full(n, lab))
            rows_part.append(np.full(n, part))
            rows_vert.append(np.arange(n))
            xs.append(x)
            ys.append(y)
            part += 1

    if not xs:
        raise ValueError("No regions found in mask.")

    x = np.concatenate(xs)
    y = np.concatenate(ys)
    hpc = src_map.wcs.pixel_to_world(x, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hgs = hpc.transform_to(frames.HeliographicStonyhurst(obstime=src_map.date))

    n_off = int(np.isnan(hgs.lon.value).sum())
    if n_off:
        warnings.warn(f"{n_off} contour vertices lie off the solar disk; "
                      "they are stored as NaN in lon/lat/radius.")

    tab = QTable()
    tab["label"] = np.concatenate(rows_lab).astype(np.int32)
    tab["part"] = np.concatenate(rows_part).astype(np.int16)
    tab["vertex"] = np.concatenate(rows_vert).astype(np.int32)
    tab["x_pix"] = x * u.pix
    tab["y_pix"] = y * u.pix
    tab["Tx"] = hpc.Tx.to_value(u.arcsec) * u.arcsec
    tab["Ty"] = hpc.Ty.to_value(u.arcsec) * u.arcsec
    tab["lon"] = hgs.lon.to_value(u.deg) * u.deg
    tab["lat"] = hgs.lat.to_value(u.deg) * u.deg
    tab["radius"] = hgs.radius.to_value(u.km) * u.km
    tab["obstime"] = Time(np.full(len(tab), src_map.date.isot), scale="utc")
    et = Time(event_time) if event_time is not None else src_map.date
    tab["event_time"] = Time(np.full(len(tab), et.utc.isot), scale="utc")

    # Only metadata shared by all frames goes in the header, so that tables
    # from many frames stack cleanly (vstack(..., metadata_conflicts="silent")).
    tab.meta.update({
        "coord_frame": "heliographic_stonyhurst",
        "coord_note": "lon/lat/radius valid at 'obstime'; x_pix/y_pix/Tx/Ty refer to the source map at 'obstime'",
        "source_instrument": str(src_map.instrument),
        "source_wavelength": str(src_map.wavelength),
    })
    if meta:
        tab.meta.update(meta)
    return tab


def save_contours(table, path, overwrite=True):
    """Write a contour table to ECSV (plain text; keeps units, times and metadata).

    Tables from many frames can be stacked first with
    ``astropy.table.vstack(tables, metadata_conflicts="silent")`` and saved
    as one catalogue file; each row carries its own ``obstime``.
    """
    table.write(path, format="ascii.ecsv", overwrite=overwrite)


def load_contours(path):
    """Read a contour table written by `save_contours`."""
    return QTable.read(path, format="ascii.ecsv")


def _contour_slices(table):
    starts = np.flatnonzero(np.asarray(table["vertex"]) == 0)
    stops = np.append(starts[1:], len(table))
    return [slice(a, b) for a, b in zip(starts, stops)]


def iter_contours(table):
    """Yield ``(label, part, SkyCoord)`` for each contour, in HGS, off-disk vertices dropped."""
    for sl in _contour_slices(table):
        sub = table[sl]
        good = np.isfinite(sub["lon"].value)
        if good.sum() < 2:
            continue
        c = SkyCoord(sub["lon"][good], sub["lat"][good], sub["radius"][good],
                     frame=frames.HeliographicStonyhurst, obstime=sub["obstime"][0])
        yield int(sub["label"][0]), int(sub["part"][0]), c


def contour_pixels(table, target_map, rotate=True):
    """Pixel positions of every contour vertex in ``target_map``.

    Parameters
    ----------
    rotate : bool
        Apply solar differential rotation from each row's ``obstime`` to the
        target map's time.  Leave True unless the times are identical.

    Returns
    -------
    x, y : ndarray
        Pixel coordinates (0-based, same row order as ``table``).  NaN where a
        vertex was off-disk or cannot be placed.
    """
    x = np.full(len(table), np.nan)
    y = np.full(len(table), np.nan)
    t_iso = np.asarray(table["obstime"].isot)
    lon, lat, rad = table["lon"], table["lat"], table["radius"]
    target_frame = target_map.coordinate_frame
    for t in np.unique(t_iso):
        sel = (t_iso == t) & np.isfinite(lon.value)
        if not sel.any():
            continue
        c = SkyCoord(lon[sel], lat[sel], rad[sel],
                     frame=frames.HeliographicStonyhurst, obstime=t)
        with _rotation(rotate):
            ct = c.transform_to(target_frame)
        px, py = target_map.wcs.world_to_pixel(ct)
        x[sel], y[sel] = px, py
    return x, y


def overplot_contours(ax, target_map, table, rotate=True, annotate=False,
                      text_kwargs=None, **plot_kwargs):
    """Draw contours on an axes that shows ``target_map``.

    ``ax`` is the WCSAxes made with ``projection=target_map`` (or plain axes
    on which ``target_map.data`` was shown with ``origin='lower'``).
    Extra keywords go to ``ax.plot`` (color, lw, alpha, ...).  With
    ``annotate=True`` each event's label number is written next to it.

    Returns the pixel arrays ``(x, y)`` from `contour_pixels`.
    """
    plot_kwargs.setdefault("lw", 0.8)
    plot_kwargs.setdefault("color", "lime")
    x, y = contour_pixels(table, target_map, rotate=rotate)
    labs = np.asarray(table["label"])
    done = set()
    for sl in _contour_slices(table):
        xs, ys = x[sl], y[sl]
        if np.isfinite(xs).sum() < 2:
            continue
        ax.plot(xs, ys, scalex=False, scaley=False, **plot_kwargs)
        lab = labs[sl.start]
        if annotate and lab not in done:
            kw = dict(color=plot_kwargs["color"], fontsize=7)
            kw.update(text_kwargs or {})
            ax.text(np.nanmax(xs) + 1, np.nanmax(ys) + 1, str(lab), clip_on=True, **kw)
            done.add(lab)
    return x, y


# --------------------------------------------------------------------------
# Raster representation: mask maps
# --------------------------------------------------------------------------
def mask_to_map(mask, src_map, meta=None):
    """Wrap a (labelled) detection mask in a sunpy Map with the source map's WCS.

    Save it with ``mask_map.save("mask.fits", overwrite=True)``.  Data are
    stored as int32 (0 = background).
    """
    mask = np.asarray(mask)
    if mask.shape != src_map.data.shape:
        raise ValueError(f"mask shape {mask.shape} != map shape {src_map.data.shape}")
    hdr = src_map.meta.copy()
    for k in _DATA_KEYS:
        hdr.pop(k, None)
    hdr["content"] = "TRANSIENT LABEL MASK"
    hdr["comment"] = "0 = background, N > 0 = event label"
    if meta:
        hdr.update(meta)
    return sunpy.map.Map(mask.astype(np.int32), hdr)


def reproject_mask(mask_map, target_map, rotate=True):
    """Resample a mask map onto ``target_map``'s pixel grid.

    Uses nearest-neighbour sampling so integer labels survive.  Works well
    when the target pixels are similar to or finer than AIA (HMI, IRIS,
    EUI-HRI, SST/GST).  For a much coarser target (e.g. EUI-FSI) small
    transients can fall between samples; overplot the contours instead, or
    reproject a boolean mask with ``algorithm='exact'`` and threshold the
    coverage.

    Tip: reproject onto a target *submap* around your region, it is far
    faster than a full-disk grid.

    Returns
    -------
    sunpy Map with int32 labels on the target grid (0 where no event or no data).
    """
    data = np.asarray(mask_map.data, dtype=float)
    m = sunpy.map.Map(data, mask_map.meta)
    with _rotation(rotate):
        out = m.reproject_to(target_map.wcs, algorithm="interpolation",
                             order="nearest-neighbor")
    lab = np.nan_to_num(out.data, nan=0).astype(np.int32)
    return sunpy.map.Map(lab, out.meta)


# --------------------------------------------------------------------------
# Self-test on synthetic AIA-like and HMI-like maps
# --------------------------------------------------------------------------
def _self_test(make_plot=True, outdir="."):
    import os
    import tempfile
    from sunpy.coordinates import get_earth
    from sunpy.map.header_helper import make_fitswcs_header

    t_aia = Time("2024-05-14T16:30:00")
    t_hmi = Time("2024-05-14T19:30:00")     # 3 h later: rotation ~25" near disk centre
    feature = SkyCoord(25 * u.deg, -15 * u.deg, frame=frames.HeliographicStonyhurst,
                       obstime=t_aia)

    def synth(t, scale, rot, shape, instrument, wavelength=None):
        obs = get_earth(t)
        centre = feature.transform_to(frames.Helioprojective(observer=obs, obstime=t))
        hdr = make_fitswcs_header(shape, centre, scale=[scale, scale] * u.arcsec / u.pix,
                                  rotation_angle=rot * u.deg, instrument=instrument,
                                  observatory="SDO", wavelength=wavelength)
        # make_fitswcs_header puts the reference coord at the central pixel; shift the
        # map centre so the feature is not exactly at the reference pixel
        hdr["crpix1"] += 23.3
        hdr["crpix2"] -= 17.6
        return sunpy.map.Map(np.zeros(shape), hdr)

    aia = synth(t_aia, 0.6, 0.0, (300, 300), "AIA", 1600 * u.AA)
    hmi = synth(t_hmi, 0.504, 180.0, (360, 360), "HMI")   # HMI is ~180 deg rolled

    # Two synthetic "transients" in AIA: an ellipse and a tilted bar.
    yy, xx = np.mgrid[:300, :300]
    labels = np.zeros((300, 300), np.int32)
    labels[((xx - 140) / 9.0) ** 2 + ((yy - 160) / 5.0) ** 2 <= 1] = 1
    labels[(np.abs((xx - 180) - (yy - 120)) <= 2) & (np.abs(xx - 180) <= 10)] = 2

    # Truth: where those pixels land in HMI after differential rotation.
    def truth_centroid(lab, target):
        yy_, xx_ = np.nonzero(labels == lab)
        c = aia.wcs.pixel_to_world(xx_, yy_)
        with propagate_with_solar_surface():
            px, py = target.wcs.world_to_pixel(c.transform_to(target.coordinate_frame))
        return np.mean(px), np.mean(py)

    tab = mask_to_contours(labels, aia, meta={"test": "synthetic"})
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "c.ecsv")
        save_contours(tab, p)
        tab2 = load_contours(p)
        mpath = os.path.join(td, "m.fits")
        mask_to_map(labels, aia).save(mpath, overwrite=True)
        mask_back = sunpy.map.Map(mpath)
        mask_back = sunpy.map.Map(np.asarray(mask_back.data), mask_back.meta)

    assert np.allclose(tab["lon"].value, tab2["lon"].value, equal_nan=True)
    assert np.array_equal(np.asarray(mask_back.data), labels)

    x_rot, y_rot = contour_pixels(tab2, hmi, rotate=True)
    x_fix, y_fix = contour_pixels(tab2, hmi, rotate=False)
    mask_hmi = reproject_mask(mask_back, hmi)

    print(f"AIA {aia.date.isot} 0.6\"/px roll 0  ->  HMI {hmi.date.isot} 0.504\"/px roll 180")
    print(f"{'label':>5} {'contour, rotated':>18} {'contour, no rot':>16} {'mask reproj':>12}   (offset from truth, HMI px)")
    ok = True
    for lab in (1, 2):
        tx, ty = truth_centroid(lab, hmi)
        sel = np.asarray(tab2["label"]) == lab
        # centroid of the polygon interior via the reprojected mask & via contour mean
        d_rot = np.hypot(np.nanmean(x_rot[sel]) - tx, np.nanmean(y_rot[sel]) - ty)
        d_fix = np.hypot(np.nanmean(x_fix[sel]) - tx, np.nanmean(y_fix[sel]) - ty)
        my, mx = np.nonzero(mask_hmi.data == lab)
        d_mask = np.hypot(mx.mean() - tx, my.mean() - ty)
        print(f"{lab:5d} {d_rot:18.2f} {d_fix:16.2f} {d_mask:12.2f}")
        ok &= (d_rot < 1.5) and (d_mask < 1.0)
    print("PASS" if ok else "FAIL")

    if make_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        img_aia = np.where(labels > 0, 1.0, 0.0)
        img_hmi = np.where(mask_hmi.data > 0, 1.0, 0.0)
        aia_show = sunpy.map.Map(img_aia, aia.meta)
        hmi_show = sunpy.map.Map(img_hmi, hmi.meta)

        fig = plt.figure(figsize=(10, 4.6))
        ax1 = fig.add_subplot(1, 2, 1, projection=aia_show)
        aia_show.plot(axes=ax1, cmap="Greys_r", vmin=0, vmax=1.5, title=False)
        overplot_contours(ax1, aia_show, tab2, color="tab:orange", lw=1.2, annotate=True)
        ax1.set_title(f"AIA-like grid, {aia.date.strftime('%H:%M')} UT\n(detected mask + traced contours)", fontsize=9)

        ax2 = fig.add_subplot(1, 2, 2, projection=hmi_show)
        hmi_show.plot(axes=ax2, cmap="Greys_r", vmin=0, vmax=1.5, title=False)
        overplot_contours(ax2, hmi_show, tab2, rotate=False, color="tab:red", lw=1.0, ls="--")
        overplot_contours(ax2, hmi_show, tab2, rotate=True, color="tab:orange", lw=1.2, annotate=True)
        ax2.set_title(f"HMI-like grid (roll 180°), {hmi.date.strftime('%H:%M')} UT\n"
                      "grey = reprojected mask, orange = rotated contours,\n"
                      "red dashed = same contours without rotation", fontsize=9)
        for ax in (ax1, ax2):
            ax.coords[0].set_axislabel("Helioprojective lon")
            ax.coords[1].set_axislabel("Helioprojective lat")
        fig.tight_layout()
        out = os.path.join(outdir, "transient_contours_selftest.png")
        fig.savefig(out, dpi=130)
        print("figure:", out)
    return ok


if __name__ == "__main__":
    _self_test()
