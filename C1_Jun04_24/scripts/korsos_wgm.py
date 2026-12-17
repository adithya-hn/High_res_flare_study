#!/usr/bin/env python3
"""
Weighted horizontal magnetic gradient (WG_M) after Korsós et al. (2014, 2015, 2019),
computed from the pydelta umbra catalogues + HMI SHARP-cutout FITS.

Method (as in K15 / Korsós, Yang & Erdélyi 2019, SWSC):
  * Selected area: a circle of radius R (default 1.5 deg, K15 uses 1.5 +/- 0.5 deg) centred on the
    barycentre of the two closest opposite-polarity umbrae; it is followed in time. All umbrae
    inside it are used.
  * Each polarity is reduced to its AREA-WEIGHTED BARYCENTRE (centre of mass of the umbrae):
        lon_p = sum_i A_i lon_i / sum_i A_i ,  lat_p likewise    (i over positive umbrae; same for -)
  * D   = great-circle distance between the + and - barycentres on the solar surface
  * SumPhi = sum_i |Phi_i| over all umbrae of both polarities in the area
  * WG_M = SumPhi / D                                                   [Wb/m]
  * also G_M (Korsós 2014 style): |<B>_p - <B>_n| / D, with area-weighted mean umbral field [G/Mm]

Umbra position: --centroid com (default) uses the geometric centre of mass of each umbra
(skimage `centroid`, all pixels equal weight). The labels are rebuilt from the FITS with the
same thresholds as sharp_pydelta_finder_2v.py, so the catalogue IDs (U<label>) map 1:1;
areas are cross-checked. --centroid weighted uses the catalogue's B-weighted centroid instead.

Differences from Korsós: they use Debrecen (SDD/HMIDD) umbral areas and mean field strengths;
here B and Phi come straight from the HMI LOS magnetogram (radial-field corrected, see
umbra_tracker.py). Their flare criteria (WG_M rise >= 30 %, barycentre convergence > 10 % for
>= 4 h, S = a*WG_M^max + b calibrated on > M5 flares) need much longer series than 2 h.

Usage:
  python korsos_wgm.py                               # auto pair, CoM centroids, R = 1.5 deg
  python korsos_wgm.py --pair 3:10 --radius 1.5 --flare-time 2024-06-04T08:05
  python korsos_wgm.py --centroid weighted           # compare with the B-weighted centroid
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from umbra_tracker import load_catalogues, add_physics  # noqa: E402

R_SUN_M = 6.96e8
MX_TO_WB = 1e-8

# thresholds copied from sharp_pydelta_finder_2v.py -- keep in sync
UILEVEL = [0, 0.6]
UMLEVEL = [500, 7000]
MINSIZE = 10


def great_circle_deg(lon1, lat1, lon2, lat2):
    la1, la2 = np.deg2rad(lat1), np.deg2rad(lat2)
    c = (np.sin(la1) * np.sin(la2)
         + np.cos(la1) * np.cos(la2) * np.cos(np.deg2rad(np.asarray(lon1) - np.asarray(lon2))))
    return np.rad2deg(np.arccos(np.clip(c, -1, 1)))


def com_positions(cat_frame, data_dir):
    """Geometric centre of mass of each catalogue umbra in one frame -> (lon, lat, row, col)."""
    from scipy import stats
    from skimage import measure
    from skimage.morphology import remove_small_objects
    from sunpy.map import Map
    import astropy.units as u

    t = cat_frame["Time"].iloc[0]
    stem = f"{t:%Y%m%d_%H%M%S}_TAI.2"
    cmap_ = Map(os.path.join(data_dir, f"hmi.ic_45s.{stem}.continuum.fits"))
    mmap_ = Map(os.path.join(data_dir, f"hmi.m_45s.{stem}.magnetogram.fits"))
    c, m = cmap_.data, mmap_.data

    qs = stats.mode(c.astype(int).flatten())[0]
    cn = c / qs
    umb = (cn > UILEVEL[0]) & (cn < UILEVEL[1]) & (np.abs(m) > UMLEVEL[0]) & (np.abs(m) < UMLEVEL[1])
    pos = measure.label(umb & (m > 1), connectivity=1)
    neg = measure.label(umb & (m < 1), connectivity=1)
    lab = pos + np.where(neg > 0, neg + pos.max(), 0)
    try:
        lab = remove_small_objects(lab, max_size=MINSIZE + 1)
    except TypeError:                       # older skimage
        lab = remove_small_objects(lab, min_size=MINSIZE + 2)
    props = {r.label: r for r in measure.regionprops(lab)}

    out = []
    for _, row in cat_frame.iterrows():
        r = props.get(int(str(row.Umbra_ID)[1:]))
        if r is None or r.area != row.Area_px:
            out.append((np.nan, np.nan, np.nan, np.nan))
            continue
        yr, xc = r.centroid                           # (row, col)
        hgs = cmap_.pixel_to_world(xc * u.pix, yr * u.pix).transform_to("heliographic_stonyhurst")
        out.append((hgs.lon.deg, hgs.lat.deg, yr, xc))
    return np.array(out)


def pick_pair(tracks, min_frac=0.5):
    nfr = tracks.Frame.nunique()
    long_ = tracks.groupby("Track_ID").filter(lambda t: len(t) >= min_frac * nfr)
    best = None
    for p in long_[long_.Polarity > 0].Track_ID.unique():
        for n in long_[long_.Polarity < 0].Track_ID.unique():
            mm = pd.merge(long_[long_.Track_ID == p], long_[long_.Track_ID == n], on="Frame")
            sep = great_circle_deg(mm.Lon_deg_x, mm.Lat_deg_x, mm.Lon_deg_y, mm.Lat_deg_y).mean()
            if best is None or sep < best[2]:
                best = (p, n, sep)
    return best


def area_centre(pid, nid, tracks, frames):
    """Circle centre per frame = midpoint of the two pair umbrae (interpolated over gaps)."""
    a = tracks[tracks.Track_ID == pid].set_index("Frame")
    b = tracks[tracks.Track_ID == nid].set_index("Frame")
    cen = pd.DataFrame(index=frames)
    cen["lon"] = (a.Lon_deg + b.Lon_deg) / 2
    cen["lat"] = (a.Lat_deg + b.Lat_deg) / 2
    return cen.interpolate(limit_direction="both")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cat-dir", default=os.path.join(here, "../results/pydelta_tracker"))
    ap.add_argument("--tracks", default=None, help="default: <cat-dir>/tracks/umbra_tracks_detections.csv")
    ap.add_argument("--data-dir", default=os.path.join(here, "../data/hmi/sharp"))
    ap.add_argument("--pair", default=None, help="pos:neg Track_IDs defining the area centre, e.g. 3:10")
    ap.add_argument("--radius", type=float, default=1.5, help="selected-area radius [deg]")
    ap.add_argument("--centroid", choices=["com", "weighted"], default="com")
    ap.add_argument("--flare-time", nargs="*", default=[])
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()

    tracks_f = a.tracks or os.path.join(a.cat_dir, "tracks/umbra_tracks_detections.csv")
    tracks = pd.read_csv(tracks_f, parse_dates=["Time"])
    if a.pair:
        pid, nid = (int(x) for x in a.pair.split(":"))
    else:
        pid, nid, sep = pick_pair(tracks)
        print(f"Area centred on closest long-lived pair T{pid}(+)/T{nid}(-), mean sep {sep:.2f} deg")
    out_dir = a.out_dir or os.path.join(a.cat_dir, "tracks", f"korsos_wgm_T{pid}_T{nid}_{a.centroid}")
    os.makedirs(out_dir, exist_ok=True)

    cat = add_physics(load_catalogues(a.cat_dir))      # every umbra in every frame
    frames = sorted(cat.Frame.unique())
    cen = area_centre(pid, nid, tracks, frames)

    rows, members, n_bad = [], [], 0
    for fr in frames:
        f = cat[cat.Frame == fr].copy()
        if a.centroid == "com":
            pos = com_positions(f, a.data_dir)
            n_bad += int(np.isnan(pos[:, 0]).sum())
            f["Lon_use"], f["Lat_use"] = pos[:, 0], pos[:, 1]
            f["CoM_row"], f["CoM_col"] = pos[:, 2], pos[:, 3]
            f = f.dropna(subset=["Lon_use"])
        else:
            f["Lon_use"], f["Lat_use"] = f.Lon_deg, f.Lat_deg
        r = great_circle_deg(f.Lon_use, f.Lat_use, cen.loc[fr, "lon"], cen.loc[fr, "lat"])
        f = f[r <= a.radius]
        P, N = f[f.Polarity > 0], f[f.Polarity < 0]
        if P.empty or N.empty:
            continue
        w = "Area_Mm2"
        lonp, latp = np.average(P.Lon_use, weights=P[w]), np.average(P.Lat_use, weights=P[w])
        lonn, latn = np.average(N.Lon_use, weights=N[w]), np.average(N.Lat_use, weights=N[w])
        D_deg = great_circle_deg(lonp, latp, lonn, latn)
        D_m = np.deg2rad(D_deg) * R_SUN_M
        phi_p = P.Flux_Mx.abs().sum() * MX_TO_WB
        phi_n = N.Flux_Mx.abs().sum() * MX_TO_WB
        Bp = np.average(P.Mean_Blos_G / P.mu, weights=P[w])     # radial-field corrected
        Bn = np.average(N.Mean_Blos_G / N.mu, weights=N[w])
        rows.append(dict(
            Time=f.Time.iloc[0], Frame=fr, N_pos=len(P), N_neg=len(N),
            Bary_lon_pos=lonp, Bary_lat_pos=latp, Bary_lon_neg=lonn, Bary_lat_neg=latn,
            D_deg=D_deg, D_Mm=D_m / 1e6,
            Phi_pos_Wb=phi_p, Phi_neg_Wb=phi_n, SumPhi_Wb=phi_p + phi_n,
            SumPhi_Mx=(phi_p + phi_n) / MX_TO_WB,
            WGM_Wb_per_m=(phi_p + phi_n) / D_m,
            Bmean_pos_G=Bp, Bmean_neg_G=Bn,
            GM_G_per_Mm=abs(Bp - Bn) / (D_m / 1e6),
            Area_pos_Mm2=P[w].sum(), Area_neg_Mm2=N[w].sum()))
        members.append(f.assign(Frame=fr)[["Frame", "Time", "Umbra_ID", "Polarity", "Lon_use",
                                           "Lat_use", "Area_px", "Area_Mm2", "Flux_Mx"]])

    if a.centroid == "com" and n_bad:
        print(f"Warning: {n_bad} catalogue umbrae could not be matched to rebuilt labels (dropped)")
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, "wgm_timeseries.csv"), index=False)
    pd.concat(members).to_csv(os.path.join(out_dir, "wgm_area_members.csv"), index=False)

    # Korsós et al. 2015 calibration (for > M5 flares, Debrecen data) -- indicative only
    a_cal, b_cal = 3.58e-11, 0.08e-5
    wmax = res.WGM_Wb_per_m.max()
    s_pred = a_cal * wmax + b_cal
    print(f"{len(res)} frames | WG_M {res.WGM_Wb_per_m.min():.3g}-{wmax:.3g} Wb/m | "
          f"D {res.D_Mm.min():.2f}-{res.D_Mm.max():.2f} Mm | "
          f"SumPhi {res.SumPhi_Mx.mean():.3g} Mx")
    print(f"K15 relation S = a*WGmax + b -> {s_pred:.2e} W/m^2 (calibrated on >M5 flares; indicative only)")

    plot(res, out_dir, pid, nid, a, [pd.Timestamp(t) for t in a.flare_time])
    print(f"Outputs written to {out_dir}")


def plot(res, out_dir, pid, nid, a, flare_times):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    fig, ax = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    ax[0].plot(res.Time, res.WGM_Wb_per_m / 1e6, "k-", lw=1)
    ax[0].fill_between(res.Time, 0.8 * res.WGM_Wb_per_m / 1e6, 1.2 * res.WGM_Wb_per_m / 1e6,
                       color="gray", alpha=0.25, lw=0, label="±20 % (K19 uncertainty)")
    ax[0].set_ylabel(r"WG$_M$ [10$^6$ Wb m$^{-1}$]")
    ax[0].legend(fontsize=8)
    ax[1].plot(res.Time, res.D_Mm, "-", color="tab:orange", lw=1)
    ax[1].set_ylabel("Barycentre distance [Mm]")
    ax[2].plot(res.Time, res.SumPhi_Wb / 1e12, "-", color="tab:blue", lw=1, label=r"$\Sigma|\Phi|$")
    ax[2].plot(res.Time, res.Phi_pos_Wb / 1e12, "--", color="tab:red", lw=0.8, label="+")
    ax[2].plot(res.Time, res.Phi_neg_Wb / 1e12, "--", color="tab:cyan", lw=0.8, label="|−|")
    ax[2].set_ylabel(r"Unsigned umbral flux [10$^{12}$ Wb]")
    ax[2].legend(fontsize=8, ncol=3)
    ax[2].set_xlabel("Time [TAI]")
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    for x in ax:
        for ft in flare_times:
            x.axvline(ft, color="tab:blue", ls="--", lw=0.8)
        x.grid(alpha=0.3)
    ax[0].set_title(f"WG$_M$ (Korsós et al.) — area around T{pid}/T{nid}, "
                    f"R = {a.radius}°, centroid = {a.centroid}")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "wgm_timeseries.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
