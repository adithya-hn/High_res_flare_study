#!/usr/bin/env python3
"""
Track umbrae across the per-frame umbra catalogues written by
sharp_pydelta_finder_2v.py and extract their physical properties.

Input : results/pydelta_tracker/umbra_catalogue_hmi.ic_45s.<YYYYMMDD_HHMMSS>_TAI.2.con.csv
Output: results/pydelta_tracker/tracks/
          umbra_tracks_detections.csv  - one row per umbra per frame, with a persistent Track_ID
          umbra_tracks_summary.csv     - one row per track (lifetime, mean/max area, flux, drift ...)
          tracks_map.png               - lon/lat trajectories coloured by track
          tracks_timeseries.png        - area and flux vs time for the longest tracks

Why tracking is needed: Umbra_ID (U002, U006, ...) is just the skimage label in each
frame, so the same umbra gets a different ID in every frame. Here umbrae are linked
frame to frame by position (Hungarian assignment, same polarity only, distance gate),
with a "memory" so a track survives a few frames of missed detection.

Physical quantities (catalogue is on the HMI plane of sky, 0.504"/pix, LOS field):
  Area_px          raw pixel count
  Area_Mm2         area_px * A_pix / mu             (foreshortening corrected)
  Area_MSH         Area_Mm2 in millionths of the solar hemisphere
  Flux_LOS_Mx      sum(B_los) * A_pix               (signed, as observed)
  Flux_Mx          sum(B_los) * A_pix / mu^2         (radial-field assumption: Br = Blos/mu,
                                                      dA = A_pix/mu)
  mu               cos(heliocentric angle) of the umbra centroid

Usage:
  python umbra_tracker.py                              # defaults below
  python umbra_tracker.py --max-dist 0.25 --memory 3 --min-length 10
  python umbra_tracker.py --plot-top 8
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

# ---------------- defaults ----------------
DEF_IN = "../results/pydelta_tracker"
PIX_ARCSEC = 0.504040003          # CDELT of the HMI cut-outs
R_SUN_KM = 696000.0
AU_KM = 1.495978707e8
HEMISPHERE_MM2 = 2 * np.pi * (R_SUN_KM / 1e3) ** 2   # ~3.04e6 Mm^2
# ------------------------------------------


def parse_time(fname):
    m = re.search(r"(\d{8})_(\d{6})_TAI", os.path.basename(fname))
    return pd.to_datetime(m.group(1) + m.group(2), format="%Y%m%d%H%M%S")


def observer_geometry(t):
    """Return (B0 [deg], Sun-Earth distance [km]). Uses sunpy if available."""
    try:
        from sunpy.coordinates import sun
        from astropy.time import Time
        tt = Time(t.to_pydatetime())
        return sun.B0(tt).deg, sun.earth_distance(tt).to("km").value
    except Exception:
        # approximate fallback
        doy = t.dayofyear
        b0 = 7.25 * np.sin(np.deg2rad(360.0 / 365.25 * (doy - 158)))
        dist = AU_KM * (1 - 0.0167 * np.cos(np.deg2rad(360.0 / 365.25 * (doy - 4))))
        return b0, dist


def synodic_rate(lat_deg):
    """Snodgrass (1990) differential rotation, synodic, deg/day."""
    s2 = np.sin(np.deg2rad(lat_deg)) ** 2
    return 14.713 - 2.396 * s2 - 1.787 * s2 ** 2 - 0.9856


def load_catalogues(in_dir):
    files = sorted(glob.glob(os.path.join(in_dir, "umbra_catalogue_*.csv")))
    if not files:
        raise SystemExit(f"No umbra_catalogue_*.csv found in {in_dir}")
    frames = []
    for k, f in enumerate(files):
        df = pd.read_csv(f)
        # pandas renames the duplicated 'Penumbra_Area' column to 'Penumbra_Area.1'
        df = df.loc[:, ~df.columns.str.endswith(".1")]
        if df.empty:
            continue
        # one umbra can appear in several rows if it sits inside >1 penumbra; keep the
        # row with the largest penumbra (or the pore row)
        df = (df.sort_values("Penumbra_Area", ascending=False, na_position="last")
                .drop_duplicates("Umbra_ID", keep="first"))
        df["Time"] = parse_time(f)
        df["Frame"] = k
        df["Source_File"] = os.path.basename(f)
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    data = data.rename(columns={
        "Umbra_HSTONY_Coords_Tx": "Lon_deg",
        "Umbra_HSTONY_Coords_Ty": "Lat_deg",
        "Umbra_Polarity": "Polarity",
        "Umbra_Area": "Area_px",
        "Umbra_BzTot": "BzSum_G_px",
        # skimage centroid_weighted is (row, col): the file's "x" is the row
        "Umbra_Centroid_x": "Pix_row",
        "Umbra_Centroid_y": "Pix_col",
    })
    return data.sort_values(["Frame", "Umbra_ID"]).reset_index(drop=True)


def add_physics(data):
    t0 = data["Time"].min()
    dt_days = (data["Time"] - t0).dt.total_seconds() / 86400.0
    # rotation-corrected longitude (co-rotating with the surface, referenced to t0)
    data["Lon_corr_deg"] = data["Lon_deg"] - synodic_rate(data["Lat_deg"]) * dt_days

    geo = {t: observer_geometry(t) for t in data["Time"].unique()}
    b0 = np.deg2rad(data["Time"].map(lambda t: geo[t][0]).astype(float))
    dist = data["Time"].map(lambda t: geo[t][1]).astype(float)
    lat = np.deg2rad(data["Lat_deg"])
    lon = np.deg2rad(data["Lon_deg"])
    mu = np.sin(lat) * np.sin(b0) + np.cos(lat) * np.cos(b0) * np.cos(lon)
    data["mu"] = mu.clip(lower=0.05)

    km_per_arcsec = dist * np.deg2rad(1 / 3600.0)
    a_pix_cm2 = (PIX_ARCSEC * km_per_arcsec * 1e5) ** 2
    a_pix_mm2 = (PIX_ARCSEC * km_per_arcsec / 1e3) ** 2

    data["Area_Mm2"] = data["Area_px"] * a_pix_mm2 / data["mu"]
    data["Area_MSH"] = data["Area_Mm2"] / HEMISPHERE_MM2 * 1e6
    data["Flux_LOS_Mx"] = data["BzSum_G_px"] * a_pix_cm2
    data["Flux_Mx"] = data["BzSum_G_px"] * a_pix_cm2 / data["mu"] ** 2
    data["Mean_Blos_G"] = data["BzSum_G_px"] / data["Area_px"]
    data["Is_Delta_Candidate"] = data["Condition_2"].astype(str).str.lower() == "true"
    return data


def link(data, max_dist, memory, area_weight):
    """Frame-to-frame linking. Distance in heliographic degrees (lon scaled by cos lat)."""
    data["Track_ID"] = -1
    active = {}       # track_id -> dict(lon, lat, pol, area, last_frame)
    next_id = 0
    for frame, idx in data.groupby("Frame").groups.items():
        cur = data.loc[idx]
        # drop tracks that have been missing too long
        active = {k: v for k, v in active.items() if frame - v["last"] <= memory + 1}
        tids = list(active)
        assigned = {}
        if tids and len(cur):
            tl = np.array([[active[t]["lon"], active[t]["lat"], active[t]["pol"],
                            active[t]["area"]] for t in tids])
            cl = cur[["Lon_corr_deg", "Lat_deg", "Polarity", "Area_px"]].to_numpy(float)
            coslat = np.cos(np.deg2rad(cl[:, 1]))[None, :]
            d = np.hypot((tl[:, 0:1] - cl[None, :, 0]) * coslat, tl[:, 1:2] - cl[None, :, 1])
            area_term = np.abs(np.log(cl[None, :, 3] / tl[:, 3:4]))
            cost = d + area_weight * max_dist * area_term
            bad = (d > max_dist) | (tl[:, 2:3] != cl[None, :, 2])
            cost[bad] = 1e6
            r, c = linear_sum_assignment(cost)
            for ri, ci in zip(r, c):
                if cost[ri, ci] < 1e6:
                    assigned[idx[ci]] = tids[ri]
        for row_i in idx:
            row = data.loc[row_i]
            tid = assigned.get(row_i)
            if tid is None:
                tid = next_id
                next_id += 1
            active[tid] = dict(lon=row["Lon_corr_deg"], lat=row["Lat_deg"],
                               pol=row["Polarity"], area=row["Area_px"], last=frame)
            data.at[row_i, "Track_ID"] = tid
    return data


def summarise(data):
    g = data.groupby("Track_ID")
    rows = []
    for tid, tr in g:
        tr = tr.sort_values("Time")
        dur_s = (tr["Time"].iloc[-1] - tr["Time"].iloc[0]).total_seconds()
        # drift speed from linear fit of rotation-corrected position (km/s)
        vlon = vlat = np.nan
        if len(tr) >= 3 and dur_s > 0:
            ts = (tr["Time"] - tr["Time"].iloc[0]).dt.total_seconds().to_numpy()
            km_deg = np.deg2rad(1) * R_SUN_KM
            coslat = np.cos(np.deg2rad(tr["Lat_deg"].mean()))
            vlon = np.polyfit(ts, tr["Lon_corr_deg"], 1)[0] * km_deg * coslat
            vlat = np.polyfit(ts, tr["Lat_deg"], 1)[0] * km_deg
        rows.append(dict(
            Track_ID=tid,
            Polarity=int(tr["Polarity"].iloc[0]),
            Start=tr["Time"].iloc[0], End=tr["Time"].iloc[-1],
            N_frames=len(tr), Lifetime_min=dur_s / 60.0,
            Lon_mean_deg=tr["Lon_deg"].mean(), Lat_mean_deg=tr["Lat_deg"].mean(),
            Area_px_mean=tr["Area_px"].mean(), Area_px_max=tr["Area_px"].max(),
            Area_Mm2_mean=tr["Area_Mm2"].mean(), Area_Mm2_max=tr["Area_Mm2"].max(),
            Area_MSH_mean=tr["Area_MSH"].mean(),
            Flux_Mx_mean=tr["Flux_Mx"].mean(),
            Flux_Mx_start=tr["Flux_Mx"].iloc[0], Flux_Mx_end=tr["Flux_Mx"].iloc[-1],
            Flux_change_Mx=tr["Flux_Mx"].iloc[-1] - tr["Flux_Mx"].iloc[0],
            Mean_Blos_G=tr["Mean_Blos_G"].mean(),
            V_lon_kms=vlon, V_lat_kms=vlat,
            Frames_as_delta=int(tr["Is_Delta_Candidate"].sum()),
            Max_delta_companions=int(tr["Delta_Companions"].max()),
            Penumbra_IDs=";".join(sorted(tr["Penumbra_ID"].dropna().astype(str).unique())),
            Umbra_IDs_per_frame=";".join(tr["Umbra_ID"].astype(str)),
        ))
    return pd.DataFrame(rows).sort_values(["N_frames", "Area_px_mean"], ascending=False)


def make_plots(data, summary, out_dir, top):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    keep = summary["Track_ID"].tolist()
    sub = data[data["Track_ID"].isin(keep)]

    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = plt.get_cmap("tab20")
    for i, (tid, tr) in enumerate(sub.groupby("Track_ID")):
        mk = "o" if tr["Polarity"].iloc[0] > 0 else "s"
        ax.plot(tr["Lon_corr_deg"], tr["Lat_deg"], "-", marker=mk, ms=2, lw=0.8,
                color=cmap(i % 20))
        ax.text(tr["Lon_corr_deg"].iloc[-1], tr["Lat_deg"].iloc[-1], str(tid), fontsize=6)
    ax.set_xlabel("Stonyhurst longitude, rotation-corrected to t0 [deg]")
    ax.set_ylabel("Stonyhurst latitude [deg]")
    ax.set_title("Umbra tracks (o = +ve, s = -ve)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "tracks_map.png"), dpi=200)
    plt.close(fig)

    top_ids = summary.head(top)["Track_ID"].tolist()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for i, tid in enumerate(top_ids):
        tr = data[data["Track_ID"] == tid].sort_values("Time")
        lab = f"T{tid} ({'+' if tr['Polarity'].iloc[0] > 0 else '-'})"
        a1.plot(tr["Time"], tr["Area_Mm2"], "-o", ms=2, lw=0.8, label=lab, color=cmap(i % 20))
        a2.plot(tr["Time"], tr["Flux_Mx"], "-o", ms=2, lw=0.8, color=cmap(i % 20))
        d = tr[tr["Is_Delta_Candidate"]]
        a2.plot(d["Time"], d["Flux_Mx"], "k*", ms=4)
    a1.set_ylabel("Umbral area [Mm$^2$]")
    a2.set_ylabel("Umbral flux [Mx]")
    a2.axhline(0, color="gray", lw=0.5)
    a2.set_xlabel("Time [UT, TAI]")
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    a1.legend(fontsize=7, ncol=2)
    a1.set_title(f"Longest {len(top_ids)} umbra tracks  (* = delta candidate frame)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "tracks_timeseries.png"), dpi=200)
    plt.close(fig)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir", default=os.path.join(here, DEF_IN))
    p.add_argument("--out-dir", default=None, help="default: <input-dir>/tracks")
    p.add_argument("--max-dist", type=float, default=0.3,
                   help="max frame-to-frame jump in heliographic deg (0.3 deg ~ 3.6 Mm)")
    p.add_argument("--memory", type=int, default=2,
                   help="frames a track may be missing and still be continued")
    p.add_argument("--area-weight", type=float, default=0.3,
                   help="weight of |log area ratio| in the matching cost (0 = position only)")
    p.add_argument("--min-length", type=int, default=5,
                   help="drop tracks seen in fewer frames than this")
    p.add_argument("--plot-top", type=int, default=10)
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args()

    out_dir = a.out_dir or os.path.join(a.input_dir, "tracks")
    os.makedirs(out_dir, exist_ok=True)

    data = load_catalogues(a.input_dir)
    print(f"Loaded {data['Frame'].nunique()} frames, {len(data)} umbra detections "
          f"({data['Time'].min()} -> {data['Time'].max()})")
    data = add_physics(data)
    data = link(data, a.max_dist, a.memory, a.area_weight)

    summary = summarise(data)
    summary = summary[summary["N_frames"] >= a.min_length]
    det = data[data["Track_ID"].isin(summary["Track_ID"])]

    cols = ["Track_ID", "Time", "Frame", "Umbra_ID", "Polarity", "Lon_deg", "Lat_deg",
            "Lon_corr_deg", "Pix_col", "Pix_row", "mu", "Area_px", "Area_Mm2", "Area_MSH",
            "BzSum_G_px", "Mean_Blos_G", "Flux_LOS_Mx", "Flux_Mx",
            "Penumbra_ID", "Penumbra_Polarity", "Penumbra_Area", "Penumbra_bzTot",
            "Condition_1", "Condition_2", "Is_Delta_Candidate", "Delta_Companions", "Source_File"]
    det.sort_values(["Track_ID", "Time"])[cols].to_csv(
        os.path.join(out_dir, "umbra_tracks_detections.csv"), index=False)
    summary.to_csv(os.path.join(out_dir, "umbra_tracks_summary.csv"), index=False)

    print(f"{data['Track_ID'].nunique()} raw tracks, {len(summary)} kept (>= {a.min_length} frames)")
    show = ["Track_ID", "Polarity", "N_frames", "Lifetime_min", "Area_Mm2_mean",
            "Flux_Mx_mean", "Flux_change_Mx", "Frames_as_delta"]
    with pd.option_context("display.width", 140, "display.float_format", "{:.3g}".format):
        print(summary[show].head(15).to_string(index=False))

    if not a.no_plots and len(summary):
        make_plots(data, summary, out_dir, a.plot_top)
    print(f"Outputs written to {out_dir}")


if __name__ == "__main__":
    main()
