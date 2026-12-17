#!/usr/bin/env python3
"""
Magnetic gradient, flux and separation between opposite-polarity umbra pairs,
using the tracks produced by umbra_tracker.py.

For each (positive track, negative track) pair and each common frame:
  Dist_Mm          great-circle distance between the umbral centroids on the solar surface
  Flux_pos_Mx      flux of the positive umbra       (from umbra_tracker, radial-field corrected)
  Flux_neg_Mx      flux of the negative umbra (signed, negative)
  Flux_unsigned_Mx Flux_pos + |Flux_neg|
  Grad_centroid    (|<B>+| + |<B>-|) / Dist          [G/Mm]  mean umbral field difference / separation
  Grad_max_line    max |dB_los/ds| along the line joining the two centroids, measured on the
                   HMI magnetogram (lightly smoothed). s is scaled to surface distance, so it is
                   in G/Mm on the same footing as Dist_Mm.   (needs the magnetogram FITS)
  PIL_frac         where the B=0 crossing sits along the line (0 = +ve centroid, 1 = -ve centroid)

Pair selection: --pairs 3:10 1:12   (pos:neg Track_IDs)
                otherwise every pair whose mean separation < --max-sep deg (default 1.0)

Outputs (results/pydelta_tracker/tracks/pair_gradient/):
  pair_<pos>_<neg>.csv      per-frame values
  pair_<pos>_<neg>.png      flux / gradient / distance vs time
  pair_<pos>_<neg>_profile.png  B profiles along the connecting line at a few times
  pairs_summary.csv

Usage:
  python umbra_pair_gradient.py
  python umbra_pair_gradient.py --pairs 3:10 1:12 --flare-time 2024-06-04T08:05
"""

import argparse
import os

import numpy as np
import pandas as pd

R_SUN_MM = 696.0
PIX_ARCSEC = 0.504040003
AU_KM = 1.495978707e8


def great_circle_deg(lon1, lat1, lon2, lat2):
    la1, la2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dl = np.deg2rad(lon1 - lon2)
    c = np.sin(la1) * np.sin(la2) + np.cos(la1) * np.cos(la2) * np.cos(dl)
    return np.rad2deg(np.arccos(np.clip(c, -1, 1)))


def mag_file(mag_dir, t):
    return os.path.join(mag_dir, f"hmi.m_45s.{t:%Y%m%d_%H%M%S}_TAI.2.magnetogram.fits")


_cache = {}


def load_mag(path):
    if path not in _cache:
        from astropy.io import fits
        with fits.open(path) as f:
            hdu = next(h for h in f if h.data is not None)
            _cache.clear()          # keep memory small: one frame at a time
            _cache[path] = np.nan_to_num(hdu.data.astype(float))
    return _cache[path]


def line_profile(bmap, p_rc, n_rc, extend=0.3, step=0.25, smooth_px=1.0):
    """Sample B along the line pos->neg (extended by `extend` of its length on both ends).
    Returns s_frac (0 at +ve centroid, 1 at -ve centroid), B, and pixel length of pos->neg."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    b = gaussian_filter(bmap, smooth_px) if smooth_px > 0 else bmap
    p, n = np.asarray(p_rc, float), np.asarray(n_rc, float)
    L = np.hypot(*(n - p))
    fr = np.arange(-extend, 1 + extend + 1e-9, step / L)
    pts = p[:, None] + (n - p)[:, None] * fr[None, :]
    return fr, map_coordinates(b, pts, order=1, mode="nearest"), L


def analyse_pair(det, pos_id, neg_id, mag_dir, use_mag):
    a = det[det.Track_ID == pos_id]
    b = det[det.Track_ID == neg_id]
    m = pd.merge(a, b, on=["Frame", "Time"], suffixes=("_p", "_n")).sort_values("Time")
    if m.empty:
        return None, None
    ang = great_circle_deg(m.Lon_deg_p, m.Lat_deg_p, m.Lon_deg_n, m.Lat_deg_n)
    out = pd.DataFrame({
        "Time": m.Time, "Frame": m.Frame,
        "Umbra_ID_pos": m.Umbra_ID_p, "Umbra_ID_neg": m.Umbra_ID_n,
        "Dist_deg": ang, "Dist_Mm": np.deg2rad(ang) * R_SUN_MM,
        "Flux_pos_Mx": m.Flux_Mx_p, "Flux_neg_Mx": m.Flux_Mx_n,
        "Flux_unsigned_Mx": m.Flux_Mx_p.abs() + m.Flux_Mx_n.abs(),
        "Flux_imbalance": (m.Flux_Mx_p + m.Flux_Mx_n) / (m.Flux_Mx_p.abs() + m.Flux_Mx_n.abs()),
        "Bmean_pos_G": m.Mean_Blos_G_p, "Bmean_neg_G": m.Mean_Blos_G_n,
        "Area_pos_Mm2": m.Area_Mm2_p, "Area_neg_Mm2": m.Area_Mm2_n,
        "Delta_pos": m.Is_Delta_Candidate_p, "Delta_neg": m.Is_Delta_Candidate_n,
    }).reset_index(drop=True)
    out["Grad_centroid_G_per_Mm"] = (out.Bmean_pos_G.abs() + out.Bmean_neg_G.abs()) / out.Dist_Mm

    profiles = {}
    out["Grad_max_line_G_per_Mm"] = np.nan
    out["PIL_frac"] = np.nan
    if use_mag:
        for i, r in m.reset_index(drop=True).iterrows():
            f = mag_file(mag_dir, r.Time)
            if not os.path.exists(f):
                continue
            bmap = load_mag(f)
            fr, B, Lpix = line_profile(bmap, (r.Pix_row_p, r.Pix_col_p), (r.Pix_row_n, r.Pix_col_n))
            s_mm = fr * out.Dist_Mm[i]                 # surface distance along the line
            g = np.abs(np.gradient(B, s_mm))
            inside = (fr >= 0) & (fr <= 1)
            out.loc[i, "Grad_max_line_G_per_Mm"] = g[inside].max()
            # first sign change +→- between the centroids = PIL crossing
            sc = np.where(inside[:-1] & (B[:-1] > 0) & (B[1:] <= 0))[0]
            if len(sc):
                j = sc[0]
                out.loc[i, "PIL_frac"] = fr[j] - B[j] * (fr[j + 1] - fr[j]) / (B[j + 1] - B[j])
            profiles[r.Time] = (s_mm, B)
    return out, profiles


def plot_pair(df, profiles, pos_id, neg_id, out_dir, flare_times):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    fig, ax = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    ax[0].plot(df.Time, df.Flux_pos_Mx, "-", color="tab:red", lw=1, label=f"T{pos_id} (+)")
    ax[0].plot(df.Time, df.Flux_neg_Mx.abs(), "-", color="tab:blue", lw=1, label=f"|T{neg_id} (−)|")
    ax[0].plot(df.Time, df.Flux_unsigned_Mx, "-", color="k", lw=1.2, label="unsigned total")
    ax[0].set_ylabel("Umbral flux [Mx]")
    ax[0].legend(fontsize=8, ncol=3)

    ax[1].plot(df.Time, df.Grad_centroid_G_per_Mm, "-", color="tab:green", lw=1,
               label=r"$(|\langle B\rangle_+|+|\langle B\rangle_-|)/d$")
    if df.Grad_max_line_G_per_Mm.notna().any():
        ax[1].plot(df.Time, df.Grad_max_line_G_per_Mm, "-", color="tab:purple", lw=1,
                   label=r"max $|dB/ds|$ along line")
    ax[1].set_ylabel("Gradient [G Mm$^{-1}$]")
    ax[1].legend(fontsize=8)

    ax[2].plot(df.Time, df.Dist_Mm, "-", color="tab:orange", lw=1)
    ax[2].set_ylabel("Separation [Mm]")
    ax[2].set_xlabel("Time [TAI]")
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    for a in ax:
        for ft in flare_times:
            a.axvline(ft, color="gray", ls="--", lw=0.8)
        a.grid(alpha=0.3)
    ax[0].set_title(f"Umbra pair T{pos_id}(+) – T{neg_id}(−)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"pair_{pos_id}_{neg_id}.png"), dpi=200)
    plt.close(fig)

    if profiles:
        times = sorted(profiles)
        pick = [times[k] for k in np.linspace(0, len(times) - 1, 5).astype(int)]
        cm = plt.get_cmap("viridis")
        fig, a = plt.subplots(figsize=(7, 4))
        for k, t in enumerate(pick):
            s, B = profiles[t]
            a.plot(s, B, color=cm(k / max(len(pick) - 1, 1)), lw=1, label=f"{t:%H:%M:%S}")
        a.axhline(0, color="gray", lw=0.5)
        a.set_xlabel("Distance from +ve centroid along line [Mm]")
        a.set_ylabel(r"$B_{los}$ [G]")
        a.set_title(f"Field profile across T{pos_id}(+) → T{neg_id}(−)")
        a.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"pair_{pos_id}_{neg_id}_profile.png"), dpi=200)
        plt.close(fig)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tracks", default=os.path.join(
        here, "../results/pydelta_tracker/tracks/umbra_tracks_detections.csv"))
    p.add_argument("--mag-dir", default=os.path.join(here, "../data/hmi/sharp"))
    p.add_argument("--out-dir", default=None)
    p.add_argument("--pairs", nargs="*", default=None, help="pos:neg track IDs, e.g. 3:10 1:12")
    p.add_argument("--max-sep", type=float, default=1.0, help="auto-pair max mean separation [deg]")
    p.add_argument("--min-common", type=int, default=30, help="min common frames for auto pairs")
    p.add_argument("--no-mag", action="store_true", help="skip magnetogram line-profile gradient")
    p.add_argument("--flare-time", nargs="*", default=[], help="vertical marker(s), e.g. 2024-06-04T08:05")
    a = p.parse_args()

    det = pd.read_csv(a.tracks, parse_dates=["Time"])
    out_dir = a.out_dir or os.path.join(os.path.dirname(a.tracks), "pair_gradient")
    os.makedirs(out_dir, exist_ok=True)

    if a.pairs:
        pairs = [tuple(int(x) for x in s.split(":")) for s in a.pairs]
    else:
        pairs = []
        tid_pol = det.groupby("Track_ID").Polarity.first()
        for pid in tid_pol[tid_pol > 0].index:
            for nid in tid_pol[tid_pol < 0].index:
                m = pd.merge(det[det.Track_ID == pid], det[det.Track_ID == nid], on="Frame")
                if len(m) < a.min_common:
                    continue
                sep = great_circle_deg(m.Lon_deg_x, m.Lat_deg_x, m.Lon_deg_y, m.Lat_deg_y).mean()
                if sep < a.max_sep:
                    pairs.append((pid, nid))
        print(f"Auto-selected pairs (mean sep < {a.max_sep} deg): {pairs}")

    flare_times = [pd.Timestamp(t) for t in a.flare_time]
    summ = []
    for pid, nid in pairs:
        df, prof = analyse_pair(det, pid, nid, a.mag_dir, not a.no_mag)
        if df is None:
            print(f"Pair {pid}:{nid} has no common frames, skipped")
            continue
        df.to_csv(os.path.join(out_dir, f"pair_{pid}_{nid}.csv"), index=False)
        plot_pair(df, prof, pid, nid, out_dir, flare_times)
        summ.append(dict(
            Pos_Track=pid, Neg_Track=nid, N_frames=len(df),
            Dist_Mm_mean=df.Dist_Mm.mean(), Dist_Mm_min=df.Dist_Mm.min(),
            Dist_change_Mm=df.Dist_Mm.iloc[-1] - df.Dist_Mm.iloc[0],
            Grad_centroid_mean=df.Grad_centroid_G_per_Mm.mean(),
            Grad_max_line_mean=df.Grad_max_line_G_per_Mm.mean(),
            Grad_max_line_peak=df.Grad_max_line_G_per_Mm.max(),
            Flux_unsigned_mean_Mx=df.Flux_unsigned_Mx.mean(),
            Flux_imbalance_mean=df.Flux_imbalance.mean()))
        print(f"Pair T{pid}(+)–T{nid}(-): {len(df)} frames, d = {df.Dist_Mm.mean():.2f} Mm, "
              f"grad_c = {df.Grad_centroid_G_per_Mm.mean():.0f}, "
              f"grad_line = {df.Grad_max_line_G_per_Mm.mean():.0f} G/Mm")
    pd.DataFrame(summ).to_csv(os.path.join(out_dir, "pairs_summary.csv"), index=False)
    print(f"Outputs written to {out_dir}")


if __name__ == "__main__":
    main()
