#!/usr/bin/env python3
"""
Horizontal magnetic gradient between opposite-polarity umbrae, after
  K14  Korsós, Baranyi & Ludmány 2014, ApJ 789, 107         (single spot pair, G_M)
  K15  Korsós, Ludmány, Erdélyi & Baranyi 2015, ApJL 802, L21 (spot cluster, WG_M)
  K19  Korsós, Yang & Erdélyi 2019, JSWSC 9, A6               (WG_M for M/C/B flares)
read from the per-frame umbra catalogues ("log") written by sharp_pydelta_finder_2v.py.

Definitions (Korsós uses Phi = f(A)*A with f(A) the mean umbral field; here Phi is measured
directly from the HMI magnetogram, radial-field corrected: Phi = sum(B_los) * A_pix / mu^2):

  K14 eq. 2   G_M  = ( Phi_p - Phi_n ) / d     = ( |Phi_p| + |Phi_n| ) / d            [Wb/m]
              d    = distance between the two umbrae on the solar surface
  K15 eq. 1   WG_M = ( sum_i Phi_p,i - sum_j Phi_n,j ) / d_pn                         [Wb/m]
              d_pn = distance between the AREA-WEIGHTED centres of the + and - umbrae
                     lying inside a circle of diameter 3 deg (+/-0.5) centred on the
                     area-weighted centre of the max-G_M pair; the circle is fixed on the
                     surface (here: co-rotating, rotation-corrected longitude).

Umbra position: CENTRE OF MASS of each umbra (geometric centroid, every pixel equal weight;
catalogue columns Umbra_CoM_Lon/Lat). --position weighted uses the B-weighted centroid
(Umbra_HSTONY_Coords_*) instead, for comparison.

Plots (as in K14 Fig. 2 / K15 Figs. 1-2): gradient, distance, unsigned flux vs time.
  - parabolic fit to the distance (K15 converging/diverging motion) -> time of minimum
  - with --flare-time: WG_M^max before the flare, WG_M at onset, percentage drop
    (K15: drop > ~54 % -> no further flare, < ~42 % -> further flaring likely),
    and the K15 S = a*WG_M^max + b intensity estimate (calibrated on > M5 flares,
    1.5 h SDD cadence, so indicative only)

Track IDs: the finder now writes persistent IDs (U0001 ...), so Track_ID = number in Umbra_ID.

Usage:
  python korsos_gradient.py                         # auto: pair with largest G_M
  python korsos_gradient.py --pair 3:10             # pos:neg track IDs
  python korsos_gradient.py --pair 3:10 --radius 1.5 --flare-time 2024-06-04T08:05
  python korsos_gradient.py --position weighted     # compare with B-weighted centroids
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
# K15 Fig. 3: S_flare = a * WG_M^max + b   [W/m^2], [Wb/m]
K15_CAL = {"single": (2.39e-11, 2.37e-5), "all": (3.58e-11, 0.08e-5)}


# ----------------------------------------------------------------------------- helpers
def great_circle_deg(lon1, lat1, lon2, lat2):
    la1, la2 = np.deg2rad(lat1), np.deg2rad(lat2)
    c = (np.sin(la1) * np.sin(la2)
         + np.cos(la1) * np.cos(la2) * np.cos(np.deg2rad(np.asarray(lon1) - np.asarray(lon2))))
    return np.rad2deg(np.arccos(np.clip(c, -1, 1)))


def deg_to_m(deg):
    return np.deg2rad(deg) * R_SUN_M


def load(cat_dir, position):
    d = load_catalogues(cat_dir)
    if position == "com":
        if "Umbra_CoM_Lon" not in d.columns:
            raise SystemExit("Catalogues have no Umbra_CoM_Lon/Lat columns: re-run "
                             "sharp_pydelta_finder_2v.py, or use --position weighted.")
        d["Lon_deg"], d["Lat_deg"] = d["Umbra_CoM_Lon"], d["Umbra_CoM_Lat"]
    d = add_physics(d)                      # mu, Area_Mm2, Flux_Mx, Lon_corr_deg (co-rotating)
    d["Track_ID"] = d["Umbra_ID"].astype(str).str[1:].astype(int)
    d["Phi_Wb"] = d["Flux_Mx"] * MX_TO_WB
    return d


# ----------------------------------------------------------------------------- K14 pair
def pair_series(d, pid, nid):
    a, b = d[d.Track_ID == pid], d[d.Track_ID == nid]
    m = pd.merge(a, b, on=["Frame", "Time"], suffixes=("_p", "_n")).sort_values("Time")
    D_deg = great_circle_deg(m.Lon_deg_p, m.Lat_deg_p, m.Lon_deg_n, m.Lat_deg_n)
    out = pd.DataFrame({
        "Time": m.Time.values, "Frame": m.Frame.values,
        "D_deg": D_deg, "D_Mm": deg_to_m(D_deg) / 1e6,
        "Phi_pos_Wb": m.Phi_Wb_p.abs().values, "Phi_neg_Wb": m.Phi_Wb_n.abs().values,
        "Area_pos_Mm2": m.Area_Mm2_p.values, "Area_neg_Mm2": m.Area_Mm2_n.values,
        "Lon_pos": m.Lon_deg_p.values, "Lat_pos": m.Lat_deg_p.values,
        "Lon_neg": m.Lon_deg_n.values, "Lat_neg": m.Lat_deg_n.values,
        "Loncorr_pos": m.Lon_corr_deg_p.values, "Loncorr_neg": m.Lon_corr_deg_n.values,
    })
    out["SumPhi_Wb"] = out.Phi_pos_Wb + out.Phi_neg_Wb
    out["GM_Wb_per_m"] = out.SumPhi_Wb / deg_to_m(out.D_deg)
    return out


def pick_pair(d, min_frac, max_sep_mm):
    """K15: opposite-polarity pair (close, <= max_sep_mm) with the largest G_M."""
    nfr = d.Frame.nunique()
    n_seen = d.groupby("Track_ID").Frame.nunique()
    pol = d.groupby("Track_ID").Polarity.first()
    long_ = n_seen[n_seen >= min_frac * nfr].index
    best = None
    for p in [t for t in long_ if pol[t] > 0]:
        for n in [t for t in long_ if pol[t] < 0]:
            s = pair_series(d, p, n)
            if len(s) < min_frac * nfr or s.D_Mm.median() > max_sep_mm:
                continue
            g = s.GM_Wb_per_m.median()
            if best is None or g > best[2]:
                best = (p, n, g, s.D_Mm.median())
    if best is None:
        raise SystemExit("No opposite-polarity pair found; relax --max-sep / --min-frac or give --pair")
    return best


# ----------------------------------------------------------------------------- K15 cluster
def wgm_series(d, pair, radius):
    """Circle fixed (co-rotating) on the area-weighted centre of the pair at its first frame."""
    r0 = pair.iloc[0]
    w = np.array([r0.Area_pos_Mm2, r0.Area_neg_Mm2])
    c_lon = np.average([r0.Loncorr_pos, r0.Loncorr_neg], weights=w)
    c_lat = np.average([r0.Lat_pos, r0.Lat_neg], weights=w)

    rows, members = [], []
    for fr, f in d.groupby("Frame"):
        f = f[great_circle_deg(f.Lon_corr_deg, f.Lat_deg, c_lon, c_lat) <= radius]
        P, N = f[f.Polarity > 0], f[f.Polarity < 0]
        if P.empty or N.empty:
            continue
        lonp, latp = np.average(P.Lon_deg, weights=P.Area_Mm2), np.average(P.Lat_deg, weights=P.Area_Mm2)
        lonn, latn = np.average(N.Lon_deg, weights=N.Area_Mm2), np.average(N.Lat_deg, weights=N.Area_Mm2)
        D_deg = great_circle_deg(lonp, latp, lonn, latn)
        php, phn = P.Phi_Wb.abs().sum(), N.Phi_Wb.abs().sum()
        rows.append(dict(Time=f.Time.iloc[0], Frame=fr, N_pos=len(P), N_neg=len(N),
                         Bary_lon_pos=lonp, Bary_lat_pos=latp, Bary_lon_neg=lonn, Bary_lat_neg=latn,
                         D_deg=D_deg, D_Mm=deg_to_m(D_deg) / 1e6,
                         Phi_pos_Wb=php, Phi_neg_Wb=phn, SumPhi_Wb=php + phn,
                         WGM_Wb_per_m=(php + phn) / deg_to_m(D_deg)))
        members.append(f[["Frame", "Time", "Umbra_ID", "Track_ID", "Polarity", "Lon_deg", "Lat_deg",
                          "Area_Mm2", "Flux_Mx"]])
    mem = pd.concat(members) if members else pd.DataFrame()
    return pd.DataFrame(rows), mem, (c_lon, c_lat)


# ----------------------------------------------------------------------------- diagnostics
def parabola_fit(t, dist):
    """K15 converging/diverging motion: d(t) = a t^2 + b t + c. Returns fit curve and t_min."""
    s = (t - t.iloc[0]).dt.total_seconds().to_numpy() / 3600.0
    ok = np.isfinite(dist.to_numpy())
    if ok.sum() < 5:
        return None, None
    a, b, c = np.polyfit(s[ok], dist.to_numpy()[ok], 2)
    t_min = t.iloc[0] + pd.Timedelta(hours=-b / (2 * a)) if a > 0 else None
    if t_min is not None and not (t.iloc[0] <= t_min <= t.iloc[-1]):
        t_min = None                        # minimum outside the observed window
    return a * s ** 2 + b * s + c, t_min


def flare_diagnostics(df, col, flare_times, label):
    lines = []
    for ft in flare_times:
        pre = df[df.Time <= ft]
        if pre.empty:
            lines.append(f"{label}: flare {ft} is before the series start")
            continue
        imax = pre[col].idxmax()
        g_max, g_fl = pre.loc[imax, col], pre[col].iloc[-1]
        drop = 100 * (g_max - g_fl) / g_max
        lines.append(f"{label}: flare {ft:%H:%M:%S}  max {g_max:.3g} Wb/m at {pre.loc[imax, 'Time']:%H:%M:%S}, "
                     f"at onset {g_fl:.3g} Wb/m, drop {drop:.1f} %")
        if col == "WGM_Wb_per_m":
            for k, (a, b) in K15_CAL.items():
                lines.append(f"    K15 S = a*WGmax + b ({k} fit): {a * g_max + b:.2e} W/m^2  (indicative only)")
    return lines


# ----------------------------------------------------------------------------- plotting
def korsos_figure(df, gcol, glabel, title, fname, flare_times, smooth, phi_labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    def sm(y):
        return y.rolling(smooth, center=True, min_periods=1).median() if smooth > 1 else y

    fig, ax = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    ax[0].plot(df.Time, df[gcol], ".", color="0.7", ms=2)
    ax[0].plot(df.Time, sm(df[gcol]), "k-", lw=1.2)
    ax[0].set_ylabel(glabel)

    ax[1].plot(df.Time, df.D_Mm, ".", color="0.7", ms=2)
    ax[1].plot(df.Time, sm(df.D_Mm), "-", color="tab:orange", lw=1.2)
    fit, t_min = parabola_fit(df.Time, df.D_Mm)
    if fit is not None:
        ax[1].plot(df.Time, fit, "--", color="tab:red", lw=0.8, label="parabolic fit")
        if t_min is not None:
            ax[1].axvline(t_min, color="tab:red", ls=":", lw=0.8, label=f"min {t_min:%H:%M}")
        ax[1].legend(fontsize=8)
    ax[1].set_ylabel("Distance [Mm]")

    ax[2].plot(df.Time, sm(df.SumPhi_Wb), "k-", lw=1.2, label=r"$\Sigma|\Phi|$")
    ax[2].plot(df.Time, sm(df.Phi_pos_Wb), "-", color="tab:red", lw=0.8, label=phi_labels[0])
    ax[2].plot(df.Time, sm(df.Phi_neg_Wb), "-", color="tab:blue", lw=0.8, label=phi_labels[1])
    ax[2].set_ylabel("Unsigned flux [Wb]")
    ax[2].legend(fontsize=8, ncol=3)
    ax[2].set_xlabel("Time [TAI]")
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    for a in ax:
        for ft in flare_times:
            a.axvline(ft, color="tab:green", ls="--", lw=1)
        a.grid(alpha=0.3)
    ax[0].set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
    plt.close(fig)
    return t_min


# ----------------------------------------------------------------------------- main
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cat-dir", default=os.path.join(here, "../results/pydelta_tracker"))
    ap.add_argument("--out-dir", default=None, help="default: <cat-dir>/korsos_gradient")
    ap.add_argument("--pair", default=None, help="pos:neg track IDs, e.g. 3:10 (default: max G_M pair)")
    ap.add_argument("--position", choices=["com", "weighted"], default="com",
                    help="umbra position: centre of mass (default) or B-weighted centroid")
    ap.add_argument("--radius", type=float, default=1.5, help="K15 circle radius [deg] (diameter 3+/-0.5)")
    ap.add_argument("--max-sep", type=float, default=40.0, help="auto pair: max median separation [Mm] (K15: 40)")
    ap.add_argument("--min-frac", type=float, default=0.5, help="auto pair: min fraction of frames seen")
    ap.add_argument("--smooth", type=int, default=9, help="running-median window [frames] for plots (1 = off)")
    ap.add_argument("--flare-time", nargs="*", default=[], help="flare onset(s), e.g. 2024-06-04T08:05")
    a = ap.parse_args()

    d = load(a.cat_dir, a.position)
    print(f"Loaded {d.Frame.nunique()} frames, {len(d)} umbrae, {d.Track_ID.nunique()} track IDs "
          f"({d.Time.min()} -> {d.Time.max()}), position = {a.position}")

    if a.pair:
        pid, nid = (int(x) for x in a.pair.split(":"))
    else:
        pid, nid, g, dm = pick_pair(d, a.min_frac, a.max_sep)
        print(f"Max-G_M pair: U{pid:04}(+) / U{nid:04}(-), median G_M {g:.3g} Wb/m, d {dm:.1f} Mm")

    out_dir = a.out_dir or os.path.join(a.cat_dir, "korsos_gradient")
    os.makedirs(out_dir, exist_ok=True)
    tag = f"U{pid:04}_U{nid:04}_{a.position}"
    flare_times = [pd.Timestamp(t) for t in a.flare_time]

    # --- K14: single pair
    pair = pair_series(d, pid, nid)
    if pair.empty:
        raise SystemExit(f"U{pid:04} and U{nid:04} never appear in the same frame")
    pair.to_csv(os.path.join(out_dir, f"GM_pair_{tag}.csv"), index=False)
    tmin_p = korsos_figure(pair, "GM_Wb_per_m", r"G$_M$ [Wb m$^{-1}$]",
                           f"K14 G$_M$: U{pid:04}(+) – U{nid:04}(−), position = {a.position}",
                           os.path.join(out_dir, f"GM_pair_{tag}.png"), flare_times, a.smooth,
                           (f"U{pid:04} (+)", f"|U{nid:04} (−)|"))

    # --- K15: cluster in a fixed circle around the pair
    wgm, mem, (clon, clat) = wgm_series(d, pair, a.radius)
    wgm.to_csv(os.path.join(out_dir, f"WGM_{tag}_R{a.radius}.csv"), index=False)
    mem.to_csv(os.path.join(out_dir, f"WGM_{tag}_R{a.radius}_members.csv"), index=False)
    tmin_w = None
    if not wgm.empty:
        tmin_w = korsos_figure(wgm, "WGM_Wb_per_m", r"WG$_M$ [Wb m$^{-1}$]",
                               f"K15 WG$_M$: R = {a.radius}° around U{pid:04}/U{nid:04} "
                               f"(lon$_{{t0}}$ {clon:.2f}°, lat {clat:.2f}°), position = {a.position}",
                               os.path.join(out_dir, f"WGM_{tag}_R{a.radius}.png"), flare_times, a.smooth,
                               (r"$\Sigma\Phi_+$", r"$\Sigma|\Phi_-|$"))

    # --- summary
    rep = [f"Pair U{pid:04}(+)/U{nid:04}(-), {len(pair)} common frames, position = {a.position}",
           f"  G_M  {pair.GM_Wb_per_m.min():.3g} - {pair.GM_Wb_per_m.max():.3g} Wb/m, "
           f"d {pair.D_Mm.min():.2f} - {pair.D_Mm.max():.2f} Mm, "
           f"distance-fit minimum: {tmin_p if tmin_p is not None else 'none (diverging/no minimum)'}"]
    if not wgm.empty:
        rep += [f"WG_M, R = {a.radius} deg: {len(wgm)} frames, "
                f"{wgm.N_pos.median():.0f} (+) / {wgm.N_neg.median():.0f} (-) umbrae (median)",
                f"  WG_M {wgm.WGM_Wb_per_m.min():.3g} - {wgm.WGM_Wb_per_m.max():.3g} Wb/m, "
                f"d_pn {wgm.D_Mm.min():.2f} - {wgm.D_Mm.max():.2f} Mm, "
                f"distance-fit minimum: {tmin_w if tmin_w is not None else 'none (diverging/no minimum)'}"]
    rep += flare_diagnostics(pair, "GM_Wb_per_m", flare_times, "G_M ")
    if not wgm.empty:
        rep += flare_diagnostics(wgm, "WGM_Wb_per_m", flare_times, "WG_M")
    print("\n".join(rep))
    with open(os.path.join(out_dir, f"summary_{tag}_R{a.radius}.txt"), "w") as fh:
        fh.write("\n".join(rep) + "\n")
    print(f"Outputs written to {out_dir}")


if __name__ == "__main__":
    main()
