"""
RFI survey analysis, 2-8 GHz (spectrum analyser + LNA).

For every pointing (elevation / azimuth) this script makes:
  * an overview figure: waterfall, channel occupancy, integrated PSD, band occupancy
  * a power-distribution figure: histograms + Gamma / Gaussian / Gumbel fits and CDFs
  * a spectral-kurtosis figure
and, across all pointings, summary figures and CSV tables.

Usage:
    python src/rfi_analysis.py --data data --out results
"""
import argparse
import os
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from scipy import stats
from scipy.ndimage import median_filter

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
F_START, F_STOP, N_POINTS = 2000.0, 8000.0, 1001   # MHz, analyser span and points
OCC_THRESHOLD_DB = 5.0     # occupancy: power > noise floor + this many dB
SK_BLOCK = 16              # spectral kurtosis: sweeps per block (M)
CLEAN_BANDS = [(4600, 5100), (6000, 8000)]   # MHz, RFI-free, used to calibrate N and SK limits
SUB_BANDS = [(2000, 3000), (3000, 4000), (4000, 5000), (5000, 6000), (6000, 7000), (7000, 8000)]
# channels shown in the power-distribution figure
DIST_CHANNELS = [("Clean", 2870), ("Clean", 4730), ("Clean", 6836),
                 ("RFI (Impulsive)", 2414), ("RFI (Persistent)", 2138), ("RFI (Intermittent)", 3530)]
# frequency allocations drawn on the summary plots
BANDS = [("LTE B1", 2110, 2170), ("LTE B40", 2300, 2400), ("Wi-Fi 2.4", 2400, 2483.5),
         ("LTE/5G B41", 2496, 2690), ("S-band radar", 2700, 2900), ("5G n78", 3300, 3670),
         ("Sat C-band", 3700, 4200), ("Wi-Fi 5", 5150, 5350), ("Wi-Fi 5", 5470, 5725), ("Wi-Fi 5", 5725, 5875)]
BAND_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860",
               "#DA8BC3", "#8C8C8C", "#8C8C8C", "#8C8C8C"]

F = np.linspace(F_START, F_STOP, N_POINTS)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})


def band(lo, hi):
    """Boolean mask of channels between lo and hi MHz."""
    return (F >= lo) & (F <= hi)


CLEAN = np.zeros_like(F, dtype=bool)
for lo, hi in CLEAN_BANDS:
    CLEAN |= band(lo, hi)


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_pointings(data_dir):
    """Read data/pointings.csv and every CSV it lists."""
    table = pd.read_csv(os.path.join(data_dir, "pointings.csv"))
    recs = []
    for _, row in table.iterrows():
        df = pd.read_csv(os.path.join(data_dir, row["file"]))
        t = pd.to_datetime(df["Timestamp"], format="%Y%m%dT%H%M%S").values
        P = df.drop(columns=["Timestamp"]).values.astype(np.float64)   # dBm, sweeps x channels
        el = int(row["elevation_deg"])
        az = None if el == 90 else float(row["azimuth_deg"])
        recs.append(dict(el=el, az=az, t=t, P=P))
    return recs


def label(r):
    return "Zenith (El 90°)" if r["el"] == 90 else f"Elevation: {r['el']}° | Azimuth: {r['az']:.1f}°"


def tag(r):
    return "el90_zenith" if r["el"] == 90 else f"el{r['el']:02d}_az{int(r['az']):03d}"


# ----------------------------------------------------------------------------
# Noise floor and occupancy
# ----------------------------------------------------------------------------
def noise_floor(spec_db, iters=6, width=101, clip_db=1.0):
    """
    Noise-floor estimate across frequency.
    Median filter, then repeatedly replace channels more than clip_db above the
    filtered curve and filter again, so that wide signals (e.g. 200 MHz of 5G n78)
    do not pull the floor up. Edges use the nearest value (no zero padding).
    """
    s = spec_db.copy()
    for _ in range(iters):
        b = median_filter(s, size=width, mode="nearest")
        b = median_filter(b, size=31, mode="nearest")
        s = np.where(spec_db > b + clip_db, b, spec_db)
    return b


def occupancy(P_db, floor_db, threshold_db=OCC_THRESHOLD_DB):
    """% of sweeps in which each channel is more than threshold_db above the floor."""
    return 100.0 * ((P_db - floor_db) > threshold_db).mean(axis=0)


# ----------------------------------------------------------------------------
# Spectral kurtosis
# ----------------------------------------------------------------------------
def sk_ratio(P_db, M=SK_BLOCK):
    """
    For blocks of M sweeps: R = M*S2/S1^2 - 1 on linear power.
    R is (variance / mean^2) of the power, which for pure noise equals ~1/N.
    Returns an array (n_blocks x channels).
    """
    L = 10 ** (P_db / 10.0)
    nb = L.shape[0] // M
    L = L[: nb * M].reshape(nb, M, -1)
    S1 = L.sum(axis=1)
    S2 = (L ** 2).sum(axis=1)
    return M * S2 / S1 ** 2 - 1


def calibrate_N(ratios, M=SK_BLOCK):
    """Effective N chosen so that RFI-free channels give SK = 1 (median)."""
    r = np.median(np.concatenate(ratios)[:, CLEAN])
    return (M - 1) / M / r


def spectral_kurtosis(ratio, N, M=SK_BLOCK):
    """Generalised SK (Nita & Gary 2010) per block, averaged over blocks."""
    return ((M * N + 1) / (M - 1) * ratio).mean(axis=0)


# ----------------------------------------------------------------------------
# Per-pointing figures
# ----------------------------------------------------------------------------
def fig_overview(x, path):
    r, P = x["r"], x["P"]
    L = label(r)
    tmin = (r["t"] - r["t"][0]).astype("timedelta64[s]").astype(float) / 60
    fig, ax = plt.subplots(2, 2, figsize=(17, 9.5))

    a = ax[0, 0]
    im = a.imshow(P, aspect="auto", origin="lower", extent=[F[0] - 3, F[-1] + 3, tmin[0], tmin[-1]],
                  cmap="viridis", vmin=-98, vmax=-40, interpolation="nearest")
    a.grid(False)
    fig.colorbar(im, ax=a, pad=0.01).set_label("Power (dBm)", fontweight="bold")
    a.set_title(f"RFI Waterfall Plot | {L}", fontweight="bold")
    a.set_xlabel("Frequency (MHz)", fontweight="bold")
    a.set_ylabel(f"Elapsed Time (Minutes) | Start: {str(r['t'][0])[:19].replace('T', ' ')}", fontweight="bold")

    a = ax[0, 1]
    a.fill_between(F, x["occ"], color="#3d8bfd", alpha=0.75, lw=0,
                   label=f"Channel Occupancy (> floor + {OCC_THRESHOLD_DB:.0f} dB)")
    a.plot(F, x["occ"], color="#0b3ea8", lw=0.7)
    a.set_ylim(0, 105); a.set_xlim(1950, 8050); a.legend(loc="upper right", fontsize=8)
    a.set_title(f"Channel Occupancy | {L}", fontweight="bold")
    a.set_xlabel("Frequency (MHz)", fontweight="bold"); a.set_ylabel("Occupancy (%)", fontweight="bold")

    a = ax[1, 0]
    psd = 10 * np.log10(np.mean(10 ** (P / 10), axis=0))
    a.plot(F, psd, color="#3b5bdb", lw=0.8, label="Integrated PSD (time-averaged power)")
    a.plot(F, x["floor"], color="0.45", ls="--", lw=0.8, label="Estimated noise floor")
    a.set_ylim(-100, 0); a.set_xlim(F_START, F_STOP); a.legend(loc="upper right", fontsize=8)
    a.set_title(f"Power Spectral Density | {L}", fontweight="bold")
    a.set_xlabel("Frequency (MHz)", fontweight="bold"); a.set_ylabel("Power (dBm)", fontweight="bold")

    a = ax[1, 1]
    vals = [x["occ"][band(s, e - 1)].mean() for s, e in SUB_BANDS]
    a.bar(range(len(SUB_BANDS)), vals, color="#2b2f8f", edgecolor="k", width=0.8)
    for i, v in enumerate(vals):
        a.text(i, v + 1, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    a.set_xticks(range(len(SUB_BANDS))); a.set_xticklabels([f"{s}-{e}" for s, e in SUB_BANDS], rotation=45)
    a.set_ylim(0, 100)
    a.set_title(f"Band-Integrated Spectral Occupancy | {L}", fontweight="bold")
    a.set_xlabel("Frequency Sub-Bands (MHz)", fontweight="bold"); a.set_ylabel("Mean Occupancy (%)", fontweight="bold")

    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def fig_distributions(x, sk_lo, sk_hi, path):
    """Histograms and CDFs with Gamma, Gaussian and Gumbel fits. Returns best fit for each clean channel."""
    P = x["P"]
    best = []
    fig, ax = plt.subplots(2, 6, figsize=(22, 7.2))
    for j, (kind, fr) in enumerate(DIST_CHANNELS):
        i = int(np.argmin(abs(F - fr)))
        p = 10 ** (P[:, i] / 10) * 1e9            # mW -> pW
        unit = "pW"
        if np.median(p) > 1000:
            p, unit = p / 1000, "nW"
        flagged = (x["sk"][i] > sk_hi) | (x["sk"][i] < sk_lo)
        name = kind if kind != "Clean" else ("Clean" if not flagged else "Expected clean (RFI here)")
        heavy = p.max() / np.median(p) > 20

        ga = stats.gamma.fit(p, floc=0)
        no = stats.norm.fit(p)
        gu = stats.gumbel_r.fit(p)
        ks = {n: stats.kstest(p, (lambda v, d=d, a_=a_: d.cdf(v, *a_))).statistic
              for n, d, a_ in [("Gamma", stats.gamma, ga), ("Gaussian", stats.norm, no), ("Gumbel", stats.gumbel_r, gu)]}
        if kind == "Clean":
            best.append(min(ks, key=ks.get))

        # top row: histogram
        a = ax[0, j]
        cut = np.percentile(p, 95) * 1.05 if heavy else p.max()
        pin = p[p <= cut]
        width = (cut - pin.min()) / 25
        a.hist(pin, bins=25, weights=np.full(len(pin), 1 / (len(p) * width)), color="#8fb3f5", edgecolor="white")
        xs = np.linspace(max(1e-6, p.min() * 0.8), cut, 400)
        a.plot(xs, stats.gamma.pdf(xs, *ga), "r-", lw=1.6, label="Gamma (χ²)")
        a.plot(xs, stats.norm.pdf(xs, *no), "k--", lw=1.1, label="Gaussian")
        a.plot(xs, stats.gumbel_r.pdf(xs, *gu), color="#1a9e77", ls=":", lw=1.6, label="Gumbel (Peak)")
        if heavy:
            a.text(0.97, 0.6, f"Tail up to\n{p.max():.1f} {unit}", transform=a.transAxes, ha="right",
                   fontsize=8, bbox=dict(fc="#fff3c4", ec="#d4a017"))
        a.set_title(f"{name}\n{F[i]:.1f} MHz (Bin {i + 1}) | SK = {x['sk'][i]:.2f}", fontsize=9.5)
        a.set_xlabel(f"Power ({unit})"); a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        if j == 0:
            a.set_ylabel("PDF (1/pW)"); a.legend(fontsize=7, loc="upper right")
        a.text(0.03, 0.97, "KS distance\n" + "\n".join(f"{n}: {v:.3f}" for n, v in ks.items()),
               transform=a.transAxes, va="top", fontsize=6.5, bbox=dict(fc="white", ec="0.8", alpha=0.85))

        # bottom row: CDF
        a = ax[1, j]
        s = np.sort(p); e = np.arange(1, len(s) + 1) / len(s)
        xs2 = np.geomspace(s.min() * 0.8, s.max() * 1.2, 500) if heavy else np.linspace(s.min() * 0.9, s.max() * 1.05, 500)
        a.plot(s, e, color="#1f3fbf", lw=1.6, label="Empirical CDF", drawstyle="steps-post")
        a.plot(xs2, stats.gamma.cdf(xs2, *ga), "r-", lw=1.1, label="Gamma CDF")
        a.plot(xs2, stats.norm.cdf(xs2, *no), "k--", lw=1, label="Gaussian CDF")
        a.plot(xs2, stats.gumbel_r.cdf(xs2, *gu), color="#1a9e77", ls=":", lw=1.3, label="Gumbel CDF")
        a.axvline(np.percentile(p, 95), color="orange", ls=":", lw=1)
        a.axhline(0.95, color="orange", ls=":", lw=1, label="95% quantile")
        if heavy:
            a.set_xscale("log"); a.set_xlabel(f"Power ({unit}) [log]")
        else:
            a.set_xlabel(f"Power ({unit})"); a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        a.set_ylim(-0.02, 1.03)
        if j == 0:
            a.set_ylabel("CDF"); a.legend(fontsize=7, loc="lower right")

    fig.suptitle(f"Power distributions of clean and RFI channels | {label(x['r'])}", fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)
    return best


def fig_sk(x, N, sk_lo, sk_hi, path):
    fig, a = plt.subplots(figsize=(17, 4.6))
    a.semilogy(F, x["sk"], color="#1f3fbf", lw=0.8, label="Spectral kurtosis")
    a.axhline(1, color="g", ls="--", lw=0.9, label="Pure noise (SK = 1)")
    a.axhline(sk_hi, color="r", lw=0.9, label=f"Limits ({sk_lo:.2f} / {sk_hi:.2f})")
    a.axhline(sk_lo, color="r", lw=0.9)
    bad = (x["sk"] > sk_hi) | (x["sk"] < sk_lo)
    a.scatter(F[bad], x["sk"][bad], color="r", s=8, zorder=5, label=f"Flagged RFI ({bad.sum()} channels)")
    a.set_ylim(0.02, 500); a.set_xlim(F_START, F_STOP); a.legend(fontsize=8, loc="upper right", ncol=2)
    a.set_title(f"Spectral Kurtosis | {label(x['r'])}   (blocks of M = {SK_BLOCK} sweeps, N = {N:.1f})", fontweight="bold")
    a.set_xlabel("Frequency (MHz)", fontweight="bold"); a.set_ylabel("Spectral kurtosis", fontweight="bold")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


# ----------------------------------------------------------------------------
# Summary figures
# ----------------------------------------------------------------------------
def shade(ax, text=False, ymax=None):
    for (n, a, c), col in zip(BANDS, BAND_COLORS):
        ax.axvspan(a, c, color=col, alpha=0.10, lw=0)
        if text and (n != "Wi-Fi 5" or a == 5470):
            ax.text((a + c) / 2, ymax, n, rotation=90, ha="center", va="top", fontsize=7, color=col,
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5), zorder=5)


def summary_figures(res, T, out):
    # occupancy matrix
    O = np.array([x["occ"] for x in res])
    labs = [label(x["r"]).replace("Elevation: ", "").replace(" | Azimuth: ", "/").replace("Zenith (El 90°)", "Zenith") for x in res]
    fig, ax = plt.subplots(figsize=(15, 8.5))
    im = ax.imshow(O, aspect="auto", cmap="magma", vmin=0, vmax=100,
                   extent=[F[0] - 3, F[-1] + 3, len(res) - 0.5, -0.5], interpolation="nearest")
    ax.set_yticks(range(len(res))); ax.set_yticklabels(labs, fontsize=8); ax.grid(False)
    els = [x["r"]["el"] for x in res]
    for k in range(1, len(els)):
        if els[k] != els[k - 1]:
            ax.axhline(k - 0.5, color="w", lw=1)
    for n, a, c in BANDS:
        if n == "Wi-Fi 5" and a != 5470:
            continue
        ax.text((a + c) / 2, -0.9, n, rotation=90, ha="center", va="bottom", fontsize=7.5)
    ax.set_xlabel("Frequency (MHz)"); ax.set_ylabel("Pointing (elevation° / azimuth°)")
    fig.colorbar(im, ax=ax, pad=0.01).set_label(f"Occupancy (% of time > {OCC_THRESHOLD_DB:.0f} dB above floor)")
    ax.set_title("Occupancy of 2–8 GHz for every pointing", loc="left", fontsize=13, pad=62)
    fig.tight_layout(); fig.savefig(f"{out}/occupancy_matrix_all_pointings.png", dpi=120); plt.close(fig)

    # spectrum overview
    allP = np.concatenate([x["P"] for x in res])
    fig, ax = plt.subplots(figsize=(15, 5.5))
    ax.plot(F, allP.max(0), color="#C44E52", lw=0.7, label="Max hold (all pointings)")
    ax.plot(F, np.percentile(allP, 95, 0), color="#DD8452", lw=0.7, label="95th percentile")
    ax.plot(F, np.median(allP, 0), color="#4C72B0", lw=0.9, label="Median")
    ax.plot(F, noise_floor(np.median(allP, 0)), "k--", lw=0.8, label="Estimated noise floor")
    shade(ax, True, -42); ax.set_ylim(-100, -40); ax.set_xlim(F_START, F_STOP)
    ax.set_xlabel("Frequency (MHz)"); ax.set_ylabel("Power (dBm per 6 MHz bin)")
    ax.legend(loc="upper right", fontsize=8, ncol=4)
    ax.set_title("Spectrum overview: all pointings combined", loc="left", fontsize=13)
    fig.tight_layout(); fig.savefig(f"{out}/spectrum_overview.png", dpi=120); plt.close(fig)

    # band level / occupancy vs azimuth
    panels = [("LTE B1 (2110–2170)", "medexcess_dB_B1_2110_2170"), ("LTE B40 (2300–2390)", "medexcess_dB_B40_2300_2390"),
              ("5G n78 (3400–3600)", "medexcess_dB_n78_3400_3600"), ("Wi-Fi 2.4 GHz", "occ_WiFi24_2400_2484"),
              ("Signal at 3930–4010", "occ_3930_4010"), ("Signal at 4260–4295", "occ_4260_4295")]
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True)
    for a, (t, key) in zip(axs.ravel(), panels):
        for el, c, m in [(0, "#C44E52", "o"), (30, "#4C72B0", "s"), (60, "#55A868", "^")]:
            s = T[T.elevation == el]
            if len(s):
                a.plot(s.azimuth, s[key], marker=m, color=c, label=f"El {el}°")
        z = T[T.elevation == 90]
        if len(z):
            a.axhline(z[key].iloc[0], color="k", ls=":", label="Zenith")
        a.set_title(t, loc="left")
        a.set_ylabel("Occupancy (%)" if key.startswith("occ") else "Median level above floor (dB)")
        a.set_xticks(range(0, 361, 60))
    for a in axs[1]:
        a.set_xlabel("Azimuth (°)")
    axs[0, 0].legend(fontsize=8)
    fig.suptitle("How the main signals change with pointing direction", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(); fig.savefig(f"{out}/band_vs_azimuth.png", dpi=120); plt.close(fig)

    # sky maps
    fig = plt.figure(figsize=(12, 5.6))
    for i, (k, t, cm) in enumerate([("pct_band_occupied_gt10pct", "% of 2–8 GHz occupied (>10% of time)", "magma"),
                                    ("pct_channels_SK_flagged", "% of channels flagged by spectral kurtosis", "viridis")]):
        a = fig.add_subplot(1, 2, i + 1, projection="polar")
        a.set_theta_zero_location("N"); a.set_theta_direction(-1)
        sc = a.scatter(np.deg2rad(T.azimuth.fillna(0)), 90 - T.elevation, c=T[k], s=260, cmap=cm, edgecolor="k", vmin=0)
        a.set_rlim(0, 95); a.set_rticks([0, 30, 60, 90]); a.set_yticklabels(["90°", "60°", "30°", "0°"], fontsize=8)
        a.set_title(t, fontsize=11, pad=18); fig.colorbar(sc, ax=a, pad=0.1, shrink=0.8)
    fig.suptitle("Sky maps (centre = zenith, edge = horizon; azimuth 0° at top)", fontsize=12)
    fig.tight_layout(); fig.savefig(f"{out}/sky_map.png", dpi=120); plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="folder with pointings.csv and the CSV files")
    ap.add_argument("--out", default="results", help="output folder")
    args = ap.parse_args()

    fig_dir = os.path.join(args.out, "figures", "pointings")
    sum_dir = os.path.join(args.out, "figures", "summary")
    tab_dir = os.path.join(args.out, "tables")
    for d in (fig_dir, sum_dir, tab_dir):
        os.makedirs(d, exist_ok=True)

    recs = load_pointings(args.data)
    print(f"Loaded {len(recs)} pointings")

    ratios = [sk_ratio(r["P"]) for r in recs]
    N = calibrate_N(ratios)

    res = []
    for r, ra in zip(recs, ratios):
        P = r["P"]
        floor = noise_floor(np.median(P, axis=0))
        res.append(dict(r=r, P=P, floor=floor, ex=P - floor, occ=occupancy(P, floor), sk=spectral_kurtosis(ra, N)))

    clean_sk = np.concatenate([x["sk"][CLEAN] for x in res])
    sk_lo, sk_hi = np.percentile(clean_sk, [0.135, 99.865])   # 3-sigma range of RFI-free channels
    print(f"Effective N = {N:.1f}; SK limits = {sk_lo:.3f} / {sk_hi:.3f}")

    best_fits = []
    for x in res:
        t = tag(x["r"])
        fig_overview(x, f"{fig_dir}/{t}_overview.png")
        best_fits += fig_distributions(x, sk_lo, sk_hi, f"{fig_dir}/{t}_distributions.png")
        fig_sk(x, N, sk_lo, sk_hi, f"{fig_dir}/{t}_sk.png")
        print("  done", t)

    # tables
    rows = []
    for x in res:
        r, o, ex, sk = x["r"], x["occ"], x["ex"], x["sk"]
        d = dict(elevation=r["el"], azimuth=r["az"] if r["az"] is not None else np.nan,
                 start=str(r["t"][0])[:19], sweeps=r["P"].shape[0],
                 floor_2p5GHz_dBm=round(float(x["floor"][np.argmin(abs(F - 2502))]), 2),
                 floor_6p5GHz_dBm=round(float(x["floor"][np.argmin(abs(F - 6500))]), 2),
                 pct_band_occupied_gt10pct=round(100 * (o > 10).mean(), 2),
                 mean_occupancy_pct=round(float(o.mean()), 2),
                 pct_channels_SK_flagged=round(100 * ((sk > sk_hi) | (sk < sk_lo)).mean(), 2))
        for n, a, c in [("B1_2110_2170", 2110, 2170), ("B40_2300_2390", 2300, 2390), ("WiFi24_2400_2484", 2400, 2484),
                        ("B41_2496_2690", 2496, 2690), ("S_2700_2900", 2700, 2900), ("n78_3400_3600", 3400, 3600),
                        ("3620_3710", 3620, 3710), ("3930_4010", 3930, 4010), ("4260_4295", 4260, 4295),
                        ("4470_4490", 4470, 4490), ("WiFi5_5150_5875", 5150, 5875)]:
            d["occ_" + n] = round(float(o[band(a, c)].mean()), 1)
            d["medexcess_dB_" + n] = round(float(np.median(ex[:, band(a, c)])), 1)
        i36 = int(np.argmin(abs(F - 2036)))
        d["occ_2036"] = round(float(o[i36]), 1)
        d["SK_2036"] = round(float(sk[i36]), 2)
        rows.append(d)
    T = pd.DataFrame(rows)
    T.to_csv(f"{tab_dir}/pointing_summary.csv", index=False)
    pd.DataFrame({"freq_MHz": F, **{tag(x["r"]): x["occ"].round(2) for x in res}}).to_csv(
        f"{tab_dir}/occupancy_all_pointings.csv", index=False)
    pd.DataFrame({"freq_MHz": F, **{tag(x["r"]): x["sk"].round(3) for x in res}}).to_csv(
        f"{tab_dir}/spectral_kurtosis_all_pointings.csv", index=False)

    summary_figures(res, T, sum_dir)

    with open(f"{tab_dir}/parameters.txt", "w") as fh:
        fh.write(f"Occupancy threshold: noise floor + {OCC_THRESHOLD_DB} dB\n")
        fh.write(f"SK block size M = {SK_BLOCK} sweeps\n")
        fh.write(f"Effective N (calibrated on {CLEAN_BANDS} MHz) = {N:.2f}\n")
        fh.write(f"SK limits (3-sigma of clean channels) = {sk_lo:.3f} / {sk_hi:.3f}\n")
        fh.write(f"Best-fitting distribution in clean channels: {dict(Counter(best_fits))}\n")
    print("Best fit in clean channels:", dict(Counter(best_fits)))
    print("Finished. Results in", args.out)


if __name__ == "__main__":
    main()
