#!/usr/bin/env python3
"""
Generate comparison figures: Bartlett vs MUSIC on Intel .dat baseline data.
Mirrors the style of plot_baseline_validation.py.

Usage:
    python3 scripts/plot_bartlett_vs_music.py
    python3 scripts/plot_bartlett_vs_music.py --bartlett results/bartlett_vs_music/bartlett_results.json \
                                              --music results/bartlett_vs_music/music_results.json
"""

import argparse
import json
import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ---------- Config ----------

CATEGORY_ORDER = ["10cm", "30cm", "50cm", "70cm", "80cm", "90cm", "Forward", "Right"]

CATEGORY_COLORS = {
    "10cm": "#4C72B0", "30cm": "#55A868", "50cm": "#C44E52",
    "70cm": "#8172B2", "80cm": "#CCB974", "90cm": "#64B5CD",
    "Forward": "#E5AE38", "Right": "#6D904F",
}

DATA_ROOT = "/home/ward/WSR_Project/Data-WSR/single_antenna"


# ---------- Helpers ----------

def parse_category(suffix):
    if "forward" in suffix:
        return "Forward"
    elif "right" in suffix:
        return "Right"
    return suffix.split("_")[0]


def extract_records(all_results):
    records = []
    for suffix, stats in sorted(all_results.items()):
        if not stats:
            continue
        try:
            gt_az  = stats["a_INFO_Transmitting_robot"]["groundtruth_azimuth"]
            peaks  = stats["d_INFO_AOA_profile"]["Top_N_peaks"]
            est_az = peaks["1"]["estimated_azimuth"]
            err_az = peaks["1"]["azimuth_error"]
            pkts   = stats["c_INFO_Performance"]["Packets_Used"]
            t_sec  = stats["c_INFO_Performance"]["time(sec)"]

            # Also find the best peak (minimum absolute error among top 5)
            best_err = abs(err_az)
            best_est = est_az
            for k in ["2", "3", "4", "5"]:
                if k in peaks:
                    e = abs(peaks[k]["azimuth_error"])
                    if e < best_err:
                        best_err = e
                        best_est = peaks[k]["estimated_azimuth"]

            records.append(dict(
                suffix=suffix, category=parse_category(suffix),
                gt=gt_az, est=est_az, error=err_az,
                abs_error=abs(err_az), packets=pkts, time=t_sec,
                best_abs_error=best_err, best_est=best_est,
            ))
        except (KeyError, TypeError):
            print(f"  [WARN] skipping {suffix}")
    cat_rank = {c: i for i, c in enumerate(CATEGORY_ORDER)}
    records.sort(key=lambda r: (cat_rank.get(r["category"], 99), r["suffix"]))
    return records


# ---------- Main ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bartlett", default="results/bartlett_vs_music/bartlett_results.json")
    parser.add_argument("--music", default="results/bartlett_vs_music/music_results.json")
    parser.add_argument("-o", "--outdir", default="results/bartlett_vs_music")
    args = parser.parse_args()

    with open(args.bartlett) as f:
        bartlett_data = json.load(f)
    with open(args.music) as f:
        music_data = json.load(f)

    os.makedirs(args.outdir, exist_ok=True)

    bart_records = extract_records(bartlett_data)
    music_records = extract_records(music_data)

    if not bart_records:
        print("No Bartlett results found.")
        return

    # Build lookup by suffix
    music_by_suffix = {r["suffix"]: r for r in music_records}

    # ============================================================
    # Figure 1: Side-by-side bar chart (top-1 peak error)
    # ============================================================
    fig1, ax1 = plt.subplots(figsize=(12, 5))

    suffixes = [r["suffix"] for r in bart_records]
    bart_errs = [r["abs_error"] for r in bart_records]
    music_errs = [music_by_suffix[s]["abs_error"] if s in music_by_suffix else np.nan
                  for s in suffixes]
    colors = [CATEGORY_COLORS.get(r["category"], "#999") for r in bart_records]

    x = np.arange(len(bart_records))
    w = 0.35

    ax1.bar(x - w/2, bart_errs, w, label="Bartlett",
            color=colors, edgecolor="black", linewidth=0.4)
    ax1.bar(x + w/2, music_errs, w, label="MUSIC",
            color=[c + "77" for c in colors], edgecolor="black", linewidth=0.4,
            hatch="//")

    ax1.axhline(y=5, color="green", ls="--", lw=0.8, alpha=0.6)
    ax1.axhline(y=10, color="orange", ls="--", lw=0.8, alpha=0.6)

    labels = [r["suffix"].replace("_", " ") for r in bart_records]
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=55, ha="right", fontsize=7.5)
    ax1.set_ylabel("Absolute Azimuth Error (deg)")
    ax1.set_title("Bartlett vs MUSIC — Top-1 Peak Error on Intel .dat Data")

    ax1.legend(handles=[
        Patch(facecolor="#666", edgecolor="black", lw=0.4, label="Bartlett"),
        Patch(facecolor="#aaa", edgecolor="black", lw=0.4, hatch="//", label="MUSIC"),
        plt.Line2D([0], [0], color="green", ls="--", lw=0.8, label="5 deg"),
        plt.Line2D([0], [0], color="orange", ls="--", lw=0.8, label="10 deg"),
    ], fontsize=8, loc="upper left", ncol=2)

    # Summary annotation
    bart_valid = [e for e in bart_errs if not np.isnan(e)]
    music_valid = [e for e in music_errs if not np.isnan(e)]
    ax1.text(0.98, 0.95,
             f"Bartlett: mean={np.mean(bart_valid):.1f} deg, median={np.median(bart_valid):.1f} deg\n"
             f"MUSIC:    mean={np.mean(music_valid):.1f} deg, median={np.median(music_valid):.1f} deg",
             transform=ax1.transAxes, fontsize=8, ha="right", va="top", family="monospace",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

    fig1.tight_layout()
    path1 = os.path.join(args.outdir, "bartlett_vs_music_comparison.png")
    fig1.savefig(path1, dpi=200)
    print(f"Saved: {path1}")
    plt.close(fig1)

    # ============================================================
    # Figure 2: Best-of-5 peaks comparison
    # ============================================================
    fig2, ax2 = plt.subplots(figsize=(12, 5))

    bart_best = [r["best_abs_error"] for r in bart_records]
    music_best = [music_by_suffix[s]["best_abs_error"] if s in music_by_suffix else np.nan
                  for s in suffixes]

    ax2.bar(x - w/2, bart_best, w, label="Bartlett (best of 5)",
            color=colors, edgecolor="black", linewidth=0.4)
    ax2.bar(x + w/2, music_best, w, label="MUSIC (best of 5)",
            color=[c + "77" for c in colors], edgecolor="black", linewidth=0.4,
            hatch="//")

    ax2.axhline(y=5, color="green", ls="--", lw=0.8, alpha=0.6)
    ax2.axhline(y=10, color="orange", ls="--", lw=0.8, alpha=0.6)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=55, ha="right", fontsize=7.5)
    ax2.set_ylabel("Absolute Azimuth Error (deg)")
    ax2.set_title("Bartlett vs MUSIC — Best-of-5 Peaks Error on Intel .dat Data")

    bart_b_valid = [e for e in bart_best if not np.isnan(e)]
    music_b_valid = [e for e in music_best if not np.isnan(e)]
    ax2.text(0.98, 0.95,
             f"Bartlett: mean={np.mean(bart_b_valid):.1f} deg, median={np.median(bart_b_valid):.1f} deg\n"
             f"MUSIC:    mean={np.mean(music_b_valid):.1f} deg, median={np.median(music_b_valid):.1f} deg",
             transform=ax2.transAxes, fontsize=8, ha="right", va="top", family="monospace",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

    ax2.legend(handles=[
        Patch(facecolor="#666", edgecolor="black", lw=0.4, label="Bartlett"),
        Patch(facecolor="#aaa", edgecolor="black", lw=0.4, hatch="//", label="MUSIC"),
        plt.Line2D([0], [0], color="green", ls="--", lw=0.8, label="5 deg"),
        plt.Line2D([0], [0], color="orange", ls="--", lw=0.8, label="10 deg"),
    ], fontsize=8, loc="upper left", ncol=2)

    fig2.tight_layout()
    path2 = os.path.join(args.outdir, "bartlett_vs_music_best_of_5.png")
    fig2.savefig(path2, dpi=200)
    print(f"Saved: {path2}")
    plt.close(fig2)

    # ============================================================
    # Figure 3: GT vs Estimated scatter (both methods)
    # ============================================================
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(10, 5))

    for ax, recs, title in [(ax3a, bart_records, "Bartlett"),
                             (ax3b, music_records, "MUSIC")]:
        for cat in CATEGORY_ORDER:
            idx = [r for r in recs if r["category"] == cat]
            if idx:
                ax.scatter([r["gt"] for r in idx], [r["est"] for r in idx],
                           color=CATEGORY_COLORS.get(cat, "#999"), label=cat, s=40, zorder=5)

        gts = [r["gt"] for r in recs]
        ests = [r["est"] for r in recs]
        if gts and ests:
            lim_min = min(min(gts), min(ests)) - 10
            lim_max = max(max(gts), max(ests)) + 10
            ax.plot([lim_min, lim_max], [lim_min, lim_max], "k--", lw=0.8, alpha=0.5)
            ax.set_xlim(lim_min, lim_max)
            ax.set_ylim(lim_min, lim_max)

        ax.set_xlabel("Ground Truth Azimuth (deg)")
        ax.set_ylabel("Estimated Azimuth (deg)")
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.legend(fontsize=6, loc="upper left")
        ax.grid(True, alpha=0.3)

    fig3.tight_layout()
    path3 = os.path.join(args.outdir, "bartlett_vs_music_scatter.png")
    fig3.savefig(path3, dpi=200)
    print(f"Saved: {path3}")
    plt.close(fig3)

    # ============================================================
    # Figure 4: Execution time comparison
    # ============================================================
    fig4, ax4 = plt.subplots(figsize=(12, 4))

    bart_times = [r["time"] for r in bart_records]
    music_times = [music_by_suffix[s]["time"] if s in music_by_suffix else np.nan
                   for s in suffixes]

    ax4.bar(x - w/2, bart_times, w, label="Bartlett", color="#4C72B0", edgecolor="black", lw=0.4)
    ax4.bar(x + w/2, music_times, w, label="MUSIC", color="#C44E52", edgecolor="black", lw=0.4)

    ax4.set_xticks(x)
    ax4.set_xticklabels(labels, rotation=55, ha="right", fontsize=7.5)
    ax4.set_ylabel("Time (seconds)")
    ax4.set_title("Execution Time: Bartlett vs MUSIC")
    ax4.legend(fontsize=8)

    fig4.tight_layout()
    path4 = os.path.join(args.outdir, "bartlett_vs_music_time.png")
    fig4.savefig(path4, dpi=200)
    print(f"Saved: {path4}")
    plt.close(fig4)

    # ============================================================
    # Summary statistics
    # ============================================================
    print(f"\n{'='*60}")
    print(f"{'Bartlett vs MUSIC Summary':^60}")
    print(f"{'='*60}")

    print(f"\n{'Metric':<30} {'Bartlett':>12} {'MUSIC':>12}")
    print("-" * 56)
    print(f"{'Datasets':<30} {len(bart_records):>12} {len(music_records):>12}")
    print(f"{'Mean |error| (top-1)':<30} {np.mean(bart_valid):>11.1f}° {np.mean(music_valid):>11.1f}°")
    print(f"{'Median |error| (top-1)':<30} {np.median(bart_valid):>11.1f}° {np.median(music_valid):>11.1f}°")
    print(f"{'Max |error| (top-1)':<30} {np.max(bart_valid):>11.1f}° {np.max(music_valid):>11.1f}°")
    print(f"{'Min |error| (top-1)':<30} {np.min(bart_valid):>11.1f}° {np.min(music_valid):>11.1f}°")
    print(f"{'Within 5 deg (top-1)':<30} {sum(1 for e in bart_valid if e<=5):>10}/{len(bart_valid)} "
          f"{sum(1 for e in music_valid if e<=5):>10}/{len(music_valid)}")
    print(f"{'Within 10 deg (top-1)':<30} {sum(1 for e in bart_valid if e<=10):>10}/{len(bart_valid)} "
          f"{sum(1 for e in music_valid if e<=10):>10}/{len(music_valid)}")
    print(f"{'Mean |error| (best-of-5)':<30} {np.mean(bart_b_valid):>11.1f}° {np.mean(music_b_valid):>11.1f}°")
    print(f"{'Mean time (s)':<30} {np.mean(bart_times):>11.2f} {np.mean([t for t in music_times if not np.isnan(t)]):>11.2f}")

    # ============================================================
    # LaTeX table
    # ============================================================
    print(f"\n{'='*60}")
    print("LaTeX Table")
    print(f"{'='*60}\n")
    print(r"\begin{tabular}{l r r r r r}")
    print(r"\toprule")
    print(r"Dataset & GT (\si{\degree}) & \multicolumn{2}{c}{Bartlett} & \multicolumn{2}{c}{MUSIC} \\")
    print(r"\cmidrule(lr){3-4} \cmidrule(lr){5-6}")
    print(r" & & Est. & Error & Est. & Error \\")
    print(r"\midrule")
    prev_cat = None
    for r in bart_records:
        if r["category"] != prev_cat and prev_cat is not None:
            print(r"\midrule")
        prev_cat = r["category"]
        m = music_by_suffix.get(r["suffix"])
        m_est = f"{m['est']:.1f}" if m else "--"
        m_err = f"{m['error']:+.1f}" if m else "--"
        print(f"  {r['suffix'].replace('_', ' ')} & {r['gt']:.1f} "
              f"& {r['est']:.1f} & {r['error']:+.1f} "
              f"& {m_est} & {m_err} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")


if __name__ == "__main__":
    main()
