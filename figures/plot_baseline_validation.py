#!/usr/bin/env python3
"""
Generate publication-quality figures for Section: Validation of new Toolbox.
Reads results from both the new and original toolboxes and produces:
  1. Side-by-side comparison bar chart (new vs original)
  2. Bar chart of AoA errors grouped by displacement category
  3. Representative AoA profile plots (best, median, worst)
  4. GT vs Estimated scatter plot
  5. LaTeX table and summary stats

Usage:
    python3 scripts/plot_baseline_validation.py
"""

import argparse
import json
import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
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
        if not stats or "error" in stats:
            continue
        try:
            gt_az  = stats["a_INFO_Transmitting_robot"]["groundtruth_azimuth"]
            peaks  = stats["d_INFO_AOA_profile"]["Top_N_peaks"]
            est_az = peaks["1"]["estimated_azimuth"]
            err_az = peaks["1"]["azimuth_error"]
            pkts   = stats["c_INFO_Performance"]["Packets_Used"]
            records.append(dict(
                suffix=suffix, category=parse_category(suffix),
                gt=gt_az, est=est_az, error=err_az,
                abs_error=abs(err_az), packets=pkts,
            ))
        except (KeyError, TypeError):
            print(f"  [WARN] skipping {suffix}")
    cat_rank = {c: i for i, c in enumerate(CATEGORY_ORDER)}
    records.sort(key=lambda r: (cat_rank.get(r["category"], 99), r["suffix"]))
    return records


def extract_original_records(orig_results):
    records = {}
    for suffix, data in orig_results.items():
        if data:
            # Support both key formats
            gt = data.get("gt", data.get("gt_azimuth", 0))
            est = data.get("est", data.get("est_azimuth", 0))
            err = data.get("error", data.get("azimuth_error", 0))
            records[suffix] = dict(gt=gt, est=est, error=err, abs_error=abs(err))
    return records


# ---------- Main ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/baseline_validation/all_results.json")
    parser.add_argument("--original", default="results/baseline_validation/original_results.json")
    parser.add_argument("-o", "--outdir", default="results/baseline_validation")
    args = parser.parse_args()

    with open(args.results) as f:
        all_results = json.load(f)

    orig_data = {}
    if os.path.exists(args.original):
        with open(args.original) as f:
            orig_data = extract_original_records(json.load(f))

    os.makedirs(args.outdir, exist_ok=True)

    records = extract_records(all_results)
    if not records:
        print("No valid results found.")
        return

    # ============================================================
    # Figure 1: Side-by-side comparison — THE key validation plot
    # ============================================================
    if orig_data:
        fig1, ax1 = plt.subplots(figsize=(11, 4.5))

        suffixes = [r["suffix"] for r in records]
        new_errs = [r["abs_error"] for r in records]
        orig_errs = [orig_data[s]["abs_error"] if s in orig_data else np.nan for s in suffixes]
        colors = [CATEGORY_COLORS.get(r["category"], "#999") for r in records]

        x = np.arange(len(records))
        w = 0.35

        bars_orig = ax1.bar(x - w/2, orig_errs, w, label="Original Toolbox (Jadhav/Sloot)",
                            color=[c + "99" for c in colors], edgecolor="black", linewidth=0.4)
        bars_new = ax1.bar(x + w/2, new_errs, w, label="New Toolbox",
                           color=colors, edgecolor="black", linewidth=0.4)

        ax1.axhline(y=5, color="green", ls="--", lw=0.8, alpha=0.6)
        ax1.axhline(y=10, color="orange", ls="--", lw=0.8, alpha=0.6)

        labels = [r["suffix"].replace("_", " ") for r in records]
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=55, ha="right", fontsize=7.5)
        ax1.set_ylabel("Absolute Azimuth Error (\u00b0)")
        ax1.set_title("Validation: New Toolbox vs Original Toolbox on Original Data")

        # Compute max difference
        diffs = [abs(n - o) for n, o in zip(new_errs, orig_errs) if not np.isnan(o)]
        max_diff = max(diffs) if diffs else 0

        # Legend
        cat_patches = []
        seen = set()
        for r in records:
            if r["category"] not in seen:
                seen.add(r["category"])
                cat_patches.append(Patch(facecolor=CATEGORY_COLORS[r["category"]],
                                         label=r["category"]))
        ax1.legend(handles=[
            Patch(facecolor="#aaa", edgecolor="black", lw=0.4, label="Original Toolbox"),
            Patch(facecolor="#666", edgecolor="black", lw=0.4, label="New Toolbox"),
            plt.Line2D([0],[0], color="green", ls="--", lw=0.8, label="5\u00b0"),
            plt.Line2D([0],[0], color="orange", ls="--", lw=0.8, label="10\u00b0"),
        ], fontsize=7, loc="upper left", ncol=2)

        # Annotate max difference
        ax1.text(0.98, 0.95, f"Max |new \u2212 orig| = {max_diff:.2f}\u00b0",
                 transform=ax1.transAxes, fontsize=8, ha="right", va="top",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

        ax1.set_ylim(0, max(max(new_errs), max(o for o in orig_errs if not np.isnan(o))) * 1.15)

        fig1.tight_layout()
        path1 = os.path.join(args.outdir, "validation_comparison.png")
        fig1.savefig(path1, dpi=200)
        print(f"Saved: {path1}")
        plt.close(fig1)

    # ============================================================
    # Figure 2: Bar chart — new toolbox only (cleaner view)
    # ============================================================
    fig2, ax2 = plt.subplots(figsize=(10, 4.5))

    labels = [r["suffix"].replace("_", " ") for r in records]
    abs_errors = [r["abs_error"] for r in records]
    colors = [CATEGORY_COLORS.get(r["category"], "#999") for r in records]

    x = np.arange(len(records))
    ax2.bar(x, abs_errors, color=colors, edgecolor="white", linewidth=0.5)
    ax2.axhline(y=5, color="green", ls="--", lw=0.8, alpha=0.7)
    ax2.axhline(y=10, color="orange", ls="--", lw=0.8, alpha=0.7)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=55, ha="right", fontsize=7.5)
    ax2.set_ylabel("Absolute Azimuth Error (\u00b0)")
    ax2.set_title("AoA Estimation Error \u2014 New Toolbox on Original Data")

    seen = []
    patches = []
    for r in records:
        if r["category"] not in seen:
            seen.append(r["category"])
            patches.append(Patch(facecolor=CATEGORY_COLORS.get(r["category"], "#999"),
                                 label=r["category"]))
    ax2.legend(handles=patches +
               [plt.Line2D([0],[0], color="green", ls="--", lw=0.8, label="5\u00b0"),
                plt.Line2D([0],[0], color="orange", ls="--", lw=0.8, label="10\u00b0")],
               fontsize=7, loc="upper right", ncol=2)
    ax2.set_ylim(0, max(abs_errors) * 1.15)

    fig2.tight_layout()
    path2 = os.path.join(args.outdir, "baseline_error_bar.png")
    fig2.savefig(path2, dpi=200)
    print(f"Saved: {path2}")
    plt.close(fig2)

    # ============================================================
    # Figure 3: Box plot by category
    # ============================================================
    fig3, ax3 = plt.subplots(figsize=(7, 4))

    cat_errors = {}
    for r in records:
        cat_errors.setdefault(r["category"], []).append(r["abs_error"])

    ordered_cats = [c for c in CATEGORY_ORDER if c in cat_errors]
    box_data = [cat_errors[c] for c in ordered_cats]
    box_colors = [CATEGORY_COLORS.get(c, "#999") for c in ordered_cats]

    bp = ax3.boxplot(box_data, labels=ordered_cats, patch_artist=True,
                     widths=0.5, showmeans=True,
                     meanprops=dict(marker="D", markerfacecolor="black", markersize=4))
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    for i, data in enumerate(box_data):
        jitter = np.random.default_rng(42).uniform(-0.12, 0.12, len(data))
        ax3.scatter(np.full(len(data), i + 1) + jitter, data,
                    color="black", s=15, zorder=5, alpha=0.6)

    ax3.axhline(y=5, color="green", ls="--", lw=0.8, alpha=0.7)
    ax3.axhline(y=10, color="orange", ls="--", lw=0.8, alpha=0.7)
    ax3.set_ylabel("Absolute Azimuth Error (\u00b0)")
    ax3.set_title("Error Distribution by Displacement Category")

    fig3.tight_layout()
    path3 = os.path.join(args.outdir, "baseline_error_boxplot.png")
    fig3.savefig(path3, dpi=200)
    print(f"Saved: {path3}")
    plt.close(fig3)

    # ============================================================
    # Figure 4: Representative AoA profiles (best, median, worst)
    # ============================================================
    sorted_by_err = sorted(records, key=lambda r: r["abs_error"])
    picks = {
        "Best":   sorted_by_err[0],
        "Median": sorted_by_err[len(sorted_by_err) // 2],
        "Worst":  sorted_by_err[-1],
    }

    fig4, axes4 = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)

    for ax, (label, rec) in zip(axes4, picks.items()):
        suffix = rec["suffix"]
        profile_glob = glob.glob(f"{DATA_ROOT}/data_{suffix}/debug/tx1_aoa_profile_*.csv")
        if not profile_glob:
            ax.text(0.5, 0.5, "Profile not found", transform=ax.transAxes,
                    ha="center", va="center")
            ax.set_title(f"{label}: {suffix}")
            continue

        profile = np.loadtxt(profile_glob[0], delimiter=",")
        phi = np.linspace(-180, 180, profile.shape[0], endpoint=False)

        ax.plot(phi, profile.flatten() / profile.max(), color="#333", linewidth=0.8)
        ax.axvline(rec["gt"], color="green", ls="--", lw=1.2, label=f'GT {rec["gt"]:.1f}\u00b0')
        ax.axvline(rec["est"], color="red", ls="--", lw=1.2, label=f'Peak {rec["est"]:.1f}\u00b0')
        ax.fill_between(phi, profile.flatten() / profile.max(), alpha=0.15, color="#4C72B0")

        ax.set_xlim(-180, 180)
        ax.set_xlabel("Azimuth (\u00b0)")
        ax.set_title(f"{label}: {suffix} (err={rec['abs_error']:.1f}\u00b0)")
        ax.legend(fontsize=7, loc="upper right")

    axes4[0].set_ylabel("Normalized Power")
    fig4.tight_layout()
    path4 = os.path.join(args.outdir, "baseline_aoa_profiles.png")
    fig4.savefig(path4, dpi=200)
    print(f"Saved: {path4}")
    plt.close(fig4)

    # ============================================================
    # Figure 5: GT vs Estimated scatter
    # ============================================================
    fig5, ax5 = plt.subplots(figsize=(5, 5))

    gts = [r["gt"] for r in records]
    ests = [r["est"] for r in records]
    cats_list = [r["category"] for r in records]

    for cat in CATEGORY_ORDER:
        idx = [i for i, c in enumerate(cats_list) if c == cat]
        if idx:
            ax5.scatter([gts[i] for i in idx], [ests[i] for i in idx],
                        color=CATEGORY_COLORS.get(cat, "#999"), label=cat, s=40, zorder=5)

    lim_min = min(min(gts), min(ests)) - 10
    lim_max = max(max(gts), max(ests)) + 10
    ax5.plot([lim_min, lim_max], [lim_min, lim_max], "k--", lw=0.8, alpha=0.5, label="Ideal")
    ax5.set_xlim(lim_min, lim_max)
    ax5.set_ylim(lim_min, lim_max)
    ax5.set_xlabel("Ground Truth Azimuth (\u00b0)")
    ax5.set_ylabel("Estimated Azimuth (\u00b0)")
    ax5.set_title("GT vs Estimated Azimuth")
    ax5.set_aspect("equal")
    ax5.legend(fontsize=7, loc="upper left")
    ax5.grid(True, alpha=0.3)

    fig5.tight_layout()
    path5 = os.path.join(args.outdir, "baseline_gt_vs_estimated.png")
    fig5.savefig(path5, dpi=200)
    print(f"Saved: {path5}")
    plt.close(fig5)

    # ============================================================
    # LaTeX table with both toolboxes
    # ============================================================
    print("\n=== LaTeX Table ===\n")
    if orig_data:
        print(r"\begin{tabular}{l r r r r r}")
        print(r"\toprule")
        print(r"Dataset & GT (\si{\degree}) & \multicolumn{2}{c}{Original} & \multicolumn{2}{c}{New Toolbox} \\")
        print(r"\cmidrule(lr){3-4} \cmidrule(lr){5-6}")
        print(r" & & Est. (\si{\degree}) & Error (\si{\degree}) & Est. (\si{\degree}) & Error (\si{\degree}) \\")
        print(r"\midrule")
        prev_cat = None
        for r in records:
            if r["category"] != prev_cat and prev_cat is not None:
                print(r"\midrule")
            prev_cat = r["category"]
            o = orig_data.get(r["suffix"], {})
            o_est = f"{o.get('est', 0):.1f}" if o else "--"
            o_err = f"{o.get('error', 0):+.1f}" if o else "--"
            print(f"  {r['suffix'].replace('_', ' ')} & {r['gt']:.1f} "
                  f"& {o_est} & {o_err} "
                  f"& {r['est']:.1f} & {r['error']:+.1f} \\\\")
        print(r"\bottomrule")
        print(r"\end{tabular}")
    else:
        print(r"\begin{tabular}{l r r r r}")
        print(r"\toprule")
        print(r"Dataset & GT (\si{\degree}) & Est. (\si{\degree}) & Error (\si{\degree}) & Packets \\")
        print(r"\midrule")
        prev_cat = None
        for r in records:
            if r["category"] != prev_cat and prev_cat is not None:
                print(r"\midrule")
            prev_cat = r["category"]
            print(f"  {r['suffix'].replace('_', ' ')} & {r['gt']:.1f} & {r['est']:.1f} "
                  f"& {r['error']:+.1f} & {r['packets']} \\\\")
        print(r"\bottomrule")
        print(r"\end{tabular}")

    # ============================================================
    # Summary stats
    # ============================================================
    abs_errs = [r["abs_error"] for r in records]
    print(f"\n=== Summary (New Toolbox) ===")
    print(f"  Datasets:       {len(records)}")
    print(f"  Mean |error|:   {np.mean(abs_errs):.2f}\u00b0")
    print(f"  Median |error|: {np.median(abs_errs):.2f}\u00b0")
    print(f"  Max |error|:    {np.max(abs_errs):.2f}\u00b0")
    print(f"  Min |error|:    {np.min(abs_errs):.2f}\u00b0")
    print(f"  Std |error|:    {np.std(abs_errs):.2f}\u00b0")
    print(f"  Within 5\u00b0:     {sum(1 for e in abs_errs if e <= 5)}/{len(records)}")
    print(f"  Within 10\u00b0:    {sum(1 for e in abs_errs if e <= 10)}/{len(records)}")

    if orig_data:
        orig_abs = [orig_data[r["suffix"]]["abs_error"] for r in records if r["suffix"] in orig_data]
        new_matched = [r["abs_error"] for r in records if r["suffix"] in orig_data]
        diffs = [abs(n - o) for n, o in zip(new_matched, orig_abs)]
        print(f"\n=== Comparison ===")
        print(f"  Matched datasets:  {len(diffs)}")
        print(f"  Max |diff|:        {max(diffs):.4f}\u00b0")
        print(f"  Mean |diff|:       {np.mean(diffs):.4f}\u00b0")
        print(f"  Identical results: {'YES' if max(diffs) < 0.1 else 'NO'}")


if __name__ == "__main__":
    main()
