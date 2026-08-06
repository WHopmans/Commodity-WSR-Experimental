#!/usr/bin/env python3
"""
Plot comparison of AoA estimator results across datasets.

Reads JSON result files from results/estimator_comparison/ and produces:
  1. estimator_per_dataset.png  - grouped bar chart of absolute error per dataset
  2. estimator_scatter_gt_vs_est.png - GT vs estimated azimuth for full-SC combos
  3. estimator_boxplot.png - boxplots of absolute error with jittered data points

Usage:
    python3 scripts/plot_estimator_comparison.py
"""

import json
import os
import sys
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO, "results", "estimator_comparison")
OUT_DIR = DATA_DIR  # save plots next to the data

COMBOS = [
    ("bartlett_jadhav", "Bartlett (Mid SC)"),
    ("bartlett_full",   "Bartlett (full SC)"),
    ("music_jadhav",    "MUSIC (Mid SC)"),
    ("music_full",      "MUSIC (full SC)"),
    ("smoothed_full",   "MUSIC-Smoothed (full SC)"),
]

# Colors: warm tones for Mid SC, cool tones for full SC
COLORS = {
    "bartlett_jadhav": "#d95f02",
    "bartlett_full":   "#1b9e77",
    "music_jadhav":    "#e7298a",
    "music_full":      "#7570b3",
    "smoothed_full":   "#66a61e",
}

MARKERS = {
    "bartlett_full":  "o",
    "music_full":     "s",
    "smoothed_full":  "^",
}

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_combo(name):
    """Load a single combo JSON and extract per-dataset GT, estimated, error."""
    path = os.path.join(DATA_DIR, f"{name}.json")
    if not os.path.isfile(path):
        print(f"WARNING: {path} not found, skipping.")
        return {}
    with open(path) as f:
        raw = json.load(f)

    results = {}
    for ds, entry in raw.items():
        try:
            gt_az = entry["a_INFO_Transmitting_robot"]["groundtruth_azimuth"]
            peaks = entry["d_INFO_AOA_profile"]["Top_N_peaks"]

            # Best-of-top-2: use whichever peak has smaller absolute azimuth error
            p1 = peaks["1"]
            est1 = p1["estimated_azimuth"]
            err1 = abs(p1["azimuth_error"])

            est, err = est1, err1
            if "2" in peaks:
                p2 = peaks["2"]
                err2 = abs(p2["azimuth_error"])
                if err2 < err1:
                    est = p2["estimated_azimuth"]
                    err = err2

            results[ds] = {"gt": gt_az, "est": est, "abs_error": err}
        except (KeyError, TypeError):
            pass
    return results


def load_all():
    """Return dict: combo_key -> {dataset -> {gt, est, abs_error}}."""
    data = {}
    for key, _ in COMBOS:
        d = load_combo(key)
        if d:
            data[key] = d
    return data


# ---------------------------------------------------------------------------
# Plot 1: grouped bar chart per dataset
# ---------------------------------------------------------------------------

def plot_per_dataset(data):
    # Find common datasets across all loaded combos
    all_ds = set()
    for v in data.values():
        all_ds.update(v.keys())
    # Only keep datasets present in all combos
    common_ds = sorted(all_ds)
    for v in data.values():
        common_ds = [d for d in common_ds if d in v]

    if not common_ds:
        print("No common datasets found, skipping per-dataset plot.")
        return

    # Sort by bartlett_jadhav error (if available), else first combo
    sort_key = "bartlett_jadhav" if "bartlett_jadhav" in data else list(data.keys())[0]
    common_ds.sort(key=lambda d: data[sort_key][d]["abs_error"])

    combo_keys = [k for k, _ in COMBOS if k in data]
    n_combos = len(combo_keys)
    n_ds = len(common_ds)

    bar_width = 0.8 / n_combos
    x = np.arange(n_ds)

    fig, ax = plt.subplots(figsize=(max(10, n_ds * 0.9), 5.5))

    for i, key in enumerate(combo_keys):
        label = dict(COMBOS)[key]
        errors = [data[key][ds]["abs_error"] for ds in common_ds]
        offset = (i - (n_combos - 1) / 2) * bar_width
        ax.bar(x + offset, errors, bar_width * 0.9, label=label,
               color=COLORS[key], edgecolor="white", linewidth=0.3)

    ax.axhline(5, color="grey", linestyle="--", linewidth=0.8, label="5 deg reference")
    ax.set_xticks(x)
    ax.set_xticklabels(common_ds, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Absolute azimuth error (deg)", fontsize=10)
    ax.set_title("Estimator comparison: per-dataset absolute error", fontsize=12)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "estimator_per_dataset.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Plot 2: scatter GT vs estimated (full-SC combos only)
# ---------------------------------------------------------------------------

def plot_scatter_gt_vs_est(data):
    full_keys = [k for k in ("bartlett_full", "music_full", "smoothed_full") if k in data]
    if not full_keys:
        print("No full-SC combos loaded, skipping scatter plot.")
        return

    fig, ax = plt.subplots(figsize=(6.5, 6))

    all_vals = []
    for key in full_keys:
        label = dict(COMBOS)[key]
        gts = [v["gt"] for v in data[key].values()]
        ests = [v["est"] for v in data[key].values()]
        all_vals.extend(gts + ests)
        ax.scatter(gts, ests, marker=MARKERS[key], color=COLORS[key],
                   s=50, alpha=0.75, edgecolors="white", linewidths=0.4,
                   label=label, zorder=3)

    lo = min(all_vals) - 10
    hi = max(all_vals) + 10
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=0.8, alpha=0.5, label="Perfect estimate")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Ground-truth azimuth (deg)", fontsize=10)
    ax.set_ylabel("Estimated azimuth (deg)", fontsize=10)
    ax.set_title("GT vs estimated azimuth (full subcarrier combos)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "estimator_scatter_gt_vs_est.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Plot 3: boxplots with jittered scatter
# ---------------------------------------------------------------------------

def plot_boxplot(data):
    combo_keys = [k for k, _ in COMBOS if k in data]
    if not combo_keys:
        print("No combos loaded, skipping boxplot.")
        return

    labels = [dict(COMBOS)[k] for k in combo_keys]
    error_lists = [[v["abs_error"] for v in data[k].values()] for k in combo_keys]

    fig, ax = plt.subplots(figsize=(8, 5.5))

    bp = ax.boxplot(error_lists, patch_artist=True, widths=0.5,
                    medianprops=dict(color="black", linewidth=1.5),
                    whiskerprops=dict(linewidth=0.8),
                    capprops=dict(linewidth=0.8),
                    flierprops=dict(marker="", linewidth=0))  # hide default outliers

    for i, key in enumerate(combo_keys):
        bp["boxes"][i].set_facecolor(COLORS[key])
        bp["boxes"][i].set_alpha(0.5)
        bp["boxes"][i].set_edgecolor(COLORS[key])

    # Jittered scatter overlay
    rng = np.random.default_rng(42)
    for i, (key, errs) in enumerate(zip(combo_keys, error_lists)):
        jitter = rng.uniform(-0.15, 0.15, size=len(errs))
        ax.scatter(np.full(len(errs), i + 1) + jitter, errs,
                   color=COLORS[key], s=25, alpha=0.8,
                   edgecolors="white", linewidths=0.3, zorder=3)

    # Visual grouping: Mid left, full right
    jadhav_count = sum(1 for k in combo_keys if "jadhav" in k)
    if 0 < jadhav_count < len(combo_keys):
        sep_x = jadhav_count + 0.5
        ax.axvline(sep_x, color="grey", linestyle=":", linewidth=0.8, alpha=0.6)
        y_top = ax.get_ylim()[1]
        ax.text(sep_x / 2 + 0.5, y_top * 0.97, "Mid SC",
                ha="center", va="top", fontsize=8, color="grey")
        ax.text((sep_x + len(combo_keys) + 0.5) / 2, y_top * 0.97, "Full SC",
                ha="center", va="top", fontsize=8, color="grey")

    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Absolute azimuth error (deg)", fontsize=10)
    ax.set_title("Estimator comparison: error distribution", fontsize=12)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "estimator_boxplot.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = load_all()
    if not data:
        print("ERROR: No result JSON files found in", DATA_DIR)
        sys.exit(1)

    print(f"Loaded {len(data)} combos: {list(data.keys())}")
    for k, v in data.items():
        errs = [e["abs_error"] for e in v.values()]
        print(f"  {k}: {len(v)} datasets, median error {np.median(errs):.1f} deg, "
              f"mean {np.mean(errs):.1f} deg")

    plot_per_dataset(data)
    plot_scatter_gt_vs_est(data)
    plot_boxplot(data)
    print("Done.")


if __name__ == "__main__":
    main()
