#!/usr/bin/env python3
"""Analyze the 3x2 estimator comparison results and produce a summary table + plot."""
import json
import os
import sys
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "estimator_comparison")

COMBOS = [
    ("bartlett_jadhav", "Bartlett", "SC 14-16, interp"),
    ("bartlett_full",   "Bartlett", "SC 0-29, no interp"),
    ("music_jadhav",    "MUSIC",    "SC 14-16, interp"),
    ("music_full",      "MUSIC",    "SC 0-29, no interp"),
    ("smoothed_jadhav", "MUSIC-sm", "SC 14-16, interp"),
    ("smoothed_full",   "MUSIC-sm", "SC 0-29, no interp"),
]


def extract_errors(results: dict) -> list:
    """Extract absolute azimuth errors from all_results.json, using best of top-2 peaks."""
    errors = []
    for suffix, stats in results.items():
        try:
            peaks = stats["d_INFO_AOA_profile"]["Top_N_peaks"]
            # Best of top-2 peaks (minimum absolute error)
            errs = []
            for k in ["1", "2"]:
                if k in peaks:
                    errs.append(abs(peaks[k]["azimuth_error"]))
            errors.append(min(errs) if errs else None)
        except (KeyError, TypeError):
            pass
    return [e for e in errors if e is not None]


def main():
    print("=" * 80)
    print("ESTIMATOR COMPARISON: 3 estimators x 2 SC configs on Intel .dat baseline")
    print("=" * 80)
    print()

    # Header
    print(f"{'Combo':<22} {'Estimator':<10} {'SC Config':<20} "
          f"{'N':>3} {'Median':>7} {'Mean':>7} {'Best':>7} {'Worst':>7} {'<5°':>5} {'<10°':>5}")
    print("-" * 100)

    all_data = {}

    for filename, est_label, sc_label in COMBOS:
        path = os.path.join(RESULTS_DIR, f"{filename}.json")
        if not os.path.exists(path):
            print(f"{filename:<22} {'--':>10} (no results file)")
            continue

        with open(path) as f:
            results = json.load(f)

        errors = extract_errors(results)
        if not errors:
            print(f"{filename:<22} {est_label:<10} {sc_label:<20} {'0':>3} (no parseable results)")
            continue

        arr = np.array(errors)
        n = len(arr)
        med = np.median(arr)
        mean = np.mean(arr)
        best = np.min(arr)
        worst = np.max(arr)
        lt5 = np.sum(arr < 5) / n * 100
        lt10 = np.sum(arr < 10) / n * 100

        print(f"{filename:<22} {est_label:<10} {sc_label:<20} "
              f"{n:>3} {med:>6.1f}° {mean:>6.1f}° {best:>6.1f}° {worst:>6.1f}° {lt5:>4.0f}% {lt10:>4.0f}%")

        all_data[filename] = arr

    print()

    # Pairwise comparisons for isolating effects
    print("--- Key comparisons (isolating one variable at a time) ---")
    print()

    comparisons = [
        ("Effect of SC range on Bartlett:",     "bartlett_jadhav", "bartlett_full"),
        ("Effect of SC range on MUSIC:",        "music_jadhav",    "music_full"),
        ("Effect of SC range on MUSIC-smooth:", "smoothed_jadhav", "smoothed_full"),
        ("Effect of smoothing (Mid SC):",    "music_jadhav",    "smoothed_jadhav"),
        ("Effect of smoothing (full SC):",      "music_full",      "smoothed_full"),
        ("MUSIC vs Bartlett (Mid SC):",      "bartlett_jadhav", "music_jadhav"),
        ("MUSIC vs Bartlett (full SC):",        "bartlett_full",   "music_full"),
    ]

    for label, a, b in comparisons:
        if a in all_data and b in all_data:
            med_a = np.median(all_data[a])
            med_b = np.median(all_data[b])
            diff = med_b - med_a
            print(f"  {label:<40} {med_a:.1f}° -> {med_b:.1f}°  (delta {diff:+.1f}°)")
        else:
            missing = [x for x in [a, b] if x not in all_data]
            print(f"  {label:<40} (missing: {', '.join(missing)})")

    print()

    # Generate plot if matplotlib available
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

        # Group by SC config
        for ax_idx, sc_label, suffix in [(0, "SC 14-16, interp=true (Mid)", "jadhav"),
                                          (1, "SC 0-29, interp=false (full)", "full")]:
            ax = axes[ax_idx]
            data_to_plot = []
            labels = []
            for prefix, est_label in [("bartlett", "Bartlett"), ("music", "MUSIC"), ("smoothed", "MUSIC-sm")]:
                key = f"{prefix}_{suffix}"
                if key in all_data:
                    data_to_plot.append(all_data[key])
                    labels.append(est_label)

            if data_to_plot:
                bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True,
                                boxprops=dict(alpha=0.7))
                colors = ["#4ECDC4", "#FF6B6B", "#45B7D1"]
                for patch, color in zip(bp["boxes"], colors):
                    patch.set_facecolor(color)

                # Overlay individual points
                for i, d in enumerate(data_to_plot):
                    x = np.random.normal(i + 1, 0.04, size=len(d))
                    ax.scatter(x, d, alpha=0.5, s=20, color="black", zorder=5)

            ax.set_title(sc_label)
            ax.set_ylabel("Absolute AoA Error (degrees)")
            ax.axhline(y=5, color="green", linestyle="--", alpha=0.5, label="5° threshold")
            ax.axhline(y=10, color="orange", linestyle="--", alpha=0.5, label="10° threshold")
            ax.legend(fontsize=8)
            ax.set_ylim(bottom=0)

        fig.suptitle("Estimator Comparison on Intel .dat Baseline (best-of-top-2)", fontsize=13)
        plt.tight_layout()

        plot_path = os.path.join(RESULTS_DIR, "estimator_comparison.png")
        plt.savefig(plot_path, dpi=150)
        print(f"Plot saved: {plot_path}")

    except ImportError:
        print("(matplotlib not available, skipping plot)")


if __name__ == "__main__":
    main()
