#!/usr/bin/env python3
"""Analyze and plot packet sweep results for 20260317."""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

def load_sweep_results(base_dir):
    """Load all packet sweep result files."""
    results = {}
    sweep_dir = Path(base_dir) / "packet_sweep"
    for f in sorted(sweep_dir.glob("results_pkt*.json")):
        npkt = int(f.stem.replace("results_pkt", ""))
        with open(f) as fh:
            data = json.load(fh)
        if data:  # skip empty
            results[npkt] = data
    return results


def extract_errors(data, gt_az=37.3):
    """Extract azimuth errors from a results dict."""
    errors = []
    for run_key, run_data in sorted(data.items()):
        peaks = run_data.get("d_INFO_AOA_profile", {}).get("Top_N_peaks", {})
        if "1" in peaks:
            err = abs(peaks["1"]["azimuth_error"])
            errors.append(err)
    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="results/20260317",
                        help="Base results directory")
    parser.add_argument("--output", "-o", default="results/20260317/packet_sweep",
                        help="Output directory for plots")
    args = parser.parse_args()

    results = load_sweep_results(args.base)
    if not results:
        print("No packet sweep results found. Run batch/run_20260317_3D_and_sweep.sh sweep first.")
        return

    # Also load full-packet baseline (2D)
    baseline_path = Path(args.base) / "all_results.json"
    if baseline_path.exists():
        with open(baseline_path) as f:
            baseline = json.load(f)
        baseline_errors = extract_errors(baseline)
    else:
        baseline_errors = None

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    # Collect stats per packet count
    pkt_counts = sorted(results.keys())
    medians = []
    means = []
    stds = []
    all_errors = {}

    for npkt in pkt_counts:
        errs = extract_errors(results[npkt])
        all_errors[npkt] = errs
        medians.append(np.median(errs))
        means.append(np.mean(errs))
        stds.append(np.std(errs))

    # ---- Plot 1: Median/Mean error vs packet count ----
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.semilogx(pkt_counts, medians, 'o-', color='#2196F3', linewidth=2,
                markersize=8, label='Median error', zorder=3)
    ax.semilogx(pkt_counts, means, 's--', color='#FF9800', linewidth=2,
                markersize=7, label='Mean error', zorder=3)

    if baseline_errors:
        ax.axhline(np.median(baseline_errors), color='#2196F3', linestyle=':',
                   alpha=0.5, label=f'Baseline median ({np.median(baseline_errors):.1f})')

    ax.axhline(90, color='gray', linestyle='--', alpha=0.3, label='Random (90 deg)')
    ax.set_xlabel('Number of packets used', fontsize=12)
    ax.set_ylabel('AoA error (degrees)', fontsize=12)
    ax.set_title('Packet Sweep: AoA Error vs Number of Packets (20260317)', fontsize=13)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 180)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(pkt_counts)
    ax.set_xticklabels([str(n) for n in pkt_counts])
    plt.tight_layout()
    plt.savefig(out / "packet_sweep_summary.png", dpi=150)
    plt.close()
    print(f"Saved: {out / 'packet_sweep_summary.png'}")

    # ---- Plot 2: Boxplot per packet count ----
    fig, ax = plt.subplots(figsize=(10, 6))
    bp_data = [all_errors[n] for n in pkt_counts]
    bp = ax.boxplot(bp_data, positions=range(len(pkt_counts)), widths=0.6,
                    patch_artist=True, showmeans=True,
                    meanprops=dict(marker='D', markerfacecolor='orange', markersize=6))
    for patch in bp['boxes']:
        patch.set_facecolor('#BBDEFB')
        patch.set_edgecolor('#1565C0')

    ax.set_xticks(range(len(pkt_counts)))
    ax.set_xticklabels([str(n) for n in pkt_counts])
    ax.set_xlabel('Number of packets used', fontsize=12)
    ax.set_ylabel('AoA error (degrees)', fontsize=12)
    ax.set_title('Packet Sweep: Error Distribution (20260317)', fontsize=13)
    ax.axhline(90, color='gray', linestyle='--', alpha=0.3)
    ax.set_ylim(0, 180)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(out / "packet_sweep_boxplot.png", dpi=150)
    plt.close()
    print(f"Saved: {out / 'packet_sweep_boxplot.png'}")

    # ---- Plot 3: Per-run heatmap ----
    run_keys = sorted(
        set().union(*(results[n].keys() for n in pkt_counts)),
        key=lambda x: int(x.split('_')[1])
    )
    error_matrix = np.full((len(run_keys), len(pkt_counts)), np.nan)
    for j, npkt in enumerate(pkt_counts):
        for i, rk in enumerate(run_keys):
            if rk in results[npkt]:
                peaks = results[npkt][rk].get("d_INFO_AOA_profile", {}).get("Top_N_peaks", {})
                if "1" in peaks:
                    error_matrix[i, j] = abs(peaks["1"]["azimuth_error"])

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(error_matrix, aspect='auto', cmap='RdYlGn_r', vmin=0, vmax=180)
    ax.set_xticks(range(len(pkt_counts)))
    ax.set_xticklabels([str(n) for n in pkt_counts])
    ax.set_yticks(range(len(run_keys)))
    ax.set_yticklabels([rk.replace('run_', '') for rk in run_keys])
    ax.set_xlabel('Number of packets', fontsize=12)
    ax.set_ylabel('Run', fontsize=12)
    ax.set_title('Per-Run Error Across Packet Counts (20260317)', fontsize=13)
    plt.colorbar(im, ax=ax, label='AoA error (degrees)')
    plt.tight_layout()
    plt.savefig(out / "packet_sweep_heatmap.png", dpi=150)
    plt.close()
    print(f"Saved: {out / 'packet_sweep_heatmap.png'}")

    # ---- Summary table ----
    print("\n=== Packet Sweep Summary ===")
    print(f"{'Packets':>8} | {'Median':>8} | {'Mean':>8} | {'Std':>8} | {'Best':>8} | {'Worst':>8} | N")
    print("-" * 70)
    for i, npkt in enumerate(pkt_counts):
        errs = all_errors[npkt]
        print(f"{npkt:>8} | {medians[i]:>7.1f}° | {means[i]:>7.1f}° | {stds[i]:>7.1f}° | "
              f"{min(errs):>7.1f}° | {max(errs):>7.1f}° | {len(errs)}")
    if baseline_errors:
        print(f"{'All':>8} | {np.median(baseline_errors):>7.1f}° | {np.mean(baseline_errors):>7.1f}° | "
              f"{np.std(baseline_errors):>7.1f}° | {min(baseline_errors):>7.1f}° | "
              f"{max(baseline_errors):>7.1f}° | {len(baseline_errors)}")


if __name__ == "__main__":
    main()
