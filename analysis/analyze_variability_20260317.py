#!/usr/bin/env python3
"""
Analyze run-to-run variability on the 20260317 dataset using iq_pcap results.
Splits analysis by aperture group and computes per-group diagnostics and correlations.

Usage:
    python3 scripts/analyze_variability_20260317.py -s iq_pcap
    python3 scripts/analyze_variability_20260317.py -s iq_pcap -o results/variability_20260317
"""

import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats as sp_stats

BASE = "data/nexmon/20260317"

# 20260317 run groups
GROUPS = {
    "Static (runs 1-5)":     list(range(1, 6)),
    "r=0.200m (runs 6-15)":  list(range(6, 16)),
    "r=0.250m (runs 16-20)": list(range(16, 21)),
    "r=0.300m (runs 21-25)": list(range(21, 26)),
}


def load_run_stats(run, suffix):
    """Load stats JSON for a run with given suffix."""
    path = f"{BASE}/run_{run}/output_{suffix}/tx1_stats_run_{run}.json"
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_run_diagnostics(run, suffix):
    """Load diagnostics JSON if available."""
    path = f"{BASE}/run_{run}/debug_{suffix}/tx1_run_{run}_diagnostics.json"
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def extract_metrics(stats, diag):
    """Extract key metrics from stats and diagnostics JSONs."""
    perf = stats["c_INFO_Performance"]
    peaks = stats["d_INFO_AOA_profile"]["Top_N_peaks"]

    metrics = {
        "packets_paired": perf.get("Packets_Paired", perf.get("Forward_channel_packets", 0)),
        "packets_processed": perf.get("Packets_Processed", 0),
        "time_sec": perf.get("time(sec)", 0),
        "memory_gb": perf.get("memory(GB)", 0),
        "peak1_az_error": peaks["1"]["azimuth_error"],
        "peak1_magnitude": peaks["1"]["magnitude"],
        "gt_azimuth": stats["a_INFO_Transmitting_robot"]["groundtruth_azimuth"],
    }

    if len(peaks) >= 2:
        metrics["peak1_peak2_ratio"] = peaks["1"]["magnitude"] / max(peaks["2"]["magnitude"], 1e-12)

    if diag:
        metrics["phase_noise_mean"] = diag.get("mean_inter_packet_phase_noise", None)
        metrics["aperture_m"] = diag.get("effective_aperture_m", None)
        metrics["mean_speed"] = diag.get("mean_speed_m_s", None)
        metrics["packet_rate"] = diag.get("packet_rate_hz", None)

    return metrics


def compute_group_stats(group_metrics):
    """Compute summary statistics for a group of runs."""
    errors = [abs(m["peak1_az_error"]) for m in group_metrics]
    n = len(errors)
    summary = {
        "n_runs": n,
        "median_error": np.median(errors),
        "mean_error": np.mean(errors),
        "std_error": np.std(errors, ddof=1) if n > 1 else 0,
        "min_error": np.min(errors),
        "max_error": np.max(errors),
        "below_30": sum(1 for e in errors if e < 30),
        "packets_processed_mean": np.mean([m["packets_processed"] for m in group_metrics]),
    }

    # CV for available diagnostics
    for key in ["phase_noise_mean", "aperture_m", "mean_speed", "packet_rate", "packets_paired"]:
        vals = [m[key] for m in group_metrics if m.get(key) is not None]
        if len(vals) > 1:
            summary[f"{key}_mean"] = np.mean(vals)
            summary[f"{key}_cv"] = np.std(vals, ddof=1) / np.mean(vals) * 100 if np.mean(vals) != 0 else 0
        elif len(vals) == 1:
            summary[f"{key}_mean"] = vals[0]
            summary[f"{key}_cv"] = 0

    return summary


def compute_correlations(group_metrics):
    """Compute Pearson correlations between diagnostics and peak-1 error."""
    errors = [abs(m["peak1_az_error"]) for m in group_metrics]
    correlations = {}
    diagnostic_keys = ["phase_noise_mean", "aperture_m", "mean_speed", "packet_rate",
                       "packets_paired", "packets_processed", "peak1_magnitude", "peak1_peak2_ratio"]

    for key in diagnostic_keys:
        vals = [m.get(key) for m in group_metrics]
        if all(v is not None for v in vals) and len(vals) >= 4:
            r, p = sp_stats.pearsonr(vals, errors)
            correlations[key] = {"r": r, "p": p}

    return correlations


def print_latex_table(all_group_data):
    """Print LaTeX table for thesis."""
    print("\n% === Per-group summary table ===")
    print("\\begin{table*}[h!]")
    print("\\centering")
    print("\\begin{tabular}{lccccccc}")
    print("\\hline")
    print("\\textbf{Group} & \\textbf{Runs} & \\textbf{Packets} & \\textbf{Aperture (m)} & "
          "\\textbf{Phase noise} & \\textbf{Speed (m/s)} & \\textbf{Median error} & \\textbf{$< 30\\textdegree{}$} \\\\")
    print("\\hline")

    for group_name, (group_metrics, summary) in all_group_data.items():
        n = summary["n_runs"]
        pkts = f"{summary['packets_processed_mean']:.0f}"
        ap = f"{summary.get('aperture_m_mean', 0):.3f}" if summary.get('aperture_m_mean') else "---"
        pn = f"{summary.get('phase_noise_mean_mean', 0):.3f}" if summary.get('phase_noise_mean_mean') else "---"
        spd = f"{summary.get('mean_speed_mean', 0):.4f}" if summary.get('mean_speed_mean') else "---"
        med = f"{summary['median_error']:.1f}\\textdegree{{}}"
        b30 = f"{summary['below_30']}/{n}"
        print(f"{group_name} & {n} & {pkts} & {ap} & {pn} & {spd} & {med} & {b30} \\\\")

    print("\\hline")
    print("\\end{tabular}")
    print("\\caption{Per-group diagnostics and AoA accuracy on the 20260317 dataset (stride-5, 3D Bartlett, corrected I/Q convention).}")
    print("\\label{tab:variability20260317}")
    print("\\end{table*}")


def print_per_run_table(group_name, group_metrics):
    """Print per-run metrics for a specific group."""
    print(f"\n% === Per-run metrics for {group_name} ===")
    print(f"{'Run':>5} | {'Pkts':>6} | {'Aperture':>9} | {'Ph.noise':>9} | {'Speed':>8} | {'Error':>8} | {'Mag':>8}")
    print("-" * 70)
    for m in sorted(group_metrics, key=lambda x: x.get('run', 0)):
        run = m.get('run', '?')
        pkts = m['packets_processed']
        ap = f"{m.get('aperture_m', 0):.3f}" if m.get('aperture_m') else "---"
        pn = f"{m.get('phase_noise_mean', 0):.3f}" if m.get('phase_noise_mean') else "---"
        spd = f"{m.get('mean_speed', 0):.4f}" if m.get('mean_speed') else "---"
        err = f"{m['peak1_az_error']:.1f}"
        mag = f"{m['peak1_magnitude']:.5f}"
        print(f"{run:>5} | {pkts:>6} | {ap:>9} | {pn:>9} | {spd:>8} | {err:>8} | {mag:>8}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--suffix", default="iq_pcap", help="Output suffix (default: iq_pcap)")
    parser.add_argument("-o", "--output-dir", default=None, help="Output directory for plots")
    args = parser.parse_args()

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

    all_group_data = {}

    for group_name, runs in GROUPS.items():
        group_metrics = []
        for run in runs:
            stats = load_run_stats(run, args.suffix)
            if stats is None:
                print(f"  Warning: no stats for run_{run}/{args.suffix}")
                continue
            diag = load_run_diagnostics(run, args.suffix)
            metrics = extract_metrics(stats, diag)
            metrics["run"] = run
            group_metrics.append(metrics)

        if not group_metrics:
            print(f"  No data for {group_name}")
            continue

        summary = compute_group_stats(group_metrics)
        correlations = compute_correlations(group_metrics)

        all_group_data[group_name] = (group_metrics, summary)

        print(f"\n{'='*60}")
        print(f"Group: {group_name} ({summary['n_runs']} runs)")
        print(f"  Median |error|: {summary['median_error']:.1f}")
        print(f"  Error range: {summary['min_error']:.1f} - {summary['max_error']:.1f}")
        print(f"  Below 30: {summary['below_30']}/{summary['n_runs']}")
        for key in ["aperture_m", "phase_noise_mean", "mean_speed", "packet_rate", "packets_paired"]:
            if f"{key}_cv" in summary:
                print(f"  {key}: mean={summary[f'{key}_mean']:.4f}, CV={summary[f'{key}_cv']:.1f}%")

        if correlations:
            print(f"\n  Correlations with |error|:")
            for key, vals in sorted(correlations.items(), key=lambda x: abs(x[1]['r']), reverse=True):
                sig = "*" if vals['p'] < 0.05 else ""
                print(f"    {key:25s}: r={vals['r']:+.3f}, p={vals['p']:.3f}{sig}")

        print_per_run_table(group_name, group_metrics)

    # Print LaTeX table
    if all_group_data:
        print_latex_table(all_group_data)

    # Pooled correlations across all moving runs
    all_metrics = []
    for group_metrics, _ in all_group_data.values():
        all_metrics.extend(group_metrics)

    if len(all_metrics) >= 5:
        pooled_corr = compute_correlations(all_metrics)
        print(f"\n{'='*60}")
        print(f"Pooled correlations ({len(all_metrics)} runs):")
        for key, vals in sorted(pooled_corr.items(), key=lambda x: abs(x[1]['r']), reverse=True):
            sig = "*" if vals['p'] < 0.05 else ""
            print(f"  {key:25s}: r={vals['r']:+.3f}, p={vals['p']:.3f}{sig}")


if __name__ == "__main__":
    main()
