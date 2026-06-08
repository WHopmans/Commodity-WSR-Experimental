#!/usr/bin/env python3
"""
Analyze CFO non-stationarity using static-period data from C++ pipeline output.

Compares the product-channel phase rate during the static period (before robot
moves) between Intel WL 5300 and CYW43455. Uses trim_to_moving=false pipeline
output to capture packets before motion start.

Usage:
  python3 scripts/analyze_cfo_static.py -o results/cfo_static_analysis.png
"""
import argparse
import csv
import json
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_channel_data(json_path):
    """Load C++ pipeline debug output."""
    with open(json_path) as f:
        data = json.load(f)
    pkts = data["channel_packets"]
    keys = sorted(pkts.keys(), key=int)
    timestamps = np.array([pkts[k]["timestamp"] for k in keys])
    phases = np.array([pkts[k]["center_subcarrier_phase"] for k in keys])
    return timestamps, phases


def find_motion_start_cyw(odom_path, threshold=0.01):
    """Find when robot starts moving from CYW odometry CSV."""
    with open(odom_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    ts = np.array([float(r['sec']) + float(r['nanosec']) / 1e9 for r in rows])
    x = np.array([float(r['pos_x']) for r in rows])
    y = np.array([float(r['pos_y']) for r in rows])
    disp = np.sqrt(x**2 + y**2)
    idx = np.where(disp > threshold)[0]
    return ts[idx[0]] if len(idx) > 0 else ts[-1]


def find_motion_start_intel(disp_path, threshold=0.001):
    """Find when robot starts moving from Intel displacement CSV (no headers)."""
    with open(disp_path) as f:
        rows = list(csv.reader(f))
    ts = np.array([float(r[0]) for r in rows])
    disp = np.array([float(r[2]) for r in rows])
    idx = np.where(np.abs(disp) > threshold)[0]
    return ts[idx[0]] if len(idx) > 0 else ts[-1]


def windowed_rate(timestamps, phases, window=1.0, step=0.5):
    """Compute mean phase rate in sliding windows."""
    t0 = timestamps[0]
    t_rel = timestamps - t0
    centers, rates = [], []
    t_start = 0.0
    while t_start + window <= t_rel[-1]:
        mask = (t_rel >= t_start) & (t_rel < t_start + window)
        idx = np.where(mask)[0]
        if len(idx) > 10:
            dt = np.diff(timestamps[idx])
            dphi = np.diff(phases[idx])
            dphi = (dphi + np.pi) % (2 * np.pi) - np.pi
            valid = dt > 0
            if np.sum(valid) > 5:
                rates.append(np.mean(dphi[valid] / dt[valid]))
                centers.append(t_start + window / 2)
        t_start += step
    return np.array(centers), np.array(rates)


def main():
    parser = argparse.ArgumentParser(
        description="Analyze CFO non-stationarity from static periods")
    parser.add_argument("-o", "--output",
                        default="results/cfo_static_analysis.png")
    parser.add_argument("--window", type=float, default=1.0,
                        help="Window size in seconds (default: 1.0)")
    parser.add_argument("--cyw-dir", default="data/nexmon/20260317",
                        help="Base directory for CYW data")
    parser.add_argument("--intel-data",
                        default="/home/ward/WSR_Project/Data-WSR/single_antenna/data_10cm_1",
                        help="Intel data directory")
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    # ===== Collect CYW static data =====
    print("=== CYW43455 static-period analysis ===")
    cyw_all_rates = []
    cyw_run_stats = []

    for run_dir in sorted(glob.glob(f"{args.cyw_dir}/run_*")):
        run_name = Path(run_dir).name
        channel_file = f"{run_dir}/debug_cfo_notrim/tx1_{run_name}_all_channel_data.json"
        odom_file = glob.glob(f"{run_dir}/*_odometry_*.csv")

        if not Path(channel_file).exists() or not odom_file:
            continue

        ts, ph = load_channel_data(channel_file)
        motion_start = find_motion_start_cyw(odom_file[0])

        static_mask = ts < motion_start
        n_static = np.sum(static_mask)
        static_duration = motion_start - ts[0] if n_static > 0 else 0

        if n_static < 50:
            print(f"  {run_name}: {n_static} static packets ({static_duration:.1f}s) -- too few, skipping")
            continue

        c, r = windowed_rate(ts[static_mask], ph[static_mask], args.window, args.window / 2)

        if len(r) > 0:
            cyw_all_rates.extend(r)
            cyw_run_stats.append({
                "run": run_name, "n_static": n_static,
                "duration": static_duration, "n_windows": len(r),
                "mean": np.mean(r), "std": np.std(r),
            })
            print(f"  {run_name}: {n_static} static pkts ({static_duration:.1f}s), "
                  f"{len(r)} windows, mean={np.mean(r):.1f} std={np.std(r):.1f} rad/s")

    cyw_all_rates = np.array(cyw_all_rates)

    # ===== Intel static data =====
    print("\n=== Intel WL 5300 static-period analysis ===")
    intel_all_rates = []

    intel_channel = f"{args.intel_data}/debug_cfo_notrim/tx1_10cm_1_all_channel_data.json"
    intel_disp = f"{args.intel_data}/rx_movement_10cm_1.csv"

    if Path(intel_channel).exists():
        ts, ph = load_channel_data(intel_channel)
        motion_start = find_motion_start_intel(intel_disp)
        static_mask = ts < motion_start
        n_static = np.sum(static_mask)
        static_duration = motion_start - ts[0] if n_static > 0 else 0

        c, r = windowed_rate(ts[static_mask], ph[static_mask], args.window, args.window / 2)
        intel_all_rates = r
        print(f"  10cm_1: {n_static} static pkts ({static_duration:.1f}s), "
              f"{len(r)} windows, mean={np.mean(r):.1f} std={np.std(r):.1f} rad/s")
    else:
        print(f"  Intel channel data not found at {intel_channel}")
        print("  Run: ./src/wsr odom config/config_cfo_investigation_intel.json .")

    # ===== Summary =====
    print(f"\n=== SUMMARY ===")
    print(f"CYW43455: {len(cyw_all_rates)} total windows across {len(cyw_run_stats)} runs")
    if len(cyw_all_rates) > 0:
        print(f"  Mean CFO residual: {np.mean(cyw_all_rates):.2f} rad/s ({np.mean(cyw_all_rates)/(2*np.pi):.2f} Hz)")
        print(f"  Std (non-stationarity): {np.std(cyw_all_rates):.2f} rad/s")
        print(f"  Range: [{np.min(cyw_all_rates):.1f}, {np.max(cyw_all_rates):.1f}] rad/s")

    print(f"\nIntel WL 5300: {len(intel_all_rates)} windows")
    if len(intel_all_rates) > 0:
        print(f"  Mean CFO residual: {np.mean(intel_all_rates):.2f} rad/s ({np.mean(intel_all_rates)/(2*np.pi):.2f} Hz)")
        print(f"  Std (non-stationarity): {np.std(intel_all_rates):.2f} rad/s")
        print(f"  Range: [{np.min(intel_all_rates):.1f}, {np.max(intel_all_rates):.1f}] rad/s")

    if len(cyw_all_rates) > 0 and len(intel_all_rates) > 0:
        ratio = np.std(cyw_all_rates) / np.std(intel_all_rates) if np.std(intel_all_rates) > 0 else float('inf')
        print(f"\n  Non-stationarity ratio (CYW/Intel): {ratio:.1f}x")

    # ===== Plot =====
    if len(cyw_all_rates) == 0:
        print("\nNo CYW data to plot. Run batch/run_cfo_notrim.sh first.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"CFO Residual During Static Period ({args.window}s windows)\n"
                 f"Product-channel phase rate, robot stationary, no geometric signal",
                 fontsize=12)

    # Left: histogram comparison
    ax = axes[0]
    all_data = np.concatenate([cyw_all_rates, intel_all_rates]) if len(intel_all_rates) > 0 else cyw_all_rates
    margin = max(np.abs(all_data)) * 0.1
    bins = np.linspace(np.min(all_data) - margin, np.max(all_data) + margin, 30)

    ax.hist(cyw_all_rates, bins=bins, alpha=0.6, color='red',
            label=f'CYW43455 (N={len(cyw_all_rates)})', density=True)
    if len(intel_all_rates) > 0:
        ax.hist(intel_all_rates, bins=bins, alpha=0.6, color='blue',
                label=f'Intel WL 5300 (N={len(intel_all_rates)})', density=True)
    ax.set_xlabel("Phase rate (rad/s)")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of windowed CFO residual")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Right: per-run box plot for CYW
    ax = axes[1]
    run_data = {}
    offset = 0
    for stat in cyw_run_stats:
        run_data[stat['run']] = (stat['mean'], stat['std'], stat['n_windows'])

    if run_data:
        names = list(run_data.keys())
        means = [run_data[n][0] for n in names]
        stds = [run_data[n][1] for n in names]
        ax.errorbar(range(len(names)), means, yerr=stds, fmt='ro', capsize=3,
                    label='CYW43455 per-run')
        if len(intel_all_rates) > 0:
            ax.axhspan(np.mean(intel_all_rates) - np.std(intel_all_rates),
                       np.mean(intel_all_rates) + np.std(intel_all_rates),
                       alpha=0.2, color='blue', label='Intel range')
            ax.axhline(np.mean(intel_all_rates), color='blue', linestyle='--', alpha=0.5)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel("Mean phase rate (rad/s)")
        ax.set_title("Per-run CFO residual (mean ± std)")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(args.output, dpi=150, bbox_inches='tight')
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
