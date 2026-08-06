#!/usr/bin/env python3
"""
Compare CFO non-stationarity between Intel WL 5300 and CYW43455.

Uses the C++ pipeline's debug output (all_channel_data.json) which contains
the forward-reverse product phase per packet, ensuring consistency with the
beamformer's actual input.

Produces a figure showing:
  - Top: Product-channel phase rate over time in sliding windows
  - Bottom: Histogram of windowed phase rates

Usage:
  python3 scripts/compare_cfo_nonstationarity.py \
      --intel /home/ward/WSR_Project/Data-WSR/single_antenna/data_10cm_1/debug_wsr/tx1_10cm_1_all_channel_data.json \
      --cyw data/nexmon/20260317/run_9/debug_iq_pcap_stride15/tx1_run_9_all_channel_data.json \
      -o results/cfo_nonstationarity_comparison.png

  Optionally compare multiple CYW runs:
      --cyw data/.../run_9/.../tx1_run_9_all_channel_data.json \
            data/.../run_14/.../tx1_run_14_all_channel_data.json
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_channel_data(json_path):
    """Load C++ pipeline debug output. Returns (timestamps, phases) arrays."""
    with open(json_path) as f:
        data = json.load(f)

    pkts = data["channel_packets"]
    keys = sorted(pkts.keys(), key=int)

    timestamps = np.array([pkts[k]["timestamp"] for k in keys])
    phases = np.array([pkts[k]["center_subcarrier_phase"] for k in keys])

    return timestamps, phases


def windowed_phase_rate(timestamps, phases, window_sec=2.5):
    """Compute mean inter-packet phase rate in sliding windows.

    Returns (window_centers, window_rates) in rad/s.
    """
    t0 = timestamps[0]
    t_rel = timestamps - t0
    t_max = t_rel[-1]

    centers, rates = [], []
    step = window_sec / 2  # 50% overlap

    t_start = 0.0
    while t_start + window_sec <= t_max:
        mask = (t_rel >= t_start) & (t_rel < t_start + window_sec)
        idx = np.where(mask)[0]

        if len(idx) > 10:
            dt = np.diff(timestamps[idx])
            dphi = np.diff(phases[idx])
            # Wrap to [-pi, pi]
            dphi = (dphi + np.pi) % (2 * np.pi) - np.pi
            valid = dt > 0
            if np.sum(valid) > 5:
                rate = np.mean(dphi[valid] / dt[valid])
                centers.append(t_start + window_sec / 2)
                rates.append(rate)

        t_start += step

    return np.array(centers), np.array(rates)


def main():
    parser = argparse.ArgumentParser(
        description="Compare CFO non-stationarity using C++ pipeline output")
    parser.add_argument("--intel", required=True, nargs='+',
                        help="Intel all_channel_data.json file(s)")
    parser.add_argument("--cyw", required=True, nargs='+',
                        help="CYW all_channel_data.json file(s)")
    parser.add_argument("-o", "--output",
                        default="results/cfo_nonstationarity_comparison.png")
    parser.add_argument("--window", type=float, default=2.5,
                        help="Window size in seconds (default: 2.5)")
    parser.add_argument("--intel-label", default="Intel WL 5300")
    parser.add_argument("--cyw-label", default="CYW43455")
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    # Load and process Intel data
    print("Loading Intel data...")
    intel_all_centers, intel_all_rates = [], []
    for f in args.intel:
        print(f"  {f}")
        ts, ph = load_channel_data(f)
        print(f"    {len(ts)} packets, {ts[-1]-ts[0]:.1f}s duration")
        c, r = windowed_phase_rate(ts, ph, args.window)
        intel_all_centers.extend(c)
        intel_all_rates.extend(r)
    intel_rates = np.array(intel_all_rates)

    # Load and process CYW data
    print("\nLoading CYW data...")
    cyw_all_centers, cyw_all_rates = [], []
    for f in args.cyw:
        print(f"  {f}")
        ts, ph = load_channel_data(f)
        print(f"    {len(ts)} packets, {ts[-1]-ts[0]:.1f}s duration")
        c, r = windowed_phase_rate(ts, ph, args.window)
        cyw_all_centers.extend(c)
        cyw_all_rates.extend(r)
    cyw_rates = np.array(cyw_all_rates)

    print(f"\nIntel: {len(intel_rates)} windows, "
          f"range [{np.min(intel_rates):.1f}, {np.max(intel_rates):.1f}] rad/s, "
          f"std={np.std(intel_rates):.1f} rad/s")
    print(f"CYW:   {len(cyw_rates)} windows, "
          f"range [{np.min(cyw_rates):.1f}, {np.max(cyw_rates):.1f}] rad/s, "
          f"std={np.std(cyw_rates):.1f} rad/s")

    # -----------------------------------------------------------------------
    # Plot: 2x2 grid
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle("CFO Residual Non-Stationarity: Intel WL 5300 vs CYW43455\n"
                 f"(Product-channel phase rate, {args.window}s windows)",
                 fontsize=13)

    # Top-left: Intel phase rate over time
    ax = axes[0, 0]
    ax.plot(intel_all_centers, intel_all_rates, 'b.-', markersize=4, linewidth=1)
    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Phase rate (rad/s)")
    ax.set_title(f"{args.intel_label}: residual CFO over time")
    ax.grid(True, alpha=0.3)

    # Top-right: CYW phase rate over time
    ax = axes[0, 1]
    ax.plot(cyw_all_centers, cyw_all_rates, 'r.-', markersize=4, linewidth=1)
    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Phase rate (rad/s)")
    ax.set_title(f"{args.cyw_label}: residual CFO over time")
    ax.grid(True, alpha=0.3)

    # Share y-axis scale
    all_rates = np.concatenate([intel_rates, cyw_rates])
    margin = max(np.abs(all_rates)) * 0.15
    ylim = (np.min(all_rates) - margin, np.max(all_rates) + margin)
    axes[0, 0].set_ylim(ylim)
    axes[0, 1].set_ylim(ylim)

    # Bottom-left: Overlaid histograms
    ax = axes[1, 0]
    bins = np.linspace(ylim[0], ylim[1], 40)
    ax.hist(intel_rates, bins=bins, alpha=0.6, color='blue',
            label=args.intel_label, density=True)
    ax.hist(cyw_rates, bins=bins, alpha=0.6, color='red',
            label=args.cyw_label, density=True)
    ax.set_xlabel("Phase rate (rad/s)")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of windowed phase rates")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Bottom-right: Summary statistics
    ax = axes[1, 1]
    ax.axis('off')
    stats_text = (
        f"{args.intel_label}:\n"
        f"  Mean:  {np.mean(intel_rates):+.1f} rad/s\n"
        f"  Std:   {np.std(intel_rates):.1f} rad/s\n"
        f"  Range: [{np.min(intel_rates):.1f}, {np.max(intel_rates):.1f}] rad/s\n"
        f"  Windows: {len(intel_rates)}\n\n"
        f"{args.cyw_label}:\n"
        f"  Mean:  {np.mean(cyw_rates):+.1f} rad/s\n"
        f"  Std:   {np.std(cyw_rates):.1f} rad/s\n"
        f"  Range: [{np.min(cyw_rates):.1f}, {np.max(cyw_rates):.1f}] rad/s\n"
        f"  Windows: {len(cyw_rates)}\n\n"
        f"Window: {args.window}s, 50% overlap\n"
        f"Source: C++ pipeline product-channel output"
    )
    ax.text(0.1, 0.95, stats_text, transform=ax.transAxes,
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(args.output, dpi=150, bbox_inches='tight')
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
