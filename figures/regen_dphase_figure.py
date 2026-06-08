#!/usr/bin/env python3
"""Regenerate dphase_std_raw_vs_averaged.png with motion-trimmed per-run averaging.

Mirrors the canonical method documented in docs/noise_discovery_20260330.md:
- Read each run's pcap
- Trim to moving-period packets using odometry-based motion detection
- Compute per-run dphase std per subcarrier
- Aggregate by averaging the per-run stds (rather than concatenating dphase samples)

This produces the canonical 1.58 rad near-DC value rather than the cross-run
concatenated 1.76 rad value of the prior figure.
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Reuse pcap parsing + averaging from the original script
sys.path.insert(0, str(Path(__file__).parent))
from analyze_averaging_phase import (  # noqa: E402
    read_pcap_csi,
    nexmon30_map,
    averaged30_map,
    average_adjacent_carriers,
    compute_products,
)
from trim_csi_to_moving import load_odometry, detect_motion_start  # noqa: E402


def detect_motion_window(odom_t, odom_x, odom_y, threshold=0.003, window=25):
    """Return (start_t, end_t) of sustained motion."""
    dx = np.diff(odom_x)
    dy = np.diff(odom_y)
    dt = np.diff(odom_t)
    speed = np.sqrt(dx**2 + dy**2) / np.maximum(dt, 1e-9)
    if len(speed) < window:
        return odom_t[0], odom_t[-1]
    kernel = np.ones(window) / window
    speed_smooth = np.convolve(speed, kernel, mode='same')
    moving = speed_smooth > threshold
    if not np.any(moving):
        return odom_t[-1], odom_t[-1]
    start_idx = int(np.argmax(moving))
    end_idx = len(moving) - 1 - int(np.argmax(moving[::-1]))
    return odom_t[start_idx], odom_t[end_idx]


def per_run_dphase_std(run_dir, stride=1, force_iq_swap=True):
    """Return (raw_std_per_sc, avg_std_per_sc) arrays of length 30, or None if invalid.

    Matches the canonical method from analyze_phase_stability.py used to
    populate noise_analysis.json (Run 9 moving_prod_noise = 1.576 rad):
    - Forward-reverse product self * peer (no conjugate)
    - np.unwrap on the angle before diff (no wrap-on-diff)
    - np.std of the unwrapped diff per subcarrier
    """
    pcap_files = sorted(run_dir.glob('*.pcap'))
    odom_files = sorted(run_dir.glob('*odometry*.csv'))
    if not pcap_files or not odom_files:
        return None

    try:
        self_csi, peer_csi, ts = read_pcap_csi(pcap_files[0], force_iq_swap=force_iq_swap)
    except Exception as e:
        print(f"  {run_dir.name}: pcap read failed: {e}")
        return None
    if len(self_csi) < 4:
        return None

    odom_t, odom_x, odom_y = load_odometry(odom_files[0])
    t_start, t_end = detect_motion_window(odom_t, odom_x, odom_y)
    if t_end <= t_start:
        return None

    mask = (ts >= t_start) & (ts <= t_end)
    if mask.sum() < 4:
        return None
    self_csi = self_csi[mask]
    peer_csi = peer_csi[mask]

    raw_map = nexmon30_map()
    avg_map = averaged30_map()

    # Forward-reverse product (no conjugate), matching analyze_phase_stability.py:157
    raw_prod = self_csi * peer_csi                       # (N, 64)
    raw_phases = np.unwrap(np.angle(raw_prod[:, raw_map]), axis=0)  # (N, 30)

    # Averaged product channel: apply pairwise carrier averaging on each side first
    self_avg = np.array([average_adjacent_carriers(self_csi[i]) for i in range(len(self_csi))])
    peer_avg = np.array([average_adjacent_carriers(peer_csi[i]) for i in range(len(peer_csi))])
    avg_prod = self_avg * peer_avg                       # (N, 64)
    avg_phases = np.unwrap(np.angle(avg_prod[:, avg_map]), axis=0)  # (N, 30)

    raw_dp = np.diff(raw_phases, axis=0)
    avg_dp = np.diff(avg_phases, axis=0)

    raw_std = np.std(raw_dp, axis=0)
    avg_std = np.std(avg_dp, axis=0)
    return raw_std, avg_std


def main():
    parser = argparse.ArgumentParser(description='Regenerate dphase_std bar chart')
    parser.add_argument('--data-dir', default='data/nexmon/20260317',
                        help='Dataset V parent directory')
    parser.add_argument('--out', default='/home/ward/WSR_Project/Writing/Media/dphase_std_raw_vs_averaged.png')
    parser.add_argument('--runs', nargs='+', type=int, default=None,
                        help='Run numbers to include (default: 6..25 except 13, the 19 moving runs)')
    parser.add_argument('--stride', type=int, default=15)
    args = parser.parse_args()

    if args.runs is None:
        args.runs = [r for r in range(6, 26) if r != 13]

    parent = Path(args.data_dir)
    if not parent.is_absolute():
        parent = Path(__file__).resolve().parent.parent / parent

    raw_stds_per_run = []
    avg_stds_per_run = []
    used_runs = []
    for n in args.runs:
        rd = parent / f'run_{n}'
        if not rd.is_dir():
            print(f"  run_{n}: missing")
            continue
        result = per_run_dphase_std(rd, stride=args.stride)
        if result is None:
            print(f"  run_{n}: skipped")
            continue
        raw_std, avg_std = result
        raw_stds_per_run.append(raw_std)
        avg_stds_per_run.append(avg_std)
        used_runs.append(n)
        # Diagnostic for SC 14-16 (near-DC)
        nd_raw = np.mean(raw_std[14:17])
        print(f"  run_{n}: SC14-16 mean raw std = {nd_raw:.3f} rad")

    if not raw_stds_per_run:
        print("No valid runs processed.")
        return

    raw_stds_per_run = np.array(raw_stds_per_run)  # (R, 30)
    avg_stds_per_run = np.array(avg_stds_per_run)
    raw_mean = raw_stds_per_run.mean(axis=0)
    avg_mean = avg_stds_per_run.mean(axis=0)

    print(f"\nAggregated across {len(used_runs)} runs.")
    print(f"  Mean raw std at SC 14-16: {raw_mean[14:17].mean():.3f} rad")
    print(f"  Mean avg std at SC 14-16: {avg_mean[14:17].mean():.3f} rad")

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(30)
    w = 0.35
    ax.bar(x - w/2, raw_mean, w, label='Raw (nexmon30)', color='#d62728', alpha=0.8)
    ax.bar(x + w/2, avg_mean, w, label='Averaged pairs', color='#2ca02c', alpha=0.8)
    ax.axhline(y=np.pi/np.sqrt(3), color='gray', linestyle='--', alpha=0.5,
               label=f'Uniform[-pi,pi] std = {np.pi/np.sqrt(3):.2f}')
    ax.axvspan(13.5, 16.5, alpha=0.1, color='blue')
    ax.set_xlabel('Subcarrier index')
    ax.set_ylabel('dphase std (rad)')
    ax.set_title(f'Inter-packet phase difference noise: raw vs averaged '
                 f'(motion-trimmed, mean across {len(used_runs)} runs)')
    ax.legend()
    ax.set_xticks(x)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"\nSaved: {args.out}")


if __name__ == '__main__':
    main()
