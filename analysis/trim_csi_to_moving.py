#!/usr/bin/env python3
"""Trim CSI JSON to only packets captured during robot motion.

Reads odometry CSV to detect when motion starts, then filters the CSI JSON
to exclude static-period packets. Writes a new file with '_moving' suffix.
"""
import argparse
import csv
import json
import os

import numpy as np


def load_odometry(filepath):
    """Load Avular odometry CSV -> t, x, y arrays."""
    rows = []
    with open(filepath) as f:
        next(f)  # skip header
        for line in f:
            tok = line.strip().split(',')
            if len(tok) < 7:
                continue
            t = float(tok[0]) + float(tok[1]) * 1e-9
            x, y = float(tok[4]), float(tok[5])
            rows.append((t, x, y))
    arr = np.array(rows)
    return arr[:, 0], arr[:, 1], arr[:, 2]


def detect_motion_start(odom_t, odom_x, odom_y, threshold=0.003, window=25):
    """Return timestamp of first sustained motion in odometry."""
    dx = np.diff(odom_x)
    dy = np.diff(odom_y)
    dt = np.diff(odom_t)
    speed = np.sqrt(dx**2 + dy**2) / np.maximum(dt, 1e-9)
    if len(speed) < window:
        return odom_t[0]
    kernel = np.ones(window) / window
    speed_smooth = np.convolve(speed, kernel, mode='same')
    moving = speed_smooth > threshold
    if not np.any(moving):
        return odom_t[-1]
    idx = int(np.argmax(moving))
    return odom_t[idx]


def main():
    parser = argparse.ArgumentParser(description="Trim CSI JSON to moving-only packets")
    parser.add_argument("--csi", required=True, help="Path to CSI JSON file")
    parser.add_argument("--odom", required=True, help="Path to odometry CSV file")
    parser.add_argument("--threshold", type=float, default=0.003,
                        help="Speed threshold for motion detection (m/s)")
    parser.add_argument("--window", type=int, default=25,
                        help="Moving average window size for speed smoothing")
    args = parser.parse_args()

    # Detect motion start from odometry
    odom_t, odom_x, odom_y = load_odometry(args.odom)
    motion_start_t = detect_motion_start(odom_t, odom_x, odom_y,
                                         threshold=args.threshold,
                                         window=args.window)
    print(f"Motion start time: {motion_start_t:.6f}")

    # Load and filter CSI JSON
    with open(args.csi) as f:
        csi_data = json.load(f)

    packets = csi_data["channel_packets"]  # dict keyed by string indices
    total = len(packets)

    # Filter to moving-period packets, re-index from 0
    moving_packets = {}
    new_idx = 0
    for key in sorted(packets.keys(), key=int):
        pkt = packets[key]
        if pkt["timestamp"] >= motion_start_t:
            moving_packets[str(new_idx)] = pkt
            new_idx += 1
    kept = len(moving_packets)
    removed = total - kept

    # Write trimmed JSON
    csi_data["channel_packets"] = moving_packets
    base, ext = os.path.splitext(args.csi)
    out_path = f"{base}_moving{ext}"
    with open(out_path, 'w') as f:
        json.dump(csi_data, f)

    print(f"Total packets:   {total}")
    print(f"Static removed:  {removed}")
    print(f"Moving kept:     {kept}")
    print(f"Output:          {out_path}")


if __name__ == "__main__":
    main()
