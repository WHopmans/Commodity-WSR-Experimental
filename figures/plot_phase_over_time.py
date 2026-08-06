#!/usr/bin/env python3
"""
Plot self-channel, peer-channel, and forward-reverse product phase over time.
Adapted from Jadhav's viz_channel_data.py for CYW43455 pcap data.

Shows:
  1. Self-channel unwrapped phase (CFO drift ~+616 rad/s)
  2. Peer-channel unwrapped phase (CFO drift ~-616 rad/s)
  3. Product-channel wrapped phase (CFO cancelled) with expected geometric signal overlay

Usage:
    python3 scripts/plot_phase_over_time.py \
        --pcap data/nexmon/20260317/run_9/20260317_csi_run_9.pcap \
        --odom data/nexmon/20260317/run_9/20260317_odometry_run_9.csv \
        --sc 15 \
        -o results/phase_over_time.png
"""

import argparse
import struct
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_pcap_phase(filepath, sc_idx=15):
    """Read pcap, return timestamps and complex CSI for one subcarrier."""
    with open(filepath, 'rb') as f:
        magic = f.read(4)
        endian = '<' if magic == b'\xd4\xc3\xb2\xa1' else '>'
        f.read(20)

        timestamps, self_csi, peer_csi = [], [], []

        while True:
            hdr = f.read(16)
            if len(hdr) < 16:
                break
            ts_sec, ts_usec, incl_len, _ = struct.unpack(endian + 'IIII', hdr)
            data = f.read(incl_len)
            if len(data) < incl_len:
                break
            if incl_len < 54 or data[23] != 17:
                continue
            dst_port = struct.unpack('>H', data[36:38])[0]
            if dst_port != 5500:
                continue

            payload = data[42:]
            if len(payload) < 528:
                continue

            timestamps.append(ts_sec + ts_usec / 1_000_000.0)

            for offset, out_list in [(12, self_csi), (272, peer_csi)]:
                raw = np.frombuffer(payload, dtype='<u4', count=64, offset=offset)
                lower = (raw & 0x3FFF).astype(np.int16)
                upper = ((raw >> 14) & 0x3FFF).astype(np.int16)
                lower[lower >= 0x2000] -= 0x4000
                upper[upper >= 0x2000] -= 0x4000
                re = np.fft.fftshift(lower.astype(np.float64))
                im = np.fft.fftshift(upper.astype(np.float64))
                csi = re + 1j * im
                out_list.append(csi[sc_idx])

    ts = np.array(timestamps)
    ts -= ts[0]
    return ts, np.array(self_csi), np.array(peer_csi)


def compute_expected_phase(odom_path, timestamps, tx_x, tx_y, lam):
    """Compute expected geometric phase from odometry using the beamformer model.

    The forward-reverse product phase is: 4*pi/lambda * rho * cos(phi_TX - yaw)
    where rho is the displacement from start and yaw is the robot heading.
    """
    odom = pd.read_csv(odom_path)
    odom_t = odom['sec'].values + odom['nanosec'].values * 1e-9
    odom_t -= odom_t[0]
    x = odom['pos_x'].values
    y = odom['pos_y'].values
    qz = odom['quat_z'].values
    qw = odom['quat_w'].values
    yaw = 2 * np.arctan2(qz, qw)

    # Interpolate at packet timestamps
    rx_x = np.interp(timestamps, odom_t, x)
    rx_y = np.interp(timestamps, odom_t, y)
    rx_yaw = np.interp(timestamps, odom_t, yaw)

    # Displacement from start
    rho = np.sqrt(rx_x**2 + rx_y**2)

    # Angle of TX in robot local frame
    phi_tx = math.atan2(tx_y, tx_x)

    # Expected phase: 4*pi/lambda * rho * cos(phi_TX - yaw)
    phase = 4 * np.pi / lam * rho * np.cos(phi_tx - rx_yaw)
    return phase


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pcap", required=True, help="Pcap file")
    parser.add_argument("--odom", default=None, help="Odometry CSV (for geometric signal overlay)")
    parser.add_argument("--sc", type=int, default=15, help="Subcarrier index after fftshift (default: 15)")
    parser.add_argument("--tx_x", type=float, default=8.25, help="TX x position in robot local frame")
    parser.add_argument("--tx_y", type=float, default=7.76, help="TX y position in robot local frame")
    parser.add_argument("-o", "--output", default="results/phase_over_time.png")
    args = parser.parse_args()

    lam = 3e8 / ((5000 + 157 * 5) * 1e6)

    print(f"Reading {args.pcap} (SC {args.sc})...")
    ts, self_csi, peer_csi = read_pcap_phase(args.pcap, args.sc)
    print(f"  {len(ts)} packets, {ts[-1]:.1f}s duration")

    # Compute product channel
    product = self_csi * np.conj(peer_csi)

    # Unwrap self and peer phase for CFO visualization
    self_phase = np.unwrap(np.angle(self_csi))
    peer_phase = np.unwrap(np.angle(peer_csi))
    product_phase = np.angle(product)  # wrapped for product

    # Estimate CFO drift rates from first 2 seconds (static portion)
    static_mask = ts < 2.0
    if static_mask.sum() > 10:
        self_drift = np.polyfit(ts[static_mask], self_phase[static_mask], 1)[0]
        peer_drift = np.polyfit(ts[static_mask], peer_phase[static_mask], 1)[0]
        print(f"  Self CFO drift: {self_drift:.1f} rad/s")
        print(f"  Peer CFO drift: {peer_drift:.1f} rad/s")

    # Expected geometric phase from odometry
    expected_phase = None
    if args.odom:
        try:
            expected_phase = compute_expected_phase(args.odom, ts, args.tx_x, args.tx_y, lam)
            print(f"  Max expected geometric phase: {expected_phase.max():.3f} rad")
        except Exception as e:
            print(f"  Could not compute expected phase: {e}")

    # Plot
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    # Panel 1: Self-channel
    axes[0].plot(ts, self_phase, '.', markersize=0.5, color='#2196F3', alpha=0.5)
    axes[0].set_ylabel('Phase (rad)')
    axes[0].set_title(f'Self-channel unwrapped phase (SC {args.sc})')
    if static_mask.sum() > 10:
        axes[0].text(0.02, 0.95, f'CFO drift: {self_drift:+.0f} rad/s',
                     transform=axes[0].transAxes, fontsize=10, va='top',
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Panel 2: Peer-channel
    axes[1].plot(ts, peer_phase, '.', markersize=0.5, color='#FF9800', alpha=0.5)
    axes[1].set_ylabel('Phase (rad)')
    axes[1].set_title(f'Peer-channel unwrapped phase (SC {args.sc})')
    if static_mask.sum() > 10:
        axes[1].text(0.02, 0.95, f'CFO drift: {peer_drift:+.0f} rad/s',
                     transform=axes[1].transAxes, fontsize=10, va='top',
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Panel 3: Product-channel (wrapped)
    axes[2].plot(ts, product_phase, '.', markersize=0.5, color='#4CAF50', alpha=0.3,
                 label='Product phase (measured)')
    if expected_phase is not None:
        max_phase = np.max(np.abs(expected_phase))
        axes[2].plot(ts, expected_phase,
                     '-', color='red', linewidth=1.5, alpha=0.8,
                     label=f'Expected geometric signal (max {max_phase:.3f} rad)')
    axes[2].set_ylabel('Phase (rad)')
    axes[2].set_xlabel('Time (s)')
    axes[2].set_title(f'Forward-reverse product phase (SC {args.sc}, CFO cancelled)')
    axes[2].set_ylim([-np.pi - 0.3, np.pi + 0.3])
    axes[2].axhline(y=np.pi, color='gray', linestyle='--', alpha=0.3)
    axes[2].axhline(y=-np.pi, color='gray', linestyle='--', alpha=0.3)
    axes[2].legend(loc='upper right', fontsize=9)

    plt.tight_layout()
    plt.savefig(args.output, dpi=200, bbox_inches='tight')
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
