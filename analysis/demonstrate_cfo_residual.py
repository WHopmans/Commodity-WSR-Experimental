#!/usr/bin/env python3
"""
Demonstrate that a residual CFO exists in Nexmon forward-reverse product data.

Produces a 4-panel figure:
  Top-left:     Unwrapped phase of FRP vs time (center subcarrier), with linear fit = CFO slope
  Top-right:    Inter-packet phase rate vs time, with mean line (≈ CFO + Doppler)
  Bottom-left:  Phase after subtracting CFO trend (pure Doppler residual)
  Bottom-right: Bartlett azimuth profile with/without CFO correction + ground truth marker

Only uses packets where the robot has moved (rho > 1 cm), matching the C++ pipeline's
behaviour of slicing CSI to the displacement time range.

Usage:
  python3 scripts/demonstrate_cfo_residual.py --run-dir data/nexmon/20260218/run_1 \
      -o results/cfo_residual_demo.png
"""
import argparse
import base64
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Constants matching C++ pipeline
# ---------------------------------------------------------------------------
NFFT = 64
BW_HZ = 20e6
C_SPEED = 3e8
CHANNEL = 108
FREQ_BAND_MHZ = 5000
CENTER_FREQ_MHZ = FREQ_BAND_MHZ + CHANNEL * 5  # 5540 MHz
CENTER_FREQ_HZ = CENTER_FREQ_MHZ * 1e6
SUBCARRIERS = 30

# Logical subcarrier indices (Intel 30-subcarrier layout, centered at 15.5)
LOGICAL_CARRIERS_30 = np.array([
    -28, -26, -24, -22, -20, -18, -16, -14, -12, -10, -8, -6, -4, -2, -1,
      1,   3,   5,   7,   9,  11,  13,  15,  17,  19,  21,  23,  25,  27,  28
])
PHYSICAL_CARRIERS = NFFT // 2 + LOGICAL_CARRIERS_30

CSI_SUBCARRIER_SPACING = BW_HZ / SUBCARRIERS  # ~666.67 kHz
CENTRAL_BIN_IDX = 15.5
PHASE_FACTOR = 4.0  # dual-device forward-reverse product


def decode_csi_b64(b64_str):
    """Decode base64 interleaved int16 IQ → complex array (NFFT bins)."""
    raw = base64.b64decode(b64_str)
    iq = np.frombuffer(raw, dtype=np.int16)
    return iq[0::2].astype(np.float64) + 1j * iq[1::2].astype(np.float64)


def load_nexmon_json(json_path):
    """Load Nexmon JSON → (timestamps, frp) where frp is the forward-reverse
    product (csi_self * csi_peer, matching C++ hForward * hReverse).
    Returns arrays sorted by sequence number, shape (N, 30).
    """
    with open(json_path) as f:
        data = json.load(f)

    packets = data["channel_packets"]
    timestamps = []
    frp_list = []

    for seq_key in sorted(packets.keys(), key=int):
        pkt = packets[seq_key]
        timestamps.append(pkt["timestamp"])
        cs = decode_csi_b64(pkt["csi_self_iq_b64"])
        cp = decode_csi_b64(pkt["csi_peer_iq_b64"])
        frp_list.append(cs[PHYSICAL_CARRIERS] * cp[PHYSICAL_CARRIERS])

    return np.array(timestamps), np.array(frp_list)


def load_odometry(csv_path):
    """Load Avular odometry CSV → (t, x, y, z) arrays."""
    lines = Path(csv_path).read_text().strip().split("\n")
    rows = []
    for line in lines[1:]:
        v = line.split(",")
        rows.append([int(v[0]) + int(v[1]) * 1e-9,
                     float(v[4]), float(v[5]), float(v[6])])
    arr = np.array(rows)
    return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]


def filter_moving_packets(timestamps, frp, odom_t, odom_x, odom_y, odom_z,
                          min_displacement=0.01):
    """Keep only CSI packets where the robot has moved > min_displacement from
    its position at the first CSI packet. Returns filtered arrays and relative
    positions (origin = first moving packet position)."""
    px = np.interp(timestamps, odom_t, odom_x)
    py = np.interp(timestamps, odom_t, odom_y)
    pz = np.interp(timestamps, odom_t, odom_z)

    px -= px[0]; py -= py[0]; pz -= pz[0]
    rho = np.sqrt(px**2 + py**2 + pz**2)
    mask = rho > min_displacement

    ts = timestamps[mask]
    frp_m = frp[mask]
    px_m = px[mask] - px[mask][0]
    py_m = py[mask] - py[mask][0]
    pz_m = pz[mask] - pz[mask][0]

    return ts, frp_m, px_m, py_m, pz_m


def bartlett_profile(frp, t_rel, pos_x, pos_y, pos_z, cfo, sc_range=(14, 15),
                     nphi=360):
    """Bartlett azimuth profile summed over subcarriers in sc_range, with CFO."""
    yaw = np.angle(-np.exp(1j * np.arctan2(pos_y, pos_x)))
    rho = np.sqrt(pos_x**2 + pos_y**2 + pos_z**2)
    pitch = np.angle(-np.exp(1j * np.arctan2(pos_z,
                     np.sqrt(pos_x**2 + pos_y**2))))
    phi = np.linspace(-np.pi, np.pi, nphi, endpoint=False)

    profile = np.zeros(nphi)
    for sc_idx in range(sc_range[0], sc_range[1] + 1):
        h = frp[:, sc_idx].copy()
        if cfo != 0.0:
            h *= np.exp(-1j * cfo * t_rel)

        centered = CENTRAL_BIN_IDX - sc_idx
        freq = CENTER_FREQ_HZ + centered * CSI_SUBCARRIER_SPACING
        lam_inv = freq / C_SPEED

        path = (np.cos(pitch)[:, None] *
                np.cos(phi[None, :] - yaw[:, None]) *
                rho[:, None])
        steering = np.exp(path.T * (PHASE_FACTOR * 1j * np.pi * lam_inv))
        profile += np.abs(steering @ h) ** 2

    return phi, profile


def cfo_grid_search(frp, t_rel, pos_x, pos_y, pos_z,
                    cfo_min=0.0, cfo_max=150.0, coarse_steps=61,
                    fine_steps=41, sc_range=(14, 15)):
    """Two-stage hierarchical CFO search matching the C++ grid_search method."""
    def peak(cfo):
        _, p = bartlett_profile(frp, t_rel, pos_x, pos_y, pos_z, cfo,
                                sc_range=sc_range)
        return p.max()

    # Coarse
    cands = np.linspace(cfo_min, cfo_max, coarse_steps)
    peaks = np.array([peak(c) for c in cands])
    coarse_best = cands[np.argmax(peaks)]

    # Fine
    step = (cfo_max - cfo_min) / (coarse_steps - 1)
    fine_cands = np.linspace(coarse_best - step, coarse_best + step, fine_steps)
    fine_peaks = np.array([peak(c) for c in fine_cands])
    return fine_cands[np.argmax(fine_peaks)]


def main():
    parser = argparse.ArgumentParser(
        description="Demonstrate CFO residual in Nexmon data")
    parser.add_argument("--run-dir", required=True, help="Run directory path")
    parser.add_argument("-o", "--output", default="results/cfo_residual_demo.png")
    parser.add_argument("--max-packets", type=int, default=2500,
                        help="Max moving packets to process")
    parser.add_argument("--tx-x", type=float, default=4.65)
    parser.add_argument("--tx-y", type=float, default=2.30)
    parser.add_argument("--sc-idx", type=int, default=14,
                        help="Subcarrier for panels 1-3 (0-29)")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    date_str = run_dir.parent.name
    run_name = run_dir.name
    csi_path = run_dir / f"{date_str}_csi_{run_name}.json"
    odom_path = run_dir / f"{date_str}_odometry_{run_name}.csv"

    if not csi_path.exists():
        sys.exit(f"CSI file not found: {csi_path}")
    if not odom_path.exists():
        sys.exit(f"Odometry file not found: {odom_path}")

    print(f"Loading CSI from {csi_path}...")
    timestamps_all, frp_all = load_nexmon_json(csi_path)
    print(f"  {len(timestamps_all)} total packets")

    print(f"Loading odometry from {odom_path}...")
    odom_t, odom_x, odom_y, odom_z = load_odometry(odom_path)

    # Filter to moving packets only (matching C++ returnClosestIndices behavior)
    print("Filtering to moving packets (displacement > 1 cm)...")
    timestamps, frp, pos_x, pos_y, pos_z = filter_moving_packets(
        timestamps_all, frp_all, odom_t, odom_x, odom_y, odom_z)
    print(f"  {len(timestamps)} moving packets")

    N = min(len(timestamps), args.max_packets)
    timestamps = timestamps[:N]
    frp = frp[:N]
    pos_x = pos_x[:N]; pos_y = pos_y[:N]; pos_z = pos_z[:N]
    t_rel = timestamps - timestamps[0]
    print(f"  Using {N} packets ({t_rel[-1]:.1f} s)")

    sc = args.sc_idx
    h = frp[:, sc]

    # -----------------------------------------------------------------------
    # CFO estimation: grid search (same as C++)
    # -----------------------------------------------------------------------
    print("\nCFO grid search (positive range, 0-150 rad/s)...")
    cfo_grid = cfo_grid_search(frp, t_rel, pos_x, pos_y, pos_z)
    print(f"  Grid search CFO: {cfo_grid:.2f} rad/s ({cfo_grid / (2*np.pi):.2f} Hz)")

    # Also compute linear fit on single subcarrier (for comparison)
    phase = np.unwrap(np.angle(h))
    coeffs = np.polyfit(t_rel, phase, 1)
    cfo_linear = coeffs[0]
    phase_fit = np.polyval(coeffs, t_rel)
    print(f"  Linear fit CFO:  {cfo_linear:.2f} rad/s ({cfo_linear / (2*np.pi):.2f} Hz)")

    # -----------------------------------------------------------------------
    # Inter-packet phase rate (panels 2)
    # -----------------------------------------------------------------------
    dt = np.diff(t_rel)
    valid = dt > 0
    phase_rate = np.zeros(len(dt))
    for m in range(1, N):
        corr = np.sum(frp[m, :] * np.conj(frp[m - 1, :]))
        if dt[m - 1] > 0:
            phase_rate[m - 1] = np.angle(corr) / dt[m - 1]
    phase_rate = phase_rate[valid]
    t_rate = t_rel[1:][valid]
    mean_rate = np.mean(phase_rate)
    median_rate = np.median(phase_rate)
    print(f"  Mean inter-packet phase rate: {mean_rate:.2f} rad/s")

    # -----------------------------------------------------------------------
    # Phase after grid-search CFO removal
    # -----------------------------------------------------------------------
    phase_corrected = phase - cfo_grid * t_rel

    # -----------------------------------------------------------------------
    # Bartlett profiles
    # -----------------------------------------------------------------------
    print("\nComputing Bartlett profiles...")
    phi_grid, profile_nocfo = bartlett_profile(
        frp, t_rel, pos_x, pos_y, pos_z, cfo=0.0, sc_range=(sc, sc))
    _, profile_withcfo = bartlett_profile(
        frp, t_rel, pos_x, pos_y, pos_z, cfo=cfo_grid, sc_range=(sc, sc))

    profile_nocfo /= profile_nocfo.sum()
    profile_withcfo /= profile_withcfo.sum()

    gt_az = np.arctan2(args.tx_y - np.mean(pos_y),
                       args.tx_x - np.mean(pos_x))
    phi_deg = np.degrees(phi_grid)
    gt_az_deg = np.degrees(gt_az)

    peak_idx = np.argmax(profile_withcfo)
    peak_az_deg = phi_deg[peak_idx]
    error = (peak_az_deg - gt_az_deg + 180) % 360 - 180
    print(f"  GT: {gt_az_deg:.1f}°, Peak: {peak_az_deg:.1f}°, Error: {error:.1f}°")

    # -----------------------------------------------------------------------
    # 4-panel figure
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"CFO Residual Demonstration — {run_name}\n"
        f"Grid-search CFO = {cfo_grid:.1f} rad/s  |  "
        f"channel {CHANNEL}  |  SC {sc}  |  {N} moving packets",
        fontsize=13, fontweight="bold")

    # Panel 1: Unwrapped phase + linear fit
    ax = axes[0, 0]
    ax.plot(t_rel, phase, ".", color="steelblue", markersize=1, alpha=0.3,
            label="Unwrapped phase")
    ax.plot(t_rel, phase_fit, "r-", linewidth=2,
            label=f"Linear fit: slope = {cfo_linear:.1f} rad/s")
    ax.plot(t_rel, cfo_grid * t_rel + coeffs[1], "--", color="orange",
            linewidth=2,
            label=f"Grid-search slope: {cfo_grid:.1f} rad/s")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Unwrapped phase (rad)")
    ax.set_title("FRP phase vs time (center subcarrier)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 2: Inter-packet phase rate
    ax = axes[0, 1]
    ax.plot(t_rate, phase_rate, ".", color="steelblue", markersize=1, alpha=0.3,
            label="Phase rate")
    ax.axhline(cfo_grid, color="orange", linewidth=2, linestyle="--",
               label=f"Grid-search CFO: {cfo_grid:.1f} rad/s")
    ax.axhline(median_rate, color="red", linewidth=1.5,
               label=f"Median rate: {median_rate:.1f} rad/s")
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Phase rate (rad/s)")
    ax.set_title("Inter-packet phase rate (CFO + Doppler)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    # Clip y axis to useful range
    ax.set_ylim(np.percentile(phase_rate, 1) - 20,
                np.percentile(phase_rate, 99) + 20)

    # Panel 3: Phase after CFO removal
    ax = axes[1, 0]
    ax.plot(t_rel, phase_corrected, ".", color="steelblue", markersize=1,
            alpha=0.3)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Phase (rad)")
    ax.set_title(f"Phase after removing CFO ({cfo_grid:.1f} rad/s)")
    ax.grid(True, alpha=0.3)

    # Panel 4: Bartlett profiles
    ax = axes[1, 1]
    ax.plot(phi_deg, profile_nocfo, "b-", linewidth=1.5, alpha=0.7,
            label="No CFO correction")
    ax.plot(phi_deg, profile_withcfo, "r-", linewidth=1.5,
            label=f"CFO = {cfo_grid:.1f} rad/s")
    ax.axvline(gt_az_deg, color="green", linewidth=2, linestyle="--",
               label=f"Ground truth ({gt_az_deg:.1f}°)")
    ax.set_xlabel("Azimuth (°)")
    ax.set_ylabel("Normalized power")
    ax.set_title(f"Bartlett profile — peak error = {error:.1f}°")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-180, 180)

    plt.tight_layout()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"\nFigure saved to {args.output}")
    plt.close(fig)


if __name__ == "__main__":
    main()
