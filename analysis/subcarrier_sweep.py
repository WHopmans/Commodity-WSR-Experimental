#!/usr/bin/env python3
"""
Subcarrier-level diagnostics for Nexmon CSI AoA estimation.

1. Single-subcarrier Bartlett sweep: run beamformer per subcarrier, plot AoA vs sc index
2. Per-subcarrier coherence: how well each subcarrier focuses toward ground truth
3. Subcarrier phase correlation matrix: global vs independent noise structure

Usage:
    python3 scripts/subcarrier_sweep.py \
        --csi data/nexmon/20260306/run_1/20260306_csi_run_1.json \
        --odom data/nexmon/20260306/run_1/20260306_odometry_run_1.csv \
        --gt-azimuth 52.0 \
        --output data/nexmon/20260306/run_1/outputIQswap/subcarrier_sweep.png
"""

import argparse, json, base64, struct
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


# --- Nexmon CSI loading (mirrors the C++ pipeline with I/Q swap fix) ---

LOGICAL_CARRIERS_30 = [
    -28,-26,-24,-22,-20,-18,-16,-14,-12,-10,-8,-6,-4,-2,-1,
      1,  3,  5,  7,  9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 28
]

def decode_b64_iq(b64_str, nfft=64):
    """Decode base64 interleaved int16 [i0,q0,i1,q1,...] to complex array with I/Q swap."""
    raw = base64.b64decode(b64_str)
    iq = np.frombuffer(raw, dtype="<i2")  # little-endian int16
    assert len(iq) == 2 * nfft
    # I/Q swap: stored slot 0 = Imag (lower 14 bits), slot 1 = Real (upper 14 bits)
    imag_all = iq[0::2].astype(np.float64)
    real_all = iq[1::2].astype(np.float64)
    csi_full = real_all + 1j * imag_all  # nfft complex values, fftshifted
    # Select 30 subcarriers matching Intel 5300 layout
    center = nfft // 2
    indices = [center + lc for lc in LOGICAL_CARRIERS_30]
    return csi_full[indices]  # shape (30,)


def load_csi_json(filename):
    """Load CSI JSON, return (H_self, H_peer, timestamps, sequences) with I/Q swap applied."""
    with open(filename) as f:
        data = json.load(f)

    nfft = data.get("meta", {}).get("nfft", 64)
    packets = data["channel_packets"]

    # Sort by sequence number
    sorted_items = sorted(packets.items(), key=lambda x: int(x[0]))

    H_self_list, H_peer_list, ts_list, seq_list = [], [], [], []
    for seq_str, pkt in sorted_items:
        if "csi_self_iq_b64" not in pkt or "csi_peer_iq_b64" not in pkt:
            continue
        H_self_list.append(decode_b64_iq(pkt["csi_self_iq_b64"], nfft))
        H_peer_list.append(decode_b64_iq(pkt["csi_peer_iq_b64"], nfft))
        ts_list.append(pkt["timestamp"])
        seq_list.append(int(seq_str))

    return (np.array(H_self_list), np.array(H_peer_list),
            np.array(ts_list), np.array(seq_list))


# --- Odometry loading (Avular format) ---

def load_odometry(filename):
    """Load Avular odometry CSV, return (timestamps_sec, x, y)."""
    ts_list, x_list, y_list = [], [], []
    with open(filename) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("sec") or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) < 6:
                continue
            try:
                sec = float(parts[0])
                nsec = float(parts[1])
                ts = sec + nsec * 1e-9
                x = float(parts[4])
                y = float(parts[5])
                ts_list.append(ts)
                x_list.append(x)
                y_list.append(y)
            except (ValueError, IndexError):
                continue
    return np.array(ts_list), np.array(x_list), np.array(y_list)


def interpolate_positions(csi_ts, odom_ts, odom_x, odom_y):
    """Interpolate odometry positions at CSI timestamps."""
    # Trim CSI to odometry time range
    mask = (csi_ts >= odom_ts[0]) & (csi_ts <= odom_ts[-1])
    csi_ts_trim = csi_ts[mask]
    x_interp = np.interp(csi_ts_trim, odom_ts, odom_x)
    y_interp = np.interp(csi_ts_trim, odom_ts, odom_y)
    return mask, x_interp, y_interp


# --- Bartlett beamformer (2D, single subcarrier) ---

def bartlett_single_sc(product_sc, x_pos, y_pos, wavelength, phi_range):
    """
    Run Bartlett beamformer on a single subcarrier's forward-reverse product.
    product_sc: shape (N,) complex
    x_pos, y_pos: shape (N,) receiver positions
    phi_range: azimuth angles in radians
    Returns: profile shape (len(phi_range),)
    """
    N = len(product_sc)
    # Displacement from first position
    dx = x_pos - x_pos[0]
    dy = y_pos - y_pos[0]

    # Compute yaw and rho for each position
    yaw = np.arctan2(dy, dx)  # direction of displacement
    rho = np.sqrt(dx**2 + dy**2)  # distance from start

    profile = np.zeros(len(phi_range))
    for i, phi in enumerate(phi_range):
        # Path length difference for far-field: rho * cos(phi - yaw)
        path_diff = rho * np.cos(phi - yaw)
        # Steering vector (4pi/lambda for forward-reverse product)
        steering = np.exp(1j * 4 * np.pi / wavelength * path_diff)
        # Bartlett: |a^H * h|^2
        val = np.abs(np.sum(np.conj(steering) * product_sc)) ** 2
        profile[i] = val

    return profile


def main():
    parser = argparse.ArgumentParser(description="Subcarrier-level AoA diagnostics")
    parser.add_argument("--csi", required=True, help="Path to CSI JSON file")
    parser.add_argument("--odom", required=True, help="Path to odometry CSV")
    parser.add_argument("--gt-azimuth", type=float, default=None,
                        help="Ground truth azimuth in degrees")
    parser.add_argument("--output", default="subcarrier_sweep.png",
                        help="Output figure path")
    parser.add_argument("--channel", type=int, default=108,
                        help="WiFi channel number")
    args = parser.parse_args()

    # Compute wavelength
    freq = (5000 + args.channel * 5) * 1e6
    c = 3e8
    wavelength = c / freq
    print(f"Channel {args.channel}, freq {freq/1e9:.3f} GHz, lambda {wavelength*100:.2f} cm")

    # Load data
    print("Loading CSI...")
    H_self, H_peer, csi_ts, csi_seq = load_csi_json(args.csi)
    print(f"  {H_self.shape[0]} packets, {H_self.shape[1]} subcarriers")

    print("Loading odometry...")
    odom_ts, odom_x, odom_y = load_odometry(args.odom)
    print(f"  {len(odom_ts)} odometry samples")

    # Forward-reverse product (counter-matched: same sequence number)
    product = H_self * np.conj(H_peer)  # shape (N, 30)

    # Interpolate positions at CSI timestamps
    mask, x_pos, y_pos = interpolate_positions(csi_ts, odom_ts, odom_x, odom_y)
    product = product[mask]
    csi_ts_trim = csi_ts[mask]
    print(f"  {len(x_pos)} packets after trimming to odometry window")

    # Azimuth grid
    phi_deg = np.arange(-180, 180, 1.0)
    phi_rad = np.deg2rad(phi_deg)

    # ================================================================
    # 1. Single-subcarrier Bartlett sweep
    # ================================================================
    print("\n=== Single-subcarrier Bartlett sweep ===")
    peak_azimuths = []
    peak_powers = []
    all_profiles = np.zeros((30, len(phi_deg)))

    for sc in range(30):
        profile = bartlett_single_sc(product[:, sc], x_pos, y_pos, wavelength, phi_rad)
        profile_norm = profile / profile.sum() if profile.sum() > 0 else profile
        all_profiles[sc] = profile_norm
        peak_idx = np.argmax(profile)
        peak_az = phi_deg[peak_idx]
        peak_azimuths.append(peak_az)
        peak_powers.append(profile[peak_idx])
        carrier = LOGICAL_CARRIERS_30[sc]
        error = ""
        if args.gt_azimuth is not None:
            err = peak_az - args.gt_azimuth
            if err > 180: err -= 360
            if err < -180: err += 360
            error = f"  error={err:+.1f}°"
        print(f"  SC {sc:2d} (carrier {carrier:+3d}): peak at {peak_az:+7.1f}°{error}")

    peak_azimuths = np.array(peak_azimuths)

    # ================================================================
    # 2. Per-subcarrier coherence toward ground truth
    # ================================================================
    print("\n=== Per-subcarrier coherence ===")
    coherence = np.zeros(30)
    if args.gt_azimuth is not None:
        gt_rad = np.deg2rad(args.gt_azimuth)
        dx = x_pos - x_pos[0]
        dy = y_pos - y_pos[0]
        yaw = np.arctan2(dy, dx)
        rho = np.sqrt(dx**2 + dy**2)
        path_diff_gt = rho * np.cos(gt_rad - yaw)
        steering_gt = np.exp(1j * 4 * np.pi / wavelength * path_diff_gt)

        for sc in range(30):
            # Coherence = |mean of product aligned to GT steering|
            aligned = product[:, sc] * np.conj(steering_gt)
            coherence[sc] = np.abs(np.mean(aligned))
            carrier = LOGICAL_CARRIERS_30[sc]
            print(f"  SC {sc:2d} (carrier {carrier:+3d}): coherence = {coherence[sc]:.4f}")

        print(f"\n  Best:  SC {np.argmax(coherence)} (coherence {coherence.max():.4f})")
        print(f"  Worst: SC {np.argmin(coherence)} (coherence {coherence.min():.4f})")
        print(f"  Ratio best/worst: {coherence.max()/coherence.min():.1f}x")

    # ================================================================
    # 3. Subcarrier phase correlation matrix
    # ================================================================
    print("\n=== Subcarrier phase correlation matrix ===")
    # Use the forward-reverse product phase
    product_phase = np.angle(product)  # shape (N, 30)
    # Inter-packet phase differences (removes slow drift)
    dphase = np.diff(product_phase, axis=0)
    # Wrap to [-pi, pi]
    dphase = (dphase + np.pi) % (2 * np.pi) - np.pi
    # Correlation matrix of inter-packet phase diffs across subcarriers
    corr_matrix = np.corrcoef(dphase.T)  # 30 x 30

    # Summary stats
    upper_tri = corr_matrix[np.triu_indices(30, k=1)]
    print(f"  Mean pairwise correlation: {np.mean(upper_tri):.4f}")
    print(f"  Std  pairwise correlation: {np.std(upper_tri):.4f}")
    print(f"  Min:  {np.min(upper_tri):.4f}")
    print(f"  Max:  {np.max(upper_tri):.4f}")

    # Group by sign: negative carriers (sc 0-14) vs positive (sc 15-29)
    neg_corr = corr_matrix[:15, :15][np.triu_indices(15, k=1)]
    pos_corr = corr_matrix[15:, 15:][np.triu_indices(15, k=1)]
    cross_corr = corr_matrix[:15, 15:].flatten()
    print(f"  Within negative carriers: mean r = {np.mean(neg_corr):.4f}")
    print(f"  Within positive carriers: mean r = {np.mean(pos_corr):.4f}")
    print(f"  Cross (neg vs pos):       mean r = {np.mean(cross_corr):.4f}")

    # ================================================================
    # 4. Multi-subcarrier combination analysis
    # ================================================================
    print("\n=== Cumulative subcarrier inclusion (sorted by coherence) ===")
    if args.gt_azimuth is not None:
        # Sort subcarriers by coherence (best first)
        sc_order = np.argsort(-coherence)
        cumulative_errors = []
        for n_sc in range(1, 31):
            selected = sc_order[:n_sc]
            # Sum profiles of selected subcarriers
            combined = all_profiles[selected].sum(axis=0)
            peak_idx = np.argmax(combined)
            peak_az = phi_deg[peak_idx]
            err = peak_az - args.gt_azimuth
            if err > 180: err -= 360
            if err < -180: err += 360
            cumulative_errors.append(abs(err))
            if n_sc <= 10 or n_sc % 5 == 0:
                scs = ",".join(str(s) for s in selected)
                print(f"  Top {n_sc:2d} SCs [{scs}]: peak={peak_az:+.1f}°, error={abs(err):.1f}°")

    # ================================================================
    # Plot
    # ================================================================
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"Subcarrier Diagnostics — {Path(args.csi).parent.name}", fontsize=14)

    # 1a. Peak azimuth per subcarrier
    ax = axes[0, 0]
    colors = ['green' if args.gt_azimuth and abs(a - args.gt_azimuth) < 30 else
              'orange' if args.gt_azimuth and abs(a - args.gt_azimuth) < 60 else
              'red' for a in peak_azimuths]
    ax.bar(range(30), peak_azimuths, color=colors, alpha=0.7)
    if args.gt_azimuth is not None:
        ax.axhline(args.gt_azimuth, color='blue', linestyle='--', linewidth=2, label=f'GT={args.gt_azimuth}°')
    ax.set_xlabel("Subcarrier index")
    ax.set_ylabel("Peak azimuth (°)")
    ax.set_title("1. Single-SC Bartlett Peak")
    ax.set_xticks(range(0, 30, 2))
    ax.set_xticklabels([str(LOGICAL_CARRIERS_30[i]) for i in range(0, 30, 2)], rotation=45, fontsize=7)
    ax.legend()

    # 1b. Heatmap of all single-SC profiles
    ax = axes[0, 1]
    extent = [phi_deg[0], phi_deg[-1], 29.5, -0.5]
    im = ax.imshow(all_profiles, aspect='auto', extent=extent, cmap='hot', interpolation='nearest')
    if args.gt_azimuth is not None:
        ax.axvline(args.gt_azimuth, color='cyan', linestyle='--', linewidth=1.5)
    ax.set_xlabel("Azimuth (°)")
    ax.set_ylabel("Subcarrier index")
    ax.set_title("2. Single-SC Profile Heatmap")
    plt.colorbar(im, ax=ax, shrink=0.8)

    # 2. Coherence per subcarrier
    ax = axes[0, 2]
    if args.gt_azimuth is not None:
        ax.bar(range(30), coherence, color='steelblue', alpha=0.8)
        ax.set_xlabel("Subcarrier index")
        ax.set_ylabel("Coherence")
        ax.set_title("3. Coherence toward GT")
        ax.set_xticks(range(0, 30, 2))
        ax.set_xticklabels([str(LOGICAL_CARRIERS_30[i]) for i in range(0, 30, 2)], rotation=45, fontsize=7)
    else:
        ax.text(0.5, 0.5, "Need --gt-azimuth", ha='center', va='center', transform=ax.transAxes)

    # 3. Correlation matrix
    ax = axes[1, 0]
    im2 = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='equal')
    ax.set_xlabel("Subcarrier")
    ax.set_ylabel("Subcarrier")
    ax.set_title("4. Phase Diff Correlation Matrix")
    plt.colorbar(im2, ax=ax, shrink=0.8)

    # 4. Cumulative error vs number of subcarriers
    ax = axes[1, 1]
    if args.gt_azimuth is not None:
        ax.plot(range(1, 31), cumulative_errors, 'o-', color='darkgreen', markersize=4)
        ax.set_xlabel("Number of subcarriers (sorted by coherence)")
        ax.set_ylabel("AoA error (°)")
        ax.set_title("5. Cumulative SC Inclusion Error")
        ax.axhline(30, color='gray', linestyle=':', alpha=0.5)
        ax.set_ylim(bottom=0)
    else:
        ax.text(0.5, 0.5, "Need --gt-azimuth", ha='center', va='center', transform=ax.transAxes)

    # 5. Phase evolution of best and worst subcarrier
    ax = axes[1, 2]
    if args.gt_azimuth is not None:
        best_sc = np.argmax(coherence)
        worst_sc = np.argmin(coherence)
    else:
        best_sc, worst_sc = 15, 0
    t_rel = csi_ts_trim - csi_ts_trim[0]
    phase_best = np.unwrap(np.angle(product[:, best_sc]))
    phase_worst = np.unwrap(np.angle(product[:, worst_sc]))
    ax.plot(t_rel, phase_best, alpha=0.3, linewidth=0.5, color='green',
            label=f"SC {best_sc} (best)")
    ax.plot(t_rel, phase_worst, alpha=0.3, linewidth=0.5, color='red',
            label=f"SC {worst_sc} (worst)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Unwrapped phase (rad)")
    ax.set_title("6. Product Phase: Best vs Worst SC")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    print(f"\nFigure saved to {args.output}")


if __name__ == "__main__":
    main()
