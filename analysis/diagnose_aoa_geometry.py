#!/usr/bin/env python3
"""
Diagnostic tool for AoA estimation geometry.

Produces a 2-panel figure:
  Left:  2D trajectory map with GT and peak bearing lines
  Right: Diagnostic summary text (geometry, aperture, angular resolution)

Usage:
  python3 scripts/diagnose_aoa_geometry.py \
      --config generated_configs/elevation_test/config_run_1.json \
      --profile data/nexmon/20260218/run_1/debug/tx1_aoa_profile_run_1.csv \
      -o results/diagnose_run_1.png
"""
import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Constants (matching C++ pipeline)
# ---------------------------------------------------------------------------
MOTION_THRESHOLD = 0.006  # meters, from findStartIndexMotionWindow.cc
C_SPEED = 3e8
FREQ_BAND_MHZ = 5000
CHANNEL_DEFAULT = 108


def load_config(config_path):
    """Load JSON config, return dict."""
    with open(config_path) as f:
        return json.load(f)


def cfg_val(config, key, default=None):
    """Extract value from config field (handles {desc, value} pattern)."""
    entry = config.get(key, {})
    if isinstance(entry, dict) and "value" in entry:
        return entry["value"]
    return default


def load_avular_odometry(csv_path):
    """Load Avular CSV → (t, x, y, z, qx, qy, qz, qw) arrays.
    Returns None for quaternion arrays if columns are missing."""
    lines = Path(csv_path).read_text().strip().split("\n")
    rows = []
    for line in lines[1:]:  # skip header
        v = line.split(",")
        if len(v) < 7:
            continue
        try:
            t = int(v[0]) + int(v[1]) * 1e-9
            x, y, z = float(v[4]), float(v[5]), float(v[6])
            qx = qy = qz = qw = None
            if len(v) >= 11:
                qx, qy, qz, qw = float(v[7]), float(v[8]), float(v[9]), float(v[10])
            rows.append((t, x, y, z, qx, qy, qz, qw))
        except (ValueError, IndexError):
            continue
    if not rows:
        sys.exit(f"No valid odometry rows in {csv_path}")
    arr = np.array([(r[0], r[1], r[2], r[3]) for r in rows])
    t, x, y, z = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]

    qx_arr = qy_arr = qz_arr = qw_arr = None
    if rows[0][4] is not None:
        qarr = np.array([(r[4], r[5], r[6], r[7]) for r in rows])
        qx_arr, qy_arr, qz_arr, qw_arr = qarr[:, 0], qarr[:, 1], qarr[:, 2], qarr[:, 3]

    return t, x, y, z, qx_arr, qy_arr, qz_arr, qw_arr


def load_nexus_odometry(csv_path):
    """Load Nexus/Intel CSV → (t, x, y, z, None, None, None, None)."""
    lines = Path(csv_path).read_text().strip().split("\n")
    rows = []
    for line in lines:
        v = line.split(",")
        nums = []
        for token in v:
            token = token.strip()
            if not token:
                continue
            try:
                nums.append(float(token))
            except ValueError:
                nums = []
                break
        if len(nums) >= 5:
            rows.append(nums[:5])
    if not rows:
        sys.exit(f"No valid odometry rows in {csv_path}")
    arr = np.array(rows)
    return arr[:, 0], arr[:, 2], arr[:, 3], arr[:, 4], None, None, None, None


def quaternion_to_yaw(qx, qy, qz, qw):
    """Convert quaternion to yaw (heading) in radians."""
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def mean_angle(a1, a2):
    """Mean of two angles in radians, robust to wrap-around (matches C++ getTrueAoa)."""
    return math.atan2(math.sin(a1) + math.sin(a2),
                      math.cos(a1) + math.cos(a2))


def find_motion_start(x, y, z):
    """Find index where motion exceeds threshold (matches C++ findStartIndexMotionWindow)."""
    for i in range(1, len(x)):
        if (abs(x[i] - x[0]) > MOTION_THRESHOLD or
            abs(y[i] - y[0]) > MOTION_THRESHOLD or
            abs(z[i] - z[0]) > MOTION_THRESHOLD):
            return i
    return 0


def load_profile(profile_path, nphi):
    """Load AoA profile CSV → (phi_deg, spectrum) arrays."""
    data = np.loadtxt(profile_path, delimiter=",")
    if data.ndim == 1:
        # 1D profile (2D mode, ntheta=1): single column of nphi values
        spectrum = data
        phi_deg = np.linspace(-180, 180, nphi, endpoint=False)
    else:
        # 2D profile (ntheta > 1): take max over theta for each phi
        spectrum = data.max(axis=1) if data.shape[1] > 1 else data[:, 0]
        phi_deg = np.linspace(-180, 180, data.shape[0], endpoint=False)
    return phi_deg, spectrum


def main():
    parser = argparse.ArgumentParser(description="AoA geometry diagnostic tool")
    parser.add_argument("--config", required=True, help="Config JSON file")
    parser.add_argument("--profile", default=None, help="AoA profile CSV file")
    parser.add_argument("-o", "--output", default="results/diagnose_aoa.png",
                        help="Output PNG path")
    args = parser.parse_args()

    # -----------------------------------------------------------------------
    # Load config
    # -----------------------------------------------------------------------
    config = load_config(args.config)
    robot_type = cfg_val(config, "robot", "nexus")
    odom_path = cfg_val(config, "input_displacement_csv_fn_rx")
    channel = cfg_val(config, "channel", CHANNEL_DEFAULT)
    nphi = cfg_val(config, "nphi", 360)
    ntheta = cfg_val(config, "ntheta", 1)

    center_freq_hz = (FREQ_BAND_MHZ + channel * 5) * 1e6
    wavelength = C_SPEED / center_freq_hz

    # TX positions
    tx_positions = {}
    tx_pos_cfg = cfg_val(config, "true_tx_positions", {})
    for tx_id, info in tx_pos_cfg.items():
        pos = info.get("position", {})
        tx_positions[tx_id] = (pos.get("x", 0), pos.get("y", 0), pos.get("z", 0))

    # -----------------------------------------------------------------------
    # Load odometry
    # -----------------------------------------------------------------------
    if not odom_path or not Path(odom_path).exists():
        sys.exit(f"Odometry file not found: {odom_path}")

    is_avular = robot_type == "avular"
    if is_avular:
        t, x, y, z, qx, qy, qz, qw = load_avular_odometry(odom_path)
    else:
        t, x, y, z, qx, qy, qz, qw = load_nexus_odometry(odom_path)

    has_quat = qx is not None

    # Relative positions (origin = first pose)
    x_rel = x - x[0]
    y_rel = y - y[0]
    z_rel = z - z[0]

    # Motion window
    motion_start = find_motion_start(x_rel, y_rel, z_rel)

    # Aperture: max displacement from start
    dist_from_start = np.sqrt(x_rel**2 + y_rel**2 + z_rel**2)
    aperture = float(np.max(dist_from_start))
    angular_resolution_deg = np.degrees(wavelength / (2 * aperture)) if aperture > 0 else float("inf")

    # Trajectory length (cumulative path)
    dx = np.diff(x)
    dy = np.diff(y)
    traj_length = float(np.sum(np.sqrt(dx**2 + dy**2)))

    duration = t[-1] - t[0]
    n_poses = len(t)
    pose_rate = n_poses / duration if duration > 0 else 0

    # Initial heading from quaternion
    initial_heading_deg = None
    if has_quat:
        # Use first pose with significant motion
        idx = min(motion_start, len(qx) - 1)
        initial_heading_deg = np.degrees(quaternion_to_yaw(qx[idx], qy[idx], qz[idx], qw[idx]))

    # -----------------------------------------------------------------------
    # GT azimuth computation (replicating C++ getTrueAoa)
    # -----------------------------------------------------------------------
    gt_info = {}
    first_pose = [0, 0, x[0], y[0], z[0]]  # [ts, id, x, y, z] matching C++ indices
    last_pose = [0, 0, x[-1], y[-1], z[-1]]

    for tx_id, (tx_x, tx_y, tx_z) in tx_positions.items():
        if tx_x == 0 and tx_y == 0 and tx_z == 0:
            continue  # skip dummy tx0

        phi_first = math.atan2(tx_y - first_pose[3], tx_x - first_pose[2])
        phi_last = math.atan2(tx_y - last_pose[3], tx_x - last_pose[2])
        phi_mean = mean_angle(phi_first, phi_last)

        mid_idx = len(x) // 2
        phi_mid = math.atan2(tx_y - y[mid_idx], tx_x - x[mid_idx])

        gt_info[tx_id] = {
            "phi_first_deg": np.degrees(phi_first),
            "phi_last_deg": np.degrees(phi_last),
            "phi_mean_deg": np.degrees(phi_mean),
            "phi_mid_deg": np.degrees(phi_mid),
            "tx_pos": (tx_x, tx_y, tx_z),
        }

    # -----------------------------------------------------------------------
    # Load profile (optional)
    # -----------------------------------------------------------------------
    profile_phi = profile_spectrum = peak_deg = peak_error = None
    if args.profile and Path(args.profile).exists():
        profile_phi, profile_spectrum = load_profile(args.profile, nphi)
        peak_idx = np.argmax(profile_spectrum)
        peak_deg = float(profile_phi[peak_idx])

    # -----------------------------------------------------------------------
    # Figure: 2 panels
    # -----------------------------------------------------------------------
    fig, (ax_map, ax_text) = plt.subplots(1, 2, figsize=(16, 8),
                                           gridspec_kw={"width_ratios": [1.2, 1]})

    run_label = Path(odom_path).stem if odom_path else "unknown"
    fig.suptitle(f"AoA Geometry Diagnostic — {run_label}", fontsize=14, fontweight="bold")

    # --- Left panel: trajectory map ---
    # Color trajectory by time
    t_norm = (t - t[0]) / (t[-1] - t[0]) if duration > 0 else np.zeros_like(t)
    scatter = ax_map.scatter(x, y, c=t_norm, cmap="viridis", s=2, zorder=2)
    cbar = plt.colorbar(scatter, ax=ax_map, fraction=0.046, pad=0.04)
    cbar.set_label("Relative time")

    # Start and end markers
    ax_map.plot(x[0], y[0], "o", color="lime", markersize=10, zorder=5, label="Start")
    ax_map.plot(x[-1], y[-1], "s", color="red", markersize=10, zorder=5, label="End")

    # TX positions and bearing lines
    for tx_id, info in gt_info.items():
        tx_x, tx_y, tx_z = info["tx_pos"]
        ax_map.plot(tx_x, tx_y, "*", color="gold", markersize=20, markeredgecolor="black",
                    markeredgewidth=1, zorder=6, label=f"{tx_id} ({tx_x:.1f}, {tx_y:.1f})")

        # GT bearing from first pose
        phi_first_rad = np.radians(info["phi_first_deg"])
        line_len = np.sqrt((tx_x - x[0])**2 + (tx_y - y[0])**2) * 1.1
        ax_map.annotate("", xy=(x[0] + line_len * np.cos(phi_first_rad),
                                y[0] + line_len * np.sin(phi_first_rad)),
                        xytext=(x[0], y[0]),
                        arrowprops=dict(arrowstyle="-|>", color="green", lw=2))
        ax_map.plot([x[0], tx_x], [y[0], tx_y], "-", color="green", lw=1.5,
                    alpha=0.5, zorder=3, label=f"GT bearing ({info['phi_first_deg']:.1f}°)")

        # GT bearing from midpoint
        mid_idx = len(x) // 2
        ax_map.plot([x[mid_idx], tx_x], [y[mid_idx], tx_y], "--", color="green",
                    lw=1.5, alpha=0.5, zorder=3, label=f"GT mid ({info['phi_mid_deg']:.1f}°)")

        # Profile peak bearing (if available)
        if peak_deg is not None:
            peak_rad = np.radians(peak_deg)
            peak_len = line_len * 0.8
            ax_map.annotate("", xy=(x[0] + peak_len * np.cos(peak_rad),
                                    y[0] + peak_len * np.sin(peak_rad)),
                            xytext=(x[0], y[0]),
                            arrowprops=dict(arrowstyle="-|>", color="red", lw=2.5,
                                            linestyle="--"))

            peak_error = (peak_deg - info["phi_mean_deg"] + 180) % 360 - 180
            ax_map.plot([], [], "--", color="red", lw=2.5,
                        label=f"Peak bearing ({peak_deg:.1f}°, err={peak_error:.1f}°)")

    # Initial heading arrow from quaternion
    if initial_heading_deg is not None:
        heading_rad = np.radians(initial_heading_deg)
        arrow_len = aperture * 0.3 if aperture > 0.1 else 0.1
        ax_map.annotate("", xy=(x[motion_start] + arrow_len * np.cos(heading_rad),
                                y[motion_start] + arrow_len * np.sin(heading_rad)),
                        xytext=(x[motion_start], y[motion_start]),
                        arrowprops=dict(arrowstyle="-|>", color="purple", lw=2))
        ax_map.plot([], [], "-", color="purple", lw=2,
                    label=f"Heading ({initial_heading_deg:.1f}°)")

    ax_map.set_xlabel("X (m)")
    ax_map.set_ylabel("Y (m)")
    ax_map.set_title("Trajectory + bearing geometry")
    ax_map.set_aspect("equal")
    ax_map.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax_map.grid(True, alpha=0.3)

    # --- Right panel: diagnostic summary text ---
    ax_text.axis("off")
    lines = []
    lines.append("TRAJECTORY")
    lines.append(f"  Odometry file:   {Path(odom_path).name}")
    lines.append(f"  Robot type:      {robot_type}")
    lines.append(f"  Poses:           {n_poses}")
    lines.append(f"  Duration:        {duration:.2f} s")
    lines.append(f"  Pose rate:       {pose_rate:.1f} Hz")
    lines.append(f"  Path length:     {traj_length:.3f} m")
    lines.append(f"  Aperture (max):  {aperture:.3f} m")
    lines.append(f"  Motion start:    index {motion_start} (threshold {MOTION_THRESHOLD} m)")
    lines.append("")
    lines.append("RF PARAMETERS")
    lines.append(f"  Channel:         {channel}")
    lines.append(f"  Center freq:     {center_freq_hz/1e6:.0f} MHz")
    lines.append(f"  Wavelength:      {wavelength*100:.2f} cm")
    lines.append(f"  Angular res:     {angular_resolution_deg:.1f}° (lambda / 2*aperture)")
    lines.append("")
    lines.append("GROUND TRUTH AZIMUTH")
    for tx_id, info in gt_info.items():
        lines.append(f"  {tx_id}:")
        lines.append(f"    From first pose:  {info['phi_first_deg']:.2f}°")
        lines.append(f"    From midpoint:    {info['phi_mid_deg']:.2f}°")
        lines.append(f"    From last pose:   {info['phi_last_deg']:.2f}°")
        lines.append(f"    Mean (C++ way):   {info['phi_mean_deg']:.2f}°")

    if peak_deg is not None:
        lines.append("")
        lines.append("PROFILE PEAK")
        lines.append(f"  Peak azimuth:    {peak_deg:.2f}°")
        if peak_error is not None:
            lines.append(f"  Error (vs mean): {peak_error:.2f}°")
        lines.append(f"  Profile file:    {Path(args.profile).name}")

    if initial_heading_deg is not None:
        lines.append("")
        lines.append("ORIENTATION (from quaternion)")
        lines.append(f"  Initial heading: {initial_heading_deg:.2f}°")

    lines.append("")
    lines.append("KEY INSIGHT")
    lines.append("  gt and odom produce identical AoA profiles when")
    lines.append("  antenna offset is zero (computeYawList recalculates")
    lines.append("  yaw from positions, ignoring stored yaw column).")

    text = "\n".join(lines)
    ax_text.text(0.02, 0.98, text, transform=ax_text.transAxes,
                 fontsize=9, verticalalignment="top", fontfamily="monospace",
                 bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow",
                           edgecolor="gray", alpha=0.9))
    ax_text.set_title("Diagnostic summary")

    plt.tight_layout()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"Diagnostic figure saved to {args.output}")
    plt.close(fig)


if __name__ == "__main__":
    main()
