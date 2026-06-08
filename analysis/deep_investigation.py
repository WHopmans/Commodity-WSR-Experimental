#!/usr/bin/env python3
"""
Deep investigation into WHY the Bartlett beamformer fails on CYW43455 Nexmon data.
Six hypotheses tested with quantitative evidence.
"""

import json
import base64
import struct
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import csv

ROOT = Path("/home/ward/WSR_Project/Ward_Hopmans_RUG_MECH_RP_AY_25_26")
OUT = ROOT / "results" / "deep_investigation"
OUT.mkdir(parents=True, exist_ok=True)

# --- Data Loading Helpers ---

def load_csi_json(path):
    """Load CSI JSON, return (meta, packets_dict_sorted_by_seq)."""
    with open(path) as f:
        d = json.load(f)
    meta = d['meta']
    pkts = d['channel_packets']
    # Sort by sequence number
    sorted_seqs = sorted(pkts.keys(), key=lambda x: int(x))
    return meta, {s: pkts[s] for s in sorted_seqs}

def decode_csi(b64_str, nfft=64, swap=False):
    """Decode base64 CSI to complex array of length nfft."""
    raw = base64.b64decode(b64_str)
    iq = np.frombuffer(raw, dtype='<i2')  # little-endian int16
    if len(iq) != 2 * nfft:
        return None
    if swap:
        re = iq[1::2].astype(float)
        im = iq[0::2].astype(float)
    else:
        re = iq[0::2].astype(float)
        im = iq[1::2].astype(float)
    return re + 1j * im

def get_subcarrier_map(nfft=64):
    """Replicate the nexmon30 map from generateSubcarrierMap.cc."""
    # Must match C++: center_index + logical_carrier
    intel_sc = [-28,-26,-24,-22,-20,-18,-16,-14,-12,-10,-8,-6,-4,-2,-1,
                 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 28]
    center = nfft // 2  # = 32 for nfft=64
    return [center + c for c in intel_sc]

def load_odometry(path):
    """Load odometry CSV, return (times, x, y, z, quat_x, quat_y, quat_z, quat_w)."""
    data = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = float(row['sec']) + float(row['nanosec']) * 1e-9
            x = float(row['pos_x'])
            y = float(row['pos_y'])
            z = float(row['pos_z'])
            qx = float(row['quat_x'])
            qy = float(row['quat_y'])
            qz = float(row['quat_z'])
            qw = float(row['quat_w'])
            data.append((t, x, y, z, qx, qy, qz, qw))
    data = np.array(data)
    return data[:, 0], data[:, 1], data[:, 2], data[:, 3], data[:, 4], data[:, 5], data[:, 6], data[:, 7]


# Load 20260316 run_1 data
print("=" * 70)
print("Loading 20260316 run_1 data...")
csi_path = ROOT / "data/nexmon/20260316/run_1/20260316_csi_run_1.json"
odom_path = ROOT / "data/nexmon/20260316/run_1/20260316_odometry_run_1.csv"
profile_path_316 = ROOT / "data/nexmon/20260316/run_1/debug/tx1_aoa_profile_run_1.csv"

meta, pkts = load_csi_json(csi_path)
layout = meta.get('csi_encoding', {}).get('layout', 'interleaved_iq')
swap = (layout == 'interleaved_iq')
nfft = meta.get('nfft', 64)
sc_map = get_subcarrier_map(nfft)

print(f"  Packets: {len(pkts)}, layout: {layout}, swap: {swap}")

# Extract all CSI for self and peer
seqs = list(pkts.keys())
n_pkts = len(seqs)
csi_self_all = np.zeros((n_pkts, nfft), dtype=complex)
csi_peer_all = np.zeros((n_pkts, nfft), dtype=complex)
timestamps = np.zeros(n_pkts)

for i, s in enumerate(seqs):
    p = pkts[s]
    timestamps[i] = p['timestamp']
    c_self = decode_csi(p['csi_self_iq_b64'], nfft, swap)
    c_peer = decode_csi(p['csi_peer_iq_b64'], nfft, swap)
    if c_self is not None:
        csi_self_all[i] = c_self
    if c_peer is not None:
        csi_peer_all[i] = c_peer

# Extract mapped subcarriers
csi_self = csi_self_all[:, sc_map]  # (n_pkts, 30)
csi_peer = csi_peer_all[:, sc_map]  # (n_pkts, 30)

# Forward-reverse product
fwd_rev = csi_self * csi_peer  # element-wise product per subcarrier

print(f"  CSI shape: {csi_self.shape}")
print(f"  Time span: {timestamps[-1] - timestamps[0]:.2f} s")


# HYPOTHESIS 1: Phase noise is NOT IID
print("\n" + "=" * 70)
print("HYPOTHESIS 1: Phase noise is NOT IID")
print("=" * 70)

# Compute inter-packet phase differences for the forward-reverse product
phases_fwdrev = np.angle(fwd_rev)  # (n_pkts, 30)
phase_diffs = np.diff(phases_fwdrev, axis=0)  # inter-packet phase change
# Wrap to [-pi, pi]
phase_diffs = (phase_diffs + np.pi) % (2 * np.pi) - np.pi

# Pick a representative subcarrier (SC 10, a data carrier far from null)
sc_idx = 10
pd = phase_diffs[:, sc_idx]

# 1a. Autocorrelation
max_lag = 200
autocorr = np.correlate(pd - np.mean(pd), pd - np.mean(pd), mode='full')
autocorr = autocorr[len(autocorr)//2:]  # positive lags only
autocorr /= autocorr[0]  # normalize

print(f"\n  SC {sc_idx} inter-packet phase diff stats:")
print(f"    Mean: {np.mean(pd):.4f} rad")
print(f"    Std:  {np.std(pd):.4f} rad")

# Significance threshold for IID: 2/sqrt(N)
sig = 2.0 / np.sqrt(len(pd))
print(f"    IID significance threshold (2/sqrt(N)): {sig:.6f}")
print(f"    Autocorrelation at lag 1: {autocorr[1]:.6f}")
print(f"    Autocorrelation at lag 2: {autocorr[2]:.6f}")
print(f"    Autocorrelation at lag 5: {autocorr[5]:.6f}")
print(f"    Autocorrelation at lag 10: {autocorr[10]:.6f}")
print(f"    Autocorrelation at lag 50: {autocorr[50]:.6f}")

# Count significant lags
n_sig = np.sum(np.abs(autocorr[1:max_lag]) > sig)
print(f"    Significant lags (out of {max_lag}): {n_sig}")

# 1b. Distribution test: is it Gaussian or uniform?
from scipy import stats as scipy_stats

# Kolmogorov-Smirnov test against uniform[-pi, pi]
ks_uniform, p_uniform = scipy_stats.kstest(pd, 'uniform', args=(-np.pi, 2*np.pi))
# KS test against normal
ks_normal, p_normal = scipy_stats.kstest(pd, 'norm', args=(np.mean(pd), np.std(pd)))

print(f"\n  Distribution tests:")
print(f"    KS vs Uniform[-pi,pi]: stat={ks_uniform:.4f}, p={p_uniform:.6f}")
print(f"    KS vs Gaussian:        stat={ks_normal:.4f}, p={p_normal:.6f}")

# Theoretical std for uniform[-pi,pi] = pi/sqrt(3) = 1.8138
uniform_std = np.pi / np.sqrt(3)
print(f"    Observed std: {np.std(pd):.4f}")
print(f"    Uniform[-pi,pi] std: {uniform_std:.4f}")
print(f"    Ratio: {np.std(pd) / uniform_std:.4f}")

# Do this for ALL subcarriers
print(f"\n  Per-subcarrier phase diff std (vs uniform {uniform_std:.4f}):")
for sc in range(30):
    pd_sc = phase_diffs[:, sc]
    ratio = np.std(pd_sc) / uniform_std
    # Also check autocorrelation at lag 1
    ac = np.correlate(pd_sc - np.mean(pd_sc), pd_sc - np.mean(pd_sc), mode='full')
    ac = ac[len(ac)//2:]
    ac /= ac[0]
    print(f"    SC {sc:2d}: std={np.std(pd_sc):.4f}, ratio={ratio:.4f}, autocorr[1]={ac[1]:.4f}")

# 1c. Check across multiple subcarriers: is noise correlated between subcarriers?
print(f"\n  Cross-subcarrier phase noise correlation:")
# Correlation matrix of phase diffs across subcarriers
corr_matrix = np.corrcoef(phase_diffs.T)
# Average off-diagonal correlation
off_diag = corr_matrix[np.triu_indices(30, k=1)]
print(f"    Mean off-diagonal correlation: {np.mean(off_diag):.4f}")
print(f"    Max off-diagonal correlation: {np.max(off_diag):.4f}")
print(f"    Std of off-diagonal correlation: {np.std(off_diag):.4f}")

# Plot autocorrelation
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

axes[0,0].bar(range(max_lag), autocorr[:max_lag], width=1, alpha=0.7)
axes[0,0].axhline(sig, color='r', ls='--', label=f'+2/sqrt(N) = {sig:.4f}')
axes[0,0].axhline(-sig, color='r', ls='--', label=f'-2/sqrt(N)')
axes[0,0].set_xlabel('Lag')
axes[0,0].set_ylabel('Autocorrelation')
axes[0,0].set_title(f'Phase diff autocorrelation (SC {sc_idx})')
axes[0,0].legend()

# Histogram of phase diffs
axes[0,1].hist(pd, bins=100, density=True, alpha=0.7, label='Observed')
x_range = np.linspace(-np.pi, np.pi, 200)
axes[0,1].axhline(1/(2*np.pi), color='r', ls='--', label='Uniform')
axes[0,1].plot(x_range, scipy_stats.norm.pdf(x_range, np.mean(pd), np.std(pd)),
               'g--', label='Gaussian fit')
axes[0,1].set_xlabel('Phase diff (rad)')
axes[0,1].set_ylabel('Density')
axes[0,1].set_title(f'Phase diff distribution (SC {sc_idx})')
axes[0,1].legend()

# Cross-subcarrier correlation heatmap
im = axes[1,0].imshow(corr_matrix, cmap='RdBu_r', vmin=-0.1, vmax=0.1)
plt.colorbar(im, ax=axes[1,0])
axes[1,0].set_xlabel('Subcarrier')
axes[1,0].set_ylabel('Subcarrier')
axes[1,0].set_title('Cross-subcarrier phase noise correlation')

# Phase diffs time series (first 500 packets)
axes[1,1].plot(pd[:500], '.', markersize=1, alpha=0.5)
axes[1,1].set_xlabel('Packet index')
axes[1,1].set_ylabel('Phase diff (rad)')
axes[1,1].set_title(f'Phase diff time series (SC {sc_idx}, first 500)')

plt.tight_layout()
plt.savefig(OUT / 'h1_phase_noise_iid.png', dpi=150)
plt.close()
print(f"\n  Saved: {OUT / 'h1_phase_noise_iid.png'}")


# HYPOTHESIS 2: CFO drift creates coherent interference at wrong angle
print("\n" + "=" * 70)
print("HYPOTHESIS 2: CFO drift as coherent interference")
print("=" * 70)

# Load odometry
t_odom, ox, oy, oz, oqx, oqy, oqz, oqw = load_odometry(odom_path)

# Compute heading from quaternion (yaw = atan2(2*(qw*qz + qx*qy), 1 - 2*(qy^2 + qz^2)))
yaw = np.arctan2(2*(oqw*oqz + oqx*oqy), 1 - 2*(oqy**2 + oqz**2))

# The forward-reverse product phase includes: geometric_phase + cfo_phase + noise
# geometric_phase = (4*pi/lambda) * displacement_projection
# cfo_phase = delta_f * 2*pi * delta_t (linear in time)

# Compute the CUMULATIVE phase of the fwd-rev product
# Use SC 14 (low noise, null carrier) for clearest signal
sc_low_noise = 14
cum_phase = np.unwrap(np.angle(fwd_rev[:, sc_low_noise]))

# Also compute geometric contribution
# Need to interpolate odometry to CSI timestamps
from scipy.interpolate import interp1d
odom_interp_x = interp1d(t_odom, ox, kind='linear', fill_value='extrapolate')
odom_interp_y = interp1d(t_odom, oy, kind='linear', fill_value='extrapolate')

rx = odom_interp_x(timestamps)
ry = odom_interp_y(timestamps)

# Displacement from first position
dx = rx - rx[0]
dy = ry - ry[0]

# GT direction
tx_x, tx_y = 8.4, 6.4
gt_angle_rad = np.arctan2(tx_y, tx_x)
gt_angle_deg = np.degrees(gt_angle_rad)

# Geometric phase contribution (far-field, single device would be 2pi/lambda)
# For forward-reverse product: phase = 4*pi/lambda * d . k_hat
# where k_hat is unit vector toward TX, d is displacement
wavelength = 0.05186  # 5GHz ch157 = 5.785 GHz -> lambda = c/f
freq = 3e8 / wavelength
k_hat = np.array([np.cos(gt_angle_rad), np.sin(gt_angle_rad)])

# Projection of displacement onto TX direction
displacement_proj = dx * k_hat[0] + dy * k_hat[1]
geo_phase = 4 * np.pi / wavelength * displacement_proj

print(f"\n  GT angle: {gt_angle_deg:.1f} deg")
print(f"  Wavelength: {wavelength*100:.2f} cm")
print(f"  Total displacement: dx={dx[-1]:.4f}, dy={dy[-1]:.4f} m")
print(f"  Max displacement projection: {np.max(np.abs(displacement_proj)):.4f} m")

# Linear fit to cumulative phase (= CFO)
time_rel = timestamps - timestamps[0]
# Fit a line to the cumulative phase
coeffs = np.polyfit(time_rel, cum_phase, 1)
cfo_slope = coeffs[0]  # rad/s
print(f"\n  Cumulative phase linear fit (SC {sc_low_noise}):")
print(f"    CFO slope: {cfo_slope:.4f} rad/s")
print(f"    Total phase from CFO over {time_rel[-1]:.1f}s: {cfo_slope * time_rel[-1]:.1f} rad")
print(f"    Total geometric phase range: {np.max(geo_phase) - np.min(geo_phase):.1f} rad")

# What azimuth would a pure CFO linear ramp point to?
# The beamformer looks for exp(j * 4pi/lambda * d(t) . k_hat(phi))
# A CFO of omega_cfo adds phase omega_cfo * t
# For a circular trajectory: d(t) = R * [cos(omega_t * t), sin(omega_t * t)]
# projection = R * cos(omega_t * t - phi)
# geometric phase = (4pi/lambda) * R * cos(omega_t * t - phi)
# This is periodic, NOT linear in t. So CFO cannot be confused with geometry
# UNLESS the trajectory is not circular but approximately linear.

# Check: what fraction of total phase variance is from CFO vs geometry?
fitted_cfo_phase = np.polyval(coeffs, time_rel)
residual = cum_phase - fitted_cfo_phase

print(f"\n  Phase variance decomposition (SC {sc_low_noise}):")
print(f"    Total phase variance: {np.var(cum_phase):.2f}")
print(f"    CFO (linear) phase variance: {np.var(fitted_cfo_phase):.2f}")
print(f"    Geometric phase variance (expected): {np.var(geo_phase):.2f}")
print(f"    Residual variance: {np.var(residual):.2f}")

# For ALL subcarriers, check the CFO slope
print(f"\n  Per-subcarrier CFO slopes:")
for sc in range(30):
    cp = np.unwrap(np.angle(fwd_rev[:, sc]))
    c = np.polyfit(time_rel, cp, 1)
    print(f"    SC {sc:2d}: slope={c[0]:+.2f} rad/s, total={c[0]*time_rel[-1]:+.1f} rad")

# Now check: does removing CFO change things?
# Detrend: remove linear phase from each subcarrier
fwd_rev_detrended = np.copy(fwd_rev)
for sc in range(30):
    cp = np.unwrap(np.angle(fwd_rev[:, sc]))
    c = np.polyfit(time_rel, cp, 1)
    linear_phase = np.polyval(c, time_rel)
    fwd_rev_detrended[:, sc] *= np.exp(-1j * linear_phase)

# Plot
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

axes[0,0].plot(time_rel, cum_phase, 'b-', alpha=0.5, label='Observed')
axes[0,0].plot(time_rel, fitted_cfo_phase, 'r--', label=f'CFO fit: {cfo_slope:.2f} rad/s')
axes[0,0].plot(time_rel, geo_phase, 'g-', label='Expected geometric')
axes[0,0].set_xlabel('Time (s)')
axes[0,0].set_ylabel('Phase (rad)')
axes[0,0].set_title(f'Cumulative phase (SC {sc_low_noise})')
axes[0,0].legend()

# Trajectory
axes[0,1].plot(rx, ry, 'b.-', markersize=1)
axes[0,1].plot(rx[0], ry[0], 'go', markersize=10, label='Start')
axes[0,1].plot(rx[-1], ry[-1], 'ro', markersize=10, label='End')
# Arrow toward TX
scale = 0.3
axes[0,1].arrow(np.mean(rx), np.mean(ry), scale*k_hat[0], scale*k_hat[1],
                head_width=0.02, color='orange', label=f'GT: {gt_angle_deg:.1f} deg')
axes[0,1].set_xlabel('x (m)')
axes[0,1].set_ylabel('y (m)')
axes[0,1].set_title('Robot trajectory (odometry)')
axes[0,1].legend()
axes[0,1].set_aspect('equal')

# Residual phase after CFO removal
axes[1,0].plot(time_rel, residual, 'b-', alpha=0.3, label='Residual')
axes[1,0].plot(time_rel, geo_phase, 'g-', label='Expected geometric')
axes[1,0].set_xlabel('Time (s)')
axes[1,0].set_ylabel('Phase (rad)')
axes[1,0].set_title(f'Phase after CFO removal (SC {sc_low_noise})')
axes[1,0].legend()

# CFO slopes across subcarriers
sc_cfo_slopes = []
for sc in range(30):
    cp = np.unwrap(np.angle(fwd_rev[:, sc]))
    c = np.polyfit(time_rel, cp, 1)
    sc_cfo_slopes.append(c[0])
axes[1,1].bar(range(30), sc_cfo_slopes)
axes[1,1].set_xlabel('Subcarrier index')
axes[1,1].set_ylabel('CFO slope (rad/s)')
axes[1,1].set_title('Per-subcarrier CFO slope')

plt.tight_layout()
plt.savefig(OUT / 'h2_cfo_drift.png', dpi=150)
plt.close()
print(f"\n  Saved: {OUT / 'h2_cfo_drift.png'}")


# HYPOTHESIS 3: Forward-reverse product timing mismatch
print("\n" + "=" * 70)
print("HYPOTHESIS 3: Forward-reverse product timing mismatch")
print("=" * 70)

# The two RPi devices exchange packets. Each packet has a single timestamp.
# Both self and peer CSI are in the same packet (same JSON object).
# The counter-matching in getForwardReverseChannel2.cc matches by frameCount,
# which is the sequence number. Since both CSI come from the same JSON packet,
# they are already matched.

# BUT: there's a physical timing offset. Device A sends a packet, device B
# receives it and measures CSI (forward channel). Then device B sends a response,
# device A receives it and measures CSI (reverse channel). The time between
# these two measurements is the round-trip protocol delay.

# In the JSON: each packet object contains BOTH csi_self and csi_peer,
# captured at the SAME time (when this device transmitted and received).
# The capture script receives UDP frames.
# Each UDP frame contains self_csi (what this device measured when receiving)
# and peer_csi (what the peer measured, forwarded).

# Actually, looking at the code: the JSON stores ONE timestamp per packet.
# The question is: when were self_csi and peer_csi measured?
# If they're from the same exchange, the timing offset is the packet exchange time.

# Check: compute the phase difference between consecutive packets
# and see if there's a systematic pattern suggesting timing issues.

# A simpler check: does the fwd-rev product phase show the expected geometric
# modulation? If timing mismatch adds noise, the geometric signal would be smeared.

# Compute the expected phase modulation from geometry
# For a circular trajectory, the phase should be sinusoidal
geo_phase_all = 4 * np.pi / wavelength * displacement_proj

# Correlate observed phase with expected geometric phase
for sc in [5, 10, 14, 15, 20, 25]:
    observed = np.unwrap(np.angle(fwd_rev[:, sc]))
    # Remove linear trend (CFO)
    c = np.polyfit(time_rel, observed, 1)
    obs_detrended = observed - np.polyval(c, time_rel)

    # Correlation
    corr = np.corrcoef(obs_detrended, geo_phase_all)[0, 1]
    print(f"  SC {sc:2d}: correlation(detrended_phase, geometric) = {corr:+.4f}")

# Also check: what's the mutual information between self and peer phases?
# If they're from different times, their phases should differ.
phase_self = np.angle(csi_self)
phase_peer = np.angle(csi_peer)

# Per-packet phase difference between self and peer (same subcarrier)
self_peer_diff = np.angle(csi_self * np.conj(csi_peer))  # = fwd_rev phase

# Check if the fwd-rev product magnitude is stable (it should be if both
# measurements are from the same environment snapshot)
fwd_rev_mag = np.abs(fwd_rev)
print(f"\n  Forward-reverse product magnitude stability:")
for sc in [5, 10, 14, 15, 20, 25]:
    m = fwd_rev_mag[:, sc]
    print(f"    SC {sc:2d}: mean={np.mean(m):.0f}, std={np.std(m):.0f}, CV={np.std(m)/np.mean(m):.3f}")

# Check packet rate regularity (timing jitter)
dt = np.diff(timestamps)
print(f"\n  Inter-packet timing:")
print(f"    Mean: {np.mean(dt)*1000:.3f} ms")
print(f"    Std:  {np.std(dt)*1000:.3f} ms")
print(f"    Min:  {np.min(dt)*1000:.3f} ms")
print(f"    Max:  {np.max(dt)*1000:.3f} ms")
print(f"    Rate: {1/np.mean(dt):.1f} Hz")

# Timing jitter contribution to phase error
# If robot moves at v m/s and timing jitter is dt_std,
# phase error = 4pi/lambda * v * dt_std
v_avg = np.mean(np.sqrt(np.diff(rx)**2 + np.diff(ry)**2) / np.diff(timestamps))
phase_from_jitter = 4 * np.pi / wavelength * v_avg * np.std(dt)
print(f"  Average speed: {v_avg:.4f} m/s")
print(f"  Phase error from timing jitter: {phase_from_jitter:.4f} rad")

print(f"\n  CONCLUSION: Timing jitter contributes {phase_from_jitter:.4f} rad vs "
      f"noise of {np.std(pd):.4f} rad -> {'negligible' if phase_from_jitter < 0.1 else 'significant'}")


# HYPOTHESIS 4: Geometric signal present but buried
print("\n" + "=" * 70)
print("HYPOTHESIS 4: Geometric signal present but buried")
print("=" * 70)

# Load AoA profiles
profile_316 = np.loadtxt(profile_path_316)
profile_310 = np.loadtxt(ROOT / "data/nexmon/20260310/run_8/debug/tx1_aoa_profile_run_8.csv")

# 20260316 run_1: GT = 37.3 deg, peak at 273 deg
gt_316 = 37.3
peak_316 = np.argmax(profile_316)
gt_idx_316 = int(round(gt_316))

# 20260310 run_8: need GT
# From diagnostics, peak at 213 deg
# 20260310 GT: need to check config
config_310_path = ROOT / "generated_configs/configs20260310/config_run_8.json"
if config_310_path.exists():
    with open(config_310_path) as f:
        cfg310 = json.load(f)
    tx_pos = cfg310['true_tx_positions']['value']['tx1']['position']
    gt_310 = np.degrees(np.arctan2(tx_pos['y'], tx_pos['x']))
else:
    # Check available configs
    gt_310 = None
    for d in ROOT.glob("generated_configs/configs20260310*"):
        for f in d.glob("config_run_8.json"):
            with open(f) as ff:
                cfg310 = json.load(ff)
            tx_pos = cfg310['true_tx_positions']['value']['tx1']['position']
            gt_310 = np.degrees(np.arctan2(tx_pos['y'], tx_pos['x']))
            break

peak_310 = np.argmax(profile_310)

print(f"\n  20260316 run_1:")
print(f"    GT azimuth: {gt_316:.1f} deg")
print(f"    Peak azimuth: {peak_316} deg")
print(f"    Error: {abs(peak_316 - gt_316):.1f} deg")
print(f"    Profile at GT: {profile_316[gt_idx_316]:.6f}")
print(f"    Profile at peak: {profile_316[peak_316]:.6f}")
print(f"    Signal-to-interference ratio: {profile_316[gt_idx_316]/profile_316[peak_316]:.4f}")
print(f"    Profile at GT relative to mean: {profile_316[gt_idx_316]/np.mean(profile_316):.4f}")
print(f"    Profile at GT relative to median: {profile_316[gt_idx_316]/np.median(profile_316):.4f}")

# Check neighborhood around GT
window = 20
gt_region = profile_316[max(0, gt_idx_316-window):min(360, gt_idx_316+window+1)]
local_max = np.max(gt_region)
local_max_idx = np.argmax(gt_region) + max(0, gt_idx_316-window)
print(f"    Local max near GT (+/-{window} deg): {local_max:.6f} at {local_max_idx} deg")
print(f"    Local max / global peak: {local_max/profile_316[peak_316]:.4f}")

if gt_310 is not None:
    gt_idx_310 = int(round(gt_310)) % 360
    print(f"\n  20260310 run_8 (best run):")
    print(f"    GT azimuth: {gt_310:.1f} deg")
    print(f"    Peak azimuth: {peak_310} deg")
    print(f"    Error: {min(abs(peak_310 - gt_310), 360-abs(peak_310 - gt_310)):.1f} deg")
    print(f"    Profile at GT: {profile_310[gt_idx_310]:.6f}")
    print(f"    Profile at peak: {profile_310[peak_310]:.6f}")
    print(f"    SIR: {profile_310[gt_idx_310]/profile_310[peak_310]:.4f}")

# Profile statistics
print(f"\n  Profile statistics (20260316):")
print(f"    Max: {np.max(profile_316):.6f}")
print(f"    Mean: {np.mean(profile_316):.6f}")
print(f"    Std: {np.std(profile_316):.6f}")
print(f"    Dynamic range (max/min): {np.max(profile_316)/np.min(profile_316):.1f}")
print(f"    Entropy: {-np.sum(profile_316/np.sum(profile_316) * np.log2(profile_316/np.sum(profile_316)+1e-30)):.2f}")

# Plot both profiles
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

angles = np.arange(360)
axes[0].plot(angles, profile_316, 'b-')
axes[0].axvline(gt_316, color='g', ls='--', label=f'GT: {gt_316:.1f} deg')
axes[0].axvline(peak_316, color='r', ls='--', label=f'Peak: {peak_316} deg')
axes[0].set_xlabel('Azimuth (deg)')
axes[0].set_ylabel('Bartlett power')
axes[0].set_title('20260316 run_1 (65-86 deg error)')
axes[0].legend()

if gt_310 is not None:
    axes[1].plot(angles, profile_310, 'b-')
    axes[1].axvline(gt_310, color='g', ls='--', label=f'GT: {gt_310:.1f} deg')
    axes[1].axvline(peak_310, color='r', ls='--', label=f'Peak: {peak_310} deg')
    axes[1].set_xlabel('Azimuth (deg)')
    axes[1].set_ylabel('Bartlett power')
    axes[1].set_title('20260310 run_8 (best run, 2.8 deg error)')
    axes[1].legend()

plt.tight_layout()
plt.savefig(OUT / 'h4_profiles.png', dpi=150)
plt.close()
print(f"\n  Saved: {OUT / 'h4_profiles.png'}")


# HYPOTHESIS 5: Subcarrier phases cancel (systematic offsets)
print("\n" + "=" * 70)
print("HYPOTHESIS 5: Subcarrier phases cancel (systematic offsets)")
print("=" * 70)

# The Bartlett beamformer sums power across subcarriers:
# P(phi) = sum_sc | sum_t a*(phi, t) * H_sc(t) |^2
#
# If each subcarrier has a different phase offset delta_sc,
# then H_sc(t) = |H| * exp(j*(geo_phase(t) + cfo(t) + delta_sc + noise))
# The steering vector cancels geo_phase(t) at the correct angle,
# leaving: sum_t exp(j*(cfo(t) + delta_sc + noise))
# The delta_sc is constant, so it doesn't affect the sum over t.
# BUT: if we're doing coherent combination across subcarriers before
# taking the magnitude, then delta_sc matters.

# Check what the Bartlett implementation actually does.
# From the code: it sums the Bartlett spectrum across subcarriers (incoherent sum)
# So delta_sc should NOT matter for incoherent sum.

# Check: are the per-subcarrier Bartlett profiles CONSISTENT?
# If they all point in the same direction, incoherent sum should work.
# If they point in different directions, that's a problem.

# Simulate per-subcarrier Bartlett for a few subcarriers
# The steering vector for 2D: a(phi, t) = exp(-j * 4pi/lambda * d(t) . k(phi))
# Bartlett: P_sc(phi) = |sum_t a*(phi,t) * H_sc(t)|^2

n_phi = 360
phi_grid = np.deg2rad(np.arange(n_phi))

# Robot positions at CSI timestamps
rx_csi = odom_interp_x(timestamps)
ry_csi = odom_interp_y(timestamps)

# Displacement from first position
dx_csi = rx_csi - rx_csi[0]
dy_csi = ry_csi - ry_csi[0]

per_sc_profiles = np.zeros((30, n_phi))
per_sc_peaks = np.zeros(30)

print(f"\n  Computing per-subcarrier Bartlett profiles...")
for sc in range(30):
    h = fwd_rev[:, sc]  # Complex channel product for this subcarrier

    for phi_idx in range(n_phi):
        phi = phi_grid[phi_idx]
        k_x = np.cos(phi)
        k_y = np.sin(phi)

        # Steering vector (conjugate)
        proj = dx_csi * k_x + dy_csi * k_y
        steering_conj = np.exp(1j * 4 * np.pi / wavelength * proj)

        # Bartlett: |sum(a* . h)|^2
        val = np.abs(np.sum(steering_conj * h))**2
        per_sc_profiles[sc, phi_idx] = val

    # Normalize each profile
    per_sc_profiles[sc] /= np.max(per_sc_profiles[sc]) + 1e-30
    per_sc_peaks[sc] = np.argmax(per_sc_profiles[sc])

print(f"\n  Per-subcarrier peak azimuths:")
for sc in range(30):
    print(f"    SC {sc:2d}: peak at {per_sc_peaks[sc]:.0f} deg "
          f"(error from GT: {min(abs(per_sc_peaks[sc]-gt_316), 360-abs(per_sc_peaks[sc]-gt_316)):.0f} deg)")

# Statistics
errors = np.array([min(abs(p-gt_316), 360-abs(p-gt_316)) for p in per_sc_peaks])
print(f"\n  Per-SC peak error stats:")
print(f"    Mean error: {np.mean(errors):.1f} deg")
print(f"    Median error: {np.median(errors):.1f} deg")
print(f"    Std error: {np.std(errors):.1f} deg")
print(f"    Min error: {np.min(errors):.1f} deg (SC {np.argmin(errors)})")
print(f"    Max error: {np.max(errors):.1f} deg (SC {np.argmax(errors)})")
n_correct = np.sum(errors < 30)
print(f"    SCs with error < 30 deg: {n_correct}/30")

# Also check: per-subcarrier phase offsets at reference packet
ref_pkt = 0
phase_offsets = np.angle(fwd_rev[ref_pkt, :])
print(f"\n  Per-subcarrier phase at packet 0:")
for sc in range(30):
    print(f"    SC {sc:2d}: phase = {phase_offsets[sc]:+.3f} rad ({np.degrees(phase_offsets[sc]):+.1f} deg)")

# Plot
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Per-SC profiles (heatmap)
im = axes[0,0].imshow(per_sc_profiles, aspect='auto', extent=[0, 360, 29.5, -0.5],
                       cmap='viridis')
axes[0,0].axvline(gt_316, color='r', ls='--', label=f'GT: {gt_316:.1f}')
plt.colorbar(im, ax=axes[0,0])
axes[0,0].set_xlabel('Azimuth (deg)')
axes[0,0].set_ylabel('Subcarrier')
axes[0,0].set_title('Per-subcarrier Bartlett profiles (normalized)')
axes[0,0].legend()

# Per-SC peak histogram
axes[0,1].hist(per_sc_peaks, bins=36, range=(0, 360))
axes[0,1].axvline(gt_316, color='g', ls='--', label=f'GT: {gt_316:.1f}')
axes[0,1].set_xlabel('Peak azimuth (deg)')
axes[0,1].set_ylabel('Count')
axes[0,1].set_title('Per-subcarrier peak distribution')
axes[0,1].legend()

# Sum profile vs individual
sum_profile = np.sum(per_sc_profiles, axis=0)
sum_profile /= np.max(sum_profile)
axes[1,0].plot(np.arange(360), sum_profile, 'b-', label='Sum of 30 SC')
axes[1,0].axvline(gt_316, color='g', ls='--', label=f'GT: {gt_316:.1f}')
axes[1,0].axvline(np.argmax(sum_profile), color='r', ls=':', label=f'Sum peak: {np.argmax(sum_profile)} deg')
axes[1,0].set_xlabel('Azimuth (deg)')
axes[1,0].set_ylabel('Normalized power')
axes[1,0].set_title('Incoherent sum profile')
axes[1,0].legend()

# Phase offsets at reference
axes[1,1].plot(range(30), phase_offsets, 'bo-')
axes[1,1].set_xlabel('Subcarrier index')
axes[1,1].set_ylabel('Phase (rad)')
axes[1,1].set_title('Per-SC phase offset (packet 0)')

plt.tight_layout()
plt.savefig(OUT / 'h5_subcarrier_cancellation.png', dpi=150)
plt.close()
print(f"\n  Saved: {OUT / 'h5_subcarrier_cancellation.png'}")


# HYPOTHESIS 6: Odometry heading drift
print("\n" + "=" * 70)
print("HYPOTHESIS 6: Odometry heading drift")
print("=" * 70)

# Check multiple runs for circle closure
print(f"\n  Checking circle closure for 20260316 runs:")

for run_id in [1, 2, 5, 10, 15, 20]:
    odom_f = ROOT / f"data/nexmon/20260316/run_{run_id}/20260316_odometry_run_{run_id}.csv"
    if not odom_f.exists():
        continue
    t, x, y, z, qx, qy, qz, qw = load_odometry(odom_f)

    # Heading from quaternion
    heading = np.arctan2(2*(qw*qz + qx*qy), 1 - 2*(qy**2 + qz**2))

    # Circle closure
    closure_dist = np.sqrt((x[-1]-x[0])**2 + (y[-1]-y[0])**2)
    heading_drift = np.degrees(heading[-1] - heading[0])
    total_path = np.sum(np.sqrt(np.diff(x)**2 + np.diff(y)**2))

    # Effective radius
    cx, cy = np.mean(x), np.mean(y)
    radii = np.sqrt((x-cx)**2 + (y-cy)**2)

    print(f"  Run {run_id:2d}: path={total_path:.3f}m, closure={closure_dist:.4f}m "
          f"({closure_dist/total_path*100:.1f}%), heading_drift={heading_drift:+.2f} deg, "
          f"radius={np.mean(radii):.3f}+/-{np.std(radii):.3f}m")

# Detailed analysis of run_1
print(f"\n  Detailed run_1 odometry analysis:")
t, x, y, z, qx, qy, qz, qw = load_odometry(odom_path)
heading = np.arctan2(2*(qw*qz + qx*qy), 1 - 2*(qy**2 + qz**2))

# Total heading change (unwrapped)
heading_unwrap = np.unwrap(heading)
total_heading = np.degrees(heading_unwrap[-1] - heading_unwrap[0])
print(f"    Total heading rotation: {total_heading:.1f} deg")
print(f"    Number of full circles: {total_heading/360:.2f}")

# Heading rate
dt_odom = np.diff(t)
heading_rate = np.diff(heading_unwrap) / dt_odom
print(f"    Mean heading rate: {np.mean(heading_rate):.4f} rad/s ({np.degrees(np.mean(heading_rate)):.2f} deg/s)")

# Position drift rate
# For a perfect circle, we can compute accumulated heading error
# by checking if reported heading matches atan2(dy, dx) of motion
dx_odom = np.diff(x)
dy_odom = np.diff(y)
motion_heading = np.arctan2(dy_odom, dx_odom)
speed = np.sqrt(dx_odom**2 + dy_odom**2) / dt_odom

# Only check when robot is actually moving
moving = speed > 0.01
if np.sum(moving) > 100:
    heading_mid = (heading[:-1] + heading[1:]) / 2
    heading_error = motion_heading[moving] - heading_mid[moving]
    heading_error = (heading_error + np.pi) % (2*np.pi) - np.pi
    print(f"    Heading vs motion direction error (when moving):")
    print(f"      Mean: {np.degrees(np.mean(heading_error)):.2f} deg")
    print(f"      Std: {np.degrees(np.std(heading_error)):.2f} deg")

# The beamformer uses positions, not heading. Check position accuracy.
# For a circle, the center should be well-defined
cx, cy = np.mean(x), np.mean(y)
radii = np.sqrt((x-cx)**2 + (y-cy)**2)
angles_from_center = np.arctan2(y-cy, x-cx)

print(f"\n    Circle fit:")
print(f"      Center: ({cx:.4f}, {cy:.4f}) m")
print(f"      Mean radius: {np.mean(radii):.4f} m")
print(f"      Radius std: {np.std(radii):.4f} m (CV={np.std(radii)/np.mean(radii):.3f})")

# Plot odometry analysis
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

axes[0,0].plot(x, y, 'b.-', markersize=1)
circle_fit = plt.Circle((cx, cy), np.mean(radii), fill=False, color='r', ls='--')
axes[0,0].add_patch(circle_fit)
axes[0,0].plot(x[0], y[0], 'go', markersize=10, label='Start')
axes[0,0].plot(x[-1], y[-1], 'ro', markersize=10, label='End')
axes[0,0].set_aspect('equal')
axes[0,0].set_xlabel('x (m)')
axes[0,0].set_ylabel('y (m)')
axes[0,0].set_title('Robot trajectory')
axes[0,0].legend()

axes[0,1].plot(t - t[0], np.degrees(heading_unwrap), 'b-')
axes[0,1].set_xlabel('Time (s)')
axes[0,1].set_ylabel('Heading (deg)')
axes[0,1].set_title(f'Heading over time (total: {total_heading:.0f} deg)')

axes[1,0].plot(t - t[0], radii, 'b-')
axes[1,0].axhline(np.mean(radii), color='r', ls='--', label=f'Mean: {np.mean(radii):.3f}m')
axes[1,0].set_xlabel('Time (s)')
axes[1,0].set_ylabel('Radius from center (m)')
axes[1,0].set_title('Radius stability')
axes[1,0].legend()

# Heading error histogram
if np.sum(moving) > 100:
    axes[1,1].hist(np.degrees(heading_error), bins=50)
    axes[1,1].set_xlabel('Heading - motion direction (deg)')
    axes[1,1].set_ylabel('Count')
    axes[1,1].set_title('Heading consistency')

plt.tight_layout()
plt.savefig(OUT / 'h6_odometry.png', dpi=150)
plt.close()
print(f"\n  Saved: {OUT / 'h6_odometry.png'}")


# BONUS: Effective array gain calculation
print("\n" + "=" * 70)
print("BONUS: Effective array gain analysis")
print("=" * 70)

# The theoretical array gain assumes IID noise: gain = 10*log10(N)
# If noise is uniform on [-pi, pi], the per-packet "SNR" is different
# from Gaussian noise.

# For uniform phase noise: E[exp(j*noise)] = sinc(1) = sin(pi)/pi = 0 (!!!)
# that's for uniform on [0, 2pi].
# For uniform on [-pi, pi]: E[exp(j*U)] = integral from -pi to pi of exp(jx)/(2pi) dx
#                                        = sin(pi)/(pi) = 0
# This means: coherent integration of signals with uniform [-pi,pi] noise
# gives ZERO expected value! The signal is completely destroyed!

print("\n  Key insight: E[exp(j*U)] for U ~ Uniform[-pi, pi]:")
N_sim = 1000000
U = np.random.uniform(-np.pi, np.pi, N_sim)
empirical = np.abs(np.mean(np.exp(1j * U)))
print(f"    Empirical |E[exp(jU)]| = {empirical:.6f}")
print(f"    Theoretical: sin(pi)/pi = 0")
print(f"    --> Coherent integration CANNOT extract signal from uniform noise!")

# But what if the signal has some coherent component?
# If phase = signal + noise, and noise is uniform, then:
# exp(j*(signal + noise)) = exp(j*signal) * exp(j*noise)
# E[exp(j*(signal+noise))] = exp(j*signal) * E[exp(j*noise)] = 0

# The only way coherent integration works is if the noise is NOT fully uniform,
# i.e., there's a residual concentration of probability around the signal phase.

# Check: what is the actual phase distribution of the forward-reverse product
# at the correct steering angle?

# Compute the beamformer input at GT angle
phi_gt = gt_angle_rad
k_x = np.cos(phi_gt)
k_y = np.sin(phi_gt)
proj_gt = dx_csi * k_x + dy_csi * k_y
steering_gt = np.exp(-1j * 4 * np.pi / wavelength * proj_gt)

# Steered phases per subcarrier
steered = fwd_rev * steering_gt[:, np.newaxis]  # (n_pkts, 30)
steered_phases = np.angle(steered)

print(f"\n  Steered phase distribution at GT angle ({gt_angle_deg:.1f} deg):")
for sc in [5, 10, 14, 15, 20, 25]:
    sp = steered_phases[:, sc]
    # Circular mean and concentration
    C = np.mean(np.cos(sp))
    S = np.mean(np.sin(sp))
    R = np.sqrt(C**2 + S**2)  # mean resultant length
    circular_mean = np.arctan2(S, C)
    print(f"    SC {sc:2d}: circular_mean={np.degrees(circular_mean):+.1f} deg, "
          f"R={R:.4f}, std={np.std(sp):.3f} rad")
    # R close to 0 = uniform; R close to 1 = concentrated
    # For perfect signal: R = 1; for uniform noise: R ~ 1/sqrt(N)

# Compare with steered at peak angle
phi_peak = np.deg2rad(peak_316)
k_x_p = np.cos(phi_peak)
k_y_p = np.sin(phi_peak)
proj_peak = dx_csi * k_x_p + dy_csi * k_y_p
steering_peak = np.exp(-1j * 4 * np.pi / wavelength * proj_peak)

steered_peak = fwd_rev * steering_peak[:, np.newaxis]
steered_phases_peak = np.angle(steered_peak)

print(f"\n  Steered phase distribution at PEAK angle ({peak_316} deg):")
for sc in [5, 10, 14, 15, 20, 25]:
    sp = steered_phases_peak[:, sc]
    C = np.mean(np.cos(sp))
    S = np.mean(np.sin(sp))
    R = np.sqrt(C**2 + S**2)
    circular_mean = np.arctan2(S, C)
    print(f"    SC {sc:2d}: circular_mean={np.degrees(circular_mean):+.1f} deg, "
          f"R={R:.4f}, std={np.std(sp):.3f} rad")

# What R would we need for the signal to be detectable?
# Bartlett output = N^2 * R^2 (approximately)
# For uniform noise: R ~ 1/sqrt(N), so output ~ N
# For signal: R = some value, output = N^2 * R^2
# Signal detectable when N^2 * R^2 >> N, i.e. R >> 1/sqrt(N)
expected_R_noise = 1.0 / np.sqrt(n_pkts)
print(f"\n  Expected R for pure noise (1/sqrt(N)): {expected_R_noise:.6f}")
print(f"  N_packets: {n_pkts}")

# Monte Carlo: distribution of Bartlett output for uniform noise
print(f"\n  Monte Carlo: Bartlett output distribution for uniform noise")
n_trials = 1000
bartlett_noise = np.zeros(n_trials)
for trial in range(n_trials):
    noise_phases = np.random.uniform(-np.pi, np.pi, n_pkts)
    bartlett_noise[trial] = np.abs(np.sum(np.exp(1j * noise_phases)))**2

print(f"    Mean Bartlett(noise): {np.mean(bartlett_noise):.1f}")
print(f"    Std Bartlett(noise): {np.std(bartlett_noise):.1f}")
print(f"    Expected (= N): {n_pkts}")

# What is the actual Bartlett output at GT and peak for one subcarrier?
for sc in [10, 14]:
    h = fwd_rev[:, sc]
    # At GT
    proj = dx_csi * np.cos(gt_angle_rad) + dy_csi * np.sin(gt_angle_rad)
    s = np.exp(1j * 4 * np.pi / wavelength * proj)
    bart_gt = np.abs(np.sum(s * h))**2
    # At peak
    proj_p = dx_csi * np.cos(np.deg2rad(peak_316)) + dy_csi * np.sin(np.deg2rad(peak_316))
    s_p = np.exp(1j * 4 * np.pi / wavelength * proj_p)
    bart_peak = np.abs(np.sum(s_p * h))**2

    print(f"\n    SC {sc}: Bartlett(GT)={bart_gt:.0f}, Bartlett(peak)={bart_peak:.0f}, "
          f"noise_floor={np.mean(bartlett_noise):.0f}")
    print(f"      Bartlett(GT)/noise: {bart_gt/np.mean(bartlett_noise):.2f}x")
    print(f"      Bartlett(peak)/noise: {bart_peak/np.mean(bartlett_noise):.2f}x")

print("\n" + "=" * 70)
print("INVESTIGATION COMPLETE")
print("=" * 70)
