#!/usr/bin/env python3
"""
V3: Focus on the CRITICAL finding -- the geometric phase coefficient is 0.3 instead of 1.0.
This means the measured phase changes are ~3x LESS than expected from the 4pi/lambda model.
This could mean the EFFECTIVE phase model is NOT 4pi/lambda for the fwd-rev product.
"""

import json
import base64
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import interp1d
import csv

ROOT = Path("/home/ward/WSR_Project/Ward_Hopmans_RUG_MECH_RP_AY_25_26")
OUT = ROOT / "results" / "deep_investigation"

def load_csi_json(path):
    with open(path) as f:
        d = json.load(f)
    return d['meta'], d['channel_packets']

def decode_csi(b64_str, nfft=64, swap=False):
    raw = base64.b64decode(b64_str)
    iq = np.frombuffer(raw, dtype='<i2')
    if len(iq) != 2 * nfft: return None
    if swap:
        re, im = iq[1::2].astype(float), iq[0::2].astype(float)
    else:
        re, im = iq[0::2].astype(float), iq[1::2].astype(float)
    return re + 1j * im

def get_subcarrier_map(nfft=64):
    sc = [-28,-26,-24,-22,-20,-18,-16,-14,-12,-10,-8,-6,-4,-2,-1,
           1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 28]
    return [nfft//2 + c for c in sc]

def load_odometry(path):
    data = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = float(row['sec']) + float(row['nanosec']) * 1e-9
            data.append((t, float(row['pos_x']), float(row['pos_y'])))
    return np.array(data)

def load_run(date, run_id):
    base = ROOT / f"data/nexmon/{date}/run_{run_id}"
    csi_path = base / f"{date}_csi_run_{run_id}.json"
    odom_path = base / f"{date}_odometry_run_{run_id}.csv"

    meta, pkts = load_csi_json(csi_path)
    nfft = meta.get('nfft', 64)
    sc_map = get_subcarrier_map(nfft)
    layout = meta.get('csi_encoding', {}).get('layout', 'interleaved_iq')
    swap = (layout == 'interleaved_iq')

    seqs = sorted(pkts.keys(), key=int)
    n = len(seqs)
    csi_s = np.zeros((n, 64), dtype=complex)
    csi_p = np.zeros((n, 64), dtype=complex)
    ts = np.zeros(n)

    for i, s in enumerate(seqs):
        p = pkts[s]
        ts[i] = p['timestamp']
        c = decode_csi(p['csi_self_iq_b64'], nfft, swap)
        if c is not None: csi_s[i] = c
        c = decode_csi(p['csi_peer_iq_b64'], nfft, swap)
        if c is not None: csi_p[i] = c

    fwd_rev = csi_s[:, sc_map] * csi_p[:, sc_map]

    odom = load_odometry(odom_path)
    rx = interp1d(odom[:, 0], odom[:, 1], fill_value='extrapolate')(ts)
    ry = interp1d(odom[:, 0], odom[:, 2], fill_value='extrapolate')(ts)
    dx = rx - rx[0]
    dy = ry - ry[0]

    return fwd_rev, dx, dy, ts - ts[0]

wavelength = 0.05186
gt_angle_rad = np.arctan2(6.4, 8.4)
gt_angle_deg = np.degrees(gt_angle_rad)
k_gt = np.array([np.cos(gt_angle_rad), np.sin(gt_angle_rad)])

print("=" * 70)
print("V3: Phase coefficient analysis")
print("=" * 70)

# Load 20260316 run_1
fv, dx, dy, t = load_run("20260316", 1)

# Expected geometric phase at GT direction
geo_phase = 4 * np.pi / wavelength * (dx * k_gt[0] + dy * k_gt[1])

print(f"\nGT angle: {gt_angle_deg:.1f} deg")
print(f"Wavelength: {wavelength*100:.2f} cm")
print(f"Max displacement: {np.max(np.sqrt(dx**2 + dy**2)):.4f} m")
print(f"Max geo phase (4pi model): {np.max(np.abs(geo_phase)):.1f} rad")

# For EACH subcarrier, fit: observed_phase = alpha * geo_phase + beta * t + constant
# alpha should be 1.0 for correct 4pi model; beta captures CFO
print(f"\n--- Per-subcarrier phase model fit ---")
print(f"  Model: phase(t) = alpha * (4pi/lambda * d.k_gt) + beta * t + c")
print(f"  alpha=1 means 4pi model correct; alpha=0.5 means 2pi; alpha=0 means no geometric signal")

for sc in range(30):
    h = fv[:, sc]
    mask = np.abs(h) > 0
    if np.sum(mask) < 100: continue

    cum = np.unwrap(np.angle(h[mask]))
    geo_m = geo_phase[mask]
    tm = t[mask]

    # Fit: phase = alpha * geo + beta * t + c
    A = np.column_stack([geo_m, tm, np.ones(len(tm))])
    result = np.linalg.lstsq(A, cum, rcond=None)
    alpha, beta, c = result[0]
    fitted = A @ result[0]
    residual = cum - fitted
    R2 = 1 - np.var(residual) / np.var(cum)

    marker = ""
    if abs(alpha - 1.0) < 0.15: marker = " <-- CORRECT (4pi)"
    elif abs(alpha - 0.5) < 0.15: marker = " <-- 2pi model?"
    elif abs(alpha) < 0.15: marker = " <-- NO geometric signal"

    print(f"  SC {sc:2d}: alpha={alpha:+.4f}, beta(CFO)={beta:+.2f} rad/s, R2={R2:.4f}, "
          f"residual_std={np.std(residual):.2f} rad{marker}")

# Now check: is alpha consistent across runs?
print(f"\n--- Alpha consistency across 20260316 runs ---")
print(f"  (SC 14 and SC 15 only)")

for run_id in range(1, 11):
    try:
        fv_r, dx_r, dy_r, t_r = load_run("20260316", run_id)
    except:
        continue

    geo_r = 4 * np.pi / wavelength * (dx_r * k_gt[0] + dy_r * k_gt[1])

    for sc in [14, 15]:
        h = fv_r[:, sc]
        mask = np.abs(h) > 0
        if np.sum(mask) < 100: continue

        cum = np.unwrap(np.angle(h[mask]))
        geo_m = geo_r[mask]
        tm = t_r[mask]

        A = np.column_stack([geo_m, tm, np.ones(len(tm))])
        result = np.linalg.lstsq(A, cum, rcond=None)
        alpha = result[0][0]
        beta = result[0][1]

        residual = cum - A @ result[0]
        R2 = 1 - np.var(residual) / np.var(cum)

        print(f"  Run {run_id:2d} SC {sc}: alpha={alpha:+.4f}, CFO={beta:+.2f}, R2={R2:.4f}")

# Also check 20260310
print(f"\n--- Alpha for 20260310 runs ---")
for run_id in [1, 5, 8, 10]:
    try:
        fv_r, dx_r, dy_r, t_r = load_run("20260310", run_id)
    except:
        continue

    geo_r = 4 * np.pi / wavelength * (dx_r * k_gt[0] + dy_r * k_gt[1])

    for sc in [14, 15]:
        h = fv_r[:, sc]
        mask = np.abs(h) > 0
        if np.sum(mask) < 100: continue

        cum = np.unwrap(np.angle(h[mask]))
        geo_m = geo_r[mask]
        tm = t_r[mask]

        A = np.column_stack([geo_m, tm, np.ones(len(tm))])
        result = np.linalg.lstsq(A, cum, rcond=None)
        alpha = result[0][0]
        beta = result[0][1]

        residual = cum - A @ result[0]
        R2 = 1 - np.var(residual) / np.var(cum)

        print(f"  Run {run_id:2d} SC {sc}: alpha={alpha:+.4f}, CFO={beta:+.2f}, R2={R2:.4f}")

# KEY QUESTION: If we use the FITTED alpha to compute the beamformer,
# does the peak move to GT?
print(f"\n--- Beamformer with FITTED phase model ---")
fv, dx, dy, t = load_run("20260316", 1)

n_phi = 360
phi_grid = np.radians(np.arange(n_phi))

for model_name, phase_mult in [("4pi (standard)", 4*np.pi/wavelength),
                                 ("2pi", 2*np.pi/wavelength),
                                 ("fitted alpha*4pi", None)]:
    profile = np.zeros(n_phi)

    for sc in range(30):
        h = fv[:, sc]
        mask = np.abs(h) > 0
        if np.sum(mask) < 100: continue

        # Remove CFO
        cum = np.unwrap(np.angle(h[mask]))
        tm = t[mask]
        dxm, dym = dx[mask], dy[mask]

        if phase_mult is None:
            # Fit alpha for this SC using GT direction
            geo_gt = 4*np.pi/wavelength * (dxm * k_gt[0] + dym * k_gt[1])
            A = np.column_stack([geo_gt, tm, np.ones(len(tm))])
            res = np.linalg.lstsq(A, cum, rcond=None)
            alpha_fit = res[0][0]
            effective_mult = alpha_fit * 4 * np.pi / wavelength
        else:
            effective_mult = phase_mult

        # CFO removal
        cfo_fit = np.polyfit(tm, cum, 1)
        h_det = h[mask] * np.exp(-1j * np.polyval(cfo_fit, tm))
        mag_h = np.abs(h_det)
        h_norm = np.where(mag_h > 0, h_det / mag_h, 0)

        for i, phi in enumerate(phi_grid):
            proj = dxm * np.cos(phi) + dym * np.sin(phi)
            # Use exp(-j * mult * proj) to match the C++ convention
            steering = np.exp(-1j * effective_mult * proj)
            profile[i] += np.abs(np.sum(steering * h_norm))**2

    pk = np.argmax(profile)
    err = min(abs(pk - gt_angle_deg), 360 - abs(pk - gt_angle_deg))
    gt_idx = int(round(gt_angle_deg))
    sir = profile[gt_idx] / profile[pk] if profile[pk] > 0 else 0
    print(f"  {model_name:25s}: peak={pk:3d} deg (error {err:.0f} deg), SIR={sir:.4f}")

# CRITICAL: What if the problem is that phase noise is SO high on data carriers
# that their Bartlett output is pure noise, and the null carriers (with lower noise)
# dominate but have a DIFFERENT phase model?
print(f"\n--- Phase noise regime analysis ---")
print(f"  For coherent integration to work: signal phase change between packets")
print(f"  must be DETECTABLE above inter-packet noise.")

for sc in [0, 5, 10, 14, 15, 20, 25, 29]:
    h = fv[:, sc]
    mask = np.abs(h) > 0
    cum = np.unwrap(np.angle(h[mask]))

    # Inter-packet phase change
    dphi = np.diff(cum)

    # Expected geometric phase change per packet (at ~539 Hz, v=0.054 m/s)
    dt_pkt = np.mean(np.diff(t[mask]))
    v = 0.054  # m/s
    geo_change_per_pkt = 4 * np.pi / wavelength * v * dt_pkt  # radians

    # Noise per packet
    # Remove smooth trend to get noise
    from scipy.signal import savgol_filter
    if len(cum) > 51:
        smooth = savgol_filter(cum, 51, 3)
        noise = cum - smooth
        noise_std = np.std(noise)
    else:
        noise_std = np.std(dphi) / np.sqrt(2)

    per_pkt_snr = geo_change_per_pkt / noise_std if noise_std > 0 else 0

    print(f"  SC {sc:2d}: geo_change/pkt = {geo_change_per_pkt:.4f} rad, "
          f"noise_std = {noise_std:.4f} rad, "
          f"per-pkt SNR = {per_pkt_snr:.3f}")

# DEFINITIVE TEST: Compute Bartlett with the EXACT C++ convention
# steering = exp(-j * 4pi/lambda * d.k(phi))
# Bartlett = |steering * H|^2 = |sum_t exp(-j * 4pi/lambda * d(t).k(phi)) * H(t)|^2
# NO CFO removal, NO normalization -- replicate C++ exactly
print(f"\n--- Exact C++ replication (no CFO removal, with magnitude) ---")

profile_cpp = np.zeros(n_phi)
for sc in range(30):  # scnum_start=0, scnum_end=29
    h = fv[:, sc]
    for i, phi in enumerate(phi_grid):
        proj = dx * np.cos(phi) + dy * np.sin(phi)
        steering = np.exp(-1j * 4*np.pi/wavelength * proj)
        profile_cpp[i] += np.abs(np.sum(steering * h))**2

# Normalize
profile_cpp /= np.sum(profile_cpp)
pk_cpp = np.argmax(profile_cpp)
err_cpp = min(abs(pk_cpp - gt_angle_deg), 360 - abs(pk_cpp - gt_angle_deg))
print(f"  Python replication peak: {pk_cpp} deg (error {err_cpp:.0f} deg)")

# Compare with actual C++ output
profile_actual = np.loadtxt(ROOT / "data/nexmon/20260316/run_1/debug/tx1_aoa_profile_run_1.csv")
pk_actual = np.argmax(profile_actual)
print(f"  C++ pipeline peak: {pk_actual} deg")

# Correlation between Python and C++ profiles
corr = np.corrcoef(profile_cpp, profile_actual)[0, 1]
print(f"  Python-C++ profile correlation: {corr:.4f}")

# Plot comparison
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
degs = np.arange(360)

axes[0,0].plot(degs, profile_cpp/np.max(profile_cpp), 'b-', label='Python replication')
axes[0,0].plot(degs, profile_actual/np.max(profile_actual), 'r--', label='C++ pipeline')
axes[0,0].axvline(gt_angle_deg, color='g', ls='--', label=f'GT: {gt_angle_deg:.1f}')
axes[0,0].set_title('Python vs C++ profile comparison')
axes[0,0].legend()
axes[0,0].set_xlabel('Azimuth (deg)')

# Per-SC alpha distribution
alphas = []
for sc in range(30):
    h = fv[:, sc]
    mask = np.abs(h) > 0
    if np.sum(mask) < 100: continue
    cum = np.unwrap(np.angle(h[mask]))
    geo_m = 4*np.pi/wavelength * (dx[mask]*k_gt[0] + dy[mask]*k_gt[1])
    A = np.column_stack([geo_m, t[mask], np.ones(np.sum(mask))])
    res = np.linalg.lstsq(A, cum, rcond=None)
    alphas.append(res[0][0])

axes[0,1].bar(range(len(alphas)), alphas)
axes[0,1].axhline(1.0, color='r', ls='--', label='Expected (4pi model)')
axes[0,1].axhline(0.5, color='orange', ls='--', label='2pi model')
axes[0,1].set_xlabel('Subcarrier')
axes[0,1].set_ylabel('Alpha (geometric phase coefficient)')
axes[0,1].set_title('Per-SC geometric phase coefficient')
axes[0,1].legend()

# Phase time series for SC 14
sc = 14
h14 = fv[:, sc]
mask = np.abs(h14) > 0
cum14 = np.unwrap(np.angle(h14[mask]))
geo14 = 4*np.pi/wavelength * (dx[mask]*k_gt[0] + dy[mask]*k_gt[1])
A14 = np.column_stack([geo14, t[mask], np.ones(np.sum(mask))])
res14 = np.linalg.lstsq(A14, cum14, rcond=None)
fitted14 = A14 @ res14[0]

axes[1,0].plot(t[mask], cum14, 'b-', alpha=0.5, label='Observed')
axes[1,0].plot(t[mask], fitted14, 'r-', label=f'Fit: {res14[0][0]:.3f}*geo + {res14[0][1]:.1f}*t')
axes[1,0].set_xlabel('Time (s)')
axes[1,0].set_ylabel('Phase (rad)')
axes[1,0].set_title(f'SC 14: Phase vs fitted model (alpha={res14[0][0]:.3f})')
axes[1,0].legend()

# Scatter: observed phase change vs geometric phase change
# Use short segments to avoid unwrapping issues
n_seg = 100
seg_len = len(t[mask]) // n_seg
obs_changes = []
geo_changes = []
for seg in range(n_seg - 1):
    i0, i1 = seg * seg_len, (seg + 1) * seg_len
    obs_changes.append(cum14[i1] - cum14[i0])
    geo_changes.append(geo14[i1] - geo14[i0])

axes[1,1].scatter(geo_changes, obs_changes, s=5, alpha=0.5)
xr = [min(geo_changes), max(geo_changes)]
axes[1,1].plot(xr, xr, 'r-', label='alpha=1 (4pi)')
axes[1,1].plot(xr, [0.5*x for x in xr], 'orange', ls='--', label='alpha=0.5 (2pi)')
axes[1,1].plot(xr, [res14[0][0]*x for x in xr], 'g-', label=f'alpha={res14[0][0]:.3f} (fitted)')
axes[1,1].set_xlabel('Geometric phase change (rad)')
axes[1,1].set_ylabel('Observed phase change (rad)')
axes[1,1].set_title('Phase change: observed vs expected')
axes[1,1].legend()

plt.tight_layout()
plt.savefig(OUT / 'v3_phase_coefficient.png', dpi=150)
plt.close()
print(f"\nSaved: {OUT / 'v3_phase_coefficient.png'}")

print("\nDone.")
