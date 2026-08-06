#!/usr/bin/env python3
"""
Follow-up investigation: Why does NO subcarrier's Bartlett profile peak near GT?
If geometric phase is present (r=0.88 correlation on SC14), why does Bartlett fail?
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
    meta = d['meta']
    pkts = d['channel_packets']
    sorted_seqs = sorted(pkts.keys(), key=lambda x: int(x))
    return meta, {s: pkts[s] for s in sorted_seqs}

def decode_csi(b64_str, nfft=64, swap=False):
    raw = base64.b64decode(b64_str)
    iq = np.frombuffer(raw, dtype='<i2')
    if len(iq) != 2 * nfft:
        return None
    if swap:
        re, im = iq[1::2].astype(float), iq[0::2].astype(float)
    else:
        re, im = iq[0::2].astype(float), iq[1::2].astype(float)
    return re + 1j * im

def get_subcarrier_map(nfft=64):
    intel_sc = [-28,-26,-24,-22,-20,-18,-16,-14,-12,-10,-8,-6,-4,-2,-1,
                 1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28]
    return [(c + nfft) % nfft for c in intel_sc]

def load_odometry(path):
    data = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = float(row['sec']) + float(row['nanosec']) * 1e-9
            data.append((t, float(row['pos_x']), float(row['pos_y'])))
    data = np.array(data)
    return data[:, 0], data[:, 1], data[:, 2]

# Load data
meta, pkts = load_csi_json(ROOT / "data/nexmon/20260316/run_1/20260316_csi_run_1.json")
nfft = meta.get('nfft', 64)
sc_map = get_subcarrier_map(nfft)
layout = meta.get('csi_encoding', {}).get('layout', 'interleaved_iq')
swap = (layout == 'interleaved_iq')

seqs = list(pkts.keys())
n_pkts = len(seqs)
csi_self = np.zeros((n_pkts, 64), dtype=complex)
csi_peer = np.zeros((n_pkts, 64), dtype=complex)
timestamps = np.zeros(n_pkts)

for i, s in enumerate(seqs):
    p = pkts[s]
    timestamps[i] = p['timestamp']
    c_self = decode_csi(p['csi_self_iq_b64'], nfft, swap)
    c_peer = decode_csi(p['csi_peer_iq_b64'], nfft, swap)
    if c_self is not None: csi_self[i] = c_self
    if c_peer is not None: csi_peer[i] = c_peer

csi_self_mapped = csi_self[:, sc_map]
csi_peer_mapped = csi_peer[:, sc_map]
fwd_rev = csi_self_mapped * csi_peer_mapped

t_odom, ox, oy = load_odometry(ROOT / "data/nexmon/20260316/run_1/20260316_odometry_run_1.csv")
odom_x = interp1d(t_odom, ox, fill_value='extrapolate')(timestamps)
odom_y = interp1d(t_odom, oy, fill_value='extrapolate')(timestamps)
dx = odom_x - odom_x[0]
dy = odom_y - odom_y[0]

wavelength = 0.05186
gt_angle_deg = 37.3
gt_angle_rad = np.radians(gt_angle_deg)
time_rel = timestamps - timestamps[0]

print("=" * 70)
print("CRITICAL QUESTION: Why does the geometric signal not produce a peak at GT?")
print("=" * 70)

# 1. Check if the geometric phase is actually present in the RAW cumulative phase
print("\n--- Phase decomposition for SC 14 (best SNR) ---")
sc = 14
cum_phase = np.unwrap(np.angle(fwd_rev[:, sc]))

# Expected geometric phase at GT
k_gt = np.array([np.cos(gt_angle_rad), np.sin(gt_angle_rad)])
geo_phase_gt = 4 * np.pi / wavelength * (dx * k_gt[0] + dy * k_gt[1])

# Remove linear CFO
cfo_fit = np.polyfit(time_rel, cum_phase, 1)
phase_no_cfo = cum_phase - np.polyval(cfo_fit, time_rel)

# Correlation between phase_no_cfo and geo_phase_gt
corr_gt = np.corrcoef(phase_no_cfo, geo_phase_gt)[0, 1]
print(f"  Correlation(phase_no_cfo, geo_phase_gt): {corr_gt:.4f}")

# What is the AMPLITUDE of the geometric component vs total?
geo_amplitude = np.std(geo_phase_gt)
total_amplitude = np.std(phase_no_cfo)
print(f"  Geometric phase amplitude (std): {geo_amplitude:.2f} rad")
print(f"  Total phase amplitude (std): {total_amplitude:.2f} rad")
print(f"  Ratio: {geo_amplitude/total_amplitude:.3f}")

# 2. KEY INSIGHT: The Bartlett beamformer uses exp(j * steered_phase).
# If the NOISE is uniform, the coherent sum gives ~0 for ANY angle.
# The Bartlett "peak" is then just a noise peak.
# Let's verify: is the Bartlett output at ALL angles just at noise floor?

# Compute Bartlett at fine grid for SC 14 alone (unnormalized magnitude)
n_phi = 3600  # 0.1 deg resolution
phi_grid = np.linspace(0, 2*np.pi, n_phi, endpoint=False)
bartlett_sc14 = np.zeros(n_phi)

h = fwd_rev[:, sc]
h_norm = h / np.abs(h)  # unit-magnitude (phase only)

for i, phi in enumerate(phi_grid):
    proj = dx * np.cos(phi) + dy * np.sin(phi)
    steering = np.exp(1j * 4 * np.pi / wavelength * proj)
    bartlett_sc14[i] = np.abs(np.sum(steering * h_norm))**2

# Also compute with MAGNITUDE included
bartlett_sc14_mag = np.zeros(n_phi)
for i, phi in enumerate(phi_grid):
    proj = dx * np.cos(phi) + dy * np.sin(phi)
    steering = np.exp(1j * 4 * np.pi / wavelength * proj)
    bartlett_sc14_mag[i] = np.abs(np.sum(steering * h))**2

# Monte Carlo noise floor
n_trials = 100
noise_bartlett = np.zeros(n_trials)
for trial in range(n_trials):
    noise = np.exp(1j * np.random.uniform(-np.pi, np.pi, n_pkts))
    proj = dx * np.cos(gt_angle_rad) + dy * np.sin(gt_angle_rad)
    steering = np.exp(1j * 4 * np.pi / wavelength * proj)
    noise_bartlett[trial] = np.abs(np.sum(steering * noise))**2

noise_mean = np.mean(noise_bartlett)
noise_std = np.std(noise_bartlett)

peak_idx = np.argmax(bartlett_sc14)
gt_idx = int(round(gt_angle_deg * 10))

print(f"\n--- Bartlett output analysis (SC 14, phase-only) ---")
print(f"  Peak: {np.degrees(phi_grid[peak_idx]):.1f} deg, value={bartlett_sc14[peak_idx]:.1f}")
print(f"  GT ({gt_angle_deg} deg): value={bartlett_sc14[gt_idx]:.1f}")
print(f"  Noise floor: mean={noise_mean:.1f}, std={noise_std:.1f}")
print(f"  Peak / noise: {bartlett_sc14[peak_idx] / noise_mean:.1f}x")
print(f"  GT / noise: {bartlett_sc14[gt_idx] / noise_mean:.1f}x")
print(f"  Peak SNR (sigma): {(bartlett_sc14[peak_idx] - noise_mean) / noise_std:.1f}")
print(f"  GT SNR (sigma): {(bartlett_sc14[gt_idx] - noise_mean) / noise_std:.1f}")

# 3. THE REAL QUESTION: what happens when we remove CFO from EACH packet's phase?
print(f"\n--- After CFO removal ---")
# Remove linear phase trend
cfo_phase = np.polyval(cfo_fit, time_rel)
h_no_cfo = h * np.exp(-1j * cfo_phase)
h_no_cfo_norm = h_no_cfo / np.abs(h_no_cfo)

bartlett_no_cfo = np.zeros(n_phi)
for i, phi in enumerate(phi_grid):
    proj = dx * np.cos(phi) + dy * np.sin(phi)
    steering = np.exp(1j * 4 * np.pi / wavelength * proj)
    bartlett_no_cfo[i] = np.abs(np.sum(steering * h_no_cfo_norm))**2

peak_nc = np.argmax(bartlett_no_cfo)
print(f"  Peak after CFO removal: {np.degrees(phi_grid[peak_nc]):.1f} deg, value={bartlett_no_cfo[peak_nc]:.1f}")
print(f"  GT value: {bartlett_no_cfo[gt_idx]:.1f}")
print(f"  Peak/noise: {bartlett_no_cfo[peak_nc]/noise_mean:.1f}x")
print(f"  GT/noise: {bartlett_no_cfo[gt_idx]/noise_mean:.1f}x")

# 4. CRITICAL: Compute what a "synthetic" signal would produce
# Create synthetic CSI with KNOWN geometric phase + measured noise level
print(f"\n--- Synthetic signal analysis ---")

# Use measured magnitude and add ONLY geometric phase + Gaussian noise
mags = np.abs(h)
true_geo = 4 * np.pi / wavelength * (dx * k_gt[0] + dy * k_gt[1])

for noise_std_test in [0.5, 1.0, 1.5, 1.78, 2.0, np.pi/np.sqrt(3)]:
    if noise_std_test < np.pi/np.sqrt(3):
        noise = np.random.normal(0, noise_std_test, n_pkts)
    else:
        noise = np.random.uniform(-np.pi, np.pi, n_pkts)

    synth = mags * np.exp(1j * (true_geo + noise))
    synth_norm = synth / np.abs(synth)

    # Bartlett at GT
    proj = dx * k_gt[0] + dy * k_gt[1]
    steering = np.exp(1j * 4 * np.pi / wavelength * proj)
    bart_gt = np.abs(np.sum(steering * synth_norm))**2

    # Bartlett at best angle
    best_bart = 0
    best_phi = 0
    for phi_test in np.linspace(0, 2*np.pi, 360):
        proj_t = dx * np.cos(phi_test) + dy * np.sin(phi_test)
        steering_t = np.exp(1j * 4 * np.pi / wavelength * proj_t)
        bt = np.abs(np.sum(steering_t * synth_norm))**2
        if bt > best_bart:
            best_bart = bt
            best_phi = phi_test

    label = "UNIFORM" if noise_std_test >= np.pi/np.sqrt(3) else f"Gauss({noise_std_test:.1f})"
    print(f"  {label:12s}: GT={bart_gt:10.0f}, peak={best_bart:10.0f} at {np.degrees(best_phi):6.1f} deg, "
          f"GT/noise={bart_gt/noise_mean:.1f}x, error={abs(np.degrees(best_phi)-gt_angle_deg):.1f} deg")

# 5. SIGN CONVENTION CHECK
# The beamformer uses exp(-j * phase) or exp(+j * phase)?
# In the C++ code: steering = exp(-j * phaseFactor) where phaseFactor = 4pi/lambda * d.k
# And Bartlett = |sum(steering^H * h)| = |sum(exp(+j*phase) * h)|
# So if signal has phase = +4pi/lambda * d.k, then at correct angle:
# exp(+j*4pi/lambda*d.k_hat) * exp(+j*4pi/lambda*d.k_true) when k_hat=k_true:
# = exp(+j*8pi/lambda*d.k)  -- this DOUBLES the phase, doesn't cancel!

# Wait, that's wrong. The fwd-rev product is H_fwd * H_rev.
# For far-field: H = alpha * exp(-j*2pi/lambda * d.k)
# Forward: H_fwd = alpha * exp(-j * 2pi/lambda * d_tx . k)  (TX moving)
# Reverse: H_rev = alpha * exp(-j * 2pi/lambda * d_rx . k)  (RX moving)
# Product: H_fwd * H_rev = |alpha|^2 * exp(-j * 2pi/lambda * (d_tx + d_rx) . k)
# With d_tx = 0 (TX static), d_rx = displacement:
# Product = |alpha|^2 * exp(-j * 2pi/lambda * d_rx . k)

# Wait -- for forward-reverse with TWO devices:
# Device A (mobile) sends to Device B (static): H_fwd = exp(-j*2pi*d_A.k/lambda)
# Device B sends back to Device A: H_rev = exp(-j*2pi*(-d_A).k/lambda) = exp(+j*2pi*d_A.k/lambda)
# Product H_fwd * H_rev = exp(-j*2pi*d_A.k/lambda) * exp(+j*2pi*d_A.k/lambda) = 1
# That cancels completely! That's the whole point of fwd-rev: cancel channel.

# No wait. The forward-reverse product for SAR is:
# H_fwd(t) * conj(H_rev(t)) or H_fwd(t) * H_rev(t)?
# In the code: channelProduct = hForward * hReverse (line 56 of getForwardReverseChannel2.cc)
# NOT conjugate! Just plain multiplication.

# For the MOBILE device (A) and STATIC device (B):
# h_A(t) = channel seen by A when B transmits at time t
# h_B(t) = channel seen by B when A transmits at time t
# By reciprocity at the same time: h_A(t) = h_B(t) = H(t)
# But they are NOT at the same time - there's a packet exchange.
# In the Nexmon setup: A sends, B measures -> h_B = H_forward(t)
#                      B sends, A measures -> h_A = H_reverse(t)
# Product = H_forward * H_reverse

# For far-field, single path:
# H_forward(t) = alpha * exp(-j*2pi*d(t).k/lambda) where d(t) is A's position
# H_reverse(t) = alpha * exp(-j*2pi*(-d(t)).k/lambda) = alpha * exp(+j*2pi*d(t).k/lambda)
# Wait -- both channels see the SAME path length. If A is at position r(t):
# Path from A->B: |r_B - r(t)|
# Path from B->A: |r(t) - r_B| = same
# So H_fwd = alpha*exp(-j*2pi*|r_B-r(t)|/lambda)
# And H_rev = alpha*exp(-j*2pi*|r(t)-r_B|/lambda) = H_fwd
# Product = |alpha|^2 * exp(-j*4pi*|r_B-r(t)|/lambda)

# In far-field approximation: |r_B - r(t)| ≈ const - d(t).k_hat
# So product = |alpha|^2 * exp(+j*4pi*d(t).k_hat/lambda)

# The STEERING VECTOR in the code is:
# steering = exp(-j * 4pi/lambda * d(t).k_hat(phi))
# Bartlett = |sum_t steering^* * H_product|^2
# = |sum_t exp(+j*4pi/lambda*d.k_hat_test) * exp(+j*4pi/lambda*d.k_hat_true)|^2
# At correct angle: = |sum_t exp(+j*8pi/lambda*d.k_hat)|^2
# This does NOT cancel to N! There's a sign error!

# The correct steering should be:
# steering = exp(+j * 4pi/lambda * d(t).k_hat(phi)) [to cancel the +j in the product]
# Or equivalently: conjugate(steering) * H_product where steering has -j

# Let me re-check the code:
print(f"\n--- SIGN CONVENTION CHECK ---")

# In computeSteeringMatrix.cc, the steering vector is computed as:
# exp(-j * phaseFactor) where phaseFactor = 4pi/lambda * d.k
# So steering(phi, t) = exp(-j * 4pi/lambda * d(t).k(phi))

# In computeProfileBartlett.cc, the Bartlett is:
# b_term = steering^H * H (matrix multiply)
# steering^H = conjugate transpose, so for a column:
# sum_t conj(steering(t)) * H(t) = sum_t exp(+j*4pi/lambda*d(t).k) * H(t)

# If H(t) = exp(+j*4pi/lambda*d(t).k_true):
# At correct phi: sum_t exp(+j*4pi/lambda*d(t).k) * exp(+j*4pi/lambda*d(t).k)
# = sum_t exp(+j*8pi/lambda*d(t).k)
# This is NOT N! This oscillates!

# WAIT. Let me re-read. For SINGLE-DEVICE CSI (single_device_csi = true):
# H = h_reverse only, no product.
# Phase model: H(t) = exp(-j*2pi*d(t).k/lambda)
# Steering: exp(-j*2pi*d(t).k(phi)/lambda) -> wait but code uses 4pi...

# Let me check the actual steering computation
print("  Checking steering vector phase model...")

# Read the key: does computeSteeringMatrix use 2pi or 4pi?
# From CLAUDE.md: single_device_csi: false -> 4pi phase model; true -> 2pi
# For the 20260316 data, single_device_csi = false (two RPi)

# So steering = exp(-j * 4pi/lambda * d.k)
# Product H = exp(+j * 4pi/lambda * d.k_true)  [from derivation above]
# Bartlett: sum_t conj(exp(-j*4pi/lambda*d.k_test)) * exp(+j*4pi/lambda*d.k_true)
# = sum_t exp(+j*4pi/lambda*d.k_test) * exp(+j*4pi/lambda*d.k_true)
# At k_test = k_true: sum_t exp(+j*8pi/lambda*d.k) -- OSCILLATES, doesn't peak!

# UNLESS the product phase is actually NEGATIVE:
# If H_product = |alpha|^2 * exp(-j*4pi/lambda*d.k) instead of +j
# Then: sum_t exp(+j*4pi/lambda*d.k_test) * exp(-j*4pi/lambda*d.k_true)
# At k_test = k_true: sum_t exp(0) = N  -> CORRECT!

# So the question is: what is the SIGN of the product phase?
# H_fwd * H_rev = exp(-j*2pi*r/lambda) * exp(-j*2pi*r/lambda) = exp(-j*4pi*r/lambda)
# where r = |r_B - r_A(t)|
# In far-field: r ≈ R - d(t).k_hat (R = constant distance to TX)
# So phase = -4pi*(R - d.k)/lambda = -4pi*R/lambda + 4pi*d.k/lambda
# The constant -4pi*R/lambda doesn't affect the beamformer.
# The varying part is +4pi*d.k/lambda

# Hmm, so the product phase IS +4pi*d.k/lambda, and the steering cancels when:
# conj(steering) * H = exp(+j*4pi*d.k_test/lambda) * exp(+j*4pi*d.k_true/lambda)
# This gives exp(+j*4pi*d*(k_test+k_true)/lambda), which is NOT zero at k_test = k_true!

# UNLESS... the reciprocity argument is wrong and the reverse channel has
# a DIFFERENT sign. Let me think again.

# Device A at r_A(t), device B at r_B (static).
# A transmits -> B receives: B sees phase = -2pi*|r_B - r_A(t)|/lambda
# B transmits -> A receives: A sees phase = -2pi*|r_A(t) - r_B|/lambda = SAME
# Product = exp(-j*2pi*r/lambda) * exp(-j*2pi*r/lambda) = exp(-j*4pi*r/lambda)
# where r = |r_B - r_A(t)|

# Far-field: r = R_0 - d(t).k_hat  (d = displacement from start)
# Product phase = -4pi*(R_0 - d.k)/lambda = -4pi*R_0/lambda + 4pi*d.k/lambda

# So product has phase +4pi*d.k/lambda (plus constant).
# Steering conj: exp(+j*4pi*d.k_test/lambda)
# conj(steering) * H_product ~ exp(+j*4pi*d.k_test/lambda) * exp(+j*4pi*d.k_true/lambda)
# = exp(+j*4pi*d.(k_test + k_true)/lambda)

# At k_test = k_true: exp(+j*8pi*d.k/lambda) -- THIS DOES NOT SUM TO N!

# CONCLUSION: There appears to be a SIGN ERROR in the phase model!
# The product should have phase -4pi*d.k/lambda for the steering to cancel.
# But reciprocity gives +4pi*d.k/lambda.

# UNLESS the original WSR-Toolbox was designed for conj(H_fwd) * H_rev,
# not H_fwd * H_rev!

# Let me verify empirically: try both signs
print("\n  Empirical sign test on SC 14:")
h14 = fwd_rev[:, sc]
h14_norm = h14 / np.abs(h14)

# Standard: conj(exp(-j*phase)) * h = exp(+j*phase) * h
# Alternative: exp(-j*phase) * h (no conjugate)
for phi_test in [gt_angle_rad, np.deg2rad(273)]:
    proj = dx * np.cos(phi_test) + dy * np.sin(phi_test)

    # Convention 1: exp(+j*4pi/lambda * d.k) * h (matches code: conj of exp(-j*...))
    s1 = np.exp(+1j * 4*np.pi/wavelength * proj)
    b1 = np.abs(np.sum(s1 * h14_norm))**2

    # Convention 2: exp(-j*4pi/lambda * d.k) * h
    s2 = np.exp(-1j * 4*np.pi/wavelength * proj)
    b2 = np.abs(np.sum(s2 * h14_norm))**2

    print(f"    phi={np.degrees(phi_test):6.1f} deg: "
          f"conv1(+j)={b1:.0f}, conv2(-j)={b2:.0f}")

# Full sweep with BOTH conventions
bartlett_conv1 = np.zeros(3600)
bartlett_conv2 = np.zeros(3600)
phi_fine = np.linspace(0, 2*np.pi, 3600, endpoint=False)

for i, phi in enumerate(phi_fine):
    proj = dx * np.cos(phi) + dy * np.sin(phi)
    s1 = np.exp(+1j * 4*np.pi/wavelength * proj)
    s2 = np.exp(-1j * 4*np.pi/wavelength * proj)
    bartlett_conv1[i] = np.abs(np.sum(s1 * h14_norm))**2
    bartlett_conv2[i] = np.abs(np.sum(s2 * h14_norm))**2

peak1 = np.degrees(phi_fine[np.argmax(bartlett_conv1)])
peak2 = np.degrees(phi_fine[np.argmax(bartlett_conv2)])

print(f"\n  Convention 1 peak: {peak1:.1f} deg (error: {min(abs(peak1-gt_angle_deg), 360-abs(peak1-gt_angle_deg)):.1f} deg)")
print(f"  Convention 2 peak: {peak2:.1f} deg (error: {min(abs(peak2-gt_angle_deg), 360-abs(peak2-gt_angle_deg)):.1f} deg)")

# Also try with ALL 30 subcarriers, summed
bartlett_all_conv1 = np.zeros(3600)
bartlett_all_conv2 = np.zeros(3600)

for i, phi in enumerate(phi_fine):
    proj = dx * np.cos(phi) + dy * np.sin(phi)
    s1 = np.exp(+1j * 4*np.pi/wavelength * proj)
    s2 = np.exp(-1j * 4*np.pi/wavelength * proj)
    for sc in range(30):
        h_sc = fwd_rev[:, sc]
        h_sc_norm = h_sc / np.abs(h_sc)
        bartlett_all_conv1[i] += np.abs(np.sum(s1 * h_sc_norm))**2
        bartlett_all_conv2[i] += np.abs(np.sum(s2 * h_sc_norm))**2

peak1_all = np.degrees(phi_fine[np.argmax(bartlett_all_conv1)])
peak2_all = np.degrees(phi_fine[np.argmax(bartlett_all_conv2)])

print(f"\n  All 30 SC combined:")
print(f"  Convention 1 peak: {peak1_all:.1f} deg (error: {min(abs(peak1_all-gt_angle_deg), 360-abs(peak1_all-gt_angle_deg)):.1f} deg)")
print(f"  Convention 2 peak: {peak2_all:.1f} deg (error: {min(abs(peak2_all-gt_angle_deg), 360-abs(peak2_all-gt_angle_deg)):.1f} deg)")

# NOW: try with CFO removal AND correct sign
print(f"\n--- CFO removal + sign convention test ---")
bartlett_all_detrended_conv1 = np.zeros(3600)
bartlett_all_detrended_conv2 = np.zeros(3600)

for sc in range(30):
    h_sc = fwd_rev[:, sc]
    # Remove linear CFO
    cum_ph = np.unwrap(np.angle(h_sc))
    cfo = np.polyfit(time_rel, cum_ph, 1)
    h_detrended = h_sc * np.exp(-1j * np.polyval(cfo, time_rel))
    h_dn = h_detrended / np.abs(h_detrended)

    for i, phi in enumerate(phi_fine):
        proj = dx * np.cos(phi) + dy * np.sin(phi)
        s1 = np.exp(+1j * 4*np.pi/wavelength * proj)
        s2 = np.exp(-1j * 4*np.pi/wavelength * proj)
        bartlett_all_detrended_conv1[i] += np.abs(np.sum(s1 * h_dn))**2
        bartlett_all_detrended_conv2[i] += np.abs(np.sum(s2 * h_dn))**2

peak1_d = np.degrees(phi_fine[np.argmax(bartlett_all_detrended_conv1)])
peak2_d = np.degrees(phi_fine[np.argmax(bartlett_all_detrended_conv2)])

print(f"  Detrended + Convention 1 peak: {peak1_d:.1f} deg (error: {min(abs(peak1_d-gt_angle_deg), 360-abs(peak1_d-gt_angle_deg)):.1f} deg)")
print(f"  Detrended + Convention 2 peak: {peak2_d:.1f} deg (error: {min(abs(peak2_d-gt_angle_deg), 360-abs(peak2_d-gt_angle_deg)):.1f} deg)")

# Let's also check: what happens with 2pi instead of 4pi?
print(f"\n--- 2pi vs 4pi phase model ---")
for phase_factor in [2, 4]:
    bart = np.zeros(3600)
    for sc in range(30):
        h_sc = fwd_rev[:, sc]
        cum_ph = np.unwrap(np.angle(h_sc))
        cfo = np.polyfit(time_rel, cum_ph, 1)
        h_dn = h_sc * np.exp(-1j * np.polyval(cfo, time_rel))
        h_dn = h_dn / np.abs(h_dn)
        for i, phi in enumerate(phi_fine):
            proj = dx * np.cos(phi) + dy * np.sin(phi)
            s = np.exp(-1j * phase_factor * np.pi / wavelength * proj)
            bart[i] += np.abs(np.sum(s * h_dn))**2

    peak = np.degrees(phi_fine[np.argmax(bart)])
    print(f"  {phase_factor}pi model: peak at {peak:.1f} deg "
          f"(error: {min(abs(peak-gt_angle_deg), 360-abs(peak-gt_angle_deg)):.1f} deg)")

# Plot
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
degs = np.degrees(phi_fine)

axes[0,0].plot(degs, bartlett_conv1/np.max(bartlett_conv1), 'b-', label='Conv1 (+j)')
axes[0,0].plot(degs, bartlett_conv2/np.max(bartlett_conv2), 'r-', label='Conv2 (-j)')
axes[0,0].axvline(gt_angle_deg, color='g', ls='--', label=f'GT: {gt_angle_deg}')
axes[0,0].set_title('SC 14 only - Sign convention test')
axes[0,0].legend()
axes[0,0].set_xlabel('Azimuth (deg)')

axes[0,1].plot(degs, bartlett_all_conv1/np.max(bartlett_all_conv1), 'b-', label='Conv1 (+j)')
axes[0,1].plot(degs, bartlett_all_conv2/np.max(bartlett_all_conv2), 'r-', label='Conv2 (-j)')
axes[0,1].axvline(gt_angle_deg, color='g', ls='--', label=f'GT: {gt_angle_deg}')
axes[0,1].set_title('All 30 SC - Sign convention test')
axes[0,1].legend()
axes[0,1].set_xlabel('Azimuth (deg)')

axes[1,0].plot(degs, bartlett_all_detrended_conv1/np.max(bartlett_all_detrended_conv1), 'b-', label='Conv1 (+j)')
axes[1,0].plot(degs, bartlett_all_detrended_conv2/np.max(bartlett_all_detrended_conv2), 'r-', label='Conv2 (-j)')
axes[1,0].axvline(gt_angle_deg, color='g', ls='--', label=f'GT: {gt_angle_deg}')
axes[1,0].set_title('All 30 SC, CFO removed - Sign convention test')
axes[1,0].legend()
axes[1,0].set_xlabel('Azimuth (deg)')

# Phase time series
ax = axes[1,1]
sc = 14
cum = np.unwrap(np.angle(fwd_rev[:, sc]))
cfo_f = np.polyfit(time_rel, cum, 1)
residual = cum - np.polyval(cfo_f, time_rel)
geo = 4*np.pi/wavelength * (dx*k_gt[0] + dy*k_gt[1])
# Scale geo to match residual
scale = np.std(residual) / np.std(geo) if np.std(geo) > 0 else 1
ax.plot(time_rel, residual, 'b-', alpha=0.5, label='Observed (CFO removed)')
ax.plot(time_rel, geo * scale, 'r-', alpha=0.7, label=f'Geometric (scaled {scale:.2f}x)')
ax.set_xlabel('Time (s)')
ax.set_ylabel('Phase (rad)')
ax.set_title(f'SC 14: Phase after CFO removal vs geometry (r={corr_gt:.3f})')
ax.legend()

plt.tight_layout()
plt.savefig(OUT / 'followup_sign_convention.png', dpi=150)
plt.close()
print(f"\n  Saved: {OUT / 'followup_sign_convention.png'}")

# 6. FINAL CHECK: Read the actual C++ steering computation
print("\n--- Reading C++ steering vector code ---")
print("  See computeSteeringMatrix.cc for the actual implementation")

# 7. Analyze run_8 from 20260310 the same way (best run, 2.8 deg error)
print(f"\n{'='*70}")
print("COMPARISON: 20260310 run_8 (best run)")
print(f"{'='*70}")

meta8, pkts8 = load_csi_json(ROOT / "data/nexmon/20260310/run_8/20260310_csi_run_8.json")
layout8 = meta8.get('csi_encoding', {}).get('layout', 'interleaved_iq')
swap8 = (layout8 == 'interleaved_iq')

seqs8 = list(pkts8.keys())
n8 = len(seqs8)
timestamps8 = np.zeros(n8)
csi_self8 = np.zeros((n8, 64), dtype=complex)
csi_peer8 = np.zeros((n8, 64), dtype=complex)

for i, s in enumerate(seqs8):
    p = pkts8[s]
    timestamps8[i] = p['timestamp']
    c_self = decode_csi(p['csi_self_iq_b64'], nfft, swap8)
    c_peer = decode_csi(p['csi_peer_iq_b64'], nfft, swap8)
    if c_self is not None: csi_self8[i] = c_self
    if c_peer is not None: csi_peer8[i] = c_peer

fwd_rev8 = csi_self8[:, sc_map] * csi_peer8[:, sc_map]
time_rel8 = timestamps8 - timestamps8[0]

t_odom8, ox8, oy8 = load_odometry(ROOT / "data/nexmon/20260310/run_8/20260310_odometry_run_8.csv")
odom_x8 = interp1d(t_odom8, ox8, fill_value='extrapolate')(timestamps8)
odom_y8 = interp1d(t_odom8, oy8, fill_value='extrapolate')(timestamps8)
dx8 = odom_x8 - odom_x8[0]
dy8 = odom_y8 - odom_y8[0]

# GT for 20260310: check config
gt_310 = 36.3  # From earlier computation
gt_310_rad = np.radians(gt_310)

# Phase noise comparison
phases8 = np.angle(fwd_rev8)
phase_diffs8 = np.diff(phases8, axis=0)
phase_diffs8 = (phase_diffs8 + np.pi) % (2*np.pi) - np.pi

print(f"  Packets: {n8}")
print(f"  Phase noise std per SC:")
for sc in [10, 14, 15]:
    std_316 = np.std(phase_diffs[:, sc])
    std_310 = np.std(phase_diffs8[:, sc])
    print(f"    SC {sc}: 20260316={std_316:.4f}, 20260310={std_310:.4f}")

# Bartlett for run_8 with both conventions
bartlett8_c1 = np.zeros(3600)
bartlett8_c2 = np.zeros(3600)

for sc in range(30):
    h8 = fwd_rev8[:, sc]
    cum8 = np.unwrap(np.angle(h8))
    cfo8 = np.polyfit(time_rel8, cum8, 1)
    h8d = h8 * np.exp(-1j * np.polyval(cfo8, time_rel8))
    h8dn = h8d / np.abs(h8d)
    for i, phi in enumerate(phi_fine):
        proj = dx8 * np.cos(phi) + dy8 * np.sin(phi)
        s1 = np.exp(+1j * 4*np.pi/wavelength * proj)
        s2 = np.exp(-1j * 4*np.pi/wavelength * proj)
        bartlett8_c1[i] += np.abs(np.sum(s1 * h8dn))**2
        bartlett8_c2[i] += np.abs(np.sum(s2 * h8dn))**2

peak8_c1 = np.degrees(phi_fine[np.argmax(bartlett8_c1)])
peak8_c2 = np.degrees(phi_fine[np.argmax(bartlett8_c2)])

print(f"\n  Run 8 detrended Bartlett:")
print(f"    Conv1 peak: {peak8_c1:.1f} deg (error: {min(abs(peak8_c1-gt_310), 360-abs(peak8_c1-gt_310)):.1f} deg)")
print(f"    Conv2 peak: {peak8_c2:.1f} deg (error: {min(abs(peak8_c2-gt_310), 360-abs(peak8_c2-gt_310)):.1f} deg)")

# Check per-SC behavior for run_8
print(f"\n  Per-subcarrier peak azimuths (run 8, detrended, conv2):")
n_near_gt_8 = 0
for sc in range(30):
    h8 = fwd_rev8[:, sc]
    cum8 = np.unwrap(np.angle(h8))
    cfo8 = np.polyfit(time_rel8, cum8, 1)
    h8d = h8 * np.exp(-1j * np.polyval(cfo8, time_rel8))
    h8dn = h8d / np.abs(h8d)

    bart_sc = np.zeros(360)
    for i in range(360):
        phi = np.radians(i)
        proj = dx8 * np.cos(phi) + dy8 * np.sin(phi)
        s = np.exp(-1j * 4*np.pi/wavelength * proj)
        bart_sc[i] = np.abs(np.sum(s * h8dn))**2

    pk = np.argmax(bart_sc)
    err = min(abs(pk - gt_310), 360 - abs(pk - gt_310))
    if err < 30:
        n_near_gt_8 += 1
    print(f"    SC {sc:2d}: peak={pk:3d} deg, error={err:.0f} deg {'<-- near GT' if err < 30 else ''}")

print(f"\n  SCs near GT (<30 deg error): {n_near_gt_8}/30")

print("\nDone.")
