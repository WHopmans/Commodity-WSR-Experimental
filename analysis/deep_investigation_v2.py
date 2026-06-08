#!/usr/bin/env python3
"""
Fixed follow-up: handle zero-magnitude CSI, proper phase unwrapping.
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
OUT.mkdir(parents=True, exist_ok=True)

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
    # Must match C++ generateSubcarrierMap: center_index + logical_carrier
    intel_sc = [-28,-26,-24,-22,-20,-18,-16,-14,-12,-10,-8,-6,-4,-2,-1,
                 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 28]
    center = nfft // 2  # = 32 for nfft=64
    return [center + c for c in intel_sc]

def load_odometry(path):
    data = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = float(row['sec']) + float(row['nanosec']) * 1e-9
            data.append((t, float(row['pos_x']), float(row['pos_y'])))
    data = np.array(data)
    return data[:, 0], data[:, 1], data[:, 2]

def safe_normalize(h):
    """Normalize to unit magnitude, filtering out zeros."""
    mag = np.abs(h)
    mask = mag > 0
    h_norm = np.zeros_like(h)
    h_norm[mask] = h[mask] / mag[mask]
    return h_norm, mask

def run_analysis(csi_path, odom_path, gt_x, gt_y, label):
    """Run Bartlett analysis on one dataset."""
    meta, pkts = load_csi_json(csi_path)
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
        c = decode_csi(p['csi_self_iq_b64'], nfft, swap)
        if c is not None: csi_self[i] = c
        c = decode_csi(p['csi_peer_iq_b64'], nfft, swap)
        if c is not None: csi_peer[i] = c

    fwd_rev = csi_self[:, sc_map] * csi_peer[:, sc_map]
    time_rel = timestamps - timestamps[0]

    t_odom, ox, oy = load_odometry(odom_path)
    rx = interp1d(t_odom, ox, fill_value='extrapolate')(timestamps)
    ry = interp1d(t_odom, oy, fill_value='extrapolate')(timestamps)
    dx = rx - rx[0]
    dy = ry - ry[0]

    gt_angle_rad = np.arctan2(gt_y, gt_x)
    gt_angle_deg = np.degrees(gt_angle_rad)
    wavelength = 0.05186

    print(f"\n{'='*70}")
    print(f"Analysis: {label}")
    print(f"GT angle: {gt_angle_deg:.1f} deg, packets: {n_pkts}")
    print(f"{'='*70}")

    # Filter out zero-magnitude packets
    mag_check = np.abs(fwd_rev[:, 14])
    valid = mag_check > 0
    n_valid = np.sum(valid)
    print(f"  Valid packets (nonzero SC14): {n_valid}/{n_pkts}")

    # Use only valid packets
    fwd_rev_v = fwd_rev[valid]
    dx_v = dx[valid]
    dy_v = dy[valid]
    time_v = time_rel[valid]

    # --- Per-subcarrier Bartlett (1 deg resolution) ---
    n_phi = 360
    phi_grid = np.radians(np.arange(n_phi))

    # Test ALL sign conventions and phase factors
    configs = [
        ("+j, 4pi", +1, 4),
        ("-j, 4pi", -1, 4),
        ("+j, 2pi", +1, 2),
        ("-j, 2pi", -1, 2),
    ]

    for config_label, sign, factor in configs:
        per_sc_peaks = []
        total_profile = np.zeros(n_phi)

        for sc in range(30):
            h = fwd_rev_v[:, sc]
            h_norm, mask = safe_normalize(h)
            dxm, dym = dx_v[mask], dy_v[mask]

            # Remove CFO
            cum = np.unwrap(np.angle(h[mask]))
            tm = time_v[mask]
            if len(tm) < 10:
                per_sc_peaks.append(-1)
                continue
            cfo = np.polyfit(tm, cum, 1)
            h_detrend = h[mask] * np.exp(-1j * np.polyval(cfo, tm))
            h_dn, mask2 = safe_normalize(h_detrend)
            dxm2, dym2 = dxm[mask2], dym[mask2]

            profile = np.zeros(n_phi)
            for i, phi in enumerate(phi_grid):
                proj = dxm2 * np.cos(phi) + dym2 * np.sin(phi)
                steering = np.exp(sign * 1j * factor * np.pi / wavelength * proj)
                profile[i] = np.abs(np.sum(steering * h_dn[mask2]))**2

            total_profile += profile
            per_sc_peaks.append(np.argmax(profile))

        peaks = np.array(per_sc_peaks)
        errors = np.array([min(abs(p - gt_angle_deg), 360 - abs(p - gt_angle_deg))
                          for p in peaks if p >= 0])
        sum_peak = np.argmax(total_profile)
        sum_error = min(abs(sum_peak - gt_angle_deg), 360 - abs(sum_peak - gt_angle_deg))

        print(f"\n  Config: {config_label}")
        print(f"    Sum profile peak: {sum_peak} deg (error: {sum_error:.0f} deg)")
        print(f"    Per-SC median error: {np.median(errors):.0f} deg")
        print(f"    Per-SC SCs with error < 30: {np.sum(errors < 30)}/30")

        # Show per-SC peaks for the standard config
        if config_label == "-j, 4pi":
            print(f"    Per-SC peaks:")
            for sc_i, pk in enumerate(per_sc_peaks):
                if pk >= 0:
                    err = min(abs(pk - gt_angle_deg), 360 - abs(pk - gt_angle_deg))
                    print(f"      SC {sc_i:2d}: {pk:3d} deg (error {err:.0f}) "
                          f"{'*** NEAR GT' if err < 20 else ''}")

    # --- Check correlation between detrended phase and geometry ---
    print(f"\n  Phase-geometry correlation per SC (after CFO removal):")
    k_gt = np.array([np.cos(gt_angle_rad), np.sin(gt_angle_rad)])
    geo_expected = 4 * np.pi / wavelength * (dx_v * k_gt[0] + dy_v * k_gt[1])

    for sc in [5, 10, 14, 15, 20, 25]:
        h = fwd_rev_v[:, sc]
        mask = np.abs(h) > 0
        if np.sum(mask) < 10:
            continue
        cum = np.unwrap(np.angle(h[mask]))
        tm = time_v[mask]
        cfo = np.polyfit(tm, cum, 1)
        detrended = cum - np.polyval(cfo, tm)

        geo_m = geo_expected[mask]
        # Remove mean from both for correlation
        corr = np.corrcoef(detrended, geo_m)[0, 1]
        print(f"    SC {sc:2d}: r = {corr:+.4f}, "
              f"phase_std = {np.std(detrended):.2f} rad, "
              f"geo_std = {np.std(geo_m):.2f} rad, "
              f"ratio = {np.std(geo_m)/max(np.std(detrended), 1e-10):.3f}")

    # --- Mean resultant length at various angles ---
    print(f"\n  Mean resultant length R (phase concentration):")
    for phi_deg in [gt_angle_deg, float(np.argmax(total_profile)), 90, 180, 270]:
        phi = np.radians(phi_deg)
        R_vals = []
        for sc in [14, 15]:  # Best SCs
            h = fwd_rev_v[:, sc]
            mask = np.abs(h) > 0
            cum = np.unwrap(np.angle(h[mask]))
            tm = time_v[mask]
            cfo = np.polyfit(tm, cum, 1)
            h_det = h[mask] * np.exp(-1j * np.polyval(cfo, tm))

            proj = dx_v[mask] * np.cos(phi) + dy_v[mask] * np.sin(phi)
            steered = h_det * np.exp(-1j * 4*np.pi/wavelength * proj)
            steered_norm = steered / np.abs(steered)
            R = np.abs(np.mean(steered_norm))
            R_vals.append(R)
        print(f"    phi={phi_deg:6.1f} deg: R(SC14)={R_vals[0]:.5f}, R(SC15)={R_vals[1]:.5f}, "
              f"noise_R={1/np.sqrt(np.sum(mask)):.5f}")

    return fwd_rev_v, dx_v, dy_v, time_v, gt_angle_deg, total_profile


# Run on both datasets

print("LOADING DATASETS...")

# 20260316 run_1
fv1, dx1, dy1, t1, gt1, prof1 = run_analysis(
    ROOT / "data/nexmon/20260316/run_1/20260316_csi_run_1.json",
    ROOT / "data/nexmon/20260316/run_1/20260316_odometry_run_1.csv",
    8.4, 6.4, "20260316 run_1 (bad)")

# 20260310 run_8
fv8, dx8, dy8, t8, gt8, prof8 = run_analysis(
    ROOT / "data/nexmon/20260310/run_8/20260310_csi_run_8.json",
    ROOT / "data/nexmon/20260310/run_8/20260310_odometry_run_8.csv",
    8.4, 6.4, "20260310 run_8 (best)")

# KEY: Compare the PROPORTION of phase that is geometric vs noise
print(f"\n{'='*70}")
print("CRITICAL COMPARISON: Signal vs Noise Regime")
print(f"{'='*70}")

wavelength = 0.05186
gt_rad = np.radians(gt1)  # Same GT for both
k_gt = np.array([np.cos(gt_rad), np.sin(gt_rad)])

for lbl, fv, dxv, dyv, tv in [("20260316_r1", fv1, dx1, dy1, t1),
                                ("20260310_r8", fv8, dx8, dy8, t8)]:
    print(f"\n  {lbl}:")
    geo = 4 * np.pi / wavelength * (dxv * k_gt[0] + dyv * k_gt[1])
    geo_range = np.max(geo) - np.min(geo)
    aperture = np.max(np.sqrt(dxv**2 + dyv**2))

    for sc in [14, 15]:
        h = fv[:, sc]
        mask = np.abs(h) > 0
        cum = np.unwrap(np.angle(h[mask]))
        tm = tv[mask]
        cfo = np.polyfit(tm, cum, 1)
        detrended = cum - np.polyval(cfo, tm)

        geo_m = geo[mask]
        noise = detrended - geo_m  # If signal present, this is noise
        # But this assumes the signal IS the geometric component...
        # Better: check if residual after subtracting best-fit geometry is smaller

        # Fit: phase = a * geo + b + noise
        # This tells us if the geometric component explains variance
        A = np.column_stack([geo_m, np.ones(len(geo_m))])
        result = np.linalg.lstsq(A, detrended, rcond=None)
        coeffs = result[0]
        fitted = A @ coeffs
        residual = detrended - fitted

        print(f"    SC {sc}: geo_range={geo_range:.1f} rad, "
              f"phase_range={np.max(detrended)-np.min(detrended):.1f} rad")
        print(f"           fit: phase = {coeffs[0]:.3f} * geo + {coeffs[1]:.3f}")
        print(f"           R2 = {1 - np.var(residual)/np.var(detrended):.4f}")
        print(f"           residual_std = {np.std(residual):.2f} rad")
        print(f"           If geo coefficient=1: signal model matches")

    print(f"    Aperture: {aperture:.3f} m = {aperture/wavelength:.1f} wavelengths")
    print(f"    Geo phase range: {geo_range:.1f} rad = {geo_range/(2*np.pi):.1f} cycles")

# SMOKING GUN TEST: What if we use ONLY the null carriers (SC 13-16)?
print(f"\n{'='*70}")
print("SMOKING GUN: Null carriers (SC 13-16) vs data carriers")
print(f"{'='*70}")

for lbl, fv, dxv, dyv, tv, gt_deg in [("20260316_r1", fv1, dx1, dy1, t1, gt1),
                                         ("20260310_r8", fv8, dx8, dy8, t8, gt8)]:
    print(f"\n  {lbl}:")
    n_phi = 360
    phi_grid = np.radians(np.arange(n_phi))

    for sc_set, name in [([13, 14, 15, 16], "Null carriers"),
                          ([0,1,2,3,4,5,6,7,8,9,10,11,17,18,19,20,21,22,23,24,25,26,27,28,29], "Data carriers"),
                          (list(range(30)), "All 30")]:
        profile = np.zeros(n_phi)
        for sc in sc_set:
            h = fv[:, sc]
            mask = np.abs(h) > 0
            if np.sum(mask) < 10:
                continue
            cum = np.unwrap(np.angle(h[mask]))
            tm = tv[mask]
            cfo = np.polyfit(tm, cum, 1)
            h_det = h[mask] * np.exp(-1j * np.polyval(cfo, tm))
            h_dn, m2 = safe_normalize(h_det)
            dxm, dym = dxv[mask][m2], dyv[mask][m2]

            for i, phi in enumerate(phi_grid):
                proj = dxm * np.cos(phi) + dym * np.sin(phi)
                s = np.exp(-1j * 4*np.pi/wavelength * proj)
                profile[i] += np.abs(np.sum(s * h_dn[m2]))**2

        pk = np.argmax(profile)
        err = min(abs(pk - gt_deg), 360 - abs(pk - gt_deg))
        print(f"    {name:20s}: peak={pk:3d} deg (error {err:.0f} deg)")

# Plot summary
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot profiles from C++ pipeline
profile_316 = np.loadtxt(ROOT / "data/nexmon/20260316/run_1/debug/tx1_aoa_profile_run_1.csv")
profile_310 = np.loadtxt(ROOT / "data/nexmon/20260310/run_8/debug/tx1_aoa_profile_run_8.csv")

axes[0,0].plot(np.arange(360), profile_316/np.max(profile_316), 'b-')
axes[0,0].axvline(37.3, color='g', ls='--', label='GT: 37.3')
axes[0,0].set_title('20260316 run_1 - C++ pipeline')
axes[0,0].legend()
axes[0,0].set_xlabel('Azimuth (deg)')

axes[0,1].plot(np.arange(360), profile_310/np.max(profile_310), 'b-')
axes[0,1].axvline(36.3, color='g', ls='--', label='GT: 36.3')
axes[0,1].set_title('20260310 run_8 - C++ pipeline')
axes[0,1].legend()
axes[0,1].set_xlabel('Azimuth (deg)')

axes[1,0].plot(np.arange(360), prof1/np.max(prof1), 'b-')
axes[1,0].axvline(37.3, color='g', ls='--', label='GT: 37.3')
axes[1,0].set_title('20260316 run_1 - Python (CFO removed, -j 4pi)')
axes[1,0].legend()
axes[1,0].set_xlabel('Azimuth (deg)')

axes[1,1].plot(np.arange(360), prof8/np.max(prof8), 'b-')
axes[1,1].axvline(36.3, color='g', ls='--', label='GT: 36.3')
axes[1,1].set_title('20260310 run_8 - Python (CFO removed, -j 4pi)')
axes[1,1].legend()
axes[1,1].set_xlabel('Azimuth (deg)')

plt.tight_layout()
plt.savefig(OUT / 'v2_summary.png', dpi=150)
plt.close()
print(f"\nSaved: {OUT / 'v2_summary.png'}")

print("\nDone.")
