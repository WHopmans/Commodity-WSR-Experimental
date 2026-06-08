#!/usr/bin/env python3
"""
Comprehensive BCM43455 CSI Phase Stability Analysis
====================================================

Generates thesis-quality figures proving inter-packet phase instability
in BCM43455/CYW43455 Nexmon CSI data and its impact on WiFi SAR.

Figures produced:
  1. phase_evolution.png       — Phase time series (self, peer, product) with displacement
  2. static_phase_noise.png    — Phase residual during static period + histograms
  3. per_subcarrier_drift.png  — Per-subcarrier apparent CFO (proves it's not true CFO)
  4. phase_motion_corr.png     — Phase-displacement correlation (the smoking gun)
  5. snr_budget.png            — Signal vs noise amplitude per subcarrier
  6. cross_run_summary.png     — Statistics across all available runs

Usage:
  # Detailed analysis on one run + cross-run summary
  python3 scripts/analyze_phase_stability.py

  # Specify a particular run for the detailed figures
  python3 scripts/analyze_phase_stability.py --run data/nexmon/20260206/run_13

  # Limit cross-run analysis
  python3 scripts/analyze_phase_stability.py --max-runs 10
"""

import argparse
import json
import base64
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.ticker as mticker


SPEED_OF_LIGHT = 3e8
CHANNEL = 108
CENTER_FREQ = (5000 + CHANNEL * 5) * 1e6          # 5.54 GHz
WAVELENGTH = SPEED_OF_LIGHT / CENTER_FREQ          # ~0.0541 m
BANDWIDTH = 20e6


NFFT = 64
LOGICAL_CARRIERS_30 = [
    -28, -26, -24, -22, -20, -18, -16, -14, -12, -10,
     -8,  -6,  -4,  -2,  -1,   1,   3,   5,   7,   9,
     11,  13,  15,  17,  19,  21,  23,  25,  27,  28
]
SC_INDICES = [32 + k for k in LOGICAL_CARRIERS_30]  # after fftshift
NULL_CARRIERS_FFTSHIFT = {0, 1, 2, 3, 32, 61, 62, 63}
N_SC = 30

# Representative subcarriers for detailed plots
SC_LOW  = 2   # subcarrier -24 (edge)
SC_MID  = 14  # subcarrier -1  (near DC)
SC_HIGH = 27  # subcarrier +25 (edge)


plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 200,
    'lines.linewidth': 0.8,
})
COLORS = plt.cm.tab10.colors



#  DATA LOADING


def decode_csi_b64(b64_str):
    """Decode base64-encoded CSI to 64 complex values (fftshifted)."""
    raw = base64.b64decode(b64_str)
    iq = np.frombuffer(raw, dtype='<i2')       # little-endian int16
    return iq[0::2].astype(float) + 1j * iq[1::2].astype(float)


def load_csi_json(filepath, max_packets=None):
    """Load Nexmon CSI JSON → timestamps, csi_self[N,30], csi_peer[N,30]."""
    with open(filepath) as f:
        data = json.load(f)
    packets = data['channel_packets']
    n_total = len(packets)
    n = n_total if max_packets is None else min(n_total, max_packets)

    timestamps = np.empty(n)
    csi_self = np.empty((n, N_SC), dtype=complex)
    csi_peer = np.empty((n, N_SC), dtype=complex)

    for i in range(n):
        p = packets[str(i)]
        timestamps[i] = p['timestamp']
        full_self = decode_csi_b64(p['csi_self_iq_b64'])
        full_peer = decode_csi_b64(p['csi_peer_iq_b64'])
        for k, sc_idx in enumerate(SC_INDICES):
            csi_self[i, k] = full_self[sc_idx]
            csi_peer[i, k] = full_peer[sc_idx]

    return timestamps, csi_self, csi_peer


def load_odometry(filepath):
    """Load Avular odometry CSV → t, x, y, z arrays."""
    rows = []
    with open(filepath) as f:
        next(f)  # skip header
        for line in f:
            tok = line.strip().split(',')
            if len(tok) < 7:
                continue
            t = float(tok[0]) + float(tok[1]) * 1e-9
            x, y, z = float(tok[4]), float(tok[5]), float(tok[6])
            rows.append((t, x, y, z))
    arr = np.array(rows)
    return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]


def detect_motion_start(odom_t, odom_x, odom_y, threshold=0.003, window=25):
    """Return index of first sustained motion in odometry."""
    dx = np.diff(odom_x)
    dy = np.diff(odom_y)
    dt = np.diff(odom_t)
    speed = np.sqrt(dx**2 + dy**2) / np.maximum(dt, 1e-9)
    if len(speed) < window:
        return 0
    kernel = np.ones(window) / window
    speed_smooth = np.convolve(speed, kernel, mode='same')
    moving = speed_smooth > threshold
    if not np.any(moving):
        return len(odom_t) - 1
    return int(np.argmax(moving))


def interpolate_odom_at_csi(csi_t, odom_t, odom_x, odom_y):
    """Linearly interpolate odometry positions at CSI timestamps."""
    x_interp = np.interp(csi_t, odom_t, odom_x)
    y_interp = np.interp(csi_t, odom_t, odom_y)
    return x_interp, y_interp



#  ANALYSIS FUNCTIONS


def compute_product(csi_self, csi_peer):
    """Forward-reverse product: self * peer (element-wise)."""
    return csi_self * csi_peer


def unwrap_phase(csi_array):
    """Unwrap phase per subcarrier. Input shape (N, 30)."""
    return np.unwrap(np.angle(csi_array), axis=0)


def linear_detrend(phase_series):
    """Remove best-fit linear trend from 1D phase series."""
    n = len(phase_series)
    t = np.arange(n)
    coeffs = np.polyfit(t, phase_series, 1)
    return phase_series - np.polyval(coeffs, t), coeffs[0]


def compute_run_metrics(csi_t, csi_self, csi_peer, odom_t, odom_x, odom_y):
    """Compute all phase stability metrics for a single run."""
    product = compute_product(csi_self, csi_peer)
    phase_self = unwrap_phase(csi_self)
    phase_peer = unwrap_phase(csi_peer)
    phase_prod = unwrap_phase(product)

    # Interpolate odometry at CSI times
    x_interp, y_interp = interpolate_odom_at_csi(csi_t, odom_t, odom_x, odom_y)
    disp = np.sqrt(x_interp**2 + y_interp**2)

    # Detect static period from odometry
    motion_idx_odom = detect_motion_start(odom_t, odom_x, odom_y)
    motion_time = odom_t[motion_idx_odom]
    static_mask = csi_t < motion_time
    moving_mask = csi_t >= motion_time
    n_static = np.sum(static_mask)
    n_moving = np.sum(moving_mask)

    dt = np.diff(csi_t)
    duration = csi_t[-1] - csi_t[0]

    metrics = {
        'n_packets': len(csi_t),
        'n_static': int(n_static),
        'n_moving': int(n_moving),
        'duration_s': duration,
        'packet_rate_hz': len(csi_t) / max(duration, 1e-9),
        'path_length_m': float(np.sum(np.sqrt(np.diff(x_interp)**2 + np.diff(y_interp)**2))),
        'max_displacement_m': float(np.max(disp)),
    }

    # Per-subcarrier metrics
    cfo_self = np.zeros(N_SC)
    cfo_peer = np.zeros(N_SC)
    cfo_prod = np.zeros(N_SC)
    noise_std_static_prod = np.zeros(N_SC)
    noise_std_interpacket_self = np.zeros(N_SC)
    noise_std_interpacket_peer = np.zeros(N_SC)
    noise_std_interpacket_prod = np.zeros(N_SC)
    phase_motion_corr = np.zeros(N_SC)

    for k in range(N_SC):
        # CFO estimates (linear fit over full run, in rad/s)
        if len(csi_t) > 2:
            c_s = np.polyfit(csi_t - csi_t[0], phase_self[:, k], 1)
            c_p = np.polyfit(csi_t - csi_t[0], phase_peer[:, k], 1)
            c_prod = np.polyfit(csi_t - csi_t[0], phase_prod[:, k], 1)
            cfo_self[k] = c_s[0]
            cfo_peer[k] = c_p[0]
            cfo_prod[k] = c_prod[0]

        # Static phase residual (product, detrended)
        if n_static > 10:
            residual, _ = linear_detrend(phase_prod[static_mask, k])
            noise_std_static_prod[k] = np.std(residual)

        # Inter-packet phase differences
        dphi_self = np.diff(phase_self[:, k])
        dphi_peer = np.diff(phase_peer[:, k])
        dphi_prod = np.diff(phase_prod[:, k])
        noise_std_interpacket_self[k] = np.std(dphi_self)
        noise_std_interpacket_peer[k] = np.std(dphi_peer)
        noise_std_interpacket_prod[k] = np.std(dphi_prod)

        # Phase-motion correlation (moving packets only)
        if n_moving > 10:
            # Displacement change per packet
            d_disp = np.diff(disp[moving_mask])
            # Phase change per packet (product, detrended for residual CFO)
            prod_moving = phase_prod[moving_mask, k]
            prod_detrend, _ = linear_detrend(prod_moving)
            d_phase = np.diff(prod_detrend)
            if len(d_disp) == len(d_phase) and np.std(d_disp) > 1e-12:
                phase_motion_corr[k] = np.corrcoef(d_phase, d_disp)[0, 1]

    metrics['cfo_self_rad_s'] = cfo_self
    metrics['cfo_peer_rad_s'] = cfo_peer
    metrics['cfo_prod_rad_s'] = cfo_prod
    metrics['noise_std_static_prod_rad'] = noise_std_static_prod
    metrics['noise_std_interpacket_self_rad'] = noise_std_interpacket_self
    metrics['noise_std_interpacket_peer_rad'] = noise_std_interpacket_peer
    metrics['noise_std_interpacket_prod_rad'] = noise_std_interpacket_prod
    metrics['phase_motion_corr'] = phase_motion_corr

    # Expected motion signal per packet (4pi/lambda * displacement_per_packet)
    if n_moving > 1:
        total_disp = disp[moving_mask][-1] - disp[moving_mask][0]
        expected_phase_per_pkt = 4 * np.pi / WAVELENGTH * abs(total_disp) / max(n_moving, 1)
    else:
        expected_phase_per_pkt = 0.0
    metrics['expected_motion_phase_per_pkt_rad'] = expected_phase_per_pkt

    return metrics, {
        'phase_self': phase_self,
        'phase_peer': phase_peer,
        'phase_prod': phase_prod,
        'csi_t': csi_t,
        'x_interp': x_interp,
        'y_interp': y_interp,
        'disp': disp,
        'static_mask': static_mask,
        'moving_mask': moving_mask,
        'product': product,
    }



#  FIGURE 1: Phase Evolution


def fig_phase_evolution(arrays, metrics, out_path, sc=SC_MID):
    """Phase time series: self, peer, product + displacement overlay."""
    t = arrays['csi_t'] - arrays['csi_t'][0]
    ph_s = arrays['phase_self'][:, sc]
    ph_p = arrays['phase_peer'][:, sc]
    ph_prod = arrays['phase_prod'][:, sc]
    disp = arrays['disp']

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    sc_label = LOGICAL_CARRIERS_30[sc]

    # (a) Self phase
    ax = axes[0]
    ax.plot(t, ph_s, color=COLORS[0], linewidth=0.4, alpha=0.8)
    ax.set_ylabel('Phase (rad)')
    ax.set_title(f'(a) Self-channel phase  [subcarrier {sc_label}]')
    rate_s = metrics['cfo_self_rad_s'][sc]
    ax.text(0.98, 0.95, f'drift = {rate_s:.0f} rad/s',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=10, bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

    # (b) Peer phase
    ax = axes[1]
    ax.plot(t, ph_p, color=COLORS[1], linewidth=0.4, alpha=0.8)
    ax.set_ylabel('Phase (rad)')
    ax.set_title(f'(b) Peer-channel phase  [subcarrier {sc_label}]')
    rate_p = metrics['cfo_peer_rad_s'][sc]
    ax.text(0.98, 0.95, f'drift = {rate_p:.0f} rad/s',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=10, bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

    # (c) Product phase + displacement
    ax = axes[2]
    ax.plot(t, ph_prod, color=COLORS[2], linewidth=0.5, alpha=0.8, label='Product phase')
    ax.set_ylabel('Phase (rad)')
    ax.set_xlabel('Time (s)')
    ax.set_title(f'(c) Forward-reverse product phase + robot displacement')
    rate_prod = metrics['cfo_prod_rad_s'][sc]
    ax.text(0.98, 0.95, f'residual drift = {rate_prod:.1f} rad/s',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=10, bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

    ax2 = ax.twinx()
    ax2.plot(t, disp, color=COLORS[3], linewidth=1.2, alpha=0.9, label='Displacement')
    ax2.set_ylabel('Displacement from origin (m)', color=COLORS[3])
    ax2.tick_params(axis='y', labelcolor=COLORS[3])

    # Motion start marker
    sm = arrays['static_mask']
    if np.any(sm) and np.any(~sm):
        t_motion = t[np.argmax(~sm)]
        for a in axes:
            a.axvline(t_motion, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
        axes[0].text(t_motion + 0.2, axes[0].get_ylim()[1] * 0.9,
                     'motion start', fontsize=8, color='gray')

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f'  Saved: {out_path}')



#  FIGURE 2: Static Phase Noise Floor


def fig_static_noise(arrays, metrics, out_path):
    """Phase residual during static period + inter-packet noise histogram."""
    t = arrays['csi_t'] - arrays['csi_t'][0]
    sm = arrays['static_mask']
    n_static = int(np.sum(sm))

    if n_static < 20:
        print(f'  Skipping static noise figure (only {n_static} static packets)')
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # (a) Detrended product phase during static period for 3 subcarriers
    ax = axes[0]
    for sc, color, label in [(SC_LOW, COLORS[0], f'SC {LOGICAL_CARRIERS_30[SC_LOW]}'),
                              (SC_MID, COLORS[2], f'SC {LOGICAL_CARRIERS_30[SC_MID]}'),
                              (SC_HIGH, COLORS[4], f'SC {LOGICAL_CARRIERS_30[SC_HIGH]}')]:
        phase_static = arrays['phase_prod'][sm, sc]
        residual, _ = linear_detrend(phase_static)
        t_static = t[sm]
        ax.plot(t_static, residual, linewidth=0.5, alpha=0.7, color=color, label=label)

    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Phase residual (rad)')
    ax.set_title('(a) Product phase residual during static period\n(linear CFO trend removed)')
    ax.legend(loc='upper right')
    ax.axhline(0, color='gray', linewidth=0.5)

    # (b) Histogram of inter-packet phase differences (product, all subcarriers combined)
    ax = axes[1]
    all_dphi = []
    for sc in range(N_SC):
        ph = arrays['phase_prod'][sm, sc]
        dphi = np.diff(ph)
        all_dphi.append(dphi)
    all_dphi = np.concatenate(all_dphi)
    std_val = np.std(all_dphi)

    ax.hist(all_dphi, bins=100, density=True, alpha=0.7, color=COLORS[2],
            edgecolor='none', label='Measured')

    # Overlay Gaussian fit
    x_gauss = np.linspace(all_dphi.min(), all_dphi.max(), 200)
    gauss = np.exp(-0.5 * (x_gauss / std_val)**2) / (std_val * np.sqrt(2 * np.pi))
    ax.plot(x_gauss, gauss, 'k--', linewidth=1.5, label=f'Gaussian (std={std_val:.3f} rad)')

    ax.set_xlabel('Inter-packet phase change (rad)')
    ax.set_ylabel('Probability density')
    ax.set_title('(b) Inter-packet phase noise distribution\n(product channel, static period, all subcarriers)')
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f'  Saved: {out_path}')



#  FIGURE 3: Per-Subcarrier Phase Drift Rate


def fig_per_subcarrier_drift(metrics, out_path):
    """Bar chart of apparent CFO per subcarrier — proving it's not true CFO."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(N_SC)
    sc_labels = [str(k) for k in LOGICAL_CARRIERS_30]

    # (a) Self-channel drift rate
    ax = axes[0]
    rates = np.abs(metrics['cfo_self_rad_s'])
    ax.bar(x, rates, color=COLORS[0], alpha=0.8, edgecolor='white', linewidth=0.5)
    ax.axhline(np.mean(rates), color='red', linestyle='--', linewidth=1,
               label=f'Mean = {np.mean(rates):.0f} rad/s')
    ax.set_xticks(x[::3])
    ax.set_xticklabels([sc_labels[i] for i in range(0, N_SC, 3)], fontsize=8)
    ax.set_xlabel('Subcarrier index')
    ax.set_ylabel('|Phase drift rate| (rad/s)')
    ax.set_title('(a) Self-channel: apparent CFO per subcarrier')
    ratio = np.max(rates) / max(np.min(rates[rates > 0]), 1)
    ax.text(0.98, 0.90, f'Max/Min ratio: {ratio:.0f}:1\nA true CFO would be\nconstant across subcarriers',
            transform=ax.transAxes, ha='right', va='top', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow', alpha=0.9))
    ax.legend(loc='upper left')

    # (b) Product drift rate (after forward-reverse cancellation)
    ax = axes[1]
    rates_prod = np.abs(metrics['cfo_prod_rad_s'])
    ax.bar(x, rates_prod, color=COLORS[2], alpha=0.8, edgecolor='white', linewidth=0.5)
    ax.axhline(np.mean(rates_prod), color='red', linestyle='--', linewidth=1,
               label=f'Mean = {np.mean(rates_prod):.1f} rad/s')
    ax.set_xticks(x[::3])
    ax.set_xticklabels([sc_labels[i] for i in range(0, N_SC, 3)], fontsize=8)
    ax.set_xlabel('Subcarrier index')
    ax.set_ylabel('|Phase drift rate| (rad/s)')
    ax.set_title('(b) Product: residual drift per subcarrier\n(after forward-reverse cancellation)')
    ratio_prod = np.max(rates_prod) / max(np.min(rates_prod[rates_prod > 0]), 1) if np.any(rates_prod > 0) else 0
    ax.text(0.98, 0.90, f'Max/Min ratio: {ratio_prod:.0f}:1\nNon-uniform residual indicates\nnon-CFO phase corruption',
            transform=ax.transAxes, ha='right', va='top', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow', alpha=0.9))
    ax.legend(loc='upper left')

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f'  Saved: {out_path}')



#  FIGURE 4: Phase–Motion Correlation (the smoking gun)


def fig_phase_motion_correlation(arrays, metrics, out_path):
    """Scatter of delta-phase vs delta-displacement + correlation bar chart."""
    mm = arrays['moving_mask']
    n_moving = int(np.sum(mm))
    if n_moving < 20:
        print(f'  Skipping phase-motion figure (only {n_moving} moving packets)')
        return

    disp = arrays['disp'][mm]
    d_disp = np.diff(disp)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # (a) Scatter for 3 representative subcarriers
    ax = axes[0]
    for sc, color, label in [(SC_LOW, COLORS[0], f'SC {LOGICAL_CARRIERS_30[SC_LOW]}'),
                              (SC_MID, COLORS[2], f'SC {LOGICAL_CARRIERS_30[SC_MID]}'),
                              (SC_HIGH, COLORS[4], f'SC {LOGICAL_CARRIERS_30[SC_HIGH]}')]:
        prod_moving = arrays['phase_prod'][mm, sc]
        residual, _ = linear_detrend(prod_moving)
        d_phase = np.diff(residual)
        # Subsample for readability
        step = max(1, len(d_phase) // 2000)
        ax.scatter(d_disp[::step] * 1000, d_phase[::step],
                   s=2, alpha=0.3, color=color, label=label, rasterized=True)

    ax.set_xlabel('Displacement change per packet (mm)')
    ax.set_ylabel('Phase change per packet (rad)')
    ax.set_title('(a) Phase change vs displacement change\n(each dot = one packet transition)')
    ax.legend(markerscale=5)
    ax.axhline(0, color='gray', linewidth=0.5)
    ax.axvline(0, color='gray', linewidth=0.5)

    # Expected trend line: dphi = 4pi/lambda * d_disp
    d_range = np.array([d_disp.min(), d_disp.max()])
    expected = 4 * np.pi / WAVELENGTH * d_range
    ax.plot(d_range * 1000, expected, 'r-', linewidth=2, alpha=0.8,
            label=f'Expected: 4pi/lambda * dd\n(slope = {4*np.pi/WAVELENGTH:.0f} rad/m)')
    ax.legend(markerscale=5, fontsize=8)

    # (b) Correlation coefficient per subcarrier
    ax = axes[1]
    corrs = metrics['phase_motion_corr']
    x = np.arange(N_SC)
    colors_bar = [COLORS[3] if abs(c) < 0.05 else COLORS[0] for c in corrs]
    ax.bar(x, corrs, color=colors_bar, alpha=0.8, edgecolor='white', linewidth=0.5)
    ax.axhline(0, color='gray', linewidth=0.5)
    ax.axhline(0.05, color='red', linestyle=':', linewidth=1, alpha=0.5)
    ax.axhline(-0.05, color='red', linestyle=':', linewidth=1, alpha=0.5)
    ax.fill_between([-0.5, N_SC - 0.5], -0.05, 0.05, color='red', alpha=0.08)

    sc_labels = [str(k) for k in LOGICAL_CARRIERS_30]
    ax.set_xticks(x[::3])
    ax.set_xticklabels([sc_labels[i] for i in range(0, N_SC, 3)], fontsize=8)
    ax.set_xlabel('Subcarrier index')
    ax.set_ylabel('Pearson correlation')
    ax.set_ylim(-0.3, 0.3)
    ax.set_title('(b) Phase-displacement correlation per subcarrier')
    mean_corr = np.mean(np.abs(corrs))
    ax.text(0.98, 0.95,
            f'Mean |r| = {mean_corr:.3f}\nRed zone: |r| < 0.05\n(no significant correlation)',
            transform=ax.transAxes, ha='right', va='top', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow', alpha=0.9))

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f'  Saved: {out_path}')



#  FIGURE 5: SNR Budget


def fig_snr_budget(metrics, out_path):
    """Signal vs noise amplitude per subcarrier."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    x = np.arange(N_SC)
    sc_labels = [str(k) for k in LOGICAL_CARRIERS_30]
    noise = metrics['noise_std_interpacket_prod_rad']
    signal = metrics['expected_motion_phase_per_pkt_rad']

    # (a) Signal vs Noise per subcarrier
    ax = axes[0]
    ax.bar(x - 0.2, noise, 0.4, color=COLORS[3], alpha=0.8,
           label='Phase noise std (product)', edgecolor='white', linewidth=0.5)
    ax.axhline(signal, color=COLORS[0], linewidth=2, linestyle='-',
               label=f'Expected motion signal = {signal:.4f} rad/pkt')
    ax.set_xticks(x[::3])
    ax.set_xticklabels([sc_labels[i] for i in range(0, N_SC, 3)], fontsize=8)
    ax.set_xlabel('Subcarrier index')
    ax.set_ylabel('Phase amplitude (rad/packet)')
    ax.set_title('(a) Per-packet noise vs expected motion signal')
    ax.legend(loc='upper right')

    # SNR values per subcarrier
    snr = signal / np.maximum(noise, 1e-12)
    mean_snr = np.mean(snr)
    ax.text(0.02, 0.95, f'Mean SNR = {mean_snr:.3f}\n({10*np.log10(mean_snr):.1f} dB)',
            transform=ax.transAxes, ha='left', va='top', fontsize=10,
            bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow', alpha=0.9))

    # (b) SNR per subcarrier in dB
    ax = axes[1]
    snr_db = 10 * np.log10(np.maximum(snr, 1e-12))
    bar_colors = [COLORS[3] if s < 0 else COLORS[0] for s in snr_db]
    ax.bar(x, snr_db, color=bar_colors, alpha=0.8, edgecolor='white', linewidth=0.5)
    ax.axhline(0, color='black', linewidth=1)
    ax.axhline(-10, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xticks(x[::3])
    ax.set_xticklabels([sc_labels[i] for i in range(0, N_SC, 3)], fontsize=8)
    ax.set_xlabel('Subcarrier index')
    ax.set_ylabel('SNR (dB)')
    ax.set_title('(b) Per-subcarrier SNR\n(motion signal / phase noise)')
    ax.text(0.98, 0.95, 'SNR < 0 dB means\nnoise exceeds signal',
            transform=ax.transAxes, ha='right', va='top', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow', alpha=0.9))

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f'  Saved: {out_path}')



#  FIGURE 6: Cross-Run Summary


def fig_cross_run_summary(all_run_metrics, out_path):
    """Box plots of key metrics across all runs."""
    n_runs = len(all_run_metrics)
    if n_runs < 2:
        print(f'  Skipping cross-run figure (only {n_runs} run)')
        return

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    run_labels = [m['label'] for m in all_run_metrics]
    dates = sorted(set(m.get('date', '?') for m in all_run_metrics))
    date_colors = {d: COLORS[i % len(COLORS)] for i, d in enumerate(dates)}

    # (a) Inter-packet phase noise (product, median across subcarriers)
    ax = axes[0, 0]
    noise_medians = [np.median(m['noise_std_interpacket_prod_rad']) for m in all_run_metrics]
    noise_means = [np.mean(m['noise_std_interpacket_prod_rad']) for m in all_run_metrics]
    colors_a = [date_colors.get(m.get('date', '?'), COLORS[0]) for m in all_run_metrics]
    bars = ax.bar(range(n_runs), noise_medians, color=colors_a, alpha=0.7,
                  edgecolor='white', linewidth=0.5)
    ax.set_ylabel('Median inter-packet\nphase noise (rad)')
    ax.set_title(f'(a) Product phase noise across {n_runs} runs')
    ax.set_xticks(range(n_runs))
    ax.set_xticklabels(run_labels, rotation=45, ha='right', fontsize=7)
    overall_median = np.median(noise_medians)
    ax.axhline(overall_median, color='red', linestyle='--', linewidth=1,
               label=f'Overall median = {overall_median:.3f} rad')
    ax.legend(fontsize=8)

    # (b) Mean |correlation| per run
    ax = axes[0, 1]
    mean_abs_corrs = [np.mean(np.abs(m['phase_motion_corr'])) for m in all_run_metrics]
    ax.bar(range(n_runs), mean_abs_corrs, color=colors_a, alpha=0.7,
           edgecolor='white', linewidth=0.5)
    ax.axhline(0.05, color='red', linestyle=':', linewidth=1, alpha=0.7,
               label='Significance threshold (0.05)')
    ax.set_ylabel('Mean |correlation|')
    ax.set_title(f'(b) Phase-motion correlation across {n_runs} runs')
    ax.set_xticks(range(n_runs))
    ax.set_xticklabels(run_labels, rotation=45, ha='right', fontsize=7)
    ax.legend(fontsize=8)

    # (c) Per-subcarrier CFO variation (self, max/min ratio)
    ax = axes[1, 0]
    cfo_ratios = []
    for m in all_run_metrics:
        rates = np.abs(m['cfo_self_rad_s'])
        pos = rates[rates > 0]
        ratio = np.max(pos) / np.min(pos) if len(pos) > 0 else 1
        cfo_ratios.append(min(ratio, 100))  # cap for display
    ax.bar(range(n_runs), cfo_ratios, color=colors_a, alpha=0.7,
           edgecolor='white', linewidth=0.5)
    ax.axhline(1.0, color='green', linestyle='--', linewidth=1,
               label='Expected for true CFO (ratio = 1)')
    ax.set_ylabel('Max/Min CFO ratio')
    ax.set_title('(c) Per-subcarrier CFO non-uniformity')
    ax.set_xticks(range(n_runs))
    ax.set_xticklabels(run_labels, rotation=45, ha='right', fontsize=7)
    ax.legend(fontsize=8)

    # (d) SNR per run
    ax = axes[1, 1]
    snrs_db = []
    for m in all_run_metrics:
        sig = m['expected_motion_phase_per_pkt_rad']
        noise_med = np.median(m['noise_std_interpacket_prod_rad'])
        snr = sig / max(noise_med, 1e-12)
        snrs_db.append(10 * np.log10(max(snr, 1e-12)))
    bar_colors = [COLORS[3] if s < 0 else COLORS[0] for s in snrs_db]
    ax.bar(range(n_runs), snrs_db, color=bar_colors, alpha=0.7,
           edgecolor='white', linewidth=0.5)
    ax.axhline(0, color='black', linewidth=1)
    ax.axhline(3, color='green', linestyle='--', linewidth=1, alpha=0.5,
               label='3 dB (minimum for reliable AoA)')
    ax.set_ylabel('SNR (dB)')
    ax.set_title('(d) Per-packet motion signal SNR')
    ax.set_xticks(range(n_runs))
    ax.set_xticklabels(run_labels, rotation=45, ha='right', fontsize=7)
    ax.legend(fontsize=8)

    # Add date legend
    for d in dates:
        fig.patches.append(plt.Rectangle((0, 0), 0, 0, fc=date_colors[d], label=d))

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f'  Saved: {out_path}')



#  RUN DISCOVERY


def discover_runs(data_root):
    """Find all (csi_json, odom_csv) pairs under data_root."""
    runs = []
    data_root = Path(data_root)
    for csi_path in sorted(data_root.rglob('*_csi_*.json')):
        run_dir = csi_path.parent
        # Find matching odometry
        odom_candidates = list(run_dir.glob('*_odometry_*.csv'))
        if not odom_candidates:
            continue
        odom_path = odom_candidates[0]
        # Extract label
        parts = str(run_dir).split('/')
        date_part = [p for p in parts if p.startswith('20')]
        date = date_part[-1] if date_part else '?'
        run_part = [p for p in parts if p.startswith('run_')]
        run_name = run_part[-1] if run_part else run_dir.name
        label = f'{date}/{run_name}'
        runs.append({
            'csi': str(csi_path),
            'odom': str(odom_path),
            'label': label,
            'date': date,
            'run_dir': str(run_dir),
        })
    return runs



#  MAIN


def main():
    parser = argparse.ArgumentParser(
        description='BCM43455 CSI Phase Stability Analysis')
    parser.add_argument('--run', type=str, default=None,
                        help='Specific run directory for detailed figures')
    parser.add_argument('--data-root', type=str, default='data/nexmon',
                        help='Root directory to search for runs')
    parser.add_argument('--output', '-o', type=str, default='results/phase_analysis',
                        help='Output directory for figures')
    parser.add_argument('--max-runs', type=int, default=20,
                        help='Maximum runs for cross-run analysis')
    parser.add_argument('--max-packets', type=int, default=None,
                        help='Max packets to load per run (for faster testing)')
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Discover runs
    all_runs = discover_runs(args.data_root)
    print(f'Discovered {len(all_runs)} runs under {args.data_root}')

    if not all_runs:
        print('ERROR: No runs found. Check --data-root path.')
        sys.exit(1)

    # Select detailed run
    if args.run:
        detail_run = None
        for r in all_runs:
            if args.run in r['run_dir'] or args.run in r['label']:
                detail_run = r
                break
        if detail_run is None:
            print(f'WARNING: --run "{args.run}" not found, using first run')
            detail_run = all_runs[0]
    else:
        # Default: pick a run from 20260206 main dir (well-characterized)
        preferred = [r for r in all_runs if '20260206/run_13' in r['run_dir']]
        detail_run = preferred[0] if preferred else all_runs[0]

    # Detailed analysis on one run
    print(f'\n=== Detailed analysis: {detail_run["label"]} ===')
    print(f'  CSI:  {detail_run["csi"]}')
    print(f'  Odom: {detail_run["odom"]}')

    print('  Loading CSI JSON...')
    csi_t, csi_self, csi_peer = load_csi_json(detail_run['csi'], args.max_packets)
    print(f'  Loaded {len(csi_t)} packets, {N_SC} subcarriers')

    print('  Loading odometry...')
    odom_t, odom_x, odom_y, odom_z = load_odometry(detail_run['odom'])
    print(f'  Loaded {len(odom_t)} odometry samples')

    print('  Computing metrics...')
    metrics, arrays = compute_run_metrics(csi_t, csi_self, csi_peer,
                                          odom_t, odom_x, odom_y)
    print(f'  Static packets: {metrics["n_static"]}, Moving: {metrics["n_moving"]}')
    print(f'  Path length: {metrics["path_length_m"]:.3f} m')
    print(f'  Expected motion phase/pkt: {metrics["expected_motion_phase_per_pkt_rad"]:.4f} rad')
    print(f'  Median noise (product): {np.median(metrics["noise_std_interpacket_prod_rad"]):.4f} rad')
    print(f'  Mean |phase-motion corr|: {np.mean(np.abs(metrics["phase_motion_corr"])):.4f}')

    # Generate detailed figures
    print('\nGenerating detailed figures...')
    fig_phase_evolution(arrays, metrics, out_dir / 'phase_evolution.png')
    fig_static_noise(arrays, metrics, out_dir / 'static_phase_noise.png')
    fig_per_subcarrier_drift(metrics, out_dir / 'per_subcarrier_drift.png')
    fig_phase_motion_correlation(arrays, metrics, out_dir / 'phase_motion_corr.png')
    fig_snr_budget(metrics, out_dir / 'snr_budget.png')

    # Cross-run analysis
    # Exclude archive duplicates if main dir versions exist
    run_dirs_main = {r['run_dir'] for r in all_runs if 'archive' not in r['run_dir']}
    filtered_runs = []
    for r in all_runs:
        if 'archive' in r['run_dir']:
            # Check if a non-archive version exists
            non_archive = r['run_dir'].replace('archive', '')
            if any(non_archive in rd for rd in run_dirs_main):
                continue
        filtered_runs.append(r)

    cross_runs = filtered_runs[:args.max_runs]
    print(f'\n=== Cross-run analysis: {len(cross_runs)} runs ===')

    all_run_metrics = []
    for i, run in enumerate(cross_runs):
        label = run['label']
        print(f'  [{i+1}/{len(cross_runs)}] {label}...', end=' ', flush=True)
        try:
            ct, cs, cp = load_csi_json(run['csi'], args.max_packets)
            ot, ox, oy, oz = load_odometry(run['odom'])
            m, _ = compute_run_metrics(ct, cs, cp, ot, ox, oy)
            m['label'] = label
            m['date'] = run['date']
            all_run_metrics.append(m)
            print(f'OK ({m["n_packets"]} pkts, noise={np.median(m["noise_std_interpacket_prod_rad"]):.3f} rad)')
        except Exception as e:
            print(f'FAILED: {e}')

    if len(all_run_metrics) >= 2:
        fig_cross_run_summary(all_run_metrics, out_dir / 'cross_run_summary.png')

    # Summary statistics
    print('\n' + '=' * 60)
    print('SUMMARY STATISTICS ACROSS ALL RUNS')
    print('=' * 60)
    noise_all = [np.median(m['noise_std_interpacket_prod_rad']) for m in all_run_metrics]
    corr_all = [np.mean(np.abs(m['phase_motion_corr'])) for m in all_run_metrics]
    snr_all = []
    for m in all_run_metrics:
        sig = m['expected_motion_phase_per_pkt_rad']
        nz = np.median(m['noise_std_interpacket_prod_rad'])
        snr_all.append(sig / max(nz, 1e-12))

    print(f'Runs analyzed:          {len(all_run_metrics)}')
    print(f'Median phase noise:     {np.median(noise_all):.4f} rad  '
          f'(range: {np.min(noise_all):.4f} - {np.max(noise_all):.4f})')
    print(f'Mean |phase-motion r|:  {np.mean(corr_all):.4f}  '
          f'(range: {np.min(corr_all):.4f} - {np.max(corr_all):.4f})')
    print(f'Median per-packet SNR:  {np.median(snr_all):.4f}  '
          f'({10*np.log10(max(np.median(snr_all), 1e-12)):.1f} dB)')
    print(f'\nAll {len(all_run_metrics)} runs show SNR < 1 (0 dB): '
          f'{sum(1 for s in snr_all if s < 1)}/{len(all_run_metrics)}')
    print(f'All {len(all_run_metrics)} runs show |correlation| < 0.05: '
          f'{sum(1 for c in corr_all if c < 0.05)}/{len(all_run_metrics)}')

    # Save metrics JSON
    metrics_out = out_dir / 'phase_stability_metrics.json'
    serializable = []
    for m in all_run_metrics:
        entry = {}
        for k, v in m.items():
            if isinstance(v, np.ndarray):
                entry[k] = v.tolist()
            elif isinstance(v, (np.floating, np.integer)):
                entry[k] = float(v)
            else:
                entry[k] = v
        serializable.append(entry)
    with open(metrics_out, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f'\nMetrics saved: {metrics_out}')

    print(f'\nAll figures saved to: {out_dir}/')
    print('Done.')


if __name__ == '__main__':
    main()
