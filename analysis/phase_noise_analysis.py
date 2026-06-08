#!/usr/bin/env python3
"""
Deep investigation of phase noise and SNR characteristics across datasets.
Compares 20260316 run_1 & run_11 (far-field compliant) with 20260310 run_8 (best prior, 7.3° error).
"""

import json
import base64
import numpy as np
from collections import OrderedDict

# Paths
DATASETS = OrderedDict({
    "20260310_run_8":  "/home/ward/WSR_Project/Ward_Hopmans_RUG_MECH_RP_AY_25_26/data/nexmon/20260310/run_8/20260310_csi_run_8.json",
    "20260316_run_1":  "/home/ward/WSR_Project/Ward_Hopmans_RUG_MECH_RP_AY_25_26/data/nexmon/20260316/run_1/20260316_csi_run_1.json",
    "20260316_run_11": "/home/ward/WSR_Project/Ward_Hopmans_RUG_MECH_RP_AY_25_26/data/nexmon/20260316/run_11/20260316_csi_run_11.json",
})

# Nexmon30 subcarrier indices (after fftshift, 0-63) matching Intel 5300 layout
# Logical carriers: -28..-1, +1..+28 → fftshift indices 4..31, 33..60
NEXMON30_IDX = list(range(4, 19)) + list(range(18, 4-1, -1))  # wrong, compute properly
# Actually: logical -28 = fftshift idx 4, ..., logical -1 = fftshift idx 31
#           logical +1 = fftshift idx 33, ..., logical +28 = fftshift idx 60
# The Intel 5300 uses 30 specific subcarriers; use the standard nexmon30 map.
# From generateSubcarrierMap.cc, the 30 subcarriers after fftshift are:
# [-28,-26,-24,-22,-20,-18,-16,-14,-12,-10,-8,-6,-4,-2,-1,+1,+2,+4,+6,+8,+10,+12,+14,+16,+18,+20,+22,+24,+26,+28]
# In fftshift indices (carrier k -> index k+32 for k<0, k+32 for k>0):
NEXMON30_LOGICAL = [-28,-26,-24,-22,-20,-18,-16,-14,-12,-10,-8,-6,-4,-2,-1,
                     1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28]
NEXMON30_IDX = [(c + 64) % 64 for c in NEXMON30_LOGICAL]  # fftshift indices

# All 64 subcarrier indices for full analysis
ALL_IDX = list(range(64))

# Null carrier indices (fftshift): 0,1,2,3 (DC and +-1,+-2,+-3) + 32 (DC?) + 61,62,63
# Actually from meta: null_carrier_idx_fftshift = [0,1,2,3,32,61,62,63]
NULL_IDX = {0, 1, 2, 3, 32, 61, 62, 63}

# Data-only subcarrier indices from nexmon30 (excluding null carriers)
NEXMON30_DATA_IDX = [idx for idx in NEXMON30_IDX if idx not in NULL_IDX]
NEXMON30_DATA_LOGICAL = [log for idx, log in zip(NEXMON30_IDX, NEXMON30_LOGICAL) if idx not in NULL_IDX]


def decode_csi(b64_str):
    """Decode base64 CSI to complex array (64 subcarriers)."""
    raw = base64.b64decode(b64_str)
    iq = np.frombuffer(raw, dtype=np.int16)  # 128 values: re0,im0,re1,im1,...
    re = iq[0::2].astype(np.float64)
    im = iq[1::2].astype(np.float64)
    return re + 1j * im


def load_dataset(path):
    """Load all packets from a JSON CSI file."""
    with open(path) as f:
        data = json.load(f)

    meta = data['meta']
    layout = meta.get('csi_encoding', {}).get('layout', 'interleaved_iq')
    need_swap = (layout == 'interleaved_iq')

    packets = data['channel_packets']
    n = len(packets)

    csi_self = np.zeros((n, 64), dtype=np.complex128)
    csi_peer = np.zeros((n, 64), dtype=np.complex128)
    timestamps = np.zeros(n)
    t_ns = np.zeros(n, dtype=np.int64)
    rssi_self = np.zeros(n)
    rssi_peer = np.zeros(n)

    for i in range(n):
        pkt = packets[str(i)]
        csi_self[i] = decode_csi(pkt['csi_self_iq_b64'])
        csi_peer[i] = decode_csi(pkt['csi_peer_iq_b64'])
        timestamps[i] = pkt['timestamp']
        t_ns[i] = pkt.get('t_ns', int(pkt['timestamp'] * 1e9))
        rssi_self[i] = pkt['rssi_self']
        rssi_peer[i] = pkt['rssi_peer']

    if need_swap:
        # Old format: stored as (imag, real), need to swap
        csi_self = csi_self.imag + 1j * csi_self.real
        csi_peer = csi_peer.imag + 1j * csi_peer.real
        print(f"  [Note: Applied I/Q swap for old layout]")

    return {
        'csi_self': csi_self,
        'csi_peer': csi_peer,
        'timestamps': timestamps,
        't_ns': t_ns,
        'rssi_self': rssi_self,
        'rssi_peer': rssi_peer,
        'n_packets': n,
        'meta': meta,
        'layout': layout,
    }


def compute_phase_noise(csi, sc_indices=None):
    """Compute inter-packet phase difference std per subcarrier."""
    if sc_indices is None:
        sc_indices = list(range(64))
    csi_sc = csi[:, sc_indices]
    phase = np.angle(csi_sc)
    # Inter-packet phase difference (wraps handled by angle of ratio)
    phase_diff = np.angle(csi_sc[1:] * np.conj(csi_sc[:-1]))
    return np.std(phase_diff, axis=0), np.mean(phase_diff, axis=0), phase_diff


def compute_fwd_rev_product(csi_self, csi_peer):
    """Compute forward-reverse channel product: H_self * conj(H_peer)."""
    return csi_self * np.conj(csi_peer)


def estimate_cfo(fwd_rev, timestamps):
    """Estimate CFO from forward-reverse product phase slope."""
    phase = np.angle(fwd_rev)
    # Use mean across nexmon30 subcarriers
    sc_idx = NEXMON30_IDX
    mean_phase = np.mean(phase[:, sc_idx], axis=1)
    # Unwrap
    mean_phase_unwrap = np.unwrap(mean_phase)
    dt = timestamps - timestamps[0]
    # Linear fit
    mask = dt > 0
    coeffs = np.polyfit(dt[mask], mean_phase_unwrap[mask], 1)
    cfo_rad_s = coeffs[0]
    return cfo_rad_s, mean_phase_unwrap, dt


def analyze_timestamps(timestamps, t_ns):
    """Check timestamp monotonicity, gaps, duplicates."""
    dt = np.diff(timestamps)
    dt_ns = np.diff(t_ns)

    mono = np.all(dt > 0)
    n_dup = np.sum(dt == 0)
    n_neg = np.sum(dt < 0)

    return {
        'monotonic': mono,
        'n_duplicates': n_dup,
        'n_negative_gaps': n_neg,
        'dt_mean_ms': np.mean(dt) * 1000,
        'dt_std_ms': np.std(dt) * 1000,
        'dt_min_ms': np.min(dt) * 1000,
        'dt_max_ms': np.max(dt) * 1000,
        'total_duration_s': timestamps[-1] - timestamps[0],
        'packet_rate_hz': len(timestamps) / (timestamps[-1] - timestamps[0]),
    }


def find_dead_subcarriers(csi, threshold=1.0):
    """Find subcarriers with near-zero magnitude."""
    mag = np.abs(csi)
    mean_mag = np.mean(mag, axis=0)
    dead = np.where(mean_mag < threshold)[0]
    return dead, mean_mag


def analyze_magnitude_dropouts(csi, sc_indices, threshold_factor=0.1):
    """Find packets where magnitude drops below threshold_factor * median."""
    mag = np.abs(csi[:, sc_indices])
    median_mag = np.median(mag, axis=0)
    # Per-packet: fraction of subcarriers below threshold
    below = mag < (threshold_factor * median_mag)
    dropout_frac = np.mean(below, axis=1)
    n_dropout_packets = np.sum(dropout_frac > 0.5)
    return n_dropout_packets, dropout_frac


def segment_analysis(fwd_rev, timestamps, sc_indices, n_segments=10):
    """Analyze CFO and phase noise in temporal segments."""
    n = len(timestamps)
    seg_size = n // n_segments
    results = []
    for i in range(n_segments):
        start = i * seg_size
        end = start + seg_size if i < n_segments - 1 else n
        seg_fwd_rev = fwd_rev[start:end, :][:, sc_indices]
        seg_t = timestamps[start:end]

        # Phase noise in segment
        phase_diff = np.angle(seg_fwd_rev[1:] * np.conj(seg_fwd_rev[:-1]))
        noise_std = np.mean(np.std(phase_diff, axis=0))

        # CFO in segment
        mean_phase = np.mean(np.angle(seg_fwd_rev), axis=1)
        mean_phase_unwrap = np.unwrap(mean_phase)
        dt = seg_t - seg_t[0]
        if np.max(dt) > 0:
            coeffs = np.polyfit(dt, mean_phase_unwrap, 1)
            seg_cfo = coeffs[0]
        else:
            seg_cfo = 0.0

        results.append({
            't_start': seg_t[0] - timestamps[0],
            't_end': seg_t[-1] - timestamps[0],
            'noise_std': noise_std,
            'cfo_rad_s': seg_cfo,
            'mean_mag': np.mean(np.abs(seg_fwd_rev)),
        })
    return results



# Main analysis


print("=" * 100)
print("PHASE NOISE & SNR ANALYSIS — 20260316 vs 20260310")
print("=" * 100)

all_data = {}
for name, path in DATASETS.items():
    print(f"\nLoading {name}...")
    all_data[name] = load_dataset(path)
    print(f"  Packets: {all_data[name]['n_packets']}, Layout: {all_data[name]['layout']}")

# 1. Packet & Timing Analysis
print("\n" + "=" * 100)
print("1. PACKET & TIMING ANALYSIS")
print("=" * 100)
print(f"\n{'Metric':<35} {'20260310_run_8':>18} {'20260316_run_1':>18} {'20260316_run_11':>18}")
print("-" * 92)

for name, d in all_data.items():
    ts = analyze_timestamps(d['timestamps'], d['t_ns'])
    d['ts_info'] = ts

metrics = ['n_packets', 'monotonic', 'n_duplicates', 'n_negative_gaps',
           'dt_mean_ms', 'dt_std_ms', 'dt_min_ms', 'dt_max_ms',
           'total_duration_s', 'packet_rate_hz']

for m in ['n_packets']:
    vals = [str(all_data[n]['n_packets']) for n in DATASETS]
    print(f"{'Packet count':<35} {vals[0]:>18} {vals[1]:>18} {vals[2]:>18}")

ts_metrics = [
    ('Monotonic timestamps', 'monotonic'),
    ('Duplicate timestamps', 'n_duplicates'),
    ('Negative gaps', 'n_negative_gaps'),
    ('Mean dt (ms)', 'dt_mean_ms'),
    ('Std dt (ms)', 'dt_std_ms'),
    ('Min dt (ms)', 'dt_min_ms'),
    ('Max dt (ms)', 'dt_max_ms'),
    ('Total duration (s)', 'total_duration_s'),
    ('Packet rate (Hz)', 'packet_rate_hz'),
]

for label, key in ts_metrics:
    vals = []
    for n in DATASETS:
        v = all_data[n]['ts_info'][key]
        if isinstance(v, bool):
            vals.append(str(v))
        elif isinstance(v, int):
            vals.append(str(v))
        else:
            vals.append(f"{v:.3f}")
    print(f"{label:<35} {vals[0]:>18} {vals[1]:>18} {vals[2]:>18}")

# RSSI
print(f"\n{'RSSI self (mean ± std)':<35}", end="")
for n in DATASETS:
    r = all_data[n]['rssi_self']
    print(f" {r.mean():.1f} ± {r.std():.1f}      ", end="")
print()
print(f"{'RSSI peer (mean ± std)':<35}", end="")
for n in DATASETS:
    r = all_data[n]['rssi_peer']
    print(f" {r.mean():.1f} ± {r.std():.1f}      ", end="")
print()

# 2. Per-Subcarrier Magnitude Statistics
print("\n" + "=" * 100)
print("2. PER-SUBCARRIER MAGNITUDE STATISTICS (nexmon30 subcarriers)")
print("=" * 100)

print(f"\n{'SC idx':<8} {'Logical':<8}", end="")
for n in DATASETS:
    print(f" {'Self mag':>10} {'Peer mag':>10}", end="")
print()
print("-" * 88)

for i, (sc_idx, sc_log) in enumerate(zip(NEXMON30_IDX, NEXMON30_LOGICAL)):
    print(f"{sc_idx:<8} {sc_log:<8}", end="")
    for n in DATASETS:
        mag_s = np.mean(np.abs(all_data[n]['csi_self'][:, sc_idx]))
        mag_p = np.mean(np.abs(all_data[n]['csi_peer'][:, sc_idx]))
        print(f" {mag_s:>10.1f} {mag_p:>10.1f}", end="")
    print()

# Summary
print(f"\n{'Summary (nexmon30)':<20}", end="")
for n in DATASETS:
    csi_s = all_data[n]['csi_self'][:, NEXMON30_IDX]
    csi_p = all_data[n]['csi_peer'][:, NEXMON30_IDX]
    ms = np.mean(np.abs(csi_s))
    mp = np.mean(np.abs(csi_p))
    ss = np.std(np.mean(np.abs(csi_s), axis=0))
    sp = np.std(np.mean(np.abs(csi_p), axis=0))
    print(f"  Self: {ms:.0f}±{ss:.0f}, Peer: {mp:.0f}±{sp:.0f}", end="")
print()

# 3. Dead Subcarriers & Anomalies
print("\n" + "=" * 100)
print("3. DEAD SUBCARRIERS & MAGNITUDE ANOMALIES (all 64 subcarriers)")
print("=" * 100)

for n in DATASETS:
    dead_s, mean_mag_s = find_dead_subcarriers(all_data[n]['csi_self'])
    dead_p, mean_mag_p = find_dead_subcarriers(all_data[n]['csi_peer'])

    print(f"\n  {n}:")
    print(f"    Dead self (mag<1):  {list(dead_s)}")
    print(f"    Dead peer (mag<1):  {list(dead_p)}")

    # Find anomalous: very high or very low compared to median
    med_s = np.median(mean_mag_s[mean_mag_s > 1])
    med_p = np.median(mean_mag_p[mean_mag_p > 1])
    anom_high_s = np.where(mean_mag_s > 3 * med_s)[0]
    anom_low_s = np.where((mean_mag_s > 0) & (mean_mag_s < 0.2 * med_s))[0]
    print(f"    Anomalous high self (>3x median): {list(anom_high_s)} (vals: {mean_mag_s[anom_high_s].astype(int)})")
    print(f"    Anomalous low self (<0.2x median): {list(anom_low_s)}")

    # Dropout packets
    n_drop, _ = analyze_magnitude_dropouts(all_data[n]['csi_self'], NEXMON30_IDX)
    print(f"    Dropout packets (>50% SC below 10% median): {n_drop}")

# 4. Inter-Packet Phase Noise (Self Channel)
print("\n" + "=" * 100)
print("4. INTER-PACKET PHASE NOISE — SELF CHANNEL (nexmon30)")
print("=" * 100)

print(f"\n{'SC idx':<8} {'Logical':<8}", end="")
for n in DATASETS:
    print(f" {'Phase std':>12}", end="")
print()
print("-" * 56)

phase_noise_self = {}
for n in DATASETS:
    pn_std, pn_mean, _ = compute_phase_noise(all_data[n]['csi_self'], NEXMON30_IDX)
    phase_noise_self[n] = pn_std

for i, (sc_idx, sc_log) in enumerate(zip(NEXMON30_IDX, NEXMON30_LOGICAL)):
    is_null = sc_idx in NULL_IDX
    marker = " *" if is_null else ""
    print(f"{sc_idx:<8} {sc_log:<8}", end="")
    for n in DATASETS:
        print(f" {phase_noise_self[n][i]:>10.4f}{marker:2}", end="")
    print()

print(f"\n{'Mean (all 30)':<20}", end="")
for n in DATASETS:
    print(f" {np.mean(phase_noise_self[n]):>12.4f}", end="")
print()
print(f"{'Mean (data only)':<20}", end="")
for n in DATASETS:
    # Exclude null carriers from nexmon30
    null_mask = np.array([NEXMON30_IDX[i] in NULL_IDX for i in range(30)])
    data_pn = phase_noise_self[n][~null_mask]
    print(f" {np.mean(data_pn):>12.4f}", end="")
print()
print("  * = null carrier")

# 5. Inter-Packet Phase Noise (Peer Channel)
print("\n" + "=" * 100)
print("5. INTER-PACKET PHASE NOISE — PEER CHANNEL (nexmon30 summary)")
print("=" * 100)

print(f"\n{'Metric':<35} {'20260310_run_8':>18} {'20260316_run_1':>18} {'20260316_run_11':>18}")
print("-" * 92)

for n in DATASETS:
    pn_std, _, _ = compute_phase_noise(all_data[n]['csi_peer'], NEXMON30_IDX)
    null_mask = np.array([NEXMON30_IDX[i] in NULL_IDX for i in range(30)])
    all_data[n]['peer_pn_all'] = np.mean(pn_std)
    all_data[n]['peer_pn_data'] = np.mean(pn_std[~null_mask])

vals_all = [f"{all_data[n]['peer_pn_all']:.4f}" for n in DATASETS]
vals_dat = [f"{all_data[n]['peer_pn_data']:.4f}" for n in DATASETS]
print(f"{'Mean phase noise (all 30)':<35} {vals_all[0]:>18} {vals_all[1]:>18} {vals_all[2]:>18}")
print(f"{'Mean phase noise (data only)':<35} {vals_dat[0]:>18} {vals_dat[1]:>18} {vals_dat[2]:>18}")

# 6. Forward-Reverse Product Phase Noise
print("\n" + "=" * 100)
print("6. FORWARD-REVERSE PRODUCT PHASE NOISE (nexmon30)")
print("=" * 100)

print(f"\n{'SC idx':<8} {'Logical':<8}", end="")
for n in DATASETS:
    print(f" {'FwdRev std':>12}", end="")
print()
print("-" * 56)

fwd_rev_noise = {}
for n in DATASETS:
    fwd_rev = compute_fwd_rev_product(all_data[n]['csi_self'], all_data[n]['csi_peer'])
    all_data[n]['fwd_rev'] = fwd_rev
    pn_std, pn_mean, _ = compute_phase_noise(fwd_rev, NEXMON30_IDX)
    fwd_rev_noise[n] = pn_std

for i, (sc_idx, sc_log) in enumerate(zip(NEXMON30_IDX, NEXMON30_LOGICAL)):
    is_null = sc_idx in NULL_IDX
    marker = " *" if is_null else ""
    print(f"{sc_idx:<8} {sc_log:<8}", end="")
    for n in DATASETS:
        print(f" {fwd_rev_noise[n][i]:>10.4f}{marker:2}", end="")
    print()

print(f"\n{'Mean (all 30)':<20}", end="")
for n in DATASETS:
    print(f" {np.mean(fwd_rev_noise[n]):>12.4f}", end="")
print()
print(f"{'Mean (data only)':<20}", end="")
null_mask = np.array([NEXMON30_IDX[i] in NULL_IDX for i in range(30)])
for n in DATASETS:
    print(f" {np.mean(fwd_rev_noise[n][~null_mask]):>12.4f}", end="")
print()

# 7. CFO Analysis
print("\n" + "=" * 100)
print("7. CFO (CARRIER FREQUENCY OFFSET) ANALYSIS")
print("=" * 100)

print(f"\n{'Metric':<35} {'20260310_run_8':>18} {'20260316_run_1':>18} {'20260316_run_11':>18}")
print("-" * 92)

for n in DATASETS:
    fwd_rev = all_data[n]['fwd_rev']
    cfo, phase_unwrap, dt = estimate_cfo(fwd_rev, all_data[n]['timestamps'])
    all_data[n]['cfo'] = cfo
    all_data[n]['phase_unwrap'] = phase_unwrap
    all_data[n]['dt'] = dt

vals = [f"{all_data[n]['cfo']:.4f}" for n in DATASETS]
print(f"{'Global CFO (rad/s)':<35} {vals[0]:>18} {vals[1]:>18} {vals[2]:>18}")

vals = [f"{all_data[n]['cfo']/(2*np.pi):.4f}" for n in DATASETS]
print(f"{'Global CFO (Hz)':<35} {vals[0]:>18} {vals[1]:>18} {vals[2]:>18}")

# Phase drift range
for label, key in [("Total phase drift (rad)", None)]:
    vals = []
    for n in DATASETS:
        pu = all_data[n]['phase_unwrap']
        drift = pu[-1] - pu[0]
        vals.append(f"{drift:.2f}")
    print(f"{'Total phase drift (rad)':<35} {vals[0]:>18} {vals[1]:>18} {vals[2]:>18}")

# 8. Segmented CFO & Phase Noise (non-stationarity)
print("\n" + "=" * 100)
print("8. SEGMENTED CFO & PHASE NOISE (10 temporal segments)")
print("=" * 100)

for n in DATASETS:
    print(f"\n  {n}:")
    segs = segment_analysis(all_data[n]['fwd_rev'], all_data[n]['timestamps'], NEXMON30_IDX)
    print(f"    {'Segment':<10} {'t_start':>8} {'t_end':>8} {'PhaseNoise':>12} {'CFO(rad/s)':>12} {'MeanMag':>10}")
    print("    " + "-" * 62)
    for i, s in enumerate(segs):
        print(f"    {i:<10} {s['t_start']:>8.2f} {s['t_end']:>8.2f} {s['noise_std']:>12.4f} {s['cfo_rad_s']:>12.2f} {s['mean_mag']:>10.0f}")

    cfos = [s['cfo_rad_s'] for s in segs]
    noises = [s['noise_std'] for s in segs]
    print(f"    CFO range: [{min(cfos):.2f}, {max(cfos):.2f}] rad/s")
    print(f"    Phase noise range: [{min(noises):.4f}, {max(noises):.4f}] rad")

# 9. Static vs Dynamic Phase Noise
print("\n" + "=" * 100)
print("9. STATIC vs DYNAMIC PHASE NOISE")
print("   (First 10% of packets = likely static; Last 80% = likely moving)")
print("=" * 100)

print(f"\n{'Metric':<35} {'20260310_run_8':>18} {'20260316_run_1':>18} {'20260316_run_11':>18}")
print("-" * 92)

for label, start_frac, end_frac in [("Static (first 10%)", 0.0, 0.1),
                                      ("Dynamic (10%-90%)", 0.1, 0.9),
                                      ("Late (last 10%)", 0.9, 1.0)]:
    vals = []
    for n in DATASETS:
        fwd_rev = all_data[n]['fwd_rev']
        n_pkt = fwd_rev.shape[0]
        s = int(n_pkt * start_frac)
        e = int(n_pkt * end_frac)
        seg = fwd_rev[s:e, :][:, NEXMON30_IDX]
        phase_diff = np.angle(seg[1:] * np.conj(seg[:-1]))
        noise = np.mean(np.std(phase_diff, axis=0))
        vals.append(f"{noise:.4f}")
    print(f"{label + ' noise (rad)':<35} {vals[0]:>18} {vals[1]:>18} {vals[2]:>18}")

# 10. Cross-Subcarrier Phase Correlation
print("\n" + "=" * 100)
print("10. CROSS-SUBCARRIER PHASE CORRELATION (fwd-rev product)")
print("=" * 100)

for n in DATASETS:
    fwd_rev = all_data[n]['fwd_rev'][:, NEXMON30_DATA_IDX]
    phase_diff = np.angle(fwd_rev[1:] * np.conj(fwd_rev[:-1]))
    n_sc = len(NEXMON30_DATA_IDX)
    corr = np.corrcoef(phase_diff.T)

    # Mean off-diagonal correlation
    mask = ~np.eye(n_sc, dtype=bool)
    mean_corr = np.nanmean(corr[mask])
    min_corr = np.nanmin(corr[mask])
    max_corr = np.nanmax(corr[mask])

    print(f"\n  {n} ({n_sc} data subcarriers):")
    print(f"    Mean cross-SC correlation: {mean_corr:.4f}")
    print(f"    Min:  {min_corr:.4f}")
    print(f"    Max:  {max_corr:.4f}")
    print(f"    (High correlation → common-mode noise like CFO dominates)")

# 11. Effective SNR Estimate
print("\n" + "=" * 100)
print("11. EFFECTIVE SNR ESTIMATE")
print("=" * 100)

print(f"\n{'Metric':<40} {'20260310_run_8':>18} {'20260316_run_1':>18} {'20260316_run_11':>18}")
print("-" * 97)

for n in DATASETS:
    fwd_rev = all_data[n]['fwd_rev'][:, NEXMON30_DATA_IDX]
    mag = np.abs(fwd_rev)

    # Signal = mean magnitude, Noise = std of magnitude
    mean_mag = np.mean(mag, axis=0)
    std_mag = np.std(mag, axis=0)
    snr_mag = mean_mag / std_mag  # per subcarrier
    all_data[n]['snr_mag'] = np.mean(snr_mag[std_mag > 0])

    # Phase-based SNR: SNR ≈ 1/(2 * var(phase_diff))
    phase_diff = np.angle(fwd_rev[1:] * np.conj(fwd_rev[:-1]))
    phase_var = np.var(phase_diff, axis=0)
    valid = phase_var > 0
    snr_phase = 1.0 / (2.0 * phase_var[valid])
    snr_phase_db = 10 * np.log10(snr_phase)
    all_data[n]['snr_phase_db'] = np.mean(snr_phase_db)

vals_m = [f"{all_data[n]['snr_mag']:.2f}" for n in DATASETS]
vals_p = [f"{all_data[n]['snr_phase_db']:.2f}" for n in DATASETS]
print(f"{'Magnitude SNR (mean/std)':<40} {vals_m[0]:>18} {vals_m[1]:>18} {vals_m[2]:>18}")
print(f"{'Phase SNR (dB, from phase variance)':<40} {vals_p[0]:>18} {vals_p[1]:>18} {vals_p[2]:>18}")

# Array gain with N packets and M subcarriers
for n in DATASETS:
    N = all_data[n]['n_packets']
    M = len(NEXMON30_DATA_IDX)
    per_pkt_snr_db = all_data[n]['snr_phase_db']
    array_gain_db = 10 * np.log10(N * M)
    all_data[n]['array_gain_db'] = array_gain_db
    all_data[n]['total_snr_db'] = per_pkt_snr_db + array_gain_db

vals_ag = [f"{all_data[n]['array_gain_db']:.1f}" for n in DATASETS]
vals_tot = [f"{all_data[n]['total_snr_db']:.1f}" for n in DATASETS]
print(f"{'Array gain (dB, N*M)':<40} {vals_ag[0]:>18} {vals_ag[1]:>18} {vals_ag[2]:>18}")
print(f"{'Total SNR after array gain (dB)':<40} {vals_tot[0]:>18} {vals_tot[1]:>18} {vals_tot[2]:>18}")

# 12. RSSI Distribution
print("\n" + "=" * 100)
print("12. RSSI DISTRIBUTION")
print("=" * 100)

print(f"\n{'Metric':<35} {'20260310_run_8':>18} {'20260316_run_1':>18} {'20260316_run_11':>18}")
print("-" * 92)

for label, key in [("RSSI self mean", 'rssi_self'), ("RSSI peer mean", 'rssi_peer')]:
    vals = [f"{np.mean(all_data[n][key]):.1f}" for n in DATASETS]
    print(f"{label:<35} {vals[0]:>18} {vals[1]:>18} {vals[2]:>18}")

for label, key in [("RSSI self std", 'rssi_self'), ("RSSI peer std", 'rssi_peer')]:
    vals = [f"{np.std(all_data[n][key]):.2f}" for n in DATASETS]
    print(f"{label:<35} {vals[0]:>18} {vals[1]:>18} {vals[2]:>18}")

for label, key in [("RSSI self range", 'rssi_self'), ("RSSI peer range", 'rssi_peer')]:
    vals = [f"[{int(np.min(all_data[n][key]))}, {int(np.max(all_data[n][key]))}]" for n in DATASETS]
    print(f"{label:<35} {vals[0]:>18} {vals[1]:>18} {vals[2]:>18}")

# 13. Duplicate Frame / Packet Analysis
print("\n" + "=" * 100)
print("13. MISSING / DUPLICATE PACKET ANALYSIS")
print("=" * 100)

for n in DATASETS:
    t_ns = all_data[n]['t_ns']
    dt_ns = np.diff(t_ns)

    # Check for exact duplicate timestamps (in nanoseconds)
    n_dup_ns = np.sum(dt_ns == 0)

    # Check for large gaps (> 10x median gap)
    median_dt = np.median(dt_ns[dt_ns > 0])
    large_gaps = np.sum(dt_ns > 10 * median_dt)

    print(f"\n  {n}:")
    print(f"    Exact duplicate timestamps (ns): {n_dup_ns}")
    print(f"    Large gaps (>10x median dt):     {large_gaps}")
    print(f"    Median inter-packet dt:          {median_dt/1e6:.3f} ms")

# Summary
print("\n" + "=" * 100)
print("SUMMARY & KEY FINDINGS")
print("=" * 100)

print("""
Comparison of phase noise characteristics across datasets:
""")

print(f"{'Metric':<45} {'20260310_run_8':>18} {'20260316_run_1':>18} {'20260316_run_11':>18}")
print("-" * 102)
# Collect key metrics
metrics_summary = [
    ("Packets", [str(all_data[n]['n_packets']) for n in DATASETS]),
    ("Duration (s)", [f"{all_data[n]['ts_info']['total_duration_s']:.1f}" for n in DATASETS]),
    ("Packet rate (Hz)", [f"{all_data[n]['ts_info']['packet_rate_hz']:.0f}" for n in DATASETS]),
    ("RSSI self (mean)", [f"{np.mean(all_data[n]['rssi_self']):.1f}" for n in DATASETS]),
    ("RSSI peer (mean)", [f"{np.mean(all_data[n]['rssi_peer']):.1f}" for n in DATASETS]),
    ("Self mag (nexmon30 mean)", [f"{np.mean(np.abs(all_data[n]['csi_self'][:, NEXMON30_IDX])):.0f}" for n in DATASETS]),
    ("Peer mag (nexmon30 mean)", [f"{np.mean(np.abs(all_data[n]['csi_peer'][:, NEXMON30_IDX])):.0f}" for n in DATASETS]),
    ("Self phase noise (rad)", [f"{np.mean(phase_noise_self[n]):.4f}" for n in DATASETS]),
    ("FwdRev phase noise (rad)", [f"{np.mean(fwd_rev_noise[n]):.4f}" for n in DATASETS]),
    ("CFO (rad/s)", [f"{all_data[n]['cfo']:.2f}" for n in DATASETS]),
    ("CFO (Hz)", [f"{all_data[n]['cfo']/(2*np.pi):.3f}" for n in DATASETS]),
    ("Phase SNR (dB)", [f"{all_data[n]['snr_phase_db']:.2f}" for n in DATASETS]),
    ("Total SNR after gain (dB)", [f"{all_data[n]['total_snr_db']:.1f}" for n in DATASETS]),
    ("Cross-SC phase corr (data)", [f"{np.nanmean(np.corrcoef(np.angle(all_data[n]['fwd_rev'][1:, NEXMON30_DATA_IDX] * np.conj(all_data[n]['fwd_rev'][:-1, NEXMON30_DATA_IDX])).T)[~np.eye(len(NEXMON30_DATA_IDX),dtype=bool)]):.4f}" for n in DATASETS]),
]

for label, vals in metrics_summary:
    print(f"{label:<45} {vals[0]:>18} {vals[1]:>18} {vals[2]:>18}")

print("\nDone.")
