#!/usr/bin/env python3
"""
Analyze all 64 FFT bins from CYW43455 CSI data.
For each bin: magnitude, phase noise, forward-reverse product phase noise.
Identifies which bins are in the current nexmon30/data30 maps and which are excluded.
"""

import json
import base64
import numpy as np
import sys

# Current subcarrier maps (logical carrier indices)
NEXMON30_LOGICAL = [
    -28,-26,-24,-22,-20,-18,-16,-14,-12,-10,-8,-6,-4,-2,-1,
      1,  3,  5,  7,  9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 28
]

DATA30_LOGICAL = [
    -28,-27,-26,-24,-22,-20,-18,-16,-14,-12,-10,-8,-6,-5,-4,
      4,  6,  7,  9, 11, 13, 15, 17, 19, 21, 23, 25, 26, 27, 28
]

# NULL_CARRIER from capture script (20 MHz, post-fftshift indices)
NULL_CARRIER_20 = [0, 1, 2, 3, 32, 61, 62, 63]

# WiFi 802.11 pilot carriers for 20MHz: ±7, ±21
PILOT_LOGICAL = [-21, -7, 7, 21]

NFFT = 64
CENTER = NFFT // 2  # = 32

def logical_to_fftshift_idx(logical):
    """Convert logical carrier number to fftshift index (0-63)."""
    return CENTER + logical

def fftshift_to_logical(idx):
    """Convert fftshift index (0-63) to logical carrier number."""
    return idx - CENTER

def decode_csi(b64_str):
    """Decode base64 CSI to complex array of 64 bins."""
    raw = base64.b64decode(b64_str)
    iq = np.frombuffer(raw, dtype=np.int16)
    re = iq[0::2].astype(np.float64)
    im = iq[1::2].astype(np.float64)
    return re + 1j * im

def analyze_file(filepath, max_packets=5000):
    print(f"\n{'='*90}")
    print(f"Analyzing: {filepath}")
    print(f"{'='*90}")

    with open(filepath, 'r') as f:
        data = json.load(f)

    packets = data["channel_packets"]
    # Sort by sequence number
    seq_keys = sorted(packets.keys(), key=int)[:max_packets]
    n_packets = len(seq_keys)
    print(f"Packets loaded: {n_packets}")

    # Build arrays: (n_packets, 64) complex
    self_csi = np.zeros((n_packets, NFFT), dtype=complex)
    peer_csi = np.zeros((n_packets, NFFT), dtype=complex)

    for i, key in enumerate(seq_keys):
        pkt = packets[key]
        self_csi[i] = decode_csi(pkt["csi_self_iq_b64"])
        peer_csi[i] = decode_csi(pkt["csi_peer_iq_b64"])

    # Build set of fftshift indices in each map
    nexmon30_idx = set(logical_to_fftshift_idx(c) for c in NEXMON30_LOGICAL)
    data30_idx = set(logical_to_fftshift_idx(c) for c in DATA30_LOGICAL)
    pilot_idx = set(logical_to_fftshift_idx(c) for c in PILOT_LOGICAL)

    # Per-bin analysis
    results = []
    for bin_idx in range(NFFT):
        logical = fftshift_to_logical(bin_idx)

        s = self_csi[:, bin_idx]
        p = peer_csi[:, bin_idx]

        # Mean magnitude
        mag_self = np.mean(np.abs(s))
        mag_peer = np.mean(np.abs(p))
        mag_avg = (mag_self + mag_peer) / 2

        # Phase of self signal
        phase_self = np.angle(s)
        # Inter-packet phase difference std (self)
        phase_diff_self = np.diff(phase_self)
        # Wrap to [-pi, pi]
        phase_diff_self = np.angle(np.exp(1j * phase_diff_self))
        phase_std_self = np.std(phase_diff_self)

        # Same for peer
        phase_peer = np.angle(p)
        phase_diff_peer = np.diff(phase_peer)
        phase_diff_peer = np.angle(np.exp(1j * phase_diff_peer))
        phase_std_peer = np.std(phase_diff_peer)

        phase_std_avg = (phase_std_self + phase_std_peer) / 2

        # Forward-reverse product: H_self * conj(H_peer)
        fwd_rev = s * np.conj(p)
        fwd_rev_phase = np.angle(fwd_rev)
        fwd_rev_diff = np.diff(fwd_rev_phase)
        fwd_rev_diff = np.angle(np.exp(1j * fwd_rev_diff))
        fwd_rev_phase_std = np.std(fwd_rev_diff)

        # Classification
        if phase_std_avg < 1.0:
            cls = "useful"
        elif phase_std_avg < 1.5:
            cls = "marginal"
        else:
            cls = "noise"

        # Fwd-rev classification
        if fwd_rev_phase_std < 1.0:
            fr_cls = "useful"
        elif fwd_rev_phase_std < 1.5:
            fr_cls = "marginal"
        else:
            fr_cls = "noise"

        in_nexmon30 = bin_idx in nexmon30_idx
        in_data30 = bin_idx in data30_idx
        is_null = bin_idx in set(NULL_CARRIER_20)
        is_pilot = bin_idx in pilot_idx

        results.append({
            'bin': bin_idx,
            'logical': logical,
            'mag_avg': mag_avg,
            'phase_std': phase_std_avg,
            'fr_phase_std': fwd_rev_phase_std,
            'cls': cls,
            'fr_cls': fr_cls,
            'in_nexmon30': in_nexmon30,
            'in_data30': in_data30,
            'is_null': is_null,
            'is_pilot': is_pilot,
        })

    # Print table
    print(f"\n{'Bin':>3} {'Logical':>7} {'MagAvg':>8} {'PhStd':>7} {'FRStd':>7} {'Class':>8} {'FR_Cls':>8} {'N30':>3} {'D30':>3} {'Null':>4} {'Pilot':>5}")
    print("-" * 90)

    excluded_useful = []
    excluded_marginal = []

    for r in results:
        flags = []
        if r['is_null']: flags.append('N')
        if r['is_pilot']: flags.append('P')
        flag_str = ','.join(flags) if flags else ''

        n30 = 'Y' if r['in_nexmon30'] else ''
        d30 = 'Y' if r['in_data30'] else ''
        null_str = 'Y' if r['is_null'] else ''
        pilot_str = 'Y' if r['is_pilot'] else ''

        marker = ''
        if not r['in_nexmon30'] and not r['in_data30']:
            if r['cls'] == 'useful' or r['fr_cls'] == 'useful':
                marker = ' <<<< EXCLUDED USEFUL'
            elif r['cls'] == 'marginal' or r['fr_cls'] == 'marginal':
                marker = ' << excluded marginal'

        print(f"{r['bin']:3d} {r['logical']:+4d}    {r['mag_avg']:8.1f} {r['phase_std']:7.3f} {r['fr_phase_std']:7.3f} {r['cls']:>8} {r['fr_cls']:>8} {n30:>3} {d30:>3} {null_str:>4} {pilot_str:>5}{marker}")

        if not r['in_nexmon30'] and not r['in_data30']:
            if r['fr_cls'] == 'useful':
                excluded_useful.append(r)
            elif r['fr_cls'] == 'marginal':
                excluded_marginal.append(r)

    # Summary
    print(f"\n--- Summary ---")
    n_in_nexmon30 = sum(1 for r in results if r['in_nexmon30'])
    n_in_data30 = sum(1 for r in results if r['in_data30'])
    n_in_either = sum(1 for r in results if r['in_nexmon30'] or r['in_data30'])
    n_useful = sum(1 for r in results if r['fr_cls'] == 'useful')
    n_useful_excluded = len(excluded_useful)
    n_marginal_excluded = len(excluded_marginal)

    print(f"Bins in nexmon30: {n_in_nexmon30}")
    print(f"Bins in data30:   {n_in_data30}")
    print(f"Bins in either:   {n_in_either}")
    print(f"Total useful (FR phase std < 1.0): {n_useful}")
    print(f"Excluded bins that are useful:     {n_useful_excluded}")
    print(f"Excluded bins that are marginal:   {n_marginal_excluded}")

    if excluded_useful:
        print(f"\n*** EXCLUDED USEFUL BINS (fwd-rev phase std < 1.0) ***")
        for r in excluded_useful:
            print(f"  Bin {r['bin']:2d} (carrier {r['logical']:+3d}): mag={r['mag_avg']:.1f}, phase_std={r['phase_std']:.3f}, fr_std={r['fr_phase_std']:.3f}")

    if excluded_marginal:
        print(f"\n  Excluded marginal bins (fwd-rev phase std 1.0-1.5):")
        for r in excluded_marginal:
            print(f"  Bin {r['bin']:2d} (carrier {r['logical']:+3d}): mag={r['mag_avg']:.1f}, phase_std={r['phase_std']:.3f}, fr_std={r['fr_phase_std']:.3f}")

    # Also print the union of both maps
    union = nexmon30_idx | data30_idx
    all_used_logical = sorted([fftshift_to_logical(i) for i in union])
    print(f"\nAll carriers used by either map: {all_used_logical}")
    print(f"Count: {len(union)}")

    # Carriers NOT in either map with nonzero magnitude
    not_used = []
    for r in results:
        if not r['in_nexmon30'] and not r['in_data30'] and r['mag_avg'] > 10:
            not_used.append(r)
    print(f"\nExcluded bins with mag > 10:")
    for r in not_used:
        print(f"  Bin {r['bin']:2d} (carrier {r['logical']:+3d}): mag={r['mag_avg']:.1f}, phase_std={r['phase_std']:.3f}, fr_std={r['fr_phase_std']:.3f}, cls={r['fr_cls']}")

    return results


if __name__ == "__main__":
    base = "/home/ward/WSR_Project/Ward_Hopmans_RUG_MECH_RP_AY_25_26/data/nexmon"

    r1 = analyze_file(f"{base}/20260316/run_1/20260316_csi_run_1.json")
    print("\n\n")
    r8 = analyze_file(f"{base}/20260310/run_8/20260310_csi_run_8.json")
