#!/usr/bin/env python3
"""
Phase noise analysis: raw vs non-overlapping averaged subcarriers.

Reads pcap CSI data directly, computes forward-reverse products per subcarrier,
and compares inter-packet phase difference (dphase) statistics for:
  1. Raw individual carriers (nexmon30 map)
  2. Non-overlapping averaged carrier pairs

Outputs:
  - Per-subcarrier dphase std comparison table
  - Histograms of dphase distributions (raw vs averaged)
  - Kurtosis and KS-test results
  - Summary figures for thesis

Usage:
  python3 scripts/analyze_averaging_phase.py -d data/nexmon/20260317/run_10 [-o output_dir]
"""

import argparse
import struct
import numpy as np
from pathlib import Path
from scipy import stats as sp_stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---------- Pcap parsing (mirrors C++ extractAllBins) ----------

PCAP_GLOBAL_HDR = 24
PCAP_PKT_HDR = 16
ETH_HDR = 14
IP_PROTO_OFFSET = 23
UDP_DST_PORT_OFFSET = 36
UDP_PAYLOAD_OFFSET = 42
CSI_HEADER_BYTES = 12
SELF_CSI_OFFSET = 12
PEER_CSI_OFFSET = 272
NFFT = 64
CSI_UDP_PORT = 5500


def sign_extend_14(v):
    return v - 0x4000 if v >= 0x2000 else v


def extract_all_bins(raw_words, force_iq_swap=True):
    """Extract 64 FFT bins in fftshifted order from 64 uint32 words."""
    bins_raw = np.zeros(NFFT, dtype=complex)
    for i in range(NFFT):
        w = raw_words[i]
        lo = sign_extend_14(w & 0x3FFF)
        hi = sign_extend_14((w >> 18) & 0x3FFF)
        if force_iq_swap:
            real_part, imag_part = hi, lo
        else:
            real_part, imag_part = lo, hi
        bins_raw[i] = complex(real_part, imag_part)

    # fftshift: move DC to center
    shifted = np.zeros(NFFT, dtype=complex)
    half = NFFT // 2
    shifted[:half] = bins_raw[half:]
    shifted[half:] = bins_raw[:half]
    return shifted


def read_pcap_csi(pcap_path, force_iq_swap=True):
    """Read all CSI packets from pcap. Returns (self_csi, peer_csi, timestamps).
    Each csi array is (N, 64) complex in fftshifted order."""
    data = pcap_path.read_bytes()
    if len(data) < PCAP_GLOBAL_HDR:
        raise ValueError("File too small for pcap")

    magic = struct.unpack_from('<I', data, 0)[0]
    if magic not in (0xa1b2c3d4, 0xd4c3b2a1):
        raise ValueError("Not a pcap file")

    pos = PCAP_GLOBAL_HDR
    self_list, peer_list, ts_list = [], [], []

    while pos + PCAP_PKT_HDR <= len(data):
        ts_sec, ts_usec, incl_len, _ = struct.unpack_from('<IIII', data, pos)
        pos += PCAP_PKT_HDR

        if incl_len == 0 or incl_len > 65535 or pos + incl_len > len(data):
            break

        pkt = data[pos:pos + incl_len]
        pos += incl_len

        if len(pkt) < UDP_PAYLOAD_OFFSET + CSI_HEADER_BYTES:
            continue
        if pkt[IP_PROTO_OFFSET] != 17:  # not UDP
            continue
        dst_port = (pkt[UDP_DST_PORT_OFFSET] << 8) | pkt[UDP_DST_PORT_OFFSET + 1]
        if dst_port != CSI_UDP_PORT:
            continue

        payload = pkt[UDP_PAYLOAD_OFFSET:]
        if len(payload) < PEER_CSI_OFFSET + NFFT * 4:
            continue

        timestamp = ts_sec + ts_usec / 1e6

        # Extract self and peer CSI
        self_words = struct.unpack_from(f'<{NFFT}I', payload, SELF_CSI_OFFSET)
        peer_words = struct.unpack_from(f'<{NFFT}I', payload, PEER_CSI_OFFSET)

        self_bins = extract_all_bins(self_words, force_iq_swap)
        peer_bins = extract_all_bins(peer_words, force_iq_swap)

        self_list.append(self_bins)
        peer_list.append(peer_bins)
        ts_list.append(timestamp)

    return np.array(self_list), np.array(peer_list), np.array(ts_list)


# ---------- Subcarrier maps ----------

def nexmon30_map():
    """Standard nexmon30: one carrier per Intel group."""
    carriers = [-28,-26,-24,-22,-20,-18,-16,-14,-12,-10,-8,-6,-4,-2,-1,
                  1,  3,  5,  7,  9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 28]
    return [c + 32 for c in carriers]  # fftshifted index


def averaged30_map():
    """Averaged30: odd carriers + 2 edges after pairwise averaging."""
    carriers = [-28,-27,-25,-23,-21,-19,-17,-15,-13,-11, -9, -7, -5, -3, -1,
                  1,  3,  5,  7,  9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 28]
    return [c + 32 for c in carriers]


def average_adjacent_carriers(csi_64, nfft=64):
    """Non-overlapping pairwise averaging (mirrors C++ averageAdjacentCarriers).
    Returns modified 64-bin array."""
    center = nfft // 2
    guard_low = 4
    guard_high = nfft - 4
    out = csi_64.copy()

    # Negative side: pairs (even, even+1), store at odd bin
    for b in range(guard_low, center - 1, 2):
        avg = (csi_64[b] + csi_64[b + 1]) / 2.0
        out[b] = 0.0        # even: cleared
        out[b + 1] = avg    # odd: averaged

    # Positive side: pairs (odd, odd+1), store at odd (first of pair)
    for b in range(center + 1, guard_high - 1, 2):
        avg = (csi_64[b] + csi_64[b + 1]) / 2.0
        out[b] = avg         # odd: averaged
        out[b + 1] = 0.0    # even: cleared

    return out


# ---------- Analysis ----------

def compute_products(self_csi, peer_csi, sc_indices, stride=1, do_avg=False):
    """Compute forward-reverse products for given subcarrier indices.
    Returns (N_products, len(sc_indices)) complex array."""
    N = len(self_csi)
    products = []

    for i in range(0, N - stride, stride):
        fwd_self = self_csi[i]
        fwd_peer = peer_csi[i]
        rev_self = self_csi[i + stride]
        rev_peer = peer_csi[i + stride]

        if do_avg:
            fwd_self = average_adjacent_carriers(fwd_self)
            fwd_peer = average_adjacent_carriers(fwd_peer)
            rev_self = average_adjacent_carriers(rev_self)
            rev_peer = average_adjacent_carriers(rev_peer)

        # Forward channel = self * conj(peer), reverse = peer * conj(self)
        fwd = fwd_self * np.conj(fwd_peer)
        rev = rev_self * np.conj(rev_peer)

        # Product: fwd * conj(rev) cancels CFO
        prod = fwd * np.conj(rev)

        products.append(prod[sc_indices])

    return np.array(products)


def analyze_dphase(products, label, sc_labels):
    """Compute inter-packet phase difference statistics."""
    phases = np.angle(products)
    # dphase = phase[i+1] - phase[i], wrapped to [-pi, pi]
    dphase = np.diff(phases, axis=0)
    dphase = np.arctan2(np.sin(dphase), np.cos(dphase))  # wrap

    results = []
    for j, sc_label in enumerate(sc_labels):
        dp = dphase[:, j]
        std = np.std(dp)
        kurt = sp_stats.kurtosis(dp)  # excess kurtosis
        # KS test against uniform [-pi, pi]
        ks_stat, ks_p = sp_stats.kstest(dp, 'uniform', args=(-np.pi, 2*np.pi))
        # KS test against normal
        ks_norm_stat, ks_norm_p = sp_stats.kstest(dp, 'norm', args=(np.mean(dp), np.std(dp)))
        results.append({
            'sc': sc_label,
            'std': std,
            'kurtosis': kurt,
            'ks_uniform_p': ks_p,
            'ks_normal_p': ks_norm_p,
            'dphase': dp,
        })
    return results


def main():
    parser = argparse.ArgumentParser(description='Phase noise: raw vs averaged')
    parser.add_argument('-d', '--run-dir', required=True, help='Run directory')
    parser.add_argument('-o', '--output', default=None, help='Output directory')
    parser.add_argument('--stride', type=int, default=15, help='Packet stride')
    parser.add_argument('--multi-run', action='store_true',
                        help='Aggregate across all runs in the parent dir')
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = Path(args.output) if args.output else run_dir / 'phase_analysis_avg'
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.multi_run:
        parent = run_dir
        run_dirs = sorted([d for d in parent.glob('run_*') if d.is_dir()])
    else:
        run_dirs = [run_dir]

    # Carrier labels for near-DC region
    # nexmon30 indices 12-17 correspond to carriers: -4,-2,-1,+1,+3,+5
    raw_map = nexmon30_map()
    avg_map = averaged30_map()

    # Focus on SC 12-17 (6 carriers around DC) for detailed comparison
    sc_range = list(range(12, 18))
    raw_indices = [raw_map[i] for i in sc_range]
    avg_indices = [avg_map[i] for i in sc_range]

    raw_carrier_labels = [-4, -2, -1, 1, 3, 5]  # nexmon30 SC 12-17
    avg_carrier_labels = [-5, -3, -1, 1, 3, 5]   # averaged30 SC 12-17

    # Also do full 30-SC comparison
    all_raw_indices = raw_map
    all_avg_indices = avg_map

    all_dphase_raw = {i: [] for i in range(30)}
    all_dphase_avg = {i: [] for i in range(30)}
    neardc_dphase_raw = {i: [] for i in range(6)}
    neardc_dphase_avg = {i: [] for i in range(6)}

    for rd in run_dirs:
        pcap_files = list(rd.glob('*_csi_*.pcap'))
        if not pcap_files:
            pcap_files = list(rd.glob('*.pcap'))
        if not pcap_files:
            print(f"  Skipping {rd.name}: no pcap found")
            continue

        pcap_path = pcap_files[0]
        print(f"Processing {rd.name}: {pcap_path.name}")

        self_csi, peer_csi, timestamps = read_pcap_csi(pcap_path, force_iq_swap=True)
        print(f"  Packets: {len(self_csi)}")

        if len(self_csi) < args.stride + 2:
            print(f"  Skipping: too few packets")
            continue

        # Raw products (no averaging)
        raw_prods = compute_products(self_csi, peer_csi, all_raw_indices,
                                     stride=args.stride, do_avg=False)
        # Averaged products
        avg_prods = compute_products(self_csi, peer_csi, all_avg_indices,
                                     stride=args.stride, do_avg=True)

        # Collect dphase for all 30 SC
        raw_phases = np.angle(raw_prods)
        avg_phases = np.angle(avg_prods)
        raw_dp = np.diff(raw_phases, axis=0)
        raw_dp = np.arctan2(np.sin(raw_dp), np.cos(raw_dp))
        avg_dp = np.diff(avg_phases, axis=0)
        avg_dp = np.arctan2(np.sin(avg_dp), np.cos(avg_dp))

        for i in range(30):
            all_dphase_raw[i].append(raw_dp[:, i])
            all_dphase_avg[i].append(avg_dp[:, i])

        # Near-DC subset
        neardc_raw_prods = compute_products(self_csi, peer_csi, raw_indices,
                                            stride=args.stride, do_avg=False)
        neardc_avg_prods = compute_products(self_csi, peer_csi, avg_indices,
                                            stride=args.stride, do_avg=True)

        neardc_raw_ph = np.angle(neardc_raw_prods)
        neardc_avg_ph = np.angle(neardc_avg_prods)
        neardc_raw_dp = np.diff(neardc_raw_ph, axis=0)
        neardc_raw_dp = np.arctan2(np.sin(neardc_raw_dp), np.cos(neardc_raw_dp))
        neardc_avg_dp = np.diff(neardc_avg_ph, axis=0)
        neardc_avg_dp = np.arctan2(np.sin(neardc_avg_dp), np.cos(neardc_avg_dp))

        for i in range(6):
            neardc_dphase_raw[i].append(neardc_raw_dp[:, i])
            neardc_dphase_avg[i].append(neardc_avg_dp[:, i])

    # Concatenate across runs
    for i in range(30):
        all_dphase_raw[i] = np.concatenate(all_dphase_raw[i]) if all_dphase_raw[i] else np.array([])
        all_dphase_avg[i] = np.concatenate(all_dphase_avg[i]) if all_dphase_avg[i] else np.array([])
    for i in range(6):
        neardc_dphase_raw[i] = np.concatenate(neardc_dphase_raw[i]) if neardc_dphase_raw[i] else np.array([])
        neardc_dphase_avg[i] = np.concatenate(neardc_dphase_avg[i]) if neardc_dphase_avg[i] else np.array([])

    # ==================== TABLE: All 30 SC ====================
    print("\n" + "=" * 80)
    print("Per-subcarrier dphase std (rad) — all 30 subcarriers")
    print(f"{'SC':>4} {'Raw std':>10} {'Avg std':>10} {'Reduction':>10} {'Raw kurt':>10} {'Avg kurt':>10}")
    print("-" * 60)
    for i in range(30):
        if len(all_dphase_raw[i]) == 0:
            continue
        r_std = np.std(all_dphase_raw[i])
        a_std = np.std(all_dphase_avg[i])
        r_kurt = sp_stats.kurtosis(all_dphase_raw[i])
        a_kurt = sp_stats.kurtosis(all_dphase_avg[i])
        reduction = (1 - a_std / r_std) * 100 if r_std > 0 else 0
        print(f"{i:>4} {r_std:>10.4f} {a_std:>10.4f} {reduction:>9.1f}% {r_kurt:>10.2f} {a_kurt:>10.2f}")

    # ==================== TABLE: Near-DC detail ====================
    print("\n" + "=" * 80)
    print("Near-DC subcarriers — detailed comparison")
    print(f"{'Carrier':>8} {'Raw std':>10} {'Avg std':>10} {'Reduction':>10} {'Raw kurt':>10} {'Avg kurt':>10} {'KS norm p (raw)':>16} {'KS norm p (avg)':>16}")
    print("-" * 100)
    for i, (rc, ac) in enumerate(zip(raw_carrier_labels, avg_carrier_labels)):
        if len(neardc_dphase_raw[i]) == 0:
            continue
        r_std = np.std(neardc_dphase_raw[i])
        a_std = np.std(neardc_dphase_avg[i])
        r_kurt = sp_stats.kurtosis(neardc_dphase_raw[i])
        a_kurt = sp_stats.kurtosis(neardc_dphase_avg[i])
        reduction = (1 - a_std / r_std) * 100
        _, r_ks_p = sp_stats.kstest(neardc_dphase_raw[i], 'norm',
                                     args=(np.mean(neardc_dphase_raw[i]), r_std))
        _, a_ks_p = sp_stats.kstest(neardc_dphase_avg[i], 'norm',
                                     args=(np.mean(neardc_dphase_avg[i]), a_std))
        print(f"{rc:>4}/{ac:<4} {r_std:>10.4f} {a_std:>10.4f} {reduction:>9.1f}% "
              f"{r_kurt:>10.2f} {a_kurt:>10.2f} {r_ks_p:>16.4e} {a_ks_p:>16.4e}")

    # ==================== FIGURE 1: dphase std across all 30 SC ====================
    fig, ax = plt.subplots(figsize=(12, 5))
    raw_stds = [np.std(all_dphase_raw[i]) for i in range(30)]
    avg_stds = [np.std(all_dphase_avg[i]) for i in range(30)]
    x = np.arange(30)
    w = 0.35
    ax.bar(x - w/2, raw_stds, w, label='Raw (nexmon30)', color='#d62728', alpha=0.8)
    ax.bar(x + w/2, avg_stds, w, label='Averaged pairs', color='#2ca02c', alpha=0.8)
    ax.axhline(y=np.pi/np.sqrt(3), color='gray', linestyle='--', alpha=0.5,
               label=f'Uniform[-pi,pi] std = {np.pi/np.sqrt(3):.2f}')
    ax.set_xlabel('Subcarrier index')
    ax.set_ylabel('dphase std (rad)')
    ax.set_title('Inter-packet phase difference noise: raw vs averaged')
    ax.legend()
    ax.set_xticks(x)
    # Mark near-DC region
    ax.axvspan(13.5, 16.5, alpha=0.1, color='blue', label='SC 14-16')
    fig.tight_layout()
    fig.savefig(out_dir / 'dphase_std_all_sc.png', dpi=150)
    print(f"\nSaved: {out_dir / 'dphase_std_all_sc.png'}")

    # ==================== FIGURE 2: Near-DC histograms ====================
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for i, (rc, ac) in enumerate(zip(raw_carrier_labels, avg_carrier_labels)):
        ax = axes[i // 3][i % 3]
        if len(neardc_dphase_raw[i]) > 0:
            ax.hist(neardc_dphase_raw[i], bins=80, density=True, alpha=0.5,
                    color='red', label=f'Raw (carrier {rc})')
        if len(neardc_dphase_avg[i]) > 0:
            ax.hist(neardc_dphase_avg[i], bins=80, density=True, alpha=0.5,
                    color='green', label=f'Avg (carrier {ac})')
        # Overlay Gaussian fit for averaged
        if len(neardc_dphase_avg[i]) > 0:
            a_std = np.std(neardc_dphase_avg[i])
            a_mean = np.mean(neardc_dphase_avg[i])
            xg = np.linspace(-np.pi, np.pi, 200)
            ax.plot(xg, sp_stats.norm.pdf(xg, a_mean, a_std), 'g--', alpha=0.8,
                    label=f'Gaussian fit (std={a_std:.2f})')
        ax.set_xlim(-np.pi, np.pi)
        ax.set_title(f'SC {sc_range[i]} (carrier {rc}/{ac})')
        ax.legend(fontsize=7)
        ax.set_xlabel('dphase (rad)')
    fig.suptitle('dphase distributions: raw vs non-overlapping averaged (near-DC)', fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / 'dphase_histograms_neardc.png', dpi=150)
    print(f"Saved: {out_dir / 'dphase_histograms_neardc.png'}")

    # ==================== FIGURE 3: Scatter plots (phase over time) ====================
    # Use SC 14 and 15 (carriers -1 and +1) for scatter
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for col, (idx, rc, ac) in enumerate([(2, -1, -1), (3, 1, 1)]):
        if len(neardc_dphase_raw[idx]) > 0:
            ax = axes[0][col]
            ax.scatter(range(len(neardc_dphase_raw[idx])), neardc_dphase_raw[idx],
                      s=0.5, alpha=0.3, c='red')
            ax.set_ylabel('dphase (rad)')
            ax.set_title(f'Raw carrier {rc} (std={np.std(neardc_dphase_raw[idx]):.3f})')
            ax.set_ylim(-np.pi, np.pi)

        if len(neardc_dphase_avg[idx]) > 0:
            ax = axes[1][col]
            ax.scatter(range(len(neardc_dphase_avg[idx])), neardc_dphase_avg[idx],
                      s=0.5, alpha=0.3, c='green')
            ax.set_xlabel('Sample index')
            ax.set_ylabel('dphase (rad)')
            ax.set_title(f'Averaged carrier {ac} (std={np.std(neardc_dphase_avg[idx]):.3f})')
            ax.set_ylim(-np.pi, np.pi)

    fig.suptitle('Phase scatter: raw vs averaged (carriers -1 and +1)', fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / 'dphase_scatter_neardc.png', dpi=150)
    print(f"Saved: {out_dir / 'dphase_scatter_neardc.png'}")

    # ==================== Summary stats ====================
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    # SC 14-16 (the ones used in beamforming)
    for label, data, indices in [
        ("Raw SC 14-16", all_dphase_raw, [14, 15, 16]),
        ("Avg SC 14-16", all_dphase_avg, [14, 15, 16]),
    ]:
        stds = [np.std(data[i]) for i in indices if len(data[i]) > 0]
        kurts = [sp_stats.kurtosis(data[i]) for i in indices if len(data[i]) > 0]
        print(f"  {label}: mean dphase std = {np.mean(stds):.4f} rad, "
              f"mean kurtosis = {np.mean(kurts):.2f}")

    # Overall reduction
    raw_mean = np.mean([np.std(all_dphase_raw[i]) for i in [14,15,16] if len(all_dphase_raw[i]) > 0])
    avg_mean = np.mean([np.std(all_dphase_avg[i]) for i in [14,15,16] if len(all_dphase_avg[i]) > 0])
    print(f"\n  Noise reduction at SC 14-16: {(1 - avg_mean/raw_mean)*100:.1f}%")
    print(f"  Theoretical (sqrt(2) averaging): {(1 - 1/np.sqrt(2))*100:.1f}%")


if __name__ == '__main__':
    main()
