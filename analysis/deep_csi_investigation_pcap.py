#!/usr/bin/env python3
"""
Deep CSI Investigation: PCAP edition with JSON comparison.

Reads raw .pcap files directly (14-bit I/Q from 32-bit firmware words,
kernel timestamps, no Python intermediary), runs the full 10-section
analysis, and compares results side-by-side with JSON data.

Output: results/deep_csi_investigation_pcap/
"""

import json, base64, struct, os, sys, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats, signal
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Paths
BASE = Path("/home/ward/WSR_Project/Ward_Hopmans_RUG_MECH_RP_AY_25_26")
OUTDIR = BASE / "results" / "deep_csi_investigation_pcap"
OUTDIR.mkdir(parents=True, exist_ok=True)

LAMBDA = 0.0585
FC = 5.785e9
NFFT = 64

# Null carrier fftshifted indices
NULL_FFTSHIFT = [0, 1, 2, 3, 32, 61, 62, 63]

# Nexmon30 logical carriers -> fftshifted bin indices
NEXMON30_LOGICAL = [-28,-26,-24,-22,-20,-18,-16,-14,-12,-10,
                    -8,-6,-4,-2,-1,
                    +1,+3,+5,+7,+9,
                    +11,+13,+15,+17,+19,+21,+23,+25,+27,+28]
NEXMON30_FFTBIN = [(k + 32) % 64 for k in NEXMON30_LOGICAL]

# ALL data carrier fftshifted indices (everything except null/guard)
ALL_DATA_BINS = [b for b in range(64) if b not in NULL_FFTSHIFT]

def get_subcarrier_label(fft_bin):
    return fft_bin - 32


# PCAP Reader

def read_pcap(filepath):
    """Read Nexmon pcap CSI file. Returns dict matching JSON reader output format."""
    CSI_UDP_PAYLOAD = 528
    CSI_PAYLOAD_OFFSET = 42  # ETH(14) + IP(20) + UDP(8)
    SELF_CSI_OFFSET = 12
    PEER_CSI_OFFSET = 272

    with open(filepath, 'rb') as f:
        magic = f.read(4)
        if magic == b'\xd4\xc3\xb2\xa1':
            endian = '<'
        elif magic == b'\xa1\xb2\xc3\xd4':
            endian = '>'
        else:
            raise ValueError(f"Not a pcap file: {magic.hex()}")

        f.read(20)  # rest of global header

        timestamps = []
        csi_self_all = []
        csi_peer_all = []
        rssi_self_all = []
        rssi_peer_all = []
        seqs = []

        while True:
            hdr = f.read(16)
            if len(hdr) < 16:
                break
            ts_sec, ts_usec, incl_len, orig_len = struct.unpack(endian + 'IIII', hdr)
            data = f.read(incl_len)
            if len(data) < incl_len:
                break

            # Filter for UDP port 5500
            if incl_len < CSI_PAYLOAD_OFFSET + 12:
                continue
            if data[23] != 17:  # IP protocol = UDP
                continue
            dst_port = struct.unpack('>H', data[36:38])[0]
            if dst_port != 5500:
                continue

            payload = data[CSI_PAYLOAD_OFFSET:]
            if len(payload) < CSI_UDP_PAYLOAD:
                continue

            # Header
            self_id = payload[0]
            peer_id = payload[1]
            rssi_self = struct.unpack('b', bytes([payload[2]]))[0]
            rssi_peer = struct.unpack('b', bytes([payload[3]]))[0]
            seq = struct.unpack('<I', payload[4:8])[0]

            # Extract CSI from 32-bit packed words (SEEMOO convention)
            for offset, out_list in [(SELF_CSI_OFFSET, csi_self_all),
                                      (PEER_CSI_OFFSET, csi_peer_all)]:
                raw_u32 = np.frombuffer(payload, dtype='<u4', count=64, offset=offset)
                # SEEMOO: lower 14 bits = Real, upper 14 bits = Imaginary
                lower = (raw_u32 & 0x3FFF).astype(np.int16)
                upper = ((raw_u32 >> 14) & 0x3FFF).astype(np.int16)
                lower[lower >= 0x2000] -= 0x4000  # sign-extend 14->16 bit
                upper[upper >= 0x2000] -= 0x4000
                re = lower.astype(np.float64)
                im = upper.astype(np.float64)
                # Apply fftshift (match JSON convention)
                re = np.fft.fftshift(re)
                im = np.fft.fftshift(im)
                out_list.append(re + 1j * im)

            timestamps.append(ts_sec + ts_usec / 1_000_000.0)
            rssi_self_all.append(rssi_self)
            rssi_peer_all.append(rssi_peer)
            seqs.append(seq)

    return {
        "timestamps": np.array(timestamps),
        "csi_self": np.array(csi_self_all),
        "csi_peer": np.array(csi_peer_all),
        "rssi_self": np.array(rssi_self_all),
        "rssi_peer": np.array(rssi_peer_all),
        "seqs": np.array(seqs),
        "n_packets": len(timestamps),
        "source": "pcap",
    }


def read_nexmon_json(filepath):
    """Read Nexmon JSON CSI file."""
    with open(filepath) as f:
        data = json.load(f)
    metadata = data.get("meta", data.get("metadata", {}))
    layout = metadata.get("csi_encoding", {}).get("layout", "interleaved_iq")
    swap = (layout == "interleaved_re_im")
    packets = data.get("channel_packets", data.get("packets", {}))

    timestamps, csi_self_all, csi_peer_all = [], [], []
    rssi_self_all, rssi_peer_all = [], []

    for key in sorted(packets.keys(), key=lambda x: int(x)):
        pkt = packets[key]
        timestamps.append(pkt["timestamp"])
        rssi_self_all.append(pkt.get("rssi_self", -99))
        rssi_peer_all.append(pkt.get("rssi_peer", -99))
        for field, lst in [("csi_self_iq_b64", csi_self_all), ("csi_peer_iq_b64", csi_peer_all)]:
            raw = base64.b64decode(pkt[field])
            iq = np.frombuffer(raw, dtype=np.int16)
            if swap:
                re, im = iq[1::2].astype(np.float64), iq[0::2].astype(np.float64)
            else:
                re, im = iq[0::2].astype(np.float64), iq[1::2].astype(np.float64)
            lst.append(re + 1j * im)

    return {
        "timestamps": np.array(timestamps),
        "csi_self": np.array(csi_self_all),
        "csi_peer": np.array(csi_peer_all),
        "rssi_self": np.array(rssi_self_all),
        "rssi_peer": np.array(rssi_peer_all),
        "n_packets": len(timestamps),
        "source": "json",
    }


def read_odometry(filepath):
    with open(filepath) as f:
        rows = list(csv.DictReader(f))
    ts = np.array([float(r["sec"]) + float(r["nanosec"]) * 1e-9 for r in rows])
    pos = np.array([[float(r["pos_x"]), float(r["pos_y"]), float(r["pos_z"])] for r in rows])
    return ts, pos


# Statistical helpers

def ks_test_uniform(phases):
    u = (phases + np.pi) / (2 * np.pi)
    return stats.kstest(u, 'uniform')

def rayleigh_test(phases):
    n = len(phases)
    C, S = np.sum(np.cos(phases)), np.sum(np.sin(phases))
    R = np.sqrt(C**2 + S**2)
    Rbar = R / n
    Z = n * Rbar**2
    pval = np.exp(-Z) * (1 + (2*Z - Z**2)/(4*n))
    return Rbar, Z, max(0, min(1, pval))

def circular_mean_resultant(phases):
    return np.abs(np.mean(np.exp(1j * phases)))



# SECTION 0: JSON vs PCAP byte-level comparison


def section0_json_vs_pcap(json_data, pcap_data, report):
    print("=" * 70)
    print("SECTION 0: JSON vs PCAP Comparison")
    print("=" * 70)
    report.append("\n# SECTION 0: JSON vs PCAP Data Comparison\n")

    n_json = json_data["n_packets"]
    n_pcap = pcap_data["n_packets"]
    report.append(f"- JSON packets: {n_json}")
    report.append(f"- PCAP packets: {n_pcap}")

    # Compare CSI values (should be byte-identical except for any processing differences)
    n_common = min(n_json, n_pcap)
    # Match by index (both sorted by sequence)
    csi_diff = np.abs(json_data["csi_self"][:n_common] - pcap_data["csi_self"][:n_common])
    max_diff = csi_diff.max()
    mean_diff = csi_diff.mean()
    report.append(f"\n### CSI Value Comparison (first {n_common} packets)")
    report.append(f"- Max |CSI_json - CSI_pcap|: {max_diff:.6f}")
    report.append(f"- Mean |CSI_json - CSI_pcap|: {mean_diff:.6f}")

    if max_diff < 0.01:
        report.append("- VERDICT: CSI data is IDENTICAL between JSON and PCAP")
    else:
        report.append(f"- VERDICT: CSI data DIFFERS (max diff = {max_diff:.2f})")
        # Find which bins differ
        diff_per_bin = csi_diff.mean(axis=0)
        differing_bins = np.where(diff_per_bin > 0.01)[0]
        report.append(f"- Differing bins: {list(differing_bins)}")
        for b in differing_bins[:10]:
            report.append(f"  bin {b}: mean_diff={diff_per_bin[b]:.2f}, "
                         f"json_mean={np.abs(json_data['csi_self'][:n_common, b]).mean():.1f}, "
                         f"pcap_mean={np.abs(pcap_data['csi_self'][:n_common, b]).mean():.1f}")

    # Timestamp comparison
    ts_json = json_data["timestamps"][:n_common]
    ts_pcap = pcap_data["timestamps"][:n_common]
    ts_diff = ts_json - ts_pcap
    report.append(f"\n### Timestamp Comparison")
    report.append(f"- JSON start: {ts_json[0]:.6f}")
    report.append(f"- PCAP start: {ts_pcap[0]:.6f}")
    report.append(f"- Offset at start: {ts_diff[0]:.6f} s")
    report.append(f"- Offset at end: {ts_diff[-1]:.6f} s")
    report.append(f"- Drift rate: {(ts_diff[-1] - ts_diff[0]) / (ts_pcap[-1] - ts_pcap[0]):.6f} s/s")

    # Packet rate comparison
    json_rate = (n_common - 1) / (ts_json[-1] - ts_json[0])
    pcap_rate = (n_common - 1) / (ts_pcap[-1] - ts_pcap[0])
    report.append(f"- JSON packet rate: {json_rate:.1f} Hz")
    report.append(f"- PCAP packet rate: {pcap_rate:.1f} Hz")

    # Phase comparison
    phase_json = np.angle(json_data["csi_self"][:n_common])
    phase_pcap = np.angle(pcap_data["csi_self"][:n_common])
    phase_diff = np.angle(np.exp(1j * (phase_json - phase_pcap)))
    report.append(f"\n### Phase Comparison")
    report.append(f"- Max phase difference: {np.abs(phase_diff).max():.6f} rad")
    report.append(f"- Mean phase difference: {np.abs(phase_diff).mean():.6f} rad")

    # Plot timestamp drift
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ax = axes[0]
    ax.plot(ts_pcap - ts_pcap[0], ts_diff, '-', linewidth=0.5)
    ax.set_xlabel('Time (s, PCAP clock)')
    ax.set_ylabel('JSON - PCAP timestamp (s)')
    ax.set_title('Timestamp Drift')

    # CSI magnitude comparison for a few bins
    ax = axes[1]
    for b in [4, 20, 40]:
        ax.plot(np.abs(json_data["csi_self"][:200, b]), alpha=0.5, label=f'JSON bin {b}')
        ax.plot(np.abs(pcap_data["csi_self"][:200, b]), '--', alpha=0.5, label=f'PCAP bin {b}')
    ax.set_xlabel('Packet')
    ax.set_ylabel('Magnitude')
    ax.set_title('CSI Magnitude: JSON vs PCAP')
    ax.legend(fontsize=7)

    # Phase difference histogram
    ax = axes[2]
    for b in [10, 30, 50]:
        ax.hist(phase_diff[:, b], bins=50, alpha=0.3, label=f'bin {b}')
    ax.set_xlabel('Phase difference (rad)')
    ax.set_ylabel('Count')
    ax.set_title('Phase(JSON) - Phase(PCAP)')
    ax.legend()

    plt.tight_layout()
    plt.savefig(OUTDIR / "s0_json_vs_pcap.png", dpi=150)
    plt.close()

    return report



# SECTION 1: Raw PCAP CSI Inspection


def section1_raw_inspection(run9, run21, report):
    print("=" * 70)
    print("SECTION 1: Raw PCAP CSI Inspection")
    print("=" * 70)
    report.append("\n# SECTION 1: Raw PCAP CSI Inspection\n")

    uniform_std = np.pi / np.sqrt(3)

    for name, data in [("run_9 PCAP (good)", run9), ("run_21 PCAP (bad)", run21)]:
        report.append(f"\n## {name}")
        report.append(f"- Packets: {data['n_packets']}")
        report.append(f"- Duration: {data['timestamps'][-1] - data['timestamps'][0]:.1f} s")

        csi = data["csi_self"]
        mag = np.abs(csi)
        phase = np.angle(csi)

        report.append(f"- Mean magnitude per bin: min={mag.mean(0).min():.1f}, max={mag.mean(0).max():.1f}")
        report.append(f"- Phase std per bin: min={phase.std(0).min():.4f}, max={phase.std(0).max():.4f}")

        phase_stds = phase.std(axis=0)
        low_noise = np.where(phase_stds < 0.9 * uniform_std)[0]
        report.append(f"- Bins with phase_std < 90% of uniform ({uniform_std:.4f}): {list(low_noise)}")

        # Check ALL 64 bins individually
        report.append(f"\n### All 64 bins (sorted by phase_std, ascending):")
        order = np.argsort(phase_stds)
        for rank, b in enumerate(order[:15]):
            mrl = circular_mean_resultant(phase[:, b])
            ks_stat, ks_p = ks_test_uniform(phase[:, b])
            report.append(f"  rank {rank:2d}: bin {b:2d} (log {get_subcarrier_label(b):+3d}) "
                         f"phase_std={phase_stds[b]:.4f} mag={mag[:,b].mean():.1f} "
                         f"MRL={mrl:.6f} KS_p={ks_p:.2e}")

    # Plot all 64 bins phase std
    fig, ax = plt.subplots(figsize=(14, 5))
    for name, data, color in [("Run 9 PCAP", run9, 'blue'), ("Run 21 PCAP", run21, 'red')]:
        stds = np.angle(data["csi_self"]).std(axis=0)
        ax.bar(np.arange(64) + (-0.2 if color == 'blue' else 0.2), stds, 0.4,
               label=name, alpha=0.7, color=color)
    ax.axhline(uniform_std, color='black', ls='--', label=f'Uniform[-pi,pi] std')
    ax.set_xlabel('FFT bin (fftshifted)')
    ax.set_ylabel('Phase std (rad)')
    ax.set_title('PCAP: Phase Noise per FFT Bin')
    ax.legend()
    # Mark null carriers
    for nc in NULL_FFTSHIFT:
        ax.axvline(nc, color='gray', alpha=0.3, ls=':')
    plt.tight_layout()
    plt.savefig(OUTDIR / "s1_phase_std_all_bins_pcap.png", dpi=150)
    plt.close()

    return report



# SECTION 2: Phase Difference Analysis + ALL 64 subcarrier sweep


def section2_phase_differences(run9, run21, static_run, report):
    print("=" * 70)
    print("SECTION 2: Phase Difference Analysis (PCAP)")
    print("=" * 70)
    report.append("\n# SECTION 2: Phase Difference Analysis (PCAP)\n")

    for name, data in [("Run 9 PCAP", run9), ("Run 21 PCAP", run21), ("Run 1 PCAP (static)", static_run)]:
        report.append(f"\n## {name}")
        phase = np.angle(data["csi_self"])
        dphi = np.angle(np.exp(1j * np.diff(phase, axis=0)))

        results = []
        for b in range(64):
            dp = dphi[:, b]
            if np.all(dp == 0):
                results.append((b, 0, 1.0, 0, 1.0))
                continue
            rbar, Z, rpval = rayleigh_test(dp)
            ks_stat, ks_pval = ks_test_uniform(dp)
            mrl = circular_mean_resultant(dp)
            results.append((b, rbar, rpval, ks_stat, ks_pval))

        # Sort by MRL
        results.sort(key=lambda x: -x[1])
        report.append(f"\n### All 64 bins by MRL (top 20):")
        report.append(f"{'Bin':>4} {'Log':>5} {'MRL':>10} {'Ray_p':>12} {'KS_stat':>9} {'KS_p':>12} {'Null?':>6}")
        for b, rbar, rpval, ks, ksp in results[:20]:
            is_null = "NULL" if b in NULL_FFTSHIFT else ""
            report.append(f"  {b:3d} {get_subcarrier_label(b):+4d} {rbar:10.6f} {rpval:12.2e} "
                         f"{ks:9.6f} {ksp:12.2e} {is_null}")

        # Count how many REJECT uniform
        n_reject = sum(1 for _, _, _, _, ksp in results if ksp < 0.01)
        report.append(f"\n  Bins rejecting uniform (KS p<0.01): {n_reject}/64")

    # Plot MRL across all 64 bins
    fig, ax = plt.subplots(figsize=(14, 5))
    for name, data, color in [("Run 9 PCAP", run9, 'blue'),
                               ("Run 21 PCAP", run21, 'red'),
                               ("Run 1 PCAP (static)", static_run, 'green')]:
        dp = np.angle(np.exp(1j * np.diff(np.angle(data["csi_self"]), axis=0)))
        mrl = [circular_mean_resultant(dp[:, b]) for b in range(64)]
        ax.plot(mrl, 'o-', label=name, color=color, markersize=3)
    for nc in NULL_FFTSHIFT:
        ax.axvline(nc, color='gray', alpha=0.3, ls=':')
    ax.set_xlabel('FFT bin')
    ax.set_ylabel('Mean Resultant Length')
    ax.set_title('PCAP: Phase Diff Concentration per Bin')
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTDIR / "s2_mrl_all_bins_pcap.png", dpi=150)
    plt.close()

    return report



# SECTION 3: Forward-Reverse Product (PCAP)


def section3_fwd_rev_product(run9, run21, static_run, report):
    print("=" * 70)
    print("SECTION 3: Forward-Reverse Product (PCAP)")
    print("=" * 70)
    report.append("\n# SECTION 3: Forward-Reverse Product (PCAP)\n")

    for name, data in [("Run 9 PCAP", run9), ("Run 21 PCAP", run21), ("Run 1 PCAP (static)", static_run)]:
        report.append(f"\n## {name}")
        product = data["csi_self"] * np.conj(data["csi_peer"])
        prod_phase = np.angle(product)

        self_mrl = np.array([circular_mean_resultant(np.angle(data["csi_self"][:, b])) for b in range(64)])
        peer_mrl = np.array([circular_mean_resultant(np.angle(data["csi_peer"][:, b])) for b in range(64)])
        prod_mrl = np.array([circular_mean_resultant(prod_phase[:, b]) for b in range(64)])

        report.append(f"  Median MRL -- Self: {np.median(self_mrl[ALL_DATA_BINS]):.6f}, "
                     f"Peer: {np.median(peer_mrl[ALL_DATA_BINS]):.6f}, "
                     f"Product: {np.median(prod_mrl[ALL_DATA_BINS]):.6f}")

        # Product phase KS test for all 64 bins
        n_reject = 0
        best_mrl_bin = -1
        best_mrl = 0
        for b in ALL_DATA_BINS:
            pp = prod_phase[:, b]
            ks_stat, ks_p = ks_test_uniform(pp)
            if ks_p < 0.01:
                n_reject += 1
            mrl = prod_mrl[b]
            if mrl > best_mrl:
                best_mrl = mrl
                best_mrl_bin = b

        report.append(f"  Product phase: {n_reject}/56 data bins reject uniform (KS p<0.01)")
        report.append(f"  Best product MRL: {best_mrl:.6f} (bin {best_mrl_bin}, "
                     f"log {get_subcarrier_label(best_mrl_bin):+d})")

    return report



# SECTION 4: Spatial Correlation with Surrogate Testing (PCAP)


def section4_spatial_correlation(run9, run21, odom9, odom21, report):
    print("=" * 70)
    print("SECTION 4: Spatial Correlation (PCAP)")
    print("=" * 70)
    report.append("\n# SECTION 4: Spatial Correlation (PCAP, with surrogate tests)\n")

    TX_POS = np.array([7.50, 5.50])

    for name, data, odom in [("Run 9 PCAP", run9, odom9), ("Run 21 PCAP", run21, odom21)]:
        report.append(f"\n## {name}")
        odom_ts, odom_pos = odom
        csi_ts = data["timestamps"]
        pos_x = np.interp(csi_ts, odom_ts, odom_pos[:, 0])
        pos_y = np.interp(csi_ts, odom_ts, odom_pos[:, 1])
        dist = np.sqrt((pos_x - TX_POS[0])**2 + (pos_y - TX_POS[1])**2)

        report.append(f"- Position range: x=[{pos_x.min():.3f}, {pos_x.max():.3f}], "
                     f"y=[{pos_y.min():.3f}, {pos_y.max():.3f}]")
        report.append(f"- Path length: {np.sum(np.sqrt(np.diff(pos_x)**2 + np.diff(pos_y)**2)):.3f} m")

        product = data["csi_self"] * np.conj(data["csi_peer"])

        # Test ALL 64 data bins with surrogate analysis
        report.append(f"\n### Detrended unwrapped phase vs position (all data bins)")
        report.append(f"{'Bin':>4} {'Log':>5} {'r_x':>8} {'r_y':>8} {'r_dist':>8} "
                     f"{'p_surr':>8} {'sig':>4}")

        significant_bins = []
        all_results = []

        for b in ALL_DATA_BINS:
            pp = np.unwrap(np.angle(product[:, b]))
            trend = np.polyfit(np.arange(len(pp)), pp, 1)
            pp_d = pp - np.polyval(trend, np.arange(len(pp)))

            r_x = np.corrcoef(pp_d, pos_x)[0, 1]
            r_y = np.corrcoef(pp_d, pos_y)[0, 1]
            r_dist = np.corrcoef(pp_d, dist)[0, 1]
            max_r = max(abs(r_x), abs(r_y), abs(r_dist))

            # Surrogate test (200 permutations for speed, focus on promising bins)
            if max_r > 0.3:
                dphi = np.diff(pp)
                surr_max_rs = []
                for _ in range(500):
                    s = np.concatenate([[0], np.cumsum(np.random.permutation(dphi))])
                    t = np.polyfit(np.arange(len(s)), s, 1)
                    sd = s - np.polyval(t, np.arange(len(s)))
                    sr_x = abs(np.corrcoef(sd, pos_x)[0, 1])
                    sr_y = abs(np.corrcoef(sd, pos_y)[0, 1])
                    sr_d = abs(np.corrcoef(sd, dist)[0, 1])
                    surr_max_rs.append(max(sr_x, sr_y, sr_d))
                p_surr = np.mean(np.array(surr_max_rs) >= max_r)
                sig = "***" if p_surr < 0.01 else "**" if p_surr < 0.05 else "*" if p_surr < 0.1 else ""
            else:
                p_surr = 1.0
                sig = ""

            all_results.append((b, r_x, r_y, r_dist, p_surr, sig))
            if p_surr < 0.05:
                significant_bins.append(b)

        # Sort by absolute correlation
        all_results.sort(key=lambda x: -max(abs(x[1]), abs(x[2]), abs(x[3])))
        for b, rx, ry, rd, ps, sig in all_results[:20]:
            report.append(f"  {b:3d} {get_subcarrier_label(b):+4d} {rx:+.4f} {ry:+.4f} "
                         f"{rd:+.4f} {ps:.3f}  {sig}")

        report.append(f"\n  Significant bins (surrogate p<0.05): {len(significant_bins)}/56")
        report.append(f"  Expected by chance: 2.8")
        if significant_bins:
            report.append(f"  Significant bin list: {significant_bins}")

        # Also try wrapped phase (no drift artifact possible)
        report.append(f"\n### Wrapped phase correlation (no unwrapping)")
        best_wrapped_r = 0
        best_wrapped_bin = -1
        for b in ALL_DATA_BINS:
            pp = np.angle(product[:, b])
            r_x = abs(np.corrcoef(pp, pos_x)[0, 1])
            r_y = abs(np.corrcoef(pp, pos_y)[0, 1])
            max_r = max(r_x, r_y)
            if max_r > best_wrapped_r:
                best_wrapped_r = max_r
                best_wrapped_bin = b
        report.append(f"  Best wrapped-phase correlation: {best_wrapped_r:.4f} (bin {best_wrapped_bin})")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (name, data, odom) in zip(axes, [("Run 9", run9, odom9), ("Run 21", run21, odom21)]):
        odom_ts, odom_pos = odom
        pos_x = np.interp(data["timestamps"], odom_ts, odom_pos[:, 0])
        pos_y = np.interp(data["timestamps"], odom_ts, odom_pos[:, 1])
        product = data["csi_self"] * np.conj(data["csi_peer"])

        corrs = []
        for b in ALL_DATA_BINS:
            pp = np.unwrap(np.angle(product[:, b]))
            t = np.polyfit(np.arange(len(pp)), pp, 1)
            pd = pp - np.polyval(t, np.arange(len(pp)))
            r = np.corrcoef(pd, pos_x)[0, 1]
            corrs.append(r)
        ax.bar(ALL_DATA_BINS, corrs, color=['blue' if b in NEXMON30_FFTBIN else 'gray' for b in ALL_DATA_BINS])
        ax.set_xlabel('FFT bin')
        ax.set_ylabel('Correlation with x-position')
        ax.set_title(f'{name} PCAP: Detrended phase vs x-pos')
        ax.axhline(0, color='black', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(OUTDIR / "s4_spatial_corr_pcap.png", dpi=150)
    plt.close()

    return report



# SECTION 5: Spectral Analysis (PCAP)


def section5_spectral(run9, run21, static_run, report):
    print("=" * 70)
    print("SECTION 5: Spectral Analysis (PCAP)")
    print("=" * 70)
    report.append("\n# SECTION 5: Spectral Analysis (PCAP)\n")

    expected_doppler_1way = 0.05 / LAMBDA
    expected_doppler_2way = 2 * expected_doppler_1way
    report.append(f"Expected Doppler: {expected_doppler_1way:.2f} Hz (1-way), {expected_doppler_2way:.2f} Hz (2-way)")

    for name, data in [("Run 9 PCAP (moving)", run9), ("Run 21 PCAP (moving)", run21),
                        ("Run 1 PCAP (static)", static_run)]:
        report.append(f"\n## {name}")
        dt = np.mean(np.diff(data["timestamps"]))
        fs = 1.0 / dt
        report.append(f"- Sampling rate: {fs:.1f} Hz")

        product = data["csi_self"] * np.conj(data["csi_peer"])
        N = product.shape[0]

        # Check all 64 data bins for Doppler
        best_snr = 0
        best_bin = -1
        best_freq = 0

        for b in ALL_DATA_BINS:
            pp = np.unwrap(np.angle(product[:, b]))
            pp -= pp.mean()
            nperseg = min(1024, N // 2)
            freqs, psd = signal.welch(pp, fs=fs, nperseg=nperseg)
            band = (freqs > 0.3) & (freqs < 5.0)
            if np.any(band):
                noise = np.median(psd)
                peak = np.max(psd[band])
                snr = peak / noise if noise > 0 else 0
                if snr > best_snr:
                    best_snr = snr
                    best_bin = b
                    best_freq = freqs[band][np.argmax(psd[band])]

        report.append(f"- Best Doppler SNR: {best_snr:.2f} at {best_freq:.2f} Hz (bin {best_bin})")

    # Spectrogram comparison: PCAP run 9 vs static
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    test_bins = [NEXMON30_FFTBIN[0], NEXMON30_FFTBIN[14], NEXMON30_FFTBIN[20]]
    for col, b in enumerate(test_bins):
        for row, (name, data) in enumerate([("Run 9 PCAP", run9), ("Run 1 PCAP (static)", static_run)]):
            ax = axes[row, col]
            product = data["csi_self"] * np.conj(data["csi_peer"])
            pp = np.unwrap(np.angle(product[:, b]))
            pp -= pp.mean()
            dt = np.mean(np.diff(data["timestamps"]))
            fs = 1.0 / dt
            nperseg = min(256, len(pp) // 4)
            f, t, Sxx = signal.spectrogram(pp, fs=fs, nperseg=nperseg, noverlap=nperseg//2)
            axes[row, col].pcolormesh(t, f, 10*np.log10(Sxx+1e-20), shading='gouraud', cmap='jet')
            axes[row, col].axhline(expected_doppler_1way, color='white', ls='--', alpha=0.7)
            axes[row, col].set_ylim(0, 10)
            axes[row, col].set_xlabel('Time (s)')
            axes[row, col].set_ylabel('Freq (Hz)')
            axes[row, col].set_title(f'{name}: bin {b}')
    plt.tight_layout()
    plt.savefig(OUTDIR / "s5_spectrogram_pcap.png", dpi=150)
    plt.close()

    return report



# SECTION 6: Covariance Eigenvalues (PCAP)


def section6_covariance(run9, run21, report):
    print("=" * 70)
    print("SECTION 6: Covariance Eigenvalues (PCAP)")
    print("=" * 70)
    report.append("\n# SECTION 6: Covariance Eigenvalues (PCAP)\n")

    for name, data in [("Run 9 PCAP", run9), ("Run 21 PCAP", run21)]:
        report.append(f"\n## {name}")
        product = data["csi_self"] * np.conj(data["csi_peer"])
        N = product.shape[0]

        # Test with ALL data bins (56) vs mapped 30
        for label, bins in [("nexmon30 (30 bins)", NEXMON30_FFTBIN),
                             ("all_data (56 bins)", ALL_DATA_BINS)]:
            mapped = product[:, bins]
            R = (mapped.T.conj() @ mapped) / N
            eigs = np.sort(np.abs(np.linalg.eigvalsh(R)))[::-1]
            report.append(f"\n  ### {label}")
            report.append(f"  - Top 5 eigenvalues: {', '.join(f'{e:.2e}' for e in eigs[:5])}")
            report.append(f"  - Ratio 1st/2nd: {eigs[0]/eigs[1]:.2f}")
            report.append(f"  - Ratio 1st/last: {eigs[0]/eigs[-1]:.2f}")
            report.append(f"  - Effective rank (>1% of max): {np.sum(eigs > 0.01*eigs[0])}")

    # Plot eigenvalue decay: 30 vs 56 subcarriers
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (label, bins) in zip(axes, [("nexmon30", NEXMON30_FFTBIN), ("all_data (56)", ALL_DATA_BINS)]):
        for name, data, color in [("Run 9", run9, 'blue'), ("Run 21", run21, 'red')]:
            product = data["csi_self"] * np.conj(data["csi_peer"])
            mapped = product[:, bins]
            R = (mapped.T.conj() @ mapped) / mapped.shape[0]
            eigs = np.sort(np.abs(np.linalg.eigvalsh(R)))[::-1]
            ax.semilogy(eigs / eigs[0], 'o-', label=name, color=color, markersize=3)
        ax.set_xlabel('Eigenvalue index')
        ax.set_ylabel('Normalized eigenvalue')
        ax.set_title(f'PCAP: {label}')
        ax.legend()
        ax.grid(True)
    plt.tight_layout()
    plt.savefig(OUTDIR / "s6_eigenvalues_pcap.png", dpi=150)
    plt.close()

    return report



# SECTION 7: Subcarrier Sweep -- which bins are best?


def section7_subcarrier_sweep(run9, odom9, report):
    print("=" * 70)
    print("SECTION 7: Full 64-bin Subcarrier Sweep (PCAP)")
    print("=" * 70)
    report.append("\n# SECTION 7: Full 64-Bin Subcarrier Quality Sweep (PCAP)\n")

    odom_ts, odom_pos = odom9
    csi_ts = run9["timestamps"]
    pos_x = np.interp(csi_ts, odom_ts, odom_pos[:, 0])
    pos_y = np.interp(csi_ts, odom_ts, odom_pos[:, 1])
    TX_POS = np.array([7.50, 5.50])
    dist = np.sqrt((pos_x - TX_POS[0])**2 + (pos_y - TX_POS[1])**2)

    product = run9["csi_self"] * np.conj(run9["csi_peer"])
    dt = np.mean(np.diff(csi_ts))
    fs = 1.0 / dt

    report.append(f"{'Bin':>4} {'Log':>5} {'Type':>6} {'PhStd':>7} {'MRL':>8} "
                 f"{'ProdMRL':>8} {'r_x':>7} {'r_y':>7} {'DoppSNR':>8} {'Mag':>7}")

    bin_stats = []
    for b in range(64):
        logical = get_subcarrier_label(b)
        btype = "NULL" if b in NULL_FFTSHIFT else ("MAP30" if b in NEXMON30_FFTBIN else "EXTRA")

        mag_mean = np.abs(run9["csi_self"][:, b]).mean()
        ph_std = np.angle(run9["csi_self"][:, b]).std()

        # Individual channel MRL
        dp = np.angle(np.exp(1j * np.diff(np.angle(run9["csi_self"][:, b]))))
        mrl = circular_mean_resultant(dp)

        # Product MRL
        pp = np.angle(product[:, b])
        prod_mrl = circular_mean_resultant(pp)

        # Spatial correlation (detrended unwrapped)
        pp_u = np.unwrap(pp)
        trend = np.polyfit(np.arange(len(pp_u)), pp_u, 1)
        pp_d = pp_u - np.polyval(trend, np.arange(len(pp_u)))
        r_x = np.corrcoef(pp_d, pos_x)[0, 1] if ph_std > 0 else 0
        r_y = np.corrcoef(pp_d, pos_y)[0, 1] if ph_std > 0 else 0

        # Doppler SNR
        if ph_std > 0:
            nperseg = min(1024, len(pp_u) // 2)
            freqs, psd = signal.welch(pp_u - pp_u.mean(), fs=fs, nperseg=nperseg)
            band = (freqs > 0.3) & (freqs < 5.0)
            noise = np.median(psd)
            doppler_snr = np.max(psd[band]) / noise if np.any(band) and noise > 0 else 0
        else:
            doppler_snr = 0

        bin_stats.append({
            'bin': b, 'logical': logical, 'type': btype,
            'ph_std': ph_std, 'mrl': mrl, 'prod_mrl': prod_mrl,
            'r_x': r_x, 'r_y': r_y, 'doppler_snr': doppler_snr, 'mag': mag_mean
        })

        report.append(f"  {b:3d} {logical:+4d} {btype:>6} {ph_std:.4f} {mrl:.5f} "
                     f"{prod_mrl:.5f} {r_x:+.4f} {r_y:+.4f} {doppler_snr:8.1f} {mag_mean:7.1f}")

    # Identify the best non-null, non-mapped bins
    extra_bins = [s for s in bin_stats if s['type'] == 'EXTRA']
    extra_bins.sort(key=lambda x: -x['mrl'])
    report.append(f"\n### Best UNMAPPED data bins (not in nexmon30, not null):")
    report.append(f"  {len(extra_bins)} extra bins available")
    for s in extra_bins[:10]:
        report.append(f"  bin {s['bin']:2d} (log {s['logical']:+3d}): MRL={s['mrl']:.5f}, "
                     f"r_x={s['r_x']:+.4f}, prod_MRL={s['prod_mrl']:.5f}")

    # Compare mapped vs extra bins
    mapped_mrls = [s['mrl'] for s in bin_stats if s['type'] == 'MAP30']
    extra_mrls = [s['mrl'] for s in bin_stats if s['type'] == 'EXTRA']
    report.append(f"\n### Mapped vs Extra bins:")
    report.append(f"  Mapped (30): mean MRL = {np.mean(mapped_mrls):.6f}, max = {np.max(mapped_mrls):.6f}")
    report.append(f"  Extra ({len(extra_mrls)}): mean MRL = {np.mean(extra_mrls):.6f}, max = {np.max(extra_mrls):.6f}")
    t_stat, t_pval = stats.ttest_ind(mapped_mrls, extra_mrls)
    report.append(f"  t-test: t={t_stat:.3f}, p={t_pval:.4f}")

    # Plot: bar chart of MRL for all 64 bins, colored by type
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))
    colors = {'NULL': 'gray', 'MAP30': 'blue', 'EXTRA': 'orange'}
    for s in bin_stats:
        axes[0].bar(s['bin'], s['mrl'], color=colors[s['type']], alpha=0.7)
    axes[0].set_xlabel('FFT bin')
    axes[0].set_ylabel('Phase diff MRL')
    axes[0].set_title('PCAP Run 9: Phase Concentration by Bin (gray=null, blue=mapped30, orange=unmapped)')

    for s in bin_stats:
        axes[1].bar(s['bin'], abs(s['r_x']), color=colors[s['type']], alpha=0.7)
    axes[1].set_xlabel('FFT bin')
    axes[1].set_ylabel('|Correlation with x-pos|')
    axes[1].set_title('Spatial Correlation by Bin')

    plt.tight_layout()
    plt.savefig(OUTDIR / "s7_subcarrier_sweep_pcap.png", dpi=150)
    plt.close()

    return report



# SECTION 8: Cross-run comparison (PCAP)


def section8_cross_run(report):
    print("=" * 70)
    print("SECTION 8: Cross-Run Comparison (PCAP)")
    print("=" * 70)
    report.append("\n# SECTION 8: Cross-Run Comparison (PCAP)\n")

    run_dir = BASE / "data" / "nexmon" / "20260317"
    runs_to_check = [6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]
    stats_list = []

    for r in runs_to_check:
        pcap_path = run_dir / f"run_{r}" / f"20260317_csi_run_{r}.pcap"
        if not pcap_path.exists():
            continue
        try:
            data = read_pcap(str(pcap_path))
        except Exception as e:
            print(f"  Failed to load run_{r} pcap: {e}")
            continue

        if data['n_packets'] < 100:
            continue

        product = data["csi_self"] * np.conj(data["csi_peer"])
        mapped = product[:, NEXMON30_FFTBIN]
        phase = np.angle(mapped)
        dphi = np.angle(np.exp(1j * np.diff(phase, axis=0)))
        mrl_vals = [circular_mean_resultant(dphi[:, s]) for s in range(30)]

        # Also test ALL 56 data bins
        all_mapped = product[:, ALL_DATA_BINS]
        all_dphi = np.angle(np.exp(1j * np.diff(np.angle(all_mapped), axis=0)))
        all_mrl = [circular_mean_resultant(all_dphi[:, s]) for s in range(56)]

        stats_list.append({
            'run': r,
            'n_packets': data['n_packets'],
            'phase_std': phase.std(),
            'mrl_30_mean': np.mean(mrl_vals),
            'mrl_30_max': np.max(mrl_vals),
            'mrl_56_mean': np.mean(all_mrl),
            'mrl_56_max': np.max(all_mrl),
            'rssi': data['rssi_self'].mean(),
        })

    report.append(f"{'Run':>4} {'Pkts':>6} {'PhStd':>7} {'MRL30m':>8} {'MRL30x':>8} "
                 f"{'MRL56m':>8} {'MRL56x':>8} {'RSSI':>6}")
    for s in stats_list:
        report.append(f"  {s['run']:3d} {s['n_packets']:5d} {s['phase_std']:.4f} "
                     f"{s['mrl_30_mean']:.5f} {s['mrl_30_max']:.5f} "
                     f"{s['mrl_56_mean']:.5f} {s['mrl_56_max']:.5f} {s['rssi']:.1f}")

    # Plot
    if stats_list:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        runs = [s['run'] for s in stats_list]
        ax = axes[0]
        ax.bar(np.arange(len(runs)) - 0.2, [s['mrl_30_mean'] for s in stats_list], 0.4,
               label='nexmon30 mean MRL', color='blue', alpha=0.7)
        ax.bar(np.arange(len(runs)) + 0.2, [s['mrl_56_mean'] for s in stats_list], 0.4,
               label='all56 mean MRL', color='orange', alpha=0.7)
        ax.set_xticks(range(len(runs)))
        ax.set_xticklabels([str(r) for r in runs], fontsize=8)
        ax.set_xlabel('Run')
        ax.set_ylabel('Mean MRL')
        ax.set_title('PCAP: Mean MRL (30 vs 56 subcarriers)')
        ax.legend()

        ax = axes[1]
        ax.bar(np.arange(len(runs)) - 0.2, [s['mrl_30_max'] for s in stats_list], 0.4,
               label='nexmon30 max MRL', color='blue', alpha=0.7)
        ax.bar(np.arange(len(runs)) + 0.2, [s['mrl_56_max'] for s in stats_list], 0.4,
               label='all56 max MRL', color='orange', alpha=0.7)
        ax.set_xticks(range(len(runs)))
        ax.set_xticklabels([str(r) for r in runs], fontsize=8)
        ax.set_xlabel('Run')
        ax.set_ylabel('Max MRL')
        ax.set_title('PCAP: Max MRL (30 vs 56 subcarriers)')
        ax.legend()

        plt.tight_layout()
        plt.savefig(OUTDIR / "s8_cross_run_pcap.png", dpi=150)
        plt.close()

    return report



# SECTION 9: Alternative subcarrier sets


def section9_alternative_subcarriers(run9, odom9, report):
    print("=" * 70)
    print("SECTION 9: Alternative Subcarrier Sets (PCAP)")
    print("=" * 70)
    report.append("\n# SECTION 9: Alternative Subcarrier Sets\n")

    odom_ts, odom_pos = odom9
    csi_ts = run9["timestamps"]
    pos_x = np.interp(csi_ts, odom_ts, odom_pos[:, 0])
    product = run9["csi_self"] * np.conj(run9["csi_peer"])

    # Compute per-bin quality metrics
    bin_quality = {}
    for b in ALL_DATA_BINS:
        dp = np.angle(np.exp(1j * np.diff(np.angle(run9["csi_self"][:, b]))))
        mrl = circular_mean_resultant(dp)

        pp = np.unwrap(np.angle(product[:, b]))
        trend = np.polyfit(np.arange(len(pp)), pp, 1)
        pp_d = pp - np.polyval(trend, np.arange(len(pp)))
        r_x = abs(np.corrcoef(pp_d, pos_x)[0, 1])

        bin_quality[b] = {'mrl': mrl, 'r_x': r_x}

    # Define candidate subcarrier sets
    # 1. nexmon30 (current default)
    # 2. All 56 data bins
    # 3. Top-30 by MRL
    # 4. Top-30 by spatial correlation
    # 5. Only even carriers (every other)
    # 6. Only odd carriers
    # 7. Low-frequency carriers (near DC, logical -14 to +14)
    # 8. High-frequency carriers (away from DC)
    # 9. Contiguous best block of 30
    # 10. No null-adjacent carriers

    sorted_by_mrl = sorted(ALL_DATA_BINS, key=lambda b: -bin_quality[b]['mrl'])
    sorted_by_rx = sorted(ALL_DATA_BINS, key=lambda b: -bin_quality[b]['r_x'])

    null_adjacent = set()
    for nc in NULL_FFTSHIFT:
        for adj in [nc-1, nc+1]:
            if 0 <= adj < 64 and adj not in NULL_FFTSHIFT:
                null_adjacent.add(adj)
    no_null_adj = [b for b in ALL_DATA_BINS if b not in null_adjacent]

    low_freq = [b for b in ALL_DATA_BINS if abs(get_subcarrier_label(b)) <= 14]
    high_freq = [b for b in ALL_DATA_BINS if abs(get_subcarrier_label(b)) > 14]

    sets = {
        'nexmon30': NEXMON30_FFTBIN,
        'all56': ALL_DATA_BINS,
        'top30_mrl': sorted_by_mrl[:30],
        'top30_rx': sorted_by_rx[:30],
        'no_null_adj': no_null_adj[:30] if len(no_null_adj) >= 30 else no_null_adj,
        'low_freq': low_freq,
        'high_freq': high_freq,
        'top20_mrl': sorted_by_mrl[:20],
        'top10_mrl': sorted_by_mrl[:10],
        'top5_mrl': sorted_by_mrl[:5],
    }

    report.append(f"{'Set':>15} {'N':>4} {'MeanMRL':>9} {'MaxMRL':>8} {'MeanRx':>8} "
                 f"{'EigRatio':>9}")

    set_results = []
    for name, bins in sets.items():
        if len(bins) < 2:
            continue
        mapped = product[:, bins]
        dphi = np.angle(np.exp(1j * np.diff(np.angle(mapped), axis=0)))
        mrls = [circular_mean_resultant(dphi[:, s]) for s in range(len(bins))]

        rxs = []
        for s in range(len(bins)):
            pp = np.unwrap(np.angle(mapped[:, s]))
            t = np.polyfit(np.arange(len(pp)), pp, 1)
            pd = pp - np.polyval(t, np.arange(len(pp)))
            rxs.append(abs(np.corrcoef(pd, pos_x)[0, 1]))

        # Eigenvalue ratio
        R = (mapped.T.conj() @ mapped) / mapped.shape[0]
        eigs = np.sort(np.abs(np.linalg.eigvalsh(R)))[::-1]
        eig_ratio = eigs[0] / eigs[1]

        set_results.append({
            'name': name, 'n': len(bins),
            'mean_mrl': np.mean(mrls), 'max_mrl': np.max(mrls),
            'mean_rx': np.mean(rxs), 'eig_ratio': eig_ratio
        })

        report.append(f"  {name:>13} {len(bins):3d} {np.mean(mrls):.6f} {np.max(mrls):.5f} "
                     f"{np.mean(rxs):.5f} {eig_ratio:9.2f}")

    report.append(f"\n### Top-30 by MRL bins:")
    report.append(f"  {sorted_by_mrl[:30]}")
    report.append(f"  Logical carriers: {[get_subcarrier_label(b) for b in sorted_by_mrl[:30]]}")

    report.append(f"\n### Bins adjacent to null carriers (excluded in no_null_adj):")
    report.append(f"  {sorted(null_adjacent)}")
    report.append(f"  Logical: {[get_subcarrier_label(b) for b in sorted(null_adjacent)]}")

    # Plot
    fig, ax = plt.subplots(figsize=(12, 6))
    names = [s['name'] for s in set_results]
    mean_mrls = [s['mean_mrl'] for s in set_results]
    ax.barh(range(len(names)), mean_mrls, tick_label=names)
    ax.set_xlabel('Mean MRL')
    ax.set_title('PCAP Run 9: Mean Phase Diff MRL by Subcarrier Set')
    plt.tight_layout()
    plt.savefig(OUTDIR / "s9_subcarrier_sets_pcap.png", dpi=150)
    plt.close()

    return report



# SECTION 10: Timestamp impact analysis


def section10_timestamp_impact(pcap9, json9, odom9, report):
    print("=" * 70)
    print("SECTION 10: Timestamp Impact on Position Mapping")
    print("=" * 70)
    report.append("\n# SECTION 10: Timestamp Impact (PCAP vs JSON)\n")
    report.append("The key difference between pcap and json is timestamps.\n"
                  "PCAP uses kernel timestamps; JSON uses Python datetime.now().\n"
                  "Does the timestamp difference affect position interpolation enough to matter?")

    odom_ts, odom_pos = odom9
    product = pcap9["csi_self"] * np.conj(pcap9["csi_peer"])

    # PCAP timestamps -> positions
    ts_pcap = pcap9["timestamps"]
    pos_x_pcap = np.interp(ts_pcap, odom_ts, odom_pos[:, 0])
    pos_y_pcap = np.interp(ts_pcap, odom_ts, odom_pos[:, 1])

    # JSON timestamps -> positions (using same CSI data via product)
    n_common = min(pcap9["n_packets"], json9["n_packets"])
    ts_json = json9["timestamps"][:n_common]
    pos_x_json = np.interp(ts_json, odom_ts, odom_pos[:, 0])
    pos_y_json = np.interp(ts_json, odom_ts, odom_pos[:, 1])

    # Position error from timestamp drift
    pos_diff_x = pos_x_pcap[:n_common] - pos_x_json
    pos_diff_y = pos_y_pcap[:n_common] - pos_y_json
    pos_diff = np.sqrt(pos_diff_x**2 + pos_diff_y**2)

    report.append(f"\n### Position mapping error from timestamp drift:")
    report.append(f"- Max position error: {pos_diff.max():.4f} m")
    report.append(f"- Mean position error: {pos_diff.mean():.4f} m")
    report.append(f"- Error at end: {pos_diff[-1]:.4f} m")
    report.append(f"- Fraction of wavelength at end: {pos_diff[-1]/LAMBDA:.2f} lambda")

    # Does using PCAP timestamps change the spatial correlation?
    report.append(f"\n### Spatial correlation comparison:")
    for b in NEXMON30_FFTBIN[:5] + [NEXMON30_FFTBIN[14]]:
        pp = np.unwrap(np.angle(product[:n_common, b]))
        trend = np.polyfit(np.arange(len(pp)), pp, 1)
        pp_d = pp - np.polyval(trend, np.arange(len(pp)))

        r_pcap = np.corrcoef(pp_d, pos_x_pcap[:n_common])[0, 1]
        r_json = np.corrcoef(pp_d, pos_x_json)[0, 1]
        report.append(f"  bin {b:2d}: r_pcap={r_pcap:+.4f}, r_json={r_json:+.4f}, "
                     f"diff={abs(r_pcap-r_json):.4f}")

    # Phase error from position error
    report.append(f"\n### Expected phase error from position misalignment:")
    phase_error = 4 * np.pi * pos_diff / LAMBDA
    report.append(f"- Max phase error: {phase_error.max():.2f} rad ({phase_error.max()/(2*np.pi):.1f} cycles)")
    report.append(f"- Mean phase error: {phase_error.mean():.2f} rad")
    report.append(f"- At end: {phase_error[-1]:.2f} rad ({phase_error[-1]/(2*np.pi):.1f} cycles)")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].plot(ts_pcap[:n_common] - ts_pcap[0], pos_diff * 100, '-', linewidth=0.5)
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel('Position error (cm)')
    axes[0].set_title('Position error: PCAP vs JSON timestamps')

    axes[1].plot(pos_x_pcap[:200], label='PCAP timestamps', linewidth=1)
    axes[1].plot(pos_x_json[:200], '--', label='JSON timestamps', linewidth=1)
    axes[1].set_xlabel('Packet index')
    axes[1].set_ylabel('x position (m)')
    axes[1].set_title('Position mapping (first 200 packets)')
    axes[1].legend()

    axes[2].plot(ts_pcap[:n_common] - ts_pcap[0], phase_error / (2*np.pi), '-', linewidth=0.5)
    axes[2].set_xlabel('Time (s)')
    axes[2].set_ylabel('Phase error (cycles)')
    axes[2].set_title('Expected phase error from timestamp drift')

    plt.tight_layout()
    plt.savefig(OUTDIR / "s10_timestamp_impact.png", dpi=150)
    plt.close()

    return report



# MAIN


def main():
    report = ["# Deep CSI Investigation: PCAP Edition with JSON Comparison",
              "# Independent analysis of CYW43455 phase quality from raw pcap data",
              ""]

    data_dir = BASE / "data" / "nexmon" / "20260317"

    # Load PCAP data
    print("Loading PCAP data...")
    pcap9 = read_pcap(str(data_dir / "run_9" / "20260317_csi_run_9.pcap"))
    pcap21 = read_pcap(str(data_dir / "run_21" / "20260317_csi_run_21.pcap"))
    pcap1 = read_pcap(str(data_dir / "run_1" / "20260317_csi_run_1.pcap"))
    print(f"  Run 9 PCAP: {pcap9['n_packets']} packets")
    print(f"  Run 21 PCAP: {pcap21['n_packets']} packets")
    print(f"  Run 1 PCAP (static): {pcap1['n_packets']} packets")

    # Load JSON data for comparison
    print("Loading JSON data...")
    json9 = read_nexmon_json(str(data_dir / "run_9" / "20260317_csi_run_9.json"))
    print(f"  Run 9 JSON: {json9['n_packets']} packets")

    # Load odometry
    print("Loading odometry...")
    odom9 = read_odometry(str(data_dir / "run_9" / "20260317_odometry_run_9.csv"))
    odom21 = read_odometry(str(data_dir / "run_21" / "20260317_odometry_run_21.csv"))

    # Run all sections
    report = section0_json_vs_pcap(json9, pcap9, report)
    report = section1_raw_inspection(pcap9, pcap21, report)
    report = section2_phase_differences(pcap9, pcap21, pcap1, report)
    report = section3_fwd_rev_product(pcap9, pcap21, pcap1, report)
    report = section4_spatial_correlation(pcap9, pcap21, odom9, odom21, report)
    report = section5_spectral(pcap9, pcap21, pcap1, report)
    report = section6_covariance(pcap9, pcap21, report)
    report = section7_subcarrier_sweep(pcap9, odom9, report)
    report = section8_cross_run(report)
    report = section9_alternative_subcarriers(pcap9, odom9, report)
    report = section10_timestamp_impact(pcap9, json9, odom9, report)

    # Write report
    report_path = OUTDIR / "investigation_report_pcap.txt"
    with open(report_path, 'w') as f:
        f.write('\n'.join(report))
    print(f"\nReport: {report_path}")
    print(f"Figures: {OUTDIR}/")


if __name__ == "__main__":
    main()
