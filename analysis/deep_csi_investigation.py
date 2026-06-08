#!/usr/bin/env python3
"""
Deep CSI Investigation: Independent analysis of CYW43455 phase quality
for SAR-based AoA estimation.

Covers: raw CSI inspection, phase difference analysis, forward-reverse products,
spatial correlation, spectral analysis, covariance eigenvalues, cross-subcarrier
coherence, Intel 5300 comparison, lucky run investigation, and alternative processing.

Output: results/deep_csi_investigation/
"""

import json, base64, struct, os, sys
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
OUTDIR = BASE / "results" / "deep_csi_investigation"
OUTDIR.mkdir(parents=True, exist_ok=True)

LAMBDA = 0.0585  # 5 GHz wavelength in meters
FC = 5.785e9      # center frequency (channel 157)

# CSI readers

def read_nexmon_json(filepath):
    """Read Nexmon JSON CSI file. Returns dict with metadata and per-packet CSI arrays."""
    with open(filepath) as f:
        data = json.load(f)

    # Support both key conventions: meta/metadata, channel_packets/packets
    metadata = data.get("meta", data.get("metadata", {}))
    layout = metadata.get("csi_encoding", {}).get("layout", "interleaved_iq")
    # For seemoo_re_im and interleaved_iq: no swap. For interleaved_re_im: swap.
    swap = (layout == "interleaved_re_im")

    packets = data.get("channel_packets", data.get("packets", {}))
    timestamps = []
    csi_self_all = []
    csi_peer_all = []
    rssi_self_all = []
    rssi_peer_all = []

    for key in sorted(packets.keys(), key=lambda x: int(x)):
        pkt = packets[key]
        timestamps.append(pkt["timestamp"])
        rssi_self_all.append(pkt.get("rssi_self", -99))
        rssi_peer_all.append(pkt.get("rssi_peer", -99))

        for field, out_list in [("csi_self_iq_b64", csi_self_all), ("csi_peer_iq_b64", csi_peer_all)]:
            raw = base64.b64decode(pkt[field])
            iq = np.frombuffer(raw, dtype=np.int16)  # 128 values = 64 subcarriers * 2
            if swap:
                re = iq[1::2].astype(np.float64)
                im = iq[0::2].astype(np.float64)
            else:
                re = iq[0::2].astype(np.float64)
                im = iq[1::2].astype(np.float64)
            csi = re + 1j * im
            out_list.append(csi)

    return {
        "timestamps": np.array(timestamps),
        "csi_self": np.array(csi_self_all),   # shape (N_packets, 64)
        "csi_peer": np.array(csi_peer_all),
        "rssi_self": np.array(rssi_self_all),
        "rssi_peer": np.array(rssi_peer_all),
        "layout": layout,
        "n_packets": len(timestamps),
    }


def read_odometry(filepath):
    """Read odometry CSV. Returns timestamps, positions."""
    import csv
    with open(filepath) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    ts = np.array([float(r["sec"]) + float(r["nanosec"]) * 1e-9 for r in rows])
    pos = np.array([[float(r["pos_x"]), float(r["pos_y"]), float(r["pos_z"])] for r in rows])
    return ts, pos


def read_intel_dat(filepath, max_packets=5000):
    """Read Intel 5300 .dat binary CSI file.
    Returns complex CSI array (N_packets, 30) and timestamps.
    """
    BITS_PER_COMPONENT = 8
    PADDING_BITS = 3
    N_SC = 30

    with open(filepath, 'rb') as f:
        raw = f.read()

    csi_list = []
    ts_list = []
    pos = 0
    count = 0

    while pos < len(raw) - 4 and count < max_packets:
        if pos + 2 > len(raw):
            break
        field_len = struct.unpack('<H', raw[pos:pos+2])[0]
        if field_len == 0 or pos + 2 + field_len > len(raw):
            break

        pkt = raw[pos+2:pos+2+field_len]
        pos += 2 + field_len

        if len(pkt) < 38 + 1:
            continue

        # Extract timestamp (bytes 0-7, little-endian uint64)
        timestamp = struct.unpack('<Q', pkt[0:8])[0]

        # CSI payload starts at offset 38
        payload = pkt[38:]
        if len(payload) < 166:
            continue

        # Bit-level extraction
        bits = ''.join(format(b, '08b') for b in payload)
        csi = np.zeros(N_SC, dtype=complex)
        bit_idx = 0

        for sc in range(N_SC):
            if sc > 0 and sc % 10 == 0:  # padding every 10 subcarriers (group of 30)
                bit_idx += PADDING_BITS

            # Extract real (8 bits, signed)
            if bit_idx + 2 * BITS_PER_COMPONENT > len(bits):
                break
            re_bits = bits[bit_idx:bit_idx + BITS_PER_COMPONENT]
            bit_idx += BITS_PER_COMPONENT
            im_bits = bits[bit_idx:bit_idx + BITS_PER_COMPONENT]
            bit_idx += BITS_PER_COMPONENT

            re = int(re_bits, 2)
            im = int(im_bits, 2)
            if re >= 128: re -= 256
            if im >= 128: im -= 256
            csi[sc] = complex(re, im)

        csi_list.append(csi)
        ts_list.append(timestamp)
        count += 1

    return np.array(csi_list), np.array(ts_list, dtype=np.float64)


# Nexmon30 subcarrier map (fftshifted indices into 64-point FFT)
# Logical carriers: -28,-26,-24,...,-4,-2,-1,+1,+3,+5,...,+27,+28
# After fftshift, logical carrier k maps to FFT bin (k + 32) % 64
NEXMON30_LOGICAL = [-28,-26,-24,-22,-20,-18,-16,-14,-12,-10,
                    -8,-6,-4,-2,-1,
                    +1,+3,+5,+7,+9,
                    +11,+13,+15,+17,+19,+21,+23,+25,+27,+28]
NEXMON30_FFTBIN = [(k + 32) % 64 for k in NEXMON30_LOGICAL]

# Null carrier fftshift indices (logical 0, ±1, ±2, ±3)
NULL_LOGICAL = [0, 1, 2, 3, -1, -2, -3]
NULL_FFTBIN = [(k + 32) % 64 for k in NULL_LOGICAL]


def get_subcarrier_label(fft_bin):
    """Convert fftshifted bin to logical carrier index."""
    return (fft_bin - 32) if fft_bin >= 32 else (fft_bin - 32)


# Analysis Functions

def ks_test_uniform(phases):
    """KS test against uniform[-pi, pi]."""
    # Normalize to [0, 1]
    u = (phases + np.pi) / (2 * np.pi)
    stat, pval = stats.kstest(u, 'uniform')
    return stat, pval


def anderson_darling_uniform(phases):
    """Anderson-Darling test against uniform distribution."""
    u = (phases + np.pi) / (2 * np.pi)
    result = stats.anderson(u, dist='norm')  # AD for uniform not directly available
    # Use KS as primary, AD as supplementary
    return result.statistic, result.critical_values


def rayleigh_test(phases):
    """Rayleigh test for circular uniformity. Returns R-bar and p-value."""
    n = len(phases)
    C = np.sum(np.cos(phases))
    S = np.sum(np.sin(phases))
    R = np.sqrt(C**2 + S**2)
    Rbar = R / n
    # Rayleigh test statistic
    Z = n * Rbar**2
    # p-value approximation
    pval = np.exp(-Z) * (1 + (2*Z - Z**2) / (4*n) - (24*Z - 132*Z**2 + 76*Z**3 - 9*Z**4) / (288*n**2))
    pval = max(0, min(1, pval))
    return Rbar, Z, pval


def circular_mean_resultant(phases):
    """Mean resultant length (0=uniform, 1=concentrated)."""
    return np.abs(np.mean(np.exp(1j * phases)))


def phase_unwrap_centered(phases):
    """Unwrap phases and remove mean."""
    unwrapped = np.unwrap(phases)
    unwrapped -= unwrapped[0]
    return unwrapped



# SECTION 1: Raw CSI Inspection


def section1_raw_inspection(run9, run21, report):
    print("=" * 70)
    print("SECTION 1: Raw CSI Inspection")
    print("=" * 70)

    report.append("\n# SECTION 1: Raw CSI Inspection\n")

    for name, data in [("run_9 (good, 1.7 deg)", run9), ("run_21 (bad)", run21)]:
        report.append(f"\n## {name}")
        report.append(f"- Packets: {data['n_packets']}")
        report.append(f"- Duration: {data['timestamps'][-1] - data['timestamps'][0]:.1f} s")
        report.append(f"- Layout: {data['layout']}")

        csi = data["csi_self"]  # (N, 64)
        mag = np.abs(csi)
        phase = np.angle(csi)

        report.append(f"- Mean magnitude per bin: min={mag.mean(0).min():.1f}, max={mag.mean(0).max():.1f}")
        report.append(f"- Phase std per bin: min={phase.std(0).min():.4f}, max={phase.std(0).max():.4f}")

        # Find DC carrier (bin 32 after fftshift)
        dc_mag = mag[:, 32].mean()
        dc_phase_std = phase[:, 32].std()
        report.append(f"- DC carrier (bin 32): mean_mag={dc_mag:.1f}, phase_std={dc_phase_std:.6f}")

        # Phase std for each of the 64 bins
        phase_stds = phase.std(axis=0)
        # Identify any bins with significantly lower phase noise than uniform (std ~ 1.81)
        uniform_std = np.pi / np.sqrt(3)  # ~1.814
        low_noise_bins = np.where(phase_stds < 0.9 * uniform_std)[0]
        report.append(f"- Uniform[-pi,pi] expected std: {uniform_std:.4f}")
        report.append(f"- Bins with phase_std < 90% of uniform: {list(low_noise_bins)}")
        for b in low_noise_bins:
            report.append(f"  bin {b} (logical {get_subcarrier_label(b)}): "
                         f"phase_std={phase_stds[b]:.4f}, mean_mag={mag[:,b].mean():.1f}")

    # Plot: magnitude and phase time series for select subcarriers
    fig, axes = plt.subplots(4, 2, figsize=(16, 12))
    for col, (name, data) in enumerate([("Run 9 (good)", run9), ("Run 21 (bad)", run21)]):
        csi = data["csi_self"]
        t = data["timestamps"] - data["timestamps"][0]
        bins_to_show = [4, 16, 32, 48]  # sample across spectrum
        for row, b in enumerate(bins_to_show):
            ax = axes[row, col]
            ax.plot(t[:500], np.angle(csi[:500, b]), '.', markersize=1, alpha=0.5)
            ax.set_ylabel(f'Phase bin {b}\n(logical {get_subcarrier_label(b)})')
            ax.set_ylim(-np.pi, np.pi)
            if row == 0:
                ax.set_title(name)
            if row == 3:
                ax.set_xlabel('Time (s)')
    plt.tight_layout()
    plt.savefig(OUTDIR / "s1_phase_timeseries.png", dpi=150)
    plt.close()

    # Plot: all 64 bins phase std comparison
    fig, ax = plt.subplots(figsize=(14, 5))
    phase_stds_9 = np.angle(run9["csi_self"]).std(axis=0)
    phase_stds_21 = np.angle(run21["csi_self"]).std(axis=0)
    x = np.arange(64)
    ax.bar(x - 0.2, phase_stds_9, 0.4, label='Run 9 (good)', alpha=0.7)
    ax.bar(x + 0.2, phase_stds_21, 0.4, label='Run 21 (bad)', alpha=0.7)
    ax.axhline(uniform_std, color='red', ls='--', label=f'Uniform std={uniform_std:.3f}')
    ax.set_xlabel('FFT bin (fftshifted)')
    ax.set_ylabel('Phase std (rad)')
    ax.set_title('Phase noise per FFT bin: Run 9 vs Run 21')
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTDIR / "s1_phase_std_all_bins.png", dpi=150)
    plt.close()

    # Magnitude heatmap
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, (name, data) in zip(axes, [("Run 9", run9), ("Run 21", run21)]):
        mag = np.abs(data["csi_self"][:200, :])
        im = ax.imshow(mag.T, aspect='auto', cmap='viridis',
                       extent=[0, 200, 63, 0])
        ax.set_xlabel('Packet index')
        ax.set_ylabel('FFT bin')
        ax.set_title(f'{name} - CSI Magnitude')
        plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(OUTDIR / "s1_magnitude_heatmap.png", dpi=150)
    plt.close()

    return report



# SECTION 2: Phase Difference Analysis


def section2_phase_differences(run9, run21, static_run, report):
    print("=" * 70)
    print("SECTION 2: Phase Difference Analysis")
    print("=" * 70)

    report.append("\n# SECTION 2: Phase Difference Analysis\n")

    for name, data in [("Run 9 (good)", run9), ("Run 21 (bad)", run21), ("Run 1 (static)", static_run)]:
        report.append(f"\n## {name}")
        csi = data["csi_self"]
        phase = np.angle(csi)

        # Inter-packet phase differences
        dphi = np.diff(phase, axis=0)
        # Wrap to [-pi, pi]
        dphi = np.angle(np.exp(1j * dphi))

        report.append(f"\n### Per-subcarrier phase difference statistics (lag=1)")

        best_rbar = 0
        best_bin = -1
        ks_results = []
        rbar_results = []

        for b in range(64):
            dp = dphi[:, b]
            if np.all(dp == 0):
                continue
            ks_stat, ks_pval = ks_test_uniform(dp)
            rbar, Z, ray_pval = rayleigh_test(dp)
            mrl = circular_mean_resultant(dp)
            ks_results.append((b, ks_stat, ks_pval))
            rbar_results.append((b, rbar, ray_pval, mrl))
            if rbar > best_rbar:
                best_rbar = rbar
                best_bin = b

        # Sort by Rayleigh Rbar (highest = most non-uniform)
        rbar_results.sort(key=lambda x: -x[1])
        report.append(f"\nTop 10 bins by mean resultant length (Rbar, higher = more concentrated):")
        for b, rb, rpval, mrl in rbar_results[:10]:
            report.append(f"  bin {b:2d} (logical {get_subcarrier_label(b):+3d}): "
                         f"Rbar={rb:.6f}, Rayleigh_p={rpval:.2e}, MRL={mrl:.6f}")

        # KS test: sort by most significant (lowest p-value but above threshold)
        ks_results.sort(key=lambda x: x[2])
        report.append(f"\nTop 10 bins by KS test (most non-uniform phase diffs):")
        for b, ks, ksp in ks_results[:10]:
            reject = "REJECT uniform" if ksp < 0.01 else "cannot reject uniform"
            report.append(f"  bin {b:2d} (logical {get_subcarrier_label(b):+3d}): "
                         f"KS_stat={ks:.6f}, p={ksp:.2e} -> {reject}")

        # Long lag analysis
        for lag in [1, 10, 50, 100]:
            if lag >= phase.shape[0]:
                continue
            dp_lag = np.angle(np.exp(1j * (phase[lag:, :] - phase[:-lag, :])))
            mrl_lag = np.array([circular_mean_resultant(dp_lag[:, b]) for b in range(64)])
            best_b = np.argmax(mrl_lag)
            report.append(f"\n  Lag {lag}: best MRL = {mrl_lag[best_b]:.6f} (bin {best_b}), "
                         f"median MRL = {np.median(mrl_lag):.6f}")

    # Plot: phase difference distributions for select bins
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    bins_show = [4, 10, 20, 32, 36, 40, 44, 48, 50, 55, 58, 60]
    for idx, b in enumerate(bins_show):
        ax = axes[idx // 4, idx % 4]
        dp9 = np.angle(np.exp(1j * np.diff(np.angle(run9["csi_self"][:, b]))))
        dp21 = np.angle(np.exp(1j * np.diff(np.angle(run21["csi_self"][:, b]))))
        ax.hist(dp9, bins=50, density=True, alpha=0.5, label='Run 9')
        ax.hist(dp21, bins=50, density=True, alpha=0.5, label='Run 21')
        ax.axhline(1/(2*np.pi), color='red', ls='--', alpha=0.5, label='Uniform')
        ax.set_title(f'Bin {b} (log {get_subcarrier_label(b):+d})')
        ax.set_xlim(-np.pi, np.pi)
        if idx == 0:
            ax.legend(fontsize=7)
    plt.suptitle('Phase Difference Distributions (lag=1)', fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTDIR / "s2_phase_diff_distributions.png", dpi=150)
    plt.close()

    # Plot: MRL across all bins for all runs
    fig, ax = plt.subplots(figsize=(14, 5))
    for name, data, color in [("Run 9", run9, 'blue'), ("Run 21", run21, 'red'),
                               ("Run 1 (static)", static_run, 'green')]:
        dp = np.angle(np.exp(1j * np.diff(np.angle(data["csi_self"]), axis=0)))
        mrl = np.array([circular_mean_resultant(dp[:, b]) for b in range(64)])
        ax.plot(np.arange(64), mrl, 'o-', label=name, color=color, markersize=3)
    ax.set_xlabel('FFT bin')
    ax.set_ylabel('Mean Resultant Length')
    ax.set_title('Phase Difference Concentration (MRL) per bin')
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTDIR / "s2_mrl_all_bins.png", dpi=150)
    plt.close()

    return report



# SECTION 3: Forward-Reverse Product Analysis


def section3_fwd_rev_product(run9, run21, static_run, report):
    print("=" * 70)
    print("SECTION 3: Forward-Reverse Product Analysis")
    print("=" * 70)

    report.append("\n# SECTION 3: Forward-Reverse Product Analysis\n")

    for name, data in [("Run 9 (good)", run9), ("Run 21 (bad)", run21), ("Run 1 (static)", static_run)]:
        report.append(f"\n## {name}")
        H_self = data["csi_self"]
        H_peer = data["csi_peer"]

        # Forward-reverse product: H_self * conj(H_peer)
        product = H_self * np.conj(H_peer)
        prod_phase = np.angle(product)
        prod_mag = np.abs(product)

        report.append(f"- Product magnitude: mean={prod_mag.mean():.1f}, std={prod_mag.std():.1f}")

        # Phase statistics of the product
        for b_idx, b in enumerate(NEXMON30_FFTBIN[:5] + [NEXMON30_FFTBIN[14], NEXMON30_FFTBIN[15]]):
            pp = prod_phase[:, b]
            mrl = circular_mean_resultant(pp)
            phase_std = np.std(pp)
            ks_stat, ks_pval = ks_test_uniform(pp)
            report.append(f"  bin {b} (logical {get_subcarrier_label(b):+3d}): "
                         f"prod_phase_std={phase_std:.4f}, MRL={mrl:.6f}, "
                         f"KS_p={ks_pval:.2e}")

        # Check if product has MORE structure than individual channels
        self_mrl = np.array([circular_mean_resultant(np.angle(H_self[:, b])) for b in range(64)])
        peer_mrl = np.array([circular_mean_resultant(np.angle(H_peer[:, b])) for b in range(64)])
        prod_mrl = np.array([circular_mean_resultant(prod_phase[:, b]) for b in range(64)])

        report.append(f"\n  MRL comparison (median across 64 bins):")
        report.append(f"    Self channel:    {np.median(self_mrl):.6f}")
        report.append(f"    Peer channel:    {np.median(peer_mrl):.6f}")
        report.append(f"    Product channel: {np.median(prod_mrl):.6f}")

        # Phase difference of product (inter-packet)
        prod_dphi = np.angle(np.exp(1j * np.diff(prod_phase, axis=0)))
        prod_dphi_mrl = np.array([circular_mean_resultant(prod_dphi[:, b]) for b in range(64)])
        report.append(f"    Product dphi MRL: {np.median(prod_dphi_mrl):.6f}")

    # Plot: product phase vs time for mapped subcarriers
    fig, axes = plt.subplots(3, 2, figsize=(16, 10))
    sc_bins = [NEXMON30_FFTBIN[0], NEXMON30_FFTBIN[14], NEXMON30_FFTBIN[20]]
    for row, b in enumerate(sc_bins):
        for col, (name, data) in enumerate([("Run 9", run9), ("Run 21", run21)]):
            ax = axes[row, col]
            product = data["csi_self"] * np.conj(data["csi_peer"])
            t = data["timestamps"] - data["timestamps"][0]
            pp = np.angle(product[:, b])
            ax.plot(t[:1000], pp[:1000], '.', markersize=1, alpha=0.3)
            # Add unwrapped phase trend
            pp_unwrap = np.unwrap(pp[:1000])
            # Smooth with moving average
            kernel = np.ones(50) / 50
            if len(pp_unwrap) > 50:
                smooth = np.convolve(pp_unwrap, kernel, mode='valid')
                ax.plot(t[25:25+len(smooth)], np.angle(np.exp(1j * smooth)),
                       'r-', linewidth=2, label='smoothed')
            ax.set_ylabel(f'Product phase\nbin {b} (log {get_subcarrier_label(b):+d})')
            ax.set_ylim(-np.pi, np.pi)
            if row == 0:
                ax.set_title(name)
            if row == 2:
                ax.set_xlabel('Time (s)')
    plt.suptitle('Forward-Reverse Product Phase vs Time', fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTDIR / "s3_product_phase_vs_time.png", dpi=150)
    plt.close()

    # Plot: MRL comparison self vs peer vs product
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (name, data) in zip(axes, [("Run 9", run9), ("Run 21", run21), ("Run 1 (static)", static_run)]):
        H_self = data["csi_self"]
        H_peer = data["csi_peer"]
        product = H_self * np.conj(H_peer)
        s_mrl = [circular_mean_resultant(np.angle(H_self[:, b])) for b in range(64)]
        p_mrl = [circular_mean_resultant(np.angle(H_peer[:, b])) for b in range(64)]
        pr_mrl = [circular_mean_resultant(np.angle(product[:, b])) for b in range(64)]
        ax.plot(s_mrl, 'o-', markersize=2, label='Self')
        ax.plot(p_mrl, 's-', markersize=2, label='Peer')
        ax.plot(pr_mrl, '^-', markersize=2, label='Product')
        ax.set_xlabel('FFT bin')
        ax.set_ylabel('MRL')
        ax.set_title(name)
        ax.legend()
    plt.tight_layout()
    plt.savefig(OUTDIR / "s3_mrl_self_peer_product.png", dpi=150)
    plt.close()

    return report



# SECTION 4: Spatial Correlation


def section4_spatial_correlation(run9, run21, odom9, odom21, report):
    print("=" * 70)
    print("SECTION 4: Spatial Correlation")
    print("=" * 70)

    report.append("\n# SECTION 4: Spatial Correlation with Robot Position\n")

    # TX position from config (corrected)
    TX_POS = np.array([7.50, 5.50])

    for name, data, odom in [("Run 9 (good)", run9, odom9), ("Run 21 (bad)", run21, odom21)]:
        report.append(f"\n## {name}")
        odom_ts, odom_pos = odom

        # Interpolate robot position to CSI timestamps
        csi_ts = data["timestamps"]
        pos_x = np.interp(csi_ts, odom_ts, odom_pos[:, 0])
        pos_y = np.interp(csi_ts, odom_ts, odom_pos[:, 1])

        # Distance to TX
        dist = np.sqrt((pos_x - TX_POS[0])**2 + (pos_y - TX_POS[1])**2)
        # Expected phase (mod 2pi)
        expected_phase = (2 * np.pi * dist / LAMBDA) % (2 * np.pi) - np.pi

        report.append(f"- Position range: x=[{pos_x.min():.3f}, {pos_x.max():.3f}], "
                     f"y=[{pos_y.min():.3f}, {pos_y.max():.3f}]")
        report.append(f"- Distance range: [{dist.min():.3f}, {dist.max():.3f}] m")
        report.append(f"- Path length: {np.sum(np.sqrt(np.diff(pos_x)**2 + np.diff(pos_y)**2)):.3f} m")

        # Product channel
        product = data["csi_self"] * np.conj(data["csi_peer"])

        report.append(f"\n### Correlations (product phase vs spatial features)")
        report.append(f"{'Bin':>4} {'LogSC':>6} {'r_x':>8} {'r_y':>8} {'r_dist':>8} "
                     f"{'r_exp':>8} {'rho_x':>8} {'rho_y':>8}")

        best_corr = 0
        best_corr_bin = -1

        for b in NEXMON30_FFTBIN:
            pp = np.angle(product[:, b])
            pp_unwrap = np.unwrap(pp)

            # Detrend
            pp_detrend = pp_unwrap - np.polyval(np.polyfit(np.arange(len(pp_unwrap)), pp_unwrap, 1),
                                                 np.arange(len(pp_unwrap)))

            # Pearson correlation
            r_x = np.corrcoef(pp_detrend, pos_x)[0, 1]
            r_y = np.corrcoef(pp_detrend, pos_y)[0, 1]
            r_dist = np.corrcoef(pp_detrend, dist)[0, 1]
            r_exp = np.corrcoef(pp_detrend, expected_phase)[0, 1]

            # Spearman correlation
            rho_x = stats.spearmanr(pp_detrend, pos_x).correlation
            rho_y = stats.spearmanr(pp_detrend, pos_y).correlation

            max_r = max(abs(r_x), abs(r_y), abs(r_dist), abs(r_exp))
            if max_r > best_corr:
                best_corr = max_r
                best_corr_bin = b

            if max_r > 0.1:  # Only report notable correlations
                report.append(f"  {b:3d} {get_subcarrier_label(b):+4d}   "
                             f"{r_x:+.4f}  {r_y:+.4f}  {r_dist:+.4f}  "
                             f"{r_exp:+.4f}  {rho_x:+.4f}  {rho_y:+.4f}")

        report.append(f"\n  Best absolute correlation: {best_corr:.4f} (bin {best_corr_bin})")

        # Also try bandpass-filtered product phase
        report.append(f"\n### Bandpass-filtered product phase correlations")
        # Design bandpass filter: 0.5 - 5 Hz (around expected 1.7 Hz Doppler)
        pkt_rate = data["n_packets"] / (csi_ts[-1] - csi_ts[0])
        if pkt_rate > 12:  # Need at least 2x Nyquist
            nyq = pkt_rate / 2
            try:
                b_filt, a_filt = signal.butter(4, [0.3/nyq, min(5.0/nyq, 0.99)], btype='bandpass')
                best_bp_corr = 0
                best_bp_bin = -1
                for b in NEXMON30_FFTBIN:
                    pp = np.unwrap(np.angle(product[:, b]))
                    pp_filt = signal.filtfilt(b_filt, a_filt, pp)
                    r_x = np.corrcoef(pp_filt, pos_x)[0, 1]
                    r_y = np.corrcoef(pp_filt, pos_y)[0, 1]
                    max_r = max(abs(r_x), abs(r_y))
                    if max_r > best_bp_corr:
                        best_bp_corr = max_r
                        best_bp_bin = b
                report.append(f"  Best bandpass-filtered correlation: {best_bp_corr:.4f} (bin {best_bp_bin})")
            except Exception as e:
                report.append(f"  Bandpass filter failed: {e}")

    # Plot: product phase vs position for best bins
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    product9 = run9["csi_self"] * np.conj(run9["csi_peer"])
    odom_ts9, odom_pos9 = odom9
    csi_ts9 = run9["timestamps"]
    pos_x9 = np.interp(csi_ts9, odom_ts9, odom_pos9[:, 0])
    pos_y9 = np.interp(csi_ts9, odom_ts9, odom_pos9[:, 1])
    dist9 = np.sqrt((pos_x9 - TX_POS[0])**2 + (pos_y9 - TX_POS[1])**2)

    for col, b in enumerate(NEXMON30_FFTBIN[:3]):
        pp = np.unwrap(np.angle(product9[:, b]))
        pp -= pp.mean()
        axes[0, col].scatter(pos_x9, pp, s=1, alpha=0.1)
        axes[0, col].set_xlabel('Robot x (m)')
        axes[0, col].set_ylabel('Unwrapped product phase')
        axes[0, col].set_title(f'Run 9: bin {b} (log {get_subcarrier_label(b):+d})')

        axes[1, col].scatter(dist9, pp, s=1, alpha=0.1)
        axes[1, col].set_xlabel('Distance to TX (m)')
        axes[1, col].set_ylabel('Unwrapped product phase')

    plt.tight_layout()
    plt.savefig(OUTDIR / "s4_spatial_correlation.png", dpi=150)
    plt.close()

    return report



# SECTION 5: Spectral Analysis


def section5_spectral_analysis(run9, run21, static_run, report):
    print("=" * 70)
    print("SECTION 5: Spectral Analysis")
    print("=" * 70)

    report.append("\n# SECTION 5: Spectral Analysis (Phase FFT)\n")

    expected_doppler = 0.05 / LAMBDA  # ~0.85 Hz (one-way), or ~1.7 Hz (two-way)
    report.append(f"Expected one-way Doppler at 0.05 m/s: {expected_doppler:.2f} Hz")
    report.append(f"Expected two-way Doppler: {2*expected_doppler:.2f} Hz")

    for name, data in [("Run 9 (good, moving)", run9), ("Run 21 (bad, moving)", run21),
                        ("Run 1 (static)", static_run)]:
        report.append(f"\n## {name}")
        csi_ts = data["timestamps"]
        dt_mean = np.mean(np.diff(csi_ts))
        fs = 1.0 / dt_mean
        report.append(f"- Sampling rate: {fs:.1f} Hz")

        product = data["csi_self"] * np.conj(data["csi_peer"])
        N = product.shape[0]

        # Use a mapped subcarrier for demonstration
        best_doppler_snr = 0
        best_doppler_bin = -1

        for b in NEXMON30_FFTBIN:
            pp = np.unwrap(np.angle(product[:, b]))
            pp -= pp.mean()

            # PSD via Welch
            nperseg = min(1024, N // 2)
            freqs, psd = signal.welch(pp, fs=fs, nperseg=nperseg)

            # Look for peak near expected Doppler
            doppler_band = (freqs > 0.3) & (freqs < 5.0)
            if np.any(doppler_band):
                psd_band = psd[doppler_band]
                noise_floor = np.median(psd)
                peak_psd = np.max(psd_band)
                snr = peak_psd / noise_floor if noise_floor > 0 else 0
                if snr > best_doppler_snr:
                    best_doppler_snr = snr
                    best_doppler_bin = b
                    best_peak_freq = freqs[doppler_band][np.argmax(psd_band)]

        if best_doppler_bin >= 0:
            report.append(f"- Best Doppler SNR: {best_doppler_snr:.2f} at {best_peak_freq:.2f} Hz "
                         f"(bin {best_doppler_bin})")
        else:
            report.append(f"- No Doppler peaks found above noise")

    # Plot: PSD comparison for a mapped subcarrier
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    sc_bins = [NEXMON30_FFTBIN[0], NEXMON30_FFTBIN[14], NEXMON30_FFTBIN[20]]

    for col, b in enumerate(sc_bins):
        for row, (name, data, color) in enumerate([("Moving (Run 9)", run9, 'blue'),
                                                     ("Static (Run 1)", static_run, 'green')]):
            ax = axes[row, col]
            product = data["csi_self"] * np.conj(data["csi_peer"])
            pp = np.unwrap(np.angle(product[:, b]))
            pp -= pp.mean()
            dt = np.mean(np.diff(data["timestamps"]))
            fs = 1.0 / dt
            nperseg = min(1024, len(pp) // 2)
            freqs, psd = signal.welch(pp, fs=fs, nperseg=nperseg)
            ax.semilogy(freqs, psd, color=color)
            ax.axvline(expected_doppler, color='red', ls='--', alpha=0.5, label=f'Doppler 1-way')
            ax.axvline(2*expected_doppler, color='orange', ls='--', alpha=0.5, label=f'Doppler 2-way')
            ax.set_xlim(0, 10)
            ax.set_xlabel('Frequency (Hz)')
            ax.set_ylabel('PSD')
            ax.set_title(f'{name}: bin {b} (log {get_subcarrier_label(b):+d})')
            if col == 0:
                ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(OUTDIR / "s5_psd_comparison.png", dpi=150)
    plt.close()

    # Spectrogram for run 9
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for col, b in enumerate(sc_bins):
        product = run9["csi_self"] * np.conj(run9["csi_peer"])
        pp = np.unwrap(np.angle(product[:, b]))
        pp -= pp.mean()
        dt = np.mean(np.diff(run9["timestamps"]))
        fs = 1.0 / dt
        nperseg = min(256, len(pp) // 4)
        f, t, Sxx = signal.spectrogram(pp, fs=fs, nperseg=nperseg, noverlap=nperseg//2)
        axes[col].pcolormesh(t, f, 10*np.log10(Sxx + 1e-20), shading='gouraud', cmap='jet')
        axes[col].axhline(expected_doppler, color='white', ls='--', alpha=0.7)
        axes[col].axhline(2*expected_doppler, color='cyan', ls='--', alpha=0.7)
        axes[col].set_ylim(0, 10)
        axes[col].set_xlabel('Time (s)')
        axes[col].set_ylabel('Frequency (Hz)')
        axes[col].set_title(f'Run 9: bin {b} (log {get_subcarrier_label(b):+d})')
    plt.tight_layout()
    plt.savefig(OUTDIR / "s5_spectrogram_run9.png", dpi=150)
    plt.close()

    return report



# SECTION 6: Covariance Matrix Analysis


def section6_covariance(run9, run21, report):
    print("=" * 70)
    print("SECTION 6: Covariance Matrix Analysis")
    print("=" * 70)

    report.append("\n# SECTION 6: Spatial Covariance Matrix & Eigenvalue Analysis\n")

    for name, data in [("Run 9 (good)", run9), ("Run 21 (bad)", run21)]:
        report.append(f"\n## {name}")

        product = data["csi_self"] * np.conj(data["csi_peer"])
        N = product.shape[0]

        # Build spatial covariance using the 30 mapped subcarriers
        # x_k = product for subcarrier k across all packets
        # But for SAR, we want covariance across "virtual array positions"
        # Use a sliding window approach

        # Method 1: Subcarrier covariance (30x30)
        mapped_csi = product[:, NEXMON30_FFTBIN]  # (N, 30)
        R_sc = (mapped_csi.T.conj() @ mapped_csi) / N  # (30, 30)
        eigvals_sc = np.sort(np.abs(np.linalg.eigvalsh(R_sc)))[::-1]

        report.append(f"\n### Subcarrier covariance matrix (30x30)")
        report.append(f"- Eigenvalues (top 10): {', '.join(f'{e:.2f}' for e in eigvals_sc[:10])}")
        report.append(f"- Eigenvalue ratio (1st/2nd): {eigvals_sc[0]/eigvals_sc[1]:.2f}")
        report.append(f"- Eigenvalue ratio (1st/last): {eigvals_sc[0]/eigvals_sc[-1]:.2f}")
        report.append(f"- Condition number: {eigvals_sc[0]/eigvals_sc[-1]:.2f}")
        report.append(f"- Effective rank (eigs > 1% of max): "
                     f"{np.sum(eigvals_sc > 0.01 * eigvals_sc[0])}")

        # Method 2: Spatial covariance (using packets as "positions")
        # Subsample to make it tractable
        M = min(200, N)
        step = max(1, N // M)
        csi_sub = mapped_csi[::step, :]  # (M, 30)
        R_spatial = (csi_sub @ csi_sub.T.conj()) / 30  # (M, M)
        eigvals_spatial = np.sort(np.abs(np.linalg.eigvalsh(R_spatial)))[::-1]

        report.append(f"\n### Spatial covariance matrix ({M}x{M}, subsampled)")
        report.append(f"- Eigenvalues (top 10): {', '.join(f'{e:.1f}' for e in eigvals_spatial[:10])}")
        report.append(f"- Eigenvalue ratio (1st/2nd): {eigvals_spatial[0]/eigvals_spatial[1]:.2f}")
        report.append(f"- Effective rank (eigs > 1% of max): "
                     f"{np.sum(eigvals_spatial > 0.01 * eigvals_spatial[0])}")

    # Plot: eigenvalue decay
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax_idx, method in enumerate(["subcarrier", "spatial"]):
        ax = axes[ax_idx]
        for name, data, color in [("Run 9", run9, 'blue'), ("Run 21", run21, 'red')]:
            product = data["csi_self"] * np.conj(data["csi_peer"])
            mapped = product[:, NEXMON30_FFTBIN]
            N = mapped.shape[0]

            if method == "subcarrier":
                R = (mapped.T.conj() @ mapped) / N
                eigs = np.sort(np.abs(np.linalg.eigvalsh(R)))[::-1]
            else:
                M = min(200, N)
                step = max(1, N // M)
                sub = mapped[::step, :]
                R = (sub @ sub.T.conj()) / 30
                eigs = np.sort(np.abs(np.linalg.eigvalsh(R)))[::-1]

            ax.semilogy(eigs / eigs[0], 'o-', label=name, color=color, markersize=3)

        ax.set_xlabel('Eigenvalue index')
        ax.set_ylabel('Normalized eigenvalue')
        ax.set_title(f'{"Subcarrier" if method == "subcarrier" else "Spatial"} Covariance Eigenvalues')
        ax.legend()
        ax.grid(True)

    plt.tight_layout()
    plt.savefig(OUTDIR / "s6_eigenvalue_decay.png", dpi=150)
    plt.close()

    return report



# SECTION 7: Cross-Subcarrier Coherence


def section7_coherence(run9, run21, static_run, report):
    print("=" * 70)
    print("SECTION 7: Cross-Subcarrier Coherence")
    print("=" * 70)

    report.append("\n# SECTION 7: Cross-Subcarrier Coherence\n")

    for name, data in [("Run 9 (good)", run9), ("Run 21 (bad)", run21), ("Run 1 (static)", static_run)]:
        report.append(f"\n## {name}")

        product = data["csi_self"] * np.conj(data["csi_peer"])
        mapped = product[:, NEXMON30_FFTBIN]  # (N, 30)
        N = mapped.shape[0]

        # Magnitude-squared coherence between all pairs
        coh_matrix = np.zeros((30, 30))
        dt = np.mean(np.diff(data["timestamps"]))
        fs = 1.0 / dt

        for i in range(30):
            for j in range(i, 30):
                # Use coherence function from scipy
                nperseg = min(256, N // 4)
                f, Cxy = signal.coherence(np.real(mapped[:, i]), np.real(mapped[:, j]),
                                          fs=fs, nperseg=nperseg)
                # Mean coherence in the Doppler band (0.3-5 Hz)
                band = (f > 0.3) & (f < 5.0)
                coh_matrix[i, j] = np.mean(Cxy[band]) if np.any(band) else 0
                coh_matrix[j, i] = coh_matrix[i, j]

        mean_coh = np.mean(coh_matrix[np.triu_indices(30, k=1)])
        max_coh = np.max(coh_matrix[np.triu_indices(30, k=1)])
        report.append(f"- Mean pairwise coherence: {mean_coh:.4f}")
        report.append(f"- Max pairwise coherence: {max_coh:.4f}")
        report.append(f"- Coherence > 0.1: {np.sum(coh_matrix[np.triu_indices(30, k=1)] > 0.1)} pairs")
        report.append(f"- Coherence > 0.3: {np.sum(coh_matrix[np.triu_indices(30, k=1)] > 0.3)} pairs")

    # Plot coherence matrices
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (name, data) in zip(axes, [("Run 9 (good)", run9), ("Run 21 (bad)", run21),
                                        ("Run 1 (static)", static_run)]):
        product = data["csi_self"] * np.conj(data["csi_peer"])
        mapped = product[:, NEXMON30_FFTBIN]
        N = mapped.shape[0]
        dt = np.mean(np.diff(data["timestamps"]))
        fs = 1.0 / dt
        coh = np.zeros((30, 30))
        for i in range(30):
            for j in range(i, 30):
                nperseg = min(256, N // 4)
                f, Cxy = signal.coherence(np.real(mapped[:, i]), np.real(mapped[:, j]),
                                          fs=fs, nperseg=nperseg)
                band = (f > 0.3) & (f < 5.0)
                coh[i, j] = np.mean(Cxy[band]) if np.any(band) else 0
                coh[j, i] = coh[i, j]
        im = ax.imshow(coh, cmap='hot', vmin=0, vmax=0.5)
        ax.set_xlabel('Subcarrier index')
        ax.set_ylabel('Subcarrier index')
        ax.set_title(name)
        plt.colorbar(im, ax=ax)
    plt.suptitle('Cross-Subcarrier Coherence (Doppler band 0.3-5 Hz)', fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTDIR / "s7_coherence_matrix.png", dpi=150)
    plt.close()

    return report



# SECTION 8: Intel 5300 Comparison


def section8_intel_comparison(run9, report):
    print("=" * 70)
    print("SECTION 8: Intel 5300 Comparison")
    print("=" * 70)

    report.append("\n# SECTION 8: Intel 5300 Baseline Comparison\n")

    # Try to read Intel data
    intel_path = BASE / "data" / "single_antenna" / "data_50cm_1" / "csi_rx_50cm_1.dat"
    if not intel_path.exists():
        report.append("Intel .dat file not found, skipping comparison.")
        return report

    try:
        intel_csi, intel_ts = read_intel_dat(intel_path)
    except Exception as e:
        report.append(f"Failed to read Intel data: {e}")
        # Use alternative approach: just compare statistics
        report.append("Skipping Intel comparison due to read error.")
        return report

    if len(intel_csi) == 0:
        report.append("No Intel packets parsed, skipping.")
        return report

    report.append(f"- Intel packets: {len(intel_csi)}")
    report.append(f"- Intel subcarriers: {intel_csi.shape[1]}")

    # Phase statistics
    intel_phase = np.angle(intel_csi)
    nex_product = run9["csi_self"] * np.conj(run9["csi_peer"])
    nex_phase = np.angle(nex_product[:, NEXMON30_FFTBIN])

    # Inter-packet phase diff
    intel_dphi = np.angle(np.exp(1j * np.diff(intel_phase, axis=0)))
    nex_dphi = np.angle(np.exp(1j * np.diff(nex_phase, axis=0)))

    # MRL comparison
    intel_mrl = [circular_mean_resultant(intel_dphi[:, s]) for s in range(intel_csi.shape[1])]
    nex_mrl = [circular_mean_resultant(nex_dphi[:, s]) for s in range(30)]

    report.append(f"\n### Phase difference MRL comparison")
    report.append(f"- Intel 5300 MRL: mean={np.mean(intel_mrl):.6f}, median={np.median(intel_mrl):.6f}, "
                 f"max={np.max(intel_mrl):.6f}")
    report.append(f"- Nexmon CYW43455 MRL: mean={np.mean(nex_mrl):.6f}, median={np.median(nex_mrl):.6f}, "
                 f"max={np.max(nex_mrl):.6f}")

    # Phase std comparison
    intel_std = intel_phase.std(axis=0)
    nex_std = nex_phase.std(axis=0)
    report.append(f"\n### Phase std comparison")
    report.append(f"- Intel: mean={np.mean(intel_std):.4f}, range=[{intel_std.min():.4f}, {intel_std.max():.4f}]")
    report.append(f"- Nexmon product: mean={np.mean(nex_std):.4f}, range=[{nex_std.min():.4f}, {nex_std.max():.4f}]")

    # KS tests
    report.append(f"\n### KS test against uniform (per subcarrier phase diffs)")
    intel_ks = [ks_test_uniform(intel_dphi[:, s]) for s in range(intel_csi.shape[1])]
    nex_ks = [ks_test_uniform(nex_dphi[:, s]) for s in range(30)]

    intel_reject = sum(1 for _, p in intel_ks if p < 0.01)
    nex_reject = sum(1 for _, p in nex_ks if p < 0.01)
    report.append(f"- Intel: {intel_reject}/{len(intel_ks)} subcarriers REJECT uniform (p<0.01)")
    report.append(f"- Nexmon: {nex_reject}/{len(nex_ks)} subcarriers REJECT uniform (p<0.01)")

    # Eigenvalue comparison
    if intel_csi.shape[1] == 30:
        R_intel = (intel_csi.T.conj() @ intel_csi) / len(intel_csi)
        eig_intel = np.sort(np.abs(np.linalg.eigvalsh(R_intel)))[::-1]
        R_nex = (nex_product[:, NEXMON30_FFTBIN].T.conj() @ nex_product[:, NEXMON30_FFTBIN]) / nex_product.shape[0]
        eig_nex = np.sort(np.abs(np.linalg.eigvalsh(R_nex)))[::-1]

        report.append(f"\n### Eigenvalue comparison (30x30 subcarrier covariance)")
        report.append(f"- Intel 1st/2nd ratio: {eig_intel[0]/eig_intel[1]:.2f}")
        report.append(f"- Nexmon 1st/2nd ratio: {eig_nex[0]/eig_nex[1]:.2f}")
        report.append(f"- Intel effective rank: {np.sum(eig_intel > 0.01 * eig_intel[0])}")
        report.append(f"- Nexmon effective rank: {np.sum(eig_nex > 0.01 * eig_nex[0])}")

    # Plot comparison
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    # Phase std
    axes[0].bar(range(len(intel_std)), intel_std, alpha=0.7, label='Intel 5300')
    axes[0].bar(range(len(nex_std)), nex_std, alpha=0.5, label='Nexmon product')
    axes[0].axhline(np.pi/np.sqrt(3), color='red', ls='--', label='Uniform')
    axes[0].set_xlabel('Subcarrier')
    axes[0].set_ylabel('Phase std (rad)')
    axes[0].legend()
    axes[0].set_title('Phase Standard Deviation')

    # MRL
    axes[1].bar(range(len(intel_mrl)), intel_mrl, alpha=0.7, label='Intel 5300')
    axes[1].bar(range(len(nex_mrl)), nex_mrl, alpha=0.5, label='Nexmon product')
    axes[1].set_xlabel('Subcarrier')
    axes[1].set_ylabel('MRL')
    axes[1].legend()
    axes[1].set_title('Phase Diff MRL (higher = more structured)')

    # Eigenvalues
    if intel_csi.shape[1] == 30:
        axes[2].semilogy(eig_intel / eig_intel[0], 'o-', label='Intel 5300')
        axes[2].semilogy(eig_nex / eig_nex[0], 's-', label='Nexmon')
        axes[2].set_xlabel('Eigenvalue index')
        axes[2].set_ylabel('Normalized eigenvalue')
        axes[2].legend()
        axes[2].set_title('Covariance Eigenvalue Decay')

    plt.tight_layout()
    plt.savefig(OUTDIR / "s8_intel_comparison.png", dpi=150)
    plt.close()

    return report



# SECTION 9: Lucky Run Investigation


def section9_lucky_runs(report):
    print("=" * 70)
    print("SECTION 9: Lucky Run Investigation")
    print("=" * 70)

    report.append("\n# SECTION 9: Lucky Run Investigation\n")

    # Load multiple runs for comparison
    run_dir = BASE / "data" / "nexmon" / "20260317"
    runs_to_check = [6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]
    run_data = {}

    for r in runs_to_check:
        csi_path = run_dir / f"run_{r}" / f"20260317_csi_run_{r}.json"
        if csi_path.exists():
            try:
                run_data[r] = read_nexmon_json(str(csi_path))
            except Exception as e:
                print(f"  Failed to load run_{r}: {e}")

    if len(run_data) < 3:
        report.append("Insufficient runs loaded for comparison.")
        return report

    report.append(f"Loaded {len(run_data)} runs for comparison.")

    # Compute per-run statistics
    stats_list = []
    for r, data in run_data.items():
        product = data["csi_self"] * np.conj(data["csi_peer"])
        mapped = product[:, NEXMON30_FFTBIN]
        phase = np.angle(mapped)

        # Overall phase std
        phase_std = phase.std()
        # MRL of phase differences
        dphi = np.angle(np.exp(1j * np.diff(phase, axis=0)))
        mrl_vals = [circular_mean_resultant(dphi[:, s]) for s in range(30)]
        mean_mrl = np.mean(mrl_vals)
        max_mrl = np.max(mrl_vals)

        # Magnitude stats
        mag = np.abs(mapped)
        mean_mag = mag.mean()
        mag_cv = mag.std() / mag.mean()

        # Covariance eigenvalue ratio
        R = (mapped.T.conj() @ mapped) / mapped.shape[0]
        eigs = np.sort(np.abs(np.linalg.eigvalsh(R)))[::-1]
        eig_ratio = eigs[0] / eigs[1]

        # RSSI
        mean_rssi = data["rssi_self"].mean()

        stats_list.append({
            'run': r,
            'phase_std': phase_std,
            'mean_mrl': mean_mrl,
            'max_mrl': max_mrl,
            'mean_mag': mean_mag,
            'mag_cv': mag_cv,
            'eig_ratio': eig_ratio,
            'mean_rssi': mean_rssi,
            'n_packets': data['n_packets'],
        })

    report.append(f"\n### Per-run statistics:")
    report.append(f"{'Run':>4} {'PhStd':>7} {'MRL_mean':>9} {'MRL_max':>8} {'Mag':>7} "
                 f"{'MagCV':>7} {'Eig1/2':>7} {'RSSI':>6} {'Pkts':>6}")
    for s in stats_list:
        report.append(f"  {s['run']:3d} {s['phase_std']:.4f} {s['mean_mrl']:.6f} "
                     f"{s['max_mrl']:.5f} {s['mean_mag']:.1f} {s['mag_cv']:.4f} "
                     f"{s['eig_ratio']:.2f} {s['mean_rssi']:.1f} {s['n_packets']:5d}")

    # Compare good vs bad runs
    # Known: run 9 = 1.7 deg, run 16 = 11.7 deg
    report.append(f"\n### Good vs bad run comparison:")
    if 9 in run_data and 21 in run_data:
        s9 = next(s for s in stats_list if s['run'] == 9)
        s21 = next(s for s in stats_list if s['run'] == 21)
        for key in ['phase_std', 'mean_mrl', 'max_mrl', 'mean_mag', 'mag_cv', 'eig_ratio', 'mean_rssi']:
            report.append(f"  {key}: run_9={s9[key]:.4f}, run_21={s21[key]:.4f}, "
                         f"ratio={s9[key]/s21[key]:.3f}" if s21[key] != 0 else
                         f"  {key}: run_9={s9[key]:.4f}, run_21={s21[key]:.4f}")

    # Plot: scatter of statistics across runs
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    metrics = ['phase_std', 'mean_mrl', 'max_mrl', 'mag_cv', 'eig_ratio', 'mean_rssi']
    for ax, metric in zip(axes.flat, metrics):
        vals = [s[metric] for s in stats_list]
        runs = [s['run'] for s in stats_list]
        ax.bar(range(len(runs)), vals, tick_label=[str(r) for r in runs])
        ax.set_xlabel('Run')
        ax.set_ylabel(metric)
        ax.set_title(metric)
        # Highlight run 9
        if 9 in runs:
            idx = runs.index(9)
            ax.bar(idx, vals[idx], color='green', alpha=0.7)
    plt.suptitle('Per-Run CSI Statistics', fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTDIR / "s9_lucky_run_stats.png", dpi=150)
    plt.close()

    return report



# SECTION 10: Alternative Processing Methods


def section10_alternative_processing(run9, odom9, report):
    print("=" * 70)
    print("SECTION 10: Alternative Processing")
    print("=" * 70)

    report.append("\n# SECTION 10: Alternative Processing Methods\n")

    odom_ts, odom_pos = odom9
    csi_ts = run9["timestamps"]
    pos_x = np.interp(csi_ts, odom_ts, odom_pos[:, 0])
    pos_y = np.interp(csi_ts, odom_ts, odom_pos[:, 1])
    TX_POS = np.array([7.50, 5.50])
    dist = np.sqrt((pos_x - TX_POS[0])**2 + (pos_y - TX_POS[1])**2)

    product = run9["csi_self"] * np.conj(run9["csi_peer"])
    mapped = product[:, NEXMON30_FFTBIN]  # (N, 30)

    # 10a: Magnitude-only analysis
    report.append(f"\n## 10a: Magnitude-only (RSS variations)")
    mag = np.abs(mapped)
    # Correlate magnitude with distance
    for s in range(30):
        r = np.corrcoef(mag[:, s], dist)[0, 1]
        if abs(r) > 0.1:
            report.append(f"  SC {s}: magnitude-distance correlation = {r:.4f}")

    mean_mag = mag.mean(axis=1)
    r_mag_dist = np.corrcoef(mean_mag, dist)[0, 1]
    report.append(f"  Mean magnitude vs distance: r = {r_mag_dist:.4f}")

    # 10b: Differential phase (between adjacent subcarriers)
    report.append(f"\n## 10b: Differential phase (adjacent subcarrier pairs)")
    phase = np.angle(mapped)
    diff_phase = np.diff(phase, axis=1)  # (N, 29)
    diff_phase = np.angle(np.exp(1j * diff_phase))

    best_diff_corr = 0
    for s in range(29):
        dp = np.unwrap(diff_phase[:, s])
        r_x = np.corrcoef(dp, pos_x)[0, 1]
        r_y = np.corrcoef(dp, pos_y)[0, 1]
        max_r = max(abs(r_x), abs(r_y))
        if max_r > best_diff_corr:
            best_diff_corr = max_r
        if max_r > 0.1:
            report.append(f"  SC pair {s}-{s+1}: r_x={r_x:.4f}, r_y={r_y:.4f}")
    report.append(f"  Best differential phase correlation: {best_diff_corr:.4f}")

    # 10c: Channel impulse response (IFFT)
    report.append(f"\n## 10c: Channel Impulse Response (IFFT of 64-bin CSI)")
    cir = np.fft.ifft(product, axis=1)  # (N, 64)
    cir_mag = np.abs(cir)
    # Find peak tap
    mean_cir = cir_mag.mean(axis=0)
    peak_tap = np.argmax(mean_cir)
    peak_mag = mean_cir[peak_tap]
    noise_floor = np.median(mean_cir)
    cir_snr = peak_mag / noise_floor
    report.append(f"  Peak tap: {peak_tap}, magnitude: {peak_mag:.1f}")
    report.append(f"  Noise floor: {noise_floor:.1f}")
    report.append(f"  CIR SNR (peak/median): {cir_snr:.2f}")
    report.append(f"  Tap 0 (DC): {mean_cir[0]:.1f}")

    # Check if CIR peak phase is correlated with distance
    cir_peak_phase = np.angle(cir[:, peak_tap])
    cir_peak_phase_unwrap = np.unwrap(cir_peak_phase)
    r_cir_dist = np.corrcoef(cir_peak_phase_unwrap, dist)[0, 1]
    report.append(f"  CIR peak phase vs distance: r = {r_cir_dist:.4f}")

    # 10d: Packet averaging
    report.append(f"\n## 10d: Packet averaging (noise reduction)")
    for N_avg in [1, 5, 10, 20, 50, 100]:
        if N_avg >= mapped.shape[0]:
            continue
        # Average N consecutive packets
        n_groups = mapped.shape[0] // N_avg
        averaged = np.zeros((n_groups, 30), dtype=complex)
        avg_pos_x = np.zeros(n_groups)
        avg_dist = np.zeros(n_groups)
        for g in range(n_groups):
            averaged[g] = mapped[g*N_avg:(g+1)*N_avg].mean(axis=0)
            avg_pos_x[g] = pos_x[g*N_avg:(g+1)*N_avg].mean()
            avg_dist[g] = dist[g*N_avg:(g+1)*N_avg].mean()

        # Phase noise reduction
        avg_phase = np.angle(averaged)
        phase_std = avg_phase.std(axis=0).mean()

        # Correlation improvement
        best_r = 0
        for s in range(30):
            pp = np.unwrap(avg_phase[:, s])
            r = abs(np.corrcoef(pp, avg_dist)[0, 1])
            if r > best_r:
                best_r = r

        report.append(f"  N_avg={N_avg:3d}: phase_std={phase_std:.4f}, "
                     f"best |r| with distance = {best_r:.4f}, "
                     f"groups = {n_groups}")

    # Plot alternative processing
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # CIR heatmap
    ax = axes[0, 0]
    im = ax.imshow(cir_mag[:200, :32].T, aspect='auto', cmap='hot',
                   extent=[0, 200, 31, 0])
    ax.set_xlabel('Packet')
    ax.set_ylabel('CIR Tap')
    ax.set_title('Channel Impulse Response Magnitude')
    plt.colorbar(im, ax=ax)

    # Mean CIR
    ax = axes[0, 1]
    ax.plot(mean_cir[:32], 'o-')
    ax.axhline(noise_floor, color='red', ls='--', label='Noise floor')
    ax.set_xlabel('CIR Tap')
    ax.set_ylabel('Magnitude')
    ax.set_title(f'Mean CIR (SNR={cir_snr:.1f})')
    ax.legend()

    # Averaging effect on phase std
    ax = axes[1, 0]
    navgs = [1, 2, 5, 10, 20, 50, 100]
    stds = []
    for N_avg in navgs:
        if N_avg >= mapped.shape[0]:
            break
        n_groups = mapped.shape[0] // N_avg
        averaged = np.zeros((n_groups, 30), dtype=complex)
        for g in range(n_groups):
            averaged[g] = mapped[g*N_avg:(g+1)*N_avg].mean(axis=0)
        stds.append(np.angle(averaged).std(axis=0).mean())
    ax.semilogx(navgs[:len(stds)], stds, 'o-')
    ax.axhline(np.pi/np.sqrt(3), color='red', ls='--', label='Uniform')
    ax.set_xlabel('Averaging window (packets)')
    ax.set_ylabel('Phase std (rad)')
    ax.set_title('Phase Noise vs Averaging')
    ax.legend()

    # Magnitude vs distance
    ax = axes[1, 1]
    ax.scatter(dist[::10], mean_mag[::10], s=5, alpha=0.3)
    ax.set_xlabel('Distance to TX (m)')
    ax.set_ylabel('Mean CSI magnitude')
    ax.set_title(f'RSS vs Distance (r={r_mag_dist:.3f})')

    plt.tight_layout()
    plt.savefig(OUTDIR / "s10_alternative_processing.png", dpi=150)
    plt.close()

    return report



# MAIN


def main():
    report = ["# Deep CSI Investigation Report",
              f"# Generated: independent analysis of CYW43455 phase quality",
              ""]

    # Load data
    print("Loading Nexmon JSON data...")
    run9 = read_nexmon_json(str(BASE / "data/nexmon/20260317/run_9/20260317_csi_run_9.json"))
    run21 = read_nexmon_json(str(BASE / "data/nexmon/20260317/run_21/20260317_csi_run_21.json"))
    static_run = read_nexmon_json(str(BASE / "data/nexmon/20260317/run_1/20260317_csi_run_1.json"))

    print("Loading odometry...")
    odom9 = read_odometry(str(BASE / "data/nexmon/20260317/run_9/20260317_odometry_run_9.csv"))
    odom21 = read_odometry(str(BASE / "data/nexmon/20260317/run_21/20260317_odometry_run_21.csv"))

    print(f"Run 9: {run9['n_packets']} packets, layout={run9['layout']}")
    print(f"Run 21: {run21['n_packets']} packets, layout={run21['layout']}")
    print(f"Static run 1: {static_run['n_packets']} packets")

    # Run all sections
    report = section1_raw_inspection(run9, run21, report)
    report = section2_phase_differences(run9, run21, static_run, report)
    report = section3_fwd_rev_product(run9, run21, static_run, report)
    report = section4_spatial_correlation(run9, run21, odom9, odom21, report)
    report = section5_spectral_analysis(run9, run21, static_run, report)
    report = section6_covariance(run9, run21, report)
    report = section7_coherence(run9, run21, static_run, report)
    report = section8_intel_comparison(run9, report)
    report = section9_lucky_runs(report)
    report = section10_alternative_processing(run9, odom9, report)


    # FINAL VERDICT

    report.append("\n" + "=" * 70)
    report.append("# FINAL VERDICT")
    report.append("=" * 70)
    report.append("")
    report.append("See analysis above for detailed statistics per section.")
    report.append("Key questions answered:")
    report.append("1. Are there ANY subcarriers with non-random phase behavior?")
    report.append("2. Does the forward-reverse product add structure?")
    report.append("3. Is there spatial correlation with robot motion?")
    report.append("4. Is there a Doppler signature in the spectrum?")
    report.append("5. Is run 9 genuinely different from bad runs?")
    report.append("6. Can alternative processing extract signal?")

    # Write report
    report_path = OUTDIR / "investigation_report.txt"
    with open(report_path, 'w') as f:
        f.write('\n'.join(report))
    print(f"\nReport written to {report_path}")
    print(f"Figures saved to {OUTDIR}/")


if __name__ == "__main__":
    main()
