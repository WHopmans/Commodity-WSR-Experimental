#!/usr/bin/env python3
"""Side-by-side near-DC dphase histograms for Intel 5300 and CYW43455.

Demonstrates the cornerstone distributional finding from Section 6.1.3:
- Intel near-DC dphase is peaked / Gaussian-like (positive excess kurtosis)
- CYW43455 near-DC dphase is uniform on [-pi, pi] (negative excess kurtosis)

Intel data: data_10cm_1 (closest TX-RX, lowest near-DC noise per the canonical
   intel_per_sc_canonical.json output). Forward-reverse product is formed by
   pairing csi_rx_*.dat and csi_tx_*.dat by Unix timestamp (matching
   analyze_intel_phase_noise.py:pair_rx_tx_packets).
CYW data: Dataset V run 9 (the representative run for the near-DC analysis).
   Forward-reverse product is formed via analyze_averaging_phase.read_pcap_csi
   with force_iq_swap=True.

Output: Writing/Media/dphase_histograms_intel_vs_cyw.png
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from analyze_intel_phase_noise import read_bfee_file, pair_rx_tx_packets  # noqa
from analyze_averaging_phase import read_pcap_csi, nexmon30_map  # noqa


SC_RANGE = [12, 13, 14, 15, 16, 17]  # match existing CYW dphase_histograms_neardc.png

# All 16 Sloot Intel datasets (matches the canonical aggregate used elsewhere; data_90cm_1 excluded for too-few-paired-packets, same as intel_per_sc_canonical.json)
INTEL_RUNS = [Path("data/single_antenna") / d for d in [
    "data_10cm_1", "data_10cm_2", "data_10cm_3",
    "data_30cm_2", "data_30cm_3",
    "data_50cm_1", "data_50cm_2",
    "data_70cm_1", "data_70cm_2",
    "data_80cm_1",
    "data_forward_1", "data_forward_2", "data_forward_3",
    "data_right_1",   "data_right_2",   "data_right_3",
]]

# All 19 moving CYW runs of Dataset V (matches the canonical aggregate)
CYW_RUNS = [Path("data/nexmon/20260317") / f"run_{n}" for n in range(6, 26) if n != 13]

OUT       = Path("/home/ward/WSR_Project/Writing/Media/dphase_histograms_intel_vs_cyw.png")


def _wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


def intel_dphase_pooled():
    """Pool per-SC dphase across all Intel datasets via the canonical forward-reverse product."""
    pooled = [[] for _ in range(30)]
    used = []
    for run_dir in INTEL_RUNS:
        rx_files = sorted(run_dir.glob('csi_rx_*.dat'))
        tx_files = sorted(run_dir.glob('csi_tx_*.dat'))
        if not rx_files or not tx_files:
            continue
        rx_pkts = read_bfee_file(str(rx_files[0]))
        tx_pkts = read_bfee_file(str(tx_files[0]))
        paired = pair_rx_tx_packets(rx_pkts, tx_pkts, threshold=0.001)
        if len(paired) < 100:
            continue
        csi_rx = np.array([rx_pkts[i_rx]['csi_full'][0, 0, :] for i_rx, _ in paired])
        csi_tx = np.array([tx_pkts[i_tx]['csi_full'][0, 0, :] for _, i_tx in paired])
        prod = csi_rx * csi_tx
        phases = np.unwrap(np.angle(prod), axis=0)
        dphase = _wrap(np.diff(phases, axis=0))          # (N-1, 30)
        for sc in range(30):
            pooled[sc].append(dphase[:, sc])
        used.append(run_dir.name)
    pooled_arr = [np.concatenate(p) if p else np.array([]) for p in pooled]
    print(f"Intel pooled across {len(used)} datasets: {used}")
    return pooled_arr


def cyw_dphase_pooled():
    """Pool per-SC dphase across all CYW Dataset V moving runs via the canonical forward-reverse product."""
    pooled = [[] for _ in range(30)]
    raw_map = nexmon30_map()
    used = []
    for run_dir in CYW_RUNS:
        pcap_files = sorted(run_dir.glob('*.pcap'))
        if not pcap_files:
            continue
        self_csi, peer_csi, _ = read_pcap_csi(pcap_files[0], force_iq_swap=True)
        if len(self_csi) < 100:
            continue
        prod = self_csi * peer_csi
        phases = np.unwrap(np.angle(prod[:, raw_map]), axis=0)
        dphase = _wrap(np.diff(phases, axis=0))
        for sc in range(30):
            pooled[sc].append(dphase[:, sc])
        used.append(run_dir.name)
    pooled_arr = [np.concatenate(p) if p else np.array([]) for p in pooled]
    print(f"CYW pooled across {len(used)} runs: {[r.replace('run_', '') for r in used]}")
    return pooled_arr


def main():
    print("Pooling Intel dphase across all Sloot datasets ...")
    intel_dp = intel_dphase_pooled()
    print(f"  Intel pooled samples per SC: {[len(intel_dp[sc]) for sc in SC_RANGE]}")
    print("Pooling CYW dphase across all 19 moving runs of Dataset V ...")
    cyw_dp = cyw_dphase_pooled()
    print(f"  CYW pooled samples per SC: {[len(cyw_dp[sc]) for sc in SC_RANGE]}")

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    bins = np.linspace(-np.pi, np.pi, 80)

    for i, sc in enumerate(SC_RANGE):
        ax = axes[i // 3][i % 3]
        intel_samples = intel_dp[sc]
        cyw_samples = cyw_dp[sc]

        ax.hist(intel_samples, bins=bins, density=True, alpha=0.55,
                color='#1f77b4', label=f'Intel 5300', edgecolor='white', linewidth=0.3)
        ax.hist(cyw_samples, bins=bins, density=True, alpha=0.55,
                color='#d62728', label=f'CYW43455', edgecolor='white', linewidth=0.3)

        intel_std = np.std(intel_samples)
        intel_kurt = stats.kurtosis(intel_samples)
        cyw_std = np.std(cyw_samples)
        cyw_kurt = stats.kurtosis(cyw_samples)

        x = np.linspace(-np.pi, np.pi, 300)
        ax.plot(x, stats.norm.pdf(x, 0, intel_std), color='#1f77b4', linestyle='--',
                linewidth=1.5, alpha=0.85, label=f'Intel Gaussian fit ($\\sigma={intel_std:.2f}$)')
        ax.plot(x, np.full_like(x, 1.0 / (2 * np.pi)), color='gray', linestyle=':',
                linewidth=1.2, alpha=0.8, label=f'Uniform $[-\\pi,\\pi]$')

        ax.set_xlim(-np.pi, np.pi)
        ax.set_xlabel('dphase (rad)')
        ax.set_title(
            f'SC {sc}  (Intel $\\sigma$={intel_std:.2f}, kurt={intel_kurt:+.2f}; '
            f'CYW $\\sigma$={cyw_std:.2f}, kurt={cyw_kurt:+.2f})',
            fontsize=9)
        if i == 0:
            ax.legend(fontsize=7, loc='upper center', ncol=2)

    fig.suptitle('Inter-packet dphase distributions near DC: Intel 5300 vs CYW43455',
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150, bbox_inches='tight')
    print(f"\nSaved: {OUT}")
    print("\nPer-SC summary (pooled across all datasets/runs):")
    print(f"  {'SC':>3} {'Intel N':>10} {'Intel std':>10} {'Intel kurt':>11} "
          f"{'CYW N':>10} {'CYW std':>10} {'CYW kurt':>11}")
    intel_kurts, cyw_kurts = [], []
    for sc in SC_RANGE:
        i_s = np.std(intel_dp[sc]); i_k = stats.kurtosis(intel_dp[sc])
        c_s = np.std(cyw_dp[sc]); c_k = stats.kurtosis(cyw_dp[sc])
        print(f"  {sc:>3} {len(intel_dp[sc]):>10d} {i_s:>10.3f} {i_k:>+11.3f} "
              f"{len(cyw_dp[sc]):>10d} {c_s:>10.3f} {c_k:>+11.3f}")
        intel_kurts.append(i_k); cyw_kurts.append(c_k)
    print(f"\nMean kurtosis across SC 14--16: Intel = {np.mean(intel_kurts[2:5]):+.3f}, "
          f"CYW = {np.mean(cyw_kurts[2:5]):+.3f}")
    print(f"Mean kurtosis across SC 12--17: Intel = {np.mean(intel_kurts):+.3f}, "
          f"CYW = {np.mean(cyw_kurts):+.3f}")


if __name__ == "__main__":
    main()
