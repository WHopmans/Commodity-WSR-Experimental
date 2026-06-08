#!/usr/bin/env python3
"""Build the side-by-side per-subcarrier dphase-std comparison figure for the
thesis (Section 6.3.1, Per-Subcarrier Noise and Intel 5300 Comparison).

Inputs:
- results/intel_phase_noise/intel_per_sc_canonical.json
    (produced by scripts/analyze_intel_phase_noise.py — forward-reverse product
     channel paired by Unix timestamp from csi_rx_*.dat and csi_tx_*.dat across
     17 Sloot Intel datasets; reproduces the C++ toolbox's all_channel_data
     output byte-for-byte at the center subcarrier.)
- data/nexmon/20260317/run_{6..25, !=13} (19 moving runs, pcap)
    (CYW43455 Dataset V; canonical method = forward-reverse product self*peer,
     motion-trim via odometry, np.unwrap angle per SC, np.diff, np.std.
     Implemented in scripts/regen_dphase_figure.py:per_run_dphase_std.)

Both platforms use the canonical convention: forward-reverse product channel,
unwrap phase per subcarrier, diff per packet, std per subcarrier — then
aggregate across runs (per-run mean for CYW; per-dataset median for Intel).

Outputs:
- Writing/Media/intel_vs_cyw_per_sc_noise.png — 2-panel side-by-side figure
  (per-SC bars on the left; near-DC zoom on the right)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from regen_dphase_figure import per_run_dphase_std  # noqa: E402


SC_NEAR_DC = (14, 15, 16)        # carriers -1, +1, +3
INTEL_LOW_RANGE = ('data_10cm_1', 'data_10cm_2', 'data_10cm_3',
                   'data_30cm_2', 'data_30cm_3')


def load_intel(json_path):
    with open(json_path) as f:
        d = json.load(f)
    per_dataset = d['per_dataset']
    # Drop datasets with too few paired packets (e.g., data_90cm_1 = 16 pkts)
    valid = [r for r in per_dataset if r['n_paired'] >= 200]
    arr = np.array([r['noise_per_sc_prod'] for r in valid])  # (D, 30)
    names = [r['name'] for r in valid]
    median_per_sc = np.median(arr, axis=0)
    mean_per_sc = np.mean(arr, axis=0)
    return arr, names, median_per_sc, mean_per_sc


def aggregate_cyw(parent_dir, run_numbers):
    raw_per_run = []
    avg_per_run = []
    used_runs = []
    for n in run_numbers:
        rd = parent_dir / f'run_{n}'
        if not rd.is_dir():
            continue
        result = per_run_dphase_std(rd)
        if result is None:
            continue
        raw_std, avg_std = result
        raw_per_run.append(raw_std)
        avg_per_run.append(avg_std)
        used_runs.append(n)
    return (np.array(raw_per_run), np.array(avg_per_run), used_runs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--intel-json', default='cached_results/intel_phase_noise/intel_per_sc_canonical.json')
    ap.add_argument('--cyw-data', default='data/nexmon/20260317')
    ap.add_argument('--out', default='/home/ward/WSR_Project/Writing/Media/intel_vs_cyw_per_sc_noise.png')
    args = ap.parse_args()

    intel_json = Path(args.intel_json)
    if not intel_json.is_absolute():
        intel_json = Path(__file__).resolve().parent.parent / intel_json
    cyw_data = Path(args.cyw_data)
    if not cyw_data.is_absolute():
        cyw_data = Path(__file__).resolve().parent.parent / cyw_data

    print(f'Loading Intel canonical data: {intel_json}')
    intel_arr, intel_names, intel_median, intel_mean = load_intel(intel_json)
    print(f'  {len(intel_names)} Intel datasets used')
    print(f'  Intel near-DC (SC 14-16) median across datasets: '
          f'{np.median(intel_median[14:17]):.3f} rad')

    cyw_runs = [r for r in range(6, 26) if r != 13]
    print(f'Loading CYW Dataset V (run {cyw_runs[0]}..{cyw_runs[-1]} except 13)...')
    cyw_raw, cyw_avg, cyw_used = aggregate_cyw(cyw_data, cyw_runs)
    print(f'  {len(cyw_used)} CYW runs used: {cyw_used}')
    cyw_raw_mean = cyw_raw.mean(axis=0)
    print(f'  CYW near-DC (SC 14-16) mean across runs:        '
          f'{cyw_raw_mean[14:17].mean():.3f} rad')

    sc_x = np.arange(30)
    uniform_lim = np.pi / np.sqrt(3)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14, 5),
                                    gridspec_kw={'width_ratios': [2, 1]})

    # --- Left panel: full per-SC profile, both platforms -------------------
    for r in intel_arr:
        axL.plot(sc_x, r, color='#1f77b4', alpha=0.18, lw=0.8)
    for r in cyw_raw:
        axL.plot(sc_x, r, color='#d62728', alpha=0.15, lw=0.8)
    axL.plot(sc_x, intel_median, color='#1f77b4', lw=2.2,
             label=f'Intel 5300 (median across {len(intel_names)} datasets)')
    axL.plot(sc_x, cyw_raw_mean, color='#d62728', lw=2.2,
             label=f'CYW43455 (mean across {len(cyw_used)} runs)')
    axL.axhline(uniform_lim, color='gray', ls='--', alpha=0.6,
                label=f'Uniform[-pi,pi] limit ({uniform_lim:.2f} rad)')
    axL.axvspan(13.5, 16.5, color='blue', alpha=0.10,
                label='SC 14-16 (near-DC, carriers -1, +1, +3)')
    axL.set_xlabel('Subcarrier index')
    axL.set_ylabel('Inter-packet dphase std (rad)')
    axL.set_title('Per-subcarrier phase noise: forward-reverse product channel')
    axL.set_ylim(0, 2.0)
    axL.set_xticks(sc_x)
    axL.tick_params(axis='x', labelsize=8)
    axL.legend(loc='lower right', fontsize=9)
    axL.grid(True, alpha=0.3)

    # --- Right panel: near-DC zoom (bar chart) -----------------------------
    near_x = np.array(SC_NEAR_DC)
    intel_near = intel_median[list(near_x)]
    cyw_near = cyw_raw_mean[list(near_x)]
    bar_w = 0.35

    bars_i = axR.bar(near_x - bar_w/2, intel_near, bar_w,
                     color='#1f77b4', label='Intel 5300 (median)', alpha=0.9)
    bars_c = axR.bar(near_x + bar_w/2, cyw_near, bar_w,
                     color='#d62728', label='CYW43455 (mean)', alpha=0.9)
    for b, v in zip(bars_i, intel_near):
        axR.text(b.get_x() + b.get_width()/2, v + 0.02, f'{v:.2f}',
                 ha='center', fontsize=10)
    for b, v in zip(bars_c, cyw_near):
        axR.text(b.get_x() + b.get_width()/2, v + 0.02, f'{v:.2f}',
                 ha='center', fontsize=10)

    ratio = float(np.mean(cyw_near) / np.mean(intel_near))
    axR.text(0.5, 0.95,
             f'Mean ratio CYW/Intel\nat near-DC: {ratio:.2f}x',
             transform=axR.transAxes, ha='center', va='top',
             fontsize=11, bbox=dict(facecolor='white', edgecolor='gray', alpha=0.85))
    axR.axhline(uniform_lim, color='gray', ls='--', alpha=0.6)
    axR.set_xticks(near_x)
    axR.set_xticklabels([f'SC {i}\n({c:+d})' for i, c in zip(near_x, [-1, 1, 3])])
    axR.set_ylim(0, 2.0)
    axR.set_ylabel('dphase std (rad)')
    axR.set_title('Near-DC zoom (SC 14-16)')
    axR.legend(fontsize=10)
    axR.grid(True, alpha=0.3, axis='y')

    fig.suptitle('Inter-packet phase noise: Intel 5300 vs CYW43455',
                 fontsize=13, y=1.00)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches='tight')
    print(f'\nSaved: {args.out}')

    # Also print a short summary for thesis prose
    print('\n--- Numbers for thesis prose ---')
    print(f'Intel: best-case (data_10cm_1) near-DC = '
          f'{intel_arr[intel_names.index("data_10cm_1") if "data_10cm_1" in intel_names else 0][14:17].mean():.3f} rad')
    print(f'Intel: median across {len(intel_names)} datasets, near-DC = '
          f'{np.median(intel_median[14:17]):.3f} rad, all-SC = '
          f'{np.median(intel_median):.3f} rad')
    print(f'CYW:   mean across {len(cyw_used)} runs, near-DC = '
          f'{cyw_raw_mean[14:17].mean():.3f} rad, all-SC = '
          f'{np.median(cyw_raw_mean):.3f} rad')


if __name__ == '__main__':
    main()
