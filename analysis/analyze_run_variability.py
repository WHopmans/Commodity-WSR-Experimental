#!/usr/bin/env python3
"""
Analyze run-to-run variability using diagnostic JSONs from dump_diagnostics.

Loads all *_diagnostics.json files from a set of run directories,
cross-references with the corresponding *_stats_*.json for AoA error,
and produces correlation plots + a summary table.

Usage:
    python3 scripts/analyze_run_variability.py --base data/nexmon/20260310 --gt 36.6
    python3 scripts/analyze_run_variability.py --dirs run_1 run_2 run_3 --gt 36.6
"""

import argparse
import json
import glob
import os
import sys
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats as sp_stats


def find_diagnostics_and_stats(run_dir):
    """Find the diagnostics JSON and stats JSON in a run's debug/output dirs."""
    diag_files = glob.glob(os.path.join(run_dir, 'debug', '*_diagnostics.json'))
    stats_files = glob.glob(os.path.join(run_dir, 'output', '*_stats_*.json'))

    if not diag_files:
        return None, None
    # Take the first (usually only one TX)
    diag_file = sorted(diag_files)[0]
    stats_file = sorted(stats_files)[0] if stats_files else None
    return diag_file, stats_file


def load_run_data(run_dir, gt_azimuth):
    """Load diagnostics and compute AoA error from stats."""
    diag_file, stats_file = find_diagnostics_and_stats(run_dir)
    if diag_file is None:
        return None

    with open(diag_file) as f:
        diag = json.load(f)

    # Get AoA error from stats JSON
    aoa_errors = []
    if stats_file:
        with open(stats_file) as f:
            st = json.load(f)
        peaks = st.get('d_INFO_AOA_profile', {}).get('Top_N_peaks', {})
        for key in sorted(peaks.keys(), key=lambda k: int(k)):
            aoa_errors.append(abs(float(peaks[key].get('azimuth_error', 999))))
    elif gt_azimuth is not None and 'top_n_azimuths_deg' in diag:
        # Fall back: compute error from diagnostics azimuths
        for az in diag['top_n_azimuths_deg']:
            err = abs(az - gt_azimuth)
            if err > 180:
                err = 360 - err
            aoa_errors.append(err)

    if not aoa_errors:
        return None

    best_of_5_error = min(aoa_errors[:5]) if len(aoa_errors) >= 5 else min(aoa_errors)
    peak1_error = aoa_errors[0]

    diag['run_dir'] = os.path.basename(run_dir)
    diag['peak1_error'] = peak1_error
    diag['best_of_5_error'] = best_of_5_error
    diag['aoa_errors'] = aoa_errors

    return diag


def main():
    parser = argparse.ArgumentParser(description='Analyze run-to-run variability')
    parser.add_argument('--base', type=str, help='Base directory containing run_N subdirs')
    parser.add_argument('--dirs', nargs='+', help='Explicit list of run directories')
    parser.add_argument('--gt', type=float, required=True, help='Ground truth azimuth (degrees)')
    parser.add_argument('--out', type=str, default='results/variability_analysis',
                        help='Output directory for plots')
    args = parser.parse_args()

    # Discover run directories
    if args.dirs:
        run_dirs = args.dirs
    elif args.base:
        run_dirs = sorted(glob.glob(os.path.join(args.base, 'run_*')))
    else:
        print("Provide --base or --dirs", file=sys.stderr)
        sys.exit(1)

    # Load all runs
    runs = []
    for rd in run_dirs:
        data = load_run_data(rd, args.gt)
        if data is not None:
            runs.append(data)

    if not runs:
        print("No diagnostic data found. Did you run with dump_diagnostics: true?",
              file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(runs)} runs with diagnostics\n")

    os.makedirs(args.out, exist_ok=True)

    # Extract arrays for correlation analysis
    metrics = {
        'packets_used':         ('Packets Used', [r['packets_used'] for r in runs]),
        'avg_phase_noise_rad':  ('Avg Phase Noise (rad)', [r['avg_phase_noise_rad'] for r in runs]),
        'effective_aperture_m': ('Effective Aperture (m)', [r['effective_aperture_m'] for r in runs]),
        'peak1_peak2_ratio':    ('Peak1/Peak2 Ratio', [r['peak1_peak2_ratio'] for r in runs]),
        'profile_entropy':      ('Profile Entropy', [r['profile_entropy'] for r in runs]),
        'packet_rate_hz':       ('Packet Rate (Hz)', [r['packet_rate_hz'] for r in runs]),
        'mean_speed_m_s':       ('Mean Speed (m/s)', [r['mean_speed_m_s'] for r in runs]),
        'best_cfo_rad_s':       ('Best CFO (rad/s)', [r['best_cfo_rad_s'] for r in runs]),
        'duration_sec':         ('Duration (s)', [r['duration_sec'] for r in runs]),
        'total_path_length_m':  ('Total Path Length (m)', [r['total_path_length_m'] for r in runs]),
    }

    best5_errors = np.array([r['best_of_5_error'] for r in runs])
    peak1_errors = np.array([r['peak1_error'] for r in runs])

    # Print summary table
    print(f"{'Run':<12} {'Pkts':>6} {'Aperture':>9} {'PhNoise':>8} "
          f"{'P1/P2':>6} {'Entropy':>8} {'CFO':>8} {'Pk1Err':>7} {'Bo5Err':>7}")
    print("-" * 85)
    for r in runs:
        print(f"{r['run_dir']:<12} {r['packets_used']:>6} "
              f"{r['effective_aperture_m']:>9.3f} "
              f"{r['avg_phase_noise_rad']:>8.3f} "
              f"{r['peak1_peak2_ratio']:>6.2f} "
              f"{r['profile_entropy']:>8.3f} "
              f"{r['best_cfo_rad_s']:>8.2f} "
              f"{r['peak1_error']:>7.1f} "
              f"{r['best_of_5_error']:>7.1f}")

    # Correlation analysis
    print("\n--- Correlation with best-of-5 error ---")
    print(f"{'Metric':<25} {'Pearson r':>10} {'p-value':>10}")
    print("-" * 47)

    correlations = {}
    for key, (label, values) in metrics.items():
        vals = np.array(values)
        if np.std(vals) < 1e-10:
            continue
        r, p = sp_stats.pearsonr(vals, best5_errors)
        correlations[key] = (r, p, label, vals)
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        print(f"{label:<25} {r:>10.3f} {p:>10.4f} {sig}")

    # Plot: correlation scatter plots (top 6 by |r|)
    sorted_corr = sorted(correlations.items(), key=lambda x: abs(x[1][0]), reverse=True)
    n_plots = min(6, len(sorted_corr))

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes = axes.flatten()

    for idx in range(n_plots):
        key, (r, p, label, vals) = sorted_corr[idx]
        ax = axes[idx]
        ax.scatter(vals, best5_errors, c='steelblue', s=40, alpha=0.7)
        ax.set_xlabel(label, fontsize=10)
        ax.set_ylabel('Best-of-5 Error (deg)', fontsize=10)
        ax.set_title(f'r={r:.3f}, p={p:.3f}', fontsize=10)

        # Add trend line if significant
        if p < 0.1 and len(vals) > 2:
            z = np.polyfit(vals, best5_errors, 1)
            x_line = np.linspace(vals.min(), vals.max(), 50)
            ax.plot(x_line, np.polyval(z, x_line), 'r--', alpha=0.5)

    for idx in range(n_plots, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(f'Diagnostic Metrics vs AoA Error ({len(runs)} runs)', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, 'correlation_scatter.png'), dpi=150)
    print(f"\nSaved correlation plot to {args.out}/correlation_scatter.png")

    # Plot: per-subcarrier phase noise across runs
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    for r in runs:
        color = 'green' if r['best_of_5_error'] < 10 else \
                'orange' if r['best_of_5_error'] < 30 else 'red'
        ax2.plot(r['sc_phase_noise_std'], alpha=0.5, color=color,
                 label=f"{r['run_dir']} ({r['best_of_5_error']:.1f}deg)")
    ax2.set_xlabel('Subcarrier Index')
    ax2.set_ylabel('Inter-packet Phase Noise Std (rad)')
    ax2.set_title('Per-Subcarrier Phase Noise (green=<10deg, orange=<30deg, red=>30deg)')
    ax2.legend(fontsize=7, ncol=2, loc='upper right')
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, 'subcarrier_phase_noise.png'), dpi=150)
    print(f"Saved subcarrier phase noise plot to {args.out}/subcarrier_phase_noise.png")

    # Plot: per-subcarrier magnitude across runs
    fig3, ax3 = plt.subplots(figsize=(10, 5))
    for r in runs:
        color = 'green' if r['best_of_5_error'] < 10 else \
                'orange' if r['best_of_5_error'] < 30 else 'red'
        ax3.plot(r['sc_magnitude_mean'], alpha=0.5, color=color,
                 label=f"{r['run_dir']} ({r['best_of_5_error']:.1f}deg)")
    ax3.set_xlabel('Subcarrier Index')
    ax3.set_ylabel('Mean Magnitude')
    ax3.set_title('Per-Subcarrier Mean Magnitude (green=<10deg, orange=<30deg, red=>30deg)')
    ax3.legend(fontsize=7, ncol=2, loc='upper right')
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, 'subcarrier_magnitude.png'), dpi=150)
    print(f"Saved subcarrier magnitude plot to {args.out}/subcarrier_magnitude.png")

    # Save summary CSV
    csv_path = os.path.join(args.out, 'variability_summary.csv')
    with open(csv_path, 'w') as f:
        headers = ['run', 'packets', 'aperture_m', 'aperture_lambda', 'phase_noise_rad',
                   'peak1_peak2', 'entropy', 'cfo_rad_s', 'packet_rate_hz',
                   'speed_m_s', 'duration_s', 'path_length_m',
                   'peak1_error', 'best5_error']
        f.write(','.join(headers) + '\n')
        for r in runs:
            vals = [r['run_dir'], r['packets_used'], f"{r['effective_aperture_m']:.4f}",
                    f"{r['aperture_wavelengths']:.2f}", f"{r['avg_phase_noise_rad']:.4f}",
                    f"{r['peak1_peak2_ratio']:.4f}", f"{r['profile_entropy']:.4f}",
                    f"{r['best_cfo_rad_s']:.4f}", f"{r['packet_rate_hz']:.1f}",
                    f"{r['mean_speed_m_s']:.4f}", f"{r['duration_sec']:.3f}",
                    f"{r['total_path_length_m']:.4f}",
                    f"{r['peak1_error']:.2f}", f"{r['best_of_5_error']:.2f}"]
            f.write(','.join(str(v) for v in vals) + '\n')
    print(f"Saved summary CSV to {csv_path}")


if __name__ == '__main__':
    main()
