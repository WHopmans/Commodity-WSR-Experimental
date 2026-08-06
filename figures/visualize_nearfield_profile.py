#!/usr/bin/env python3
"""
Near-field 2D (x, y) position profile visualization.

Produces a heatmap over the spatial grid with optional ground-truth
and peak markers, plus profile slices through both the peak and GT.

Usage:
    python3 scripts/visualize_nearfield_profile.py \
        --file <profile.csv> --nx 100 --ny 100 \
        --x_min -3 --x_max 8 --y_min -3 --y_max 6

    # With ground truth marker:
    python3 scripts/visualize_nearfield_profile.py \
        --file <profile.csv> --nx 100 --ny 100 \
        --x_min -3 --x_max 8 --y_min -3 --y_max 6 \
        --gt_x 4.65 --gt_y 2.30
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import os


def main():
    parser = argparse.ArgumentParser(
        description="Near-field (x, y) position profile visualization")
    parser.add_argument("--file", required=True, help="Profile CSV file")
    parser.add_argument("--nx", type=int, required=True, help="X grid resolution")
    parser.add_argument("--ny", type=int, required=True, help="Y grid resolution")
    parser.add_argument("--x_min", type=float, required=True)
    parser.add_argument("--x_max", type=float, required=True)
    parser.add_argument("--y_min", type=float, required=True)
    parser.add_argument("--y_max", type=float, required=True)
    parser.add_argument("--gt_x", type=float, default=None,
                        help="Ground truth X position (meters)")
    parser.add_argument("--gt_y", type=float, default=None,
                        help="Ground truth Y position (meters)")
    parser.add_argument("-o", "--output", default=None,
                        help="Output PNG filename")
    args = parser.parse_args()

    # Load profile — the C++ pipeline writes shape (nPhi*nTheta, 1) or transposed
    raw = np.loadtxt(args.file, delimiter=',')
    spectrum = raw.flatten()

    nx, ny = args.nx, args.ny
    expected = nx * ny
    if spectrum.size != expected:
        raise ValueError(
            f"Profile has {spectrum.size} elements, expected nx*ny = {expected}")

    # Reshape: row-major with y as outer dimension (matches getBtermNearField2D)
    grid = spectrum.reshape(ny, nx)

    x = np.linspace(args.x_min, args.x_max, nx)
    y = np.linspace(args.y_min, args.y_max, ny)
    X, Y = np.meshgrid(x, y)

    # Find peak
    peak_flat = np.argmax(spectrum)
    peak_iy, peak_ix = divmod(peak_flat, nx)
    peak_x = x[peak_ix]
    peak_y = y[peak_iy]
    peak_val = spectrum[peak_flat]

    # Distance to GT
    dist_str = ""
    if args.gt_x is not None and args.gt_y is not None:
        dist = np.sqrt((peak_x - args.gt_x)**2 + (peak_y - args.gt_y)**2)
        dist_str = f"  |  Peak-to-GT: {dist:.2f} m"

    fig = plt.figure(figsize=(14, 12))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1], hspace=0.28, wspace=0.30)

    # --- Main heatmap (power-norm for better dynamic range) ---
    ax_heat = fig.add_subplot(gs[0, :])
    extent = [args.x_min, args.x_max, args.y_min, args.y_max]

    # Clip to 97th percentile and use power normalization for better dynamic range
    vmax = np.percentile(grid, 97)
    norm = PowerNorm(gamma=0.45, vmin=0, vmax=vmax, clip=True)

    im = ax_heat.imshow(grid, origin='lower', aspect='equal', extent=extent,
                        cmap='inferno', norm=norm, interpolation='bilinear')
    cbar = fig.colorbar(im, ax=ax_heat, shrink=0.85, pad=0.02)
    cbar.set_label('Spectrum (power-scaled)', fontsize=10)

    # Contour overlay at key levels
    levels = [0.1 * vmax, 0.25 * vmax, 0.5 * vmax, 0.75 * vmax]
    levels = [l for l in levels if l > 0]
    if levels:
        ax_heat.contour(X, Y, grid, levels=levels, colors='white',
                        linewidths=0.5, alpha=0.4)

    # Peak marker
    ax_heat.plot(peak_x, peak_y, 'c*', markersize=18, markeredgecolor='white',
                 markeredgewidth=0.8, label=f'Peak ({peak_x:.2f}, {peak_y:.2f})')

    # Ground truth marker
    if args.gt_x is not None and args.gt_y is not None:
        ax_heat.plot(args.gt_x, args.gt_y, 'g^', markersize=14,
                     markeredgecolor='white', markeredgewidth=1.5,
                     label=f'GT ({args.gt_x:.2f}, {args.gt_y:.2f})')
        # Line from peak to GT
        ax_heat.plot([peak_x, args.gt_x], [peak_y, args.gt_y],
                     'w--', linewidth=1, alpha=0.5)

    # RX origin — annotate with arrow if outside grid, plot directly if inside
    ox, oy = 0.0, 0.0
    if args.x_min <= ox <= args.x_max and args.y_min <= oy <= args.y_max:
        ax_heat.plot(ox, oy, 'ws', markersize=8, markeredgecolor='black',
                     markeredgewidth=1.0, label='RX origin')
    else:
        # Arrow from grid edge pointing toward origin
        arrow_x = args.x_min + 0.05 * (args.x_max - args.x_min)
        arrow_y = args.y_min + 0.05 * (args.y_max - args.y_min)
        ax_heat.annotate(f'RX ({ox:.0f},{oy:.0f})',
                         xy=(arrow_x, arrow_y), fontsize=8, color='white',
                         ha='left', va='bottom',
                         bbox=dict(boxstyle='round,pad=0.2', fc='black', alpha=0.5))

    # Keep axes tight to the search grid
    ax_heat.set_xlim(args.x_min, args.x_max)
    ax_heat.set_ylim(args.y_min, args.y_max)

    ax_heat.set_xlabel('X (meters)', fontsize=11)
    ax_heat.set_ylabel('Y (meters)', fontsize=11)
    ax_heat.set_title(f'Near-Field Position Profile{dist_str}', fontsize=13)
    ax_heat.legend(loc='upper left', fontsize=9, framealpha=0.8)

    # --- X slice through GT y (if available), else peak y ---
    ax_xslice = fig.add_subplot(gs[1, 0])
    if args.gt_y is not None:
        gt_iy = np.argmin(np.abs(y - args.gt_y))
        ax_xslice.plot(x, grid[gt_iy, :], color='green', linewidth=1.5,
                       alpha=0.8, label=f'Slice at GT Y={args.gt_y:.2f}')
    ax_xslice.plot(x, grid[peak_iy, :], color='steelblue', linewidth=1.5,
                   label=f'Slice at Peak Y={peak_y:.2f}')
    ax_xslice.axvline(peak_x, color='cyan', linestyle='--', alpha=0.7,
                      label=f'Peak X={peak_x:.2f}')
    if args.gt_x is not None:
        ax_xslice.axvline(args.gt_x, color='green', linestyle='--', alpha=0.8,
                          label=f'GT X={args.gt_x:.2f}')
    ax_xslice.set_xlabel('X (meters)', fontsize=10)
    ax_xslice.set_ylabel('Spectrum', fontsize=10)
    ax_xslice.set_title('X slices', fontsize=11)
    ax_xslice.legend(fontsize=8)
    ax_xslice.grid(alpha=0.3)

    # --- Y slice through GT x (if available), else peak x ---
    ax_yslice = fig.add_subplot(gs[1, 1])
    if args.gt_x is not None:
        gt_ix = np.argmin(np.abs(x - args.gt_x))
        ax_yslice.plot(y, grid[:, gt_ix], color='green', linewidth=1.5,
                       alpha=0.8, label=f'Slice at GT X={args.gt_x:.2f}')
    ax_yslice.plot(y, grid[:, peak_ix], color='steelblue', linewidth=1.5,
                   label=f'Slice at Peak X={peak_x:.2f}')
    ax_yslice.axvline(peak_y, color='cyan', linestyle='--', alpha=0.7,
                      label=f'Peak Y={peak_y:.2f}')
    if args.gt_y is not None:
        ax_yslice.axvline(args.gt_y, color='green', linestyle='--', alpha=0.8,
                          label=f'GT Y={args.gt_y:.2f}')
    ax_yslice.set_xlabel('Y (meters)', fontsize=10)
    ax_yslice.set_ylabel('Spectrum', fontsize=10)
    ax_yslice.set_title('Y slices', fontsize=11)
    ax_yslice.legend(fontsize=8)
    ax_yslice.grid(alpha=0.3)

    output = args.output
    if output is None:
        base_name, _ = os.path.splitext(args.file)
        output = base_name + "_nearfield.png"

    plt.savefig(output, dpi=150, bbox_inches='tight')
    print(f"Saved near-field profile to: {output}")


if __name__ == "__main__":
    main()
