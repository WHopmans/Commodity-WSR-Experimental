#!/usr/bin/env python3
"""Generate presentation figures explaining Bartlett beamformer AoA estimation.

Usage:
    python3 scripts/presentation_figures.py -o results/presentation/
    python3 scripts/presentation_figures.py --frame 1
"""

import argparse
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec
from matplotlib.patches import Arc

# --- Consistent style ---
BLUE    = '#1565C0'
RED     = '#C62828'
PURPLE  = '#6A1B9A'
GREEN   = '#2E7D32'
ORANGE  = '#E65100'
GRAY    = '#757575'
LGRAY   = '#BDBDBD'
DARK    = '#212121'
YELLOW  = '#F9A825'

plt.rcParams.update({
    'font.size': 13,
    'font.family': 'sans-serif',
    'axes.titlesize': 15,
    'axes.titleweight': 'bold',
    'axes.labelsize': 13,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
    'savefig.bbox': 'tight',
    'savefig.dpi': 200,
    'lines.linewidth': 2,
})


def draw_phasor(ax, x, y, angle_rad, length=0.2, color=BLUE, lw=2.5,
                head_width=0.06, head_length=0.04):
    """Draw a phasor arrow at (x, y)."""
    dx = length * np.cos(angle_rad)
    dy = length * np.sin(angle_rad)
    ax.arrow(x, y, dx, dy, head_width=head_width, head_length=head_length,
             fc=color, ec=color, lw=lw, length_includes_head=True, zorder=5)


def frame1_synthetic_aperture(output_dir):
    """Frame 1: Robot collecting CSI at multiple positions = virtual antenna array."""
    fig, ax = plt.subplots(figsize=(10, 8))

    # Robot circular path
    M = 8
    theta_path = np.linspace(0.15 * np.pi, 1.85 * np.pi, M)
    radius = 1.8
    robot_x = radius * np.cos(theta_path)
    robot_y = radius * np.sin(theta_path)

    # Smooth path
    theta_smooth = np.linspace(0.1 * np.pi, 1.9 * np.pi, 200)
    ax.plot(radius * np.cos(theta_smooth), radius * np.sin(theta_smooth),
            '--', color=ORANGE, lw=2, alpha=0.5, zorder=1)

    # Direction arrow on path
    idx = 160
    ax.annotate('', xy=(radius * np.cos(theta_smooth[idx]),
                        radius * np.sin(theta_smooth[idx])),
                xytext=(radius * np.cos(theta_smooth[idx - 5]),
                        radius * np.sin(theta_smooth[idx - 5])),
                arrowprops=dict(arrowstyle='->', color=ORANGE, lw=2.5))

    # TX
    tx_x, tx_y = 5.5, 2.0
    ax.plot(tx_x, tx_y, '*', color=GREEN, markersize=25, zorder=6,
            markeredgecolor='white', markeredgewidth=1)
    ax.text(tx_x, tx_y + 0.5, 'TX', fontsize=16, fontweight='bold',
            color=GREEN, ha='center')

    # Wavefronts (arcs centered on TX)
    for rw in np.arange(2.0, 7.0, 0.8):
        angles = np.linspace(np.pi - 0.5, np.pi + 0.5, 80)
        wx = tx_x + rw * np.cos(angles)
        wy = tx_y + rw * np.sin(angles)
        mask = (wx > -3.5) & (wx < 4) & (wy > -3.5) & (wy < 4)
        ax.plot(wx[mask], wy[mask], '-', color=GREEN, alpha=0.12, lw=5)

    # CSI phasors and robot markers
    lam = 0.052
    for i in range(M):
        # Signal path line
        ax.plot([tx_x, robot_x[i]], [tx_y, robot_y[i]],
                '-', color=GREEN, alpha=0.15, lw=1)

        # Robot marker
        ax.plot(robot_x[i], robot_y[i], 'o', color=ORANGE, markersize=16,
                zorder=4, markeredgecolor='white', markeredgewidth=2)

        # Position label
        offset_x = -0.55 * np.cos(theta_path[i])
        offset_y = -0.55 * np.sin(theta_path[i])
        ax.text(robot_x[i] + offset_x, robot_y[i] + offset_y,
                f'$m_{i+1}$', fontsize=11, color=DARK, ha='center', va='center')

        # CSI phasor
        dist = np.hypot(tx_x - robot_x[i], tx_y - robot_y[i])
        phase = (4 * np.pi * dist / lam) % (2 * np.pi)
        phasor_scale = 0.45
        draw_phasor(ax, robot_x[i], robot_y[i], phase, length=phasor_scale,
                    color=BLUE, lw=2, head_width=0.1, head_length=0.06)

    # Annotations
    ax.text(0, -3.2,
            'Each position = one virtual antenna element\n'
            'Together they form a synthetic aperture array',
            fontsize=12, ha='center', va='top', color=DARK,
            bbox=dict(boxstyle='round,pad=0.6', facecolor='#E3F2FD',
                      edgecolor=BLUE, alpha=0.9))

    # Legend
    handles = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=ORANGE,
                    markersize=12, label='Robot position'),
        plt.Line2D([0], [0], marker='*', color='w', markerfacecolor=GREEN,
                    markersize=15, label='WiFi transmitter'),
        plt.Line2D([0], [0], color=BLUE, lw=2.5, label='CSI phasor $h(m)$'),
    ]
    ax.legend(handles=handles, loc='upper left', fontsize=11, framealpha=0.95)

    ax.set_xlim(-3.8, 7)
    ax.set_ylim(-3.8, 4.5)
    ax.set_aspect('equal')
    ax.set_xlabel('x (meters)', fontsize=13)
    ax.set_ylabel('y (meters)', fontsize=13)
    ax.set_title('Synthetic Aperture: CSI Collection Along Robot Trajectory')
    ax.grid(True, alpha=0.1)

    fig.savefig(output_dir / 'frame1_synthetic_aperture.png')
    plt.close()
    print("  Saved: frame1_synthetic_aperture.png")


def frame2_phase_difference(output_dir):
    """Frame 2: Geometric path difference creates phase shift encoding AoA."""
    fig, ax = plt.subplots(figsize=(10, 7))

    # Two positions
    m1 = np.array([0.0, 0.0])
    m2 = np.array([2.0, 0.7])
    d_vec = m2 - m1
    d_len = np.linalg.norm(d_vec)
    yaw = np.arctan2(d_vec[1], d_vec[0])

    # TX direction
    phi_true = 50  # degrees
    phi_rad = np.radians(phi_true)
    tx_dir = np.array([np.cos(phi_rad), np.sin(phi_rad)])

    # Positions
    for pos, label, va in [(m1, '$m$', 'top'), (m2, '$m$+1', 'top')]:
        ax.plot(*pos, 'o', color=ORANGE, markersize=18, zorder=6,
                markeredgecolor='white', markeredgewidth=2)
        ax.text(pos[0], pos[1] - 0.35, label, fontsize=14,
                fontweight='bold', color=DARK, ha='center', va=va)

    # Displacement vector d (thick orange)
    ax.annotate('', xy=m2, xytext=m1,
                arrowprops=dict(arrowstyle='->', color=ORANGE, lw=3))
    mid = (m1 + m2) / 2
    perp = np.array([-d_vec[1], d_vec[0]]) / d_len
    ax.text(mid[0] + perp[0] * 0.25, mid[1] + perp[1] * 0.25,
            '$\\mathbf{d}$', fontsize=18, fontweight='bold', color=ORANGE,
            ha='center', va='center')

    # Incoming wave direction (dashed green arrow from both positions)
    for pos in [m1, m2]:
        end = pos + tx_dir * 3.5
        ax.annotate('', xy=end, xytext=pos + tx_dir * 0.5,
                    arrowprops=dict(arrowstyle='->', color=GREEN, lw=2, ls='--'))

    ax.text(m1[0] + tx_dir[0] * 3.8, m1[1] + tx_dir[1] * 3.8,
            f'To TX ($\\phi$ = {phi_true}$\\degree$)',
            fontsize=13, color=GREEN, fontweight='bold')

    # Path length projection delta
    delta = np.dot(d_vec, tx_dir)
    proj_point = m1 + tx_dir * delta

    # Projection line from m2 perpendicular to TX direction
    ax.plot([m2[0], proj_point[0]], [m2[1], proj_point[1]],
            ':', color=GRAY, lw=2)

    # Delta arrow (red)
    ax.annotate('', xy=proj_point, xytext=m1,
                arrowprops=dict(arrowstyle='->', color=RED, lw=3))
    delta_mid = (m1 + proj_point) / 2
    delta_perp = np.array([-tx_dir[1], tx_dir[0]])
    ax.text(delta_mid[0] + delta_perp[0] * 0.3,
            delta_mid[1] + delta_perp[1] * 0.3,
            '$\\delta$', fontsize=18, fontweight='bold', color=RED)

    # Angle arc between d and TX direction
    arc_r = 0.8
    angle_start = np.degrees(yaw)
    angle_end = phi_true
    arc = Arc(m1, 2 * arc_r, 2 * arc_r, angle=0,
              theta1=angle_start, theta2=angle_end, color=DARK, lw=2)
    ax.add_patch(arc)
    arc_mid = np.radians((angle_start + angle_end) / 2)
    ax.text(m1[0] + (arc_r + 0.2) * np.cos(arc_mid),
            m1[1] + (arc_r + 0.2) * np.sin(arc_mid),
            '$\\phi - \\psi$', fontsize=14, color=DARK, ha='center', va='center')

    # Formula box
    formulas = (
        'Path length difference:\n'
        '$\\delta = |\\mathbf{d}| \\cdot \\cos(\\phi - \\psi)$\n\n'
        'Phase shift:\n'
        '$\\Delta\\varphi = \\frac{4\\pi\\delta}{\\lambda}$'
    )
    ax.text(0.98, 0.98, formulas, transform=ax.transAxes, fontsize=14,
            va='top', ha='right', fontfamily='serif',
            bbox=dict(boxstyle='round,pad=0.6', facecolor='#FFF9C4',
                      edgecolor=YELLOW, alpha=0.95))

    ax.set_xlim(-1.0, 5.0)
    ax.set_ylim(-1.0, 4.0)
    ax.set_aspect('equal')
    ax.set_xlabel('x (meters)', fontsize=13)
    ax.set_ylabel('y (meters)', fontsize=13)
    ax.set_title('Phase Difference from Path Length Projection')
    ax.grid(True, alpha=0.1)

    fig.savefig(output_dir / 'frame2_phase_difference.png')
    plt.close()
    print("  Saved: frame2_phase_difference.png")


def frame3_steering_vector(output_dir):
    """Frame 3: Steering vector matches measurement when angle is correct."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))

    M = 8
    lam = 0.052
    phi_true = 40

    # Positions along a path
    t = np.linspace(0, np.pi * 0.7, M)
    pos_x = 1.5 * t
    pos_y = 0.6 * np.sin(t * 1.5)

    cases = [
        (axes[0], phi_true, True),
        (axes[1], phi_true + 90, False),
    ]

    for ax, phi_deg, is_correct in cases:
        phi_rad = np.radians(phi_deg)

        # Path
        t_smooth = np.linspace(0, np.pi * 0.7, 100)
        ax.plot(1.5 * t_smooth, 0.6 * np.sin(t_smooth * 1.5),
                '--', color=ORANGE, lw=1.5, alpha=0.4)

        # Robot positions
        for i in range(M):
            ax.plot(pos_x[i], pos_y[i], 'o', color=ORANGE, markersize=12,
                    zorder=4, markeredgecolor='white', markeredgewidth=1.5)

        # Compute phases
        phi_true_rad = np.radians(phi_true)
        for i in range(M):
            dist_true = pos_x[i] * np.cos(phi_true_rad) + pos_y[i] * np.sin(phi_true_rad)
            phase_meas = (4 * np.pi * dist_true / lam) % (2 * np.pi)

            dist_steer = pos_x[i] * np.cos(phi_rad) + pos_y[i] * np.sin(phi_rad)
            phase_steer = (4 * np.pi * dist_steer / lam) % (2 * np.pi)

            # Measured (blue, above)
            draw_phasor(ax, pos_x[i], pos_y[i] + 0.25, phase_meas,
                        length=0.22, color=BLUE, lw=2, head_width=0.06, head_length=0.035)
            # Steering (red, below)
            draw_phasor(ax, pos_x[i], pos_y[i] - 0.25, phase_steer,
                        length=0.22, color=RED, lw=2, head_width=0.06, head_length=0.035)

        # Labels
        ax.plot([], [], '-', color=BLUE, lw=3, label='Measured $h(m)$')
        ax.plot([], [], '-', color=RED, lw=3, label=f'Steering $a(m, {phi_deg}\\degree)$')
        ax.legend(fontsize=11, loc='upper left', framealpha=0.95)

        # Result box
        if is_correct:
            text = 'Phases MATCH\nhigh $P(\\phi)$'
            box_color = GREEN
            bg = '#E8F5E9'
        else:
            text = 'Phases DIFFER\nlow $P(\\phi)$'
            box_color = RED
            bg = '#FFEBEE'

        ax.text(0.98, 0.05, text, transform=ax.transAxes, fontsize=14,
                ha='right', va='bottom', fontweight='bold', color=box_color,
                bbox=dict(boxstyle='round,pad=0.5', facecolor=bg,
                          edgecolor=box_color, lw=2))

        ax.set_title(f'$\\phi$ = {phi_deg}$\\degree$'
                     + (' (true direction)' if is_correct else ' (wrong direction)'),
                     fontsize=13)
        ax.set_xlim(-0.5, 4.0)
        ax.set_ylim(-0.9, 1.4)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.1)
        ax.set_xlabel('x (meters)')

    axes[0].set_ylabel('y (meters)')
    fig.suptitle('Steering Vector: Predicted vs Measured Phase Pattern',
                 fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()
    fig.savefig(output_dir / 'frame3_steering_vector.png')
    plt.close()
    print("  Saved: frame3_steering_vector.png")


def frame4_bartlett_power(output_dir):
    """Frame 4: Coherent summation visualized with unit-circle phasors."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 6),
                              gridspec_kw={'width_ratios': [1, 1, 0.8]})

    M = 6
    lam = 0.052
    phi_true = 40

    positions = np.linspace(0, 1.5, M)

    for col, (ax, phi_deg, label) in enumerate([
        (axes[0], phi_true, 'Correct angle'),
        (axes[1], phi_true + 90, 'Wrong angle'),
    ]):
        phi_rad = np.radians(phi_deg)
        phi_true_rad = np.radians(phi_true)

        # Compute product phases a*(m) * h(m)
        products = []
        for i in range(M):
            phase_meas = 4 * np.pi * positions[i] * np.cos(phi_true_rad) / lam
            phase_steer = 4 * np.pi * positions[i] * np.cos(phi_rad) / lam
            product_phase = phase_meas - phase_steer
            products.append(product_phase)

        # Draw unit circle
        theta_c = np.linspace(0, 2 * np.pi, 100)
        circle_r = 0.9
        ax.plot(circle_r * np.cos(theta_c), circle_r * np.sin(theta_c),
                '-', color=LGRAY, lw=1.5)
        ax.axhline(0, color=LGRAY, lw=0.5, alpha=0.5)
        ax.axvline(0, color=LGRAY, lw=0.5, alpha=0.5)

        # Individual product phasors
        colors_m = plt.cm.viridis(np.linspace(0.2, 0.8, M))
        for i in range(M):
            dx = circle_r * np.cos(products[i])
            dy = circle_r * np.sin(products[i])
            ax.arrow(0, 0, dx * 0.9, dy * 0.9,
                     head_width=0.08, head_length=0.05,
                     fc=colors_m[i], ec=colors_m[i], lw=2,
                     length_includes_head=True, alpha=0.6, zorder=3)

        # Resultant (sum)
        sum_re = sum(np.cos(p) for p in products)
        sum_im = sum(np.sin(p) for p in products)
        resultant_mag = np.hypot(sum_re, sum_im)
        resultant_angle = np.arctan2(sum_im, sum_re)

        # Scale resultant to show relative to M
        scale = circle_r / M
        ax.arrow(0, 0, sum_re * scale * 0.9, sum_im * scale * 0.9,
                 head_width=0.1, head_length=0.06,
                 fc=PURPLE, ec=PURPLE, lw=3,
                 length_includes_head=True, zorder=5)

        power = resultant_mag**2
        max_power = M**2

        result_color = GREEN if phi_deg == phi_true else RED
        ax.text(0, -1.35,
                f'$P(\\phi)$ = {power:.1f} / {max_power:.0f}',
                fontsize=14, ha='center', va='top', fontweight='bold',
                color=result_color)

        ax.set_title(f'{label} ($\\phi$ = {phi_deg}$\\degree$)', fontsize=13)
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.5, 1.3)
        ax.set_aspect('equal')
        ax.axis('off')

        # Arrow labels
        ax.plot([], [], '-', color=colors_m[M // 2], lw=2, alpha=0.6,
                label=f'$a^*(m) \\cdot h(m)$')
        ax.plot([], [], '-', color=PURPLE, lw=3, label='Sum (resultant)')
        ax.legend(fontsize=10, loc='upper right', framealpha=0.9)

    # Right panel: formula
    ax_f = axes[2]
    ax_f.axis('off')
    formula = (
        'Bartlett Beamformer\n'
        '━━━━━━━━━━━━━━━━━\n\n'
        '$P(\\phi) = \\left|\\mathbf{a}(\\phi)^H \\mathbf{h}\\right|^2$\n\n'
        '$= \\left|\\sum_{m=1}^{M}'
        ' a^*(m) \\cdot h(m)\\right|^2$\n\n'
        '━━━━━━━━━━━━━━━━━\n\n'
        'Correct $\\phi$:\n'
        '  products align $\\rightarrow$ large $|\\Sigma|^2$\n\n'
        'Wrong $\\phi$:\n'
        '  products cancel $\\rightarrow$ small $|\\Sigma|^2$'
    )
    ax_f.text(0.5, 0.5, formula, transform=ax_f.transAxes, fontsize=13,
              ha='center', va='center', fontfamily='serif',
              bbox=dict(boxstyle='round,pad=0.8', facecolor='#FFF9C4',
                        edgecolor=YELLOW, lw=1.5))

    fig.suptitle('Bartlett Power: Coherent vs Incoherent Summation',
                 fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()
    fig.savefig(output_dir / 'frame4_bartlett_power.png')
    plt.close()
    print("  Saved: frame4_bartlett_power.png")


def frame5_azimuth_profile(output_dir):
    """Frame 5: Sweeping phi to build the 1D profile. Clean ideal case."""
    fig, ax = plt.subplots(figsize=(12, 5.5))

    # Simulate with moderate noise (good SNR to show ideal behavior)
    M = 50
    lam = 0.052
    phi_true = 37.3
    np.random.seed(42)

    t = np.linspace(0, 2 * np.pi * 0.8, M)
    r = 0.3
    pos_x = r * np.cos(t)
    pos_y = r * np.sin(t)

    phi_grid = np.linspace(-180, 180, 360)
    profile = np.zeros(360)

    phi_true_rad = np.radians(phi_true)
    signal = np.exp(-1j * 4 * np.pi / lam *
                    (pos_x * np.cos(phi_true_rad) + pos_y * np.sin(phi_true_rad)))
    noise = 0.15 * (np.random.randn(M) + 1j * np.random.randn(M))
    measured = signal + noise

    for i, phi in enumerate(phi_grid):
        phi_rad = np.radians(phi)
        steering = np.exp(-1j * 4 * np.pi / lam *
                          (pos_x * np.cos(phi_rad) + pos_y * np.sin(phi_rad)))
        profile[i] = np.abs(np.conj(steering) @ measured)**2

    profile /= profile.max()

    # Plot
    ax.fill_between(phi_grid, profile, alpha=0.15, color=PURPLE)
    ax.plot(phi_grid, profile, '-', color=PURPLE, lw=2.5, label='$P(\\phi)$')

    # GT and peak
    peak_idx = np.argmax(profile)
    ax.axvline(phi_true, color=GREEN, lw=2.5, ls='--', alpha=0.8,
               label=f'Ground truth = {phi_true}$\\degree$')
    ax.plot(phi_grid[peak_idx], profile[peak_idx], 'v', color=RED,
            markersize=14, zorder=6,
            label=f'Peak = {phi_grid[peak_idx]:.0f}$\\degree$')

    # Annotate the sweep concept
    ax.annotate('Sweep $\\phi$ from $-180\\degree$ to $+180\\degree$\n'
                'and evaluate $P(\\phi)$ at each angle',
                xy=(-120, 0.6), fontsize=12, color=DARK,
                bbox=dict(boxstyle='round,pad=0.4', facecolor='#F3E5F5',
                          edgecolor=PURPLE, alpha=0.9))

    ax.set_xlabel('Candidate azimuth $\\phi$ (degrees)', fontsize=13)
    ax.set_ylabel('Normalized Bartlett Power $P(\\phi)$', fontsize=13)
    ax.set_title('1D Azimuth Profile: Peak Indicates Estimated AoA')
    ax.legend(fontsize=12, loc='upper right')
    ax.set_xlim(-180, 180)
    ax.set_ylim(0, 1.08)
    ax.grid(True, alpha=0.15)

    fig.savefig(output_dir / 'frame5_azimuth_profile.png')
    plt.close()
    print("  Saved: frame5_azimuth_profile.png")


def frame6_2d_heatmap(output_dir):
    """Frame 6: Extending to 2D (phi x theta) search grid."""
    fig = plt.figure(figsize=(15, 6))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.2, 2, 1.2], wspace=0.35)

    M = 40
    lam = 0.052
    phi_true = 37.3
    np.random.seed(42)

    t = np.linspace(0, 2 * np.pi * 0.8, M)
    r = 0.3
    pos_x = r * np.cos(t)
    pos_y = r * np.sin(t)

    nphi, ntheta = 180, 45
    phi_grid = np.linspace(-180, 180, nphi)
    theta_grid = np.linspace(1, 90, ntheta)  # avoid theta=0

    phi_true_rad = np.radians(phi_true)
    # Signal arrives at theta=90 (horizontal)
    signal = np.exp(-1j * 4 * np.pi / lam *
                    (pos_x * np.cos(phi_true_rad) + pos_y * np.sin(phi_true_rad)))
    noise = 0.15 * (np.random.randn(M) + 1j * np.random.randn(M))
    measured = signal + noise

    profile_2d = np.zeros((ntheta, nphi))
    for i, phi in enumerate(phi_grid):
        phi_rad = np.radians(phi)
        for j, theta in enumerate(theta_grid):
            theta_rad = np.radians(theta)
            path = np.sin(theta_rad) * (pos_x * np.cos(phi_rad) +
                                         pos_y * np.sin(phi_rad))
            steering = np.exp(-1j * 4 * np.pi / lam * path)
            profile_2d[j, i] = np.abs(np.conj(steering) @ measured)**2

    profile_2d /= profile_2d.max()

    # LEFT: 1D slice at theta ~ 0
    ax_left = fig.add_subplot(gs[0])
    slice_low = profile_2d[1, :]  # theta ~ 2 deg
    ax_left.plot(phi_grid, slice_low / max(slice_low.max(), 1e-10),
                 '-', color=GRAY, lw=2)
    ax_left.axvline(phi_true, color=GREEN, lw=2, ls='--', alpha=0.7)
    ax_left.set_title('$\\theta \\approx 0\\degree$\n(no discrimination)', fontsize=12,
                      color=RED)
    ax_left.set_xlabel('Azimuth $\\phi$ (deg)')
    ax_left.set_ylabel('Normalized Power')
    ax_left.set_xlim(-180, 180)
    ax_left.set_ylim(0, 1.1)
    ax_left.grid(True, alpha=0.15)

    # CENTER: 2D heatmap
    ax_center = fig.add_subplot(gs[1])
    extent = [-180, 180, theta_grid[0], theta_grid[-1]]
    im = ax_center.imshow(profile_2d, aspect='auto', origin='lower',
                           extent=extent, cmap='inferno', vmin=0, vmax=1)
    ax_center.axvline(phi_true, color=GREEN, lw=2, ls='--', alpha=0.8)

    # Mark peak
    peak_flat = np.argmax(profile_2d)
    pj, pi = np.unravel_index(peak_flat, profile_2d.shape)
    ax_center.plot(phi_grid[pi], theta_grid[pj], 'x', color='white',
                   markersize=15, markeredgewidth=3, zorder=6)
    ax_center.text(phi_grid[pi] + 5, theta_grid[pj] - 5, 'Peak',
                   color='white', fontsize=11, fontweight='bold')

    ax_center.set_xlabel('Azimuth $\\phi$ (degrees)')
    ax_center.set_ylabel('Elevation $\\theta$ (degrees)')
    ax_center.set_title('2D Bartlett Profile (360 $\\times$ 90)', fontsize=13)
    plt.colorbar(im, ax=ax_center, shrink=0.85, label='Power', pad=0.02)

    # Horizontal lines showing the two slices
    ax_center.axhline(theta_grid[1], color=RED, lw=1.5, ls=':', alpha=0.7)
    ax_center.axhline(theta_grid[-1], color=GREEN, lw=1.5, ls=':', alpha=0.7)

    # RIGHT: max-over-theta marginal
    ax_right = fig.add_subplot(gs[2])
    marginal = profile_2d.max(axis=0)
    marginal /= marginal.max()

    # Also show the theta=90 slice
    slice_90 = profile_2d[-1, :]
    slice_90 /= slice_90.max()

    ax_right.plot(phi_grid, slice_90, '-', color=GREEN, lw=1.5, alpha=0.5,
                  label='$\\theta = 90\\degree$ slice')
    ax_right.plot(phi_grid, marginal, '-', color=PURPLE, lw=2.5,
                  label='max over $\\theta$')
    ax_right.axvline(phi_true, color=GREEN, lw=2, ls='--', alpha=0.7)
    ax_right.set_title('Azimuth Marginal\n(max over $\\theta$)', fontsize=12,
                       color=PURPLE)
    ax_right.set_xlabel('Azimuth $\\phi$ (deg)')
    ax_right.set_xlim(-180, 180)
    ax_right.set_ylim(0, 1.1)
    ax_right.legend(fontsize=9, loc='upper left')
    ax_right.grid(True, alpha=0.15)

    fig.suptitle('Extending to 2D: Adding Elevation $\\theta$ to the Search Grid',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig(output_dir / 'frame6_2d_heatmap.png')
    plt.close()
    print("  Saved: frame6_2d_heatmap.png")


def frame7_comparison(output_dir):
    """Frame 7: Bar chart of actual experimental errors -- 2D vs 3D."""
    import json
    from pathlib import Path

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    phi_true = 37.3
    data_base = Path('data/nexmon/20260317')
    moving_runs = list(range(6, 26))  # skip static runs 1-5

    # Collect peak azimuths from stats JSONs
    peaks_2d = {}
    peaks_3d = {}

    for r in moving_runs:
        # 2D stats (from output/ or all_results.json)
        f2d = data_base / f'run_{r}' / 'output' / f'tx1_stats_run_{r}.json'
        if not f2d.exists():
            # Try the batch results
            batch_f = Path('results/20260317/all_results.json')
            if batch_f.exists():
                with open(batch_f) as f:
                    batch = json.load(f)
                key = f'run_{r}'
                if key in batch:
                    p = batch[key].get('d_INFO_AOA_profile', {}).get('Top_N_peaks', {})
                    if '1' in p:
                        peaks_2d[r] = p['1']['estimated_azimuth']
        else:
            with open(f2d) as f:
                s = json.load(f)
            p = s.get('d_INFO_AOA_profile', {}).get('Top_N_peaks', {})
            if '1' in p:
                peaks_2d[r] = p['1']['estimated_azimuth']

        # 3D stats
        f3d = data_base / f'run_{r}' / 'output_3D_ntheta90' / f'tx1_stats_run_{r}.json'
        if f3d.exists():
            with open(f3d) as f:
                s = json.load(f)
            p = s.get('d_INFO_AOA_profile', {}).get('Top_N_peaks', {})
            if '1' in p:
                peaks_3d[r] = p['1']['estimated_azimuth']

    has_data = len(peaks_2d) >= 3 and len(peaks_3d) >= 3

    if has_data:
        common_runs = sorted(set(peaks_2d.keys()) & set(peaks_3d.keys()))
        errors_2d = [abs(peaks_2d[r] - phi_true) for r in common_runs]
        errors_3d = [abs(peaks_3d[r] - phi_true) for r in common_runs]
        # Wrap errors > 180
        errors_2d = [min(e, 360 - e) for e in errors_2d]
        errors_3d = [min(e, 360 - e) for e in errors_3d]

        x = np.arange(len(common_runs))
        w = 0.38

        # Left: grouped bar chart
        ax = axes[0]
        ax.bar(x - w/2, errors_2d, w, color=RED, alpha=0.8, label='2D (ntheta=1)')
        ax.bar(x + w/2, errors_3d, w, color=GREEN, alpha=0.8, label='3D (ntheta=90)')
        ax.set_xticks(x)
        ax.set_xticklabels([str(r) for r in common_runs], fontsize=9)
        ax.set_xlabel('Run number', fontsize=12)
        ax.set_ylabel('Azimuth error (degrees)', fontsize=12)
        ax.set_title('Per-Run Error Comparison', fontsize=13)
        ax.axhline(90, color=GRAY, ls='--', lw=1, alpha=0.4, label='Random baseline')
        ax.legend(fontsize=10)
        ax.set_ylim(0, 180)
        ax.grid(True, alpha=0.15, axis='y')

        # Right: scatter of peak azimuths
        ax2 = axes[1]
        az_2d = [peaks_2d[r] for r in common_runs]
        az_3d = [peaks_3d[r] for r in common_runs]

        ax2.scatter(x - 0.15, az_2d, s=80, color=RED, zorder=4,
                    edgecolors='white', linewidths=1.5, label='2D (ntheta=1)')
        ax2.scatter(x + 0.15, az_3d, s=80, color=GREEN, zorder=4,
                    edgecolors='white', linewidths=1.5, label='3D (ntheta=90)')
        ax2.axhline(phi_true, color=GREEN, lw=2.5, ls='--', alpha=0.6,
                    label=f'GT = {phi_true}$\\degree$')
        ax2.set_xticks(x)
        ax2.set_xticklabels([str(r) for r in common_runs], fontsize=9)
        ax2.set_xlabel('Run number', fontsize=12)
        ax2.set_ylabel('Estimated azimuth (degrees)', fontsize=12)
        ax2.set_title('Peak Azimuth per Run', fontsize=13)
        ax2.set_ylim(-180, 180)
        ax2.legend(fontsize=10, loc='lower left')
        ax2.grid(True, alpha=0.15)

        # Add median annotations
        med_2d = np.median(errors_2d)
        med_3d = np.median(errors_3d)
        std_2d = np.std(az_2d)
        std_3d = np.std(az_3d)

        fig.text(0.5, 0.01,
                 f'2D: median error = {med_2d:.0f}$\\degree$, '
                 f'azimuth std = {std_2d:.0f}$\\degree$   |   '
                 f'3D: median error = {med_3d:.0f}$\\degree$, '
                 f'azimuth std = {std_3d:.0f}$\\degree$',
                 fontsize=12, ha='center', va='bottom',
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='#F5F5F5',
                           edgecolor=GRAY))
    else:
        # No data available -- show placeholder
        for ax in axes:
            ax.text(0.5, 0.5, 'Run experiments first:\n'
                    'bash batch/run_all.sh\n'
                    'bash batch/run_all.sh -s 3D_ntheta90',
                    transform=ax.transAxes, fontsize=14, ha='center', va='center',
                    color=GRAY)
            ax.set_title('No experimental data available')

    fig.suptitle('Experimental Comparison: 2D vs 3D Beamformer on 20260317 Data',
                 fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()
    fig.savefig(output_dir / 'frame7_comparison.png')
    plt.close()
    print("  Saved: frame7_comparison.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-o', '--output', default='results/presentation/',
                        help='Output directory')
    parser.add_argument('--frame', type=int, default=None,
                        help='Generate only this frame (1-7)')
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = {
        1: frame1_synthetic_aperture,
        2: frame2_phase_difference,
        3: frame3_steering_vector,
        4: frame4_bartlett_power,
        5: frame5_azimuth_profile,
        6: frame6_2d_heatmap,
        7: frame7_comparison,
    }

    if args.frame:
        if args.frame in frames:
            print(f"Generating frame {args.frame}...")
            frames[args.frame](output_dir)
        else:
            print(f"Unknown frame: {args.frame}. Valid: 1-7")
    else:
        print(f"Generating all 7 frames to {output_dir}/")
        for num, func in frames.items():
            print(f"  Frame {num}...")
            func(output_dir)

    print("Done.")


if __name__ == "__main__":
    main()
