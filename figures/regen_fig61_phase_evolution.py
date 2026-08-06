#!/usr/bin/env python3
"""Regenerate Figure 6.1 (phase_evolution_pcap.png) so the CFO drift is
actually visible.

The previous version clipped the y-axis to ~[-pi, pi], making the
self/peer drift indistinguishable from noise. This regeneration uses the
unwrapped phase with a y-axis that fits the full drift, and annotates the
measured drift rates.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from analyze_averaging_phase import read_pcap_csi  # noqa: E402


SC_INDEX = 31     # FFT bin for carrier -1 (near-DC); this is nexmon30 index 14
OUT_DIAG = Path("/tmp/phase_evolution_pcap_regen.png")  # render here first for review
RUN_DIR  = Path("data/nexmon/20260317/run_9")
OUT      = Path("/home/ward/WSR_Project/Writing/Media/phase_evolution_pcap.png")


def main():
    pcap = sorted(RUN_DIR.glob("*.pcap"))[0]
    self_csi, peer_csi, ts = read_pcap_csi(pcap, force_iq_swap=True)
    t = ts - ts[0]

    h_self = self_csi[:, SC_INDEX]
    h_peer = peer_csi[:, SC_INDEX]
    h_prod = h_self * h_peer

    ph_self = np.unwrap(np.angle(h_self))
    ph_peer = np.unwrap(np.angle(h_peer))
    ph_prod = np.unwrap(np.angle(h_prod))

    # Linear-fit slopes (rad/s)
    def slope(t, phi):
        return np.polyfit(t, phi, 1)[0]
    rate_self = slope(t, ph_self)
    rate_peer = slope(t, ph_peer)
    rate_prod = slope(t, ph_prod)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    # (a) Self phase
    axes[0].plot(t, ph_self, color='#1f77b4', linewidth=0.6)
    axes[0].set_ylabel('Phase (rad)')
    axes[0].set_title(f'(a) Self-channel unwrapped phase  [SC index {SC_INDEX}, carrier $-1$]')
    axes[0].text(0.98, 0.95, f'linear-fit drift = {rate_self:+.0f} rad/s',
                 transform=axes[0].transAxes, ha='right', va='top', fontsize=10,
                 bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.85))
    axes[0].grid(True, alpha=0.3)

    # (b) Peer phase
    axes[1].plot(t, ph_peer, color='#ff7f0e', linewidth=0.6)
    axes[1].set_ylabel('Phase (rad)')
    axes[1].set_title('(b) Peer-channel unwrapped phase')
    axes[1].text(0.98, 0.95, f'linear-fit drift = {rate_peer:+.0f} rad/s',
                 transform=axes[1].transAxes, ha='right', va='top', fontsize=10,
                 bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.85))
    axes[1].grid(True, alpha=0.3)

    # (c) Forward-reverse product phase
    axes[2].plot(t, ph_prod, color='#2ca02c', linewidth=0.6)
    axes[2].set_ylabel('Phase (rad)')
    axes[2].set_xlabel('Time (s)')
    axes[2].set_title('(c) Forward-reverse product phase (self $\\times$ peer)')
    axes[2].text(0.98, 0.95, f'residual drift = {rate_prod:+.1f} rad/s',
                 transform=axes[2].transAxes, ha='right', va='top', fontsize=10,
                 bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.85))
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(f'Dataset V, run 9, SC 14 (carrier $-1$): CFO cancellation via the '
                 f'forward-reverse product\n'
                 f'self drifts at {rate_self:+.0f} rad/s, peer drifts at {rate_peer:+.0f} '
                 f'rad/s; the product residual is {rate_prod:+.1f} rad/s (a '
                 f'${abs(rate_self/rate_prod):.0f}\\times$ reduction).',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIAG, dpi=150, bbox_inches='tight')
    print(f"Saved diagnostic (review before overwriting Writing/Media/): {OUT_DIAG}")
    print(f"(overwrite target: {OUT})")
    print(f"  self drift  = {rate_self:+.2f} rad/s ({rate_self/(2*np.pi):+.2f} Hz)")
    print(f"  peer drift  = {rate_peer:+.2f} rad/s ({rate_peer/(2*np.pi):+.2f} Hz)")
    print(f"  product res = {rate_prod:+.2f} rad/s ({rate_prod/(2*np.pi):+.2f} Hz)")
    print(f"  reduction   = {abs(rate_self/rate_prod):.0f}x")


if __name__ == "__main__":
    main()
