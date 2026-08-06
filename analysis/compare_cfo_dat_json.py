#!/usr/bin/env python3
"""
Compare CFO characteristics between Intel .dat (two-device, original hardware)
and Nexmon .json (single-device, current hardware).

Plots overlaid inter-packet phase rate histograms to show that:
  - .dat distribution is tight, centered near 0 (CFO cancels in forward-reverse product)
  - .json distribution is offset by the CFO (CFO does NOT cancel)

Usage:
  python3 scripts/compare_cfo_dat_json.py \
      --dat-dir /home/ward/WSR_Project/WSR-Toolbox-cpp/data/Sample_data/two_antenna/ \
      --json data/nexmon/20260218/run_1/20260218_csi_run_1.json \
      -o results/cfo_dat_vs_json.png
"""
import argparse
import base64
import json
import struct
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SUBCARRIERS = 30
NFFT = 64
LOGICAL_CARRIERS_30 = np.array([
    -28, -26, -24, -22, -20, -18, -16, -14, -12, -10, -8, -6, -4, -2, -1,
      1,   3,   5,   7,   9,  11,  13,  15,  17,  19,  21,  23,  25,  27,  28
])
PHYSICAL_CARRIERS = NFFT // 2 + LOGICAL_CARRIERS_30

PACKET_INTEGRITY = 187  # code byte value for CSI records in .dat


# ---------------------------------------------------------------------------
# Intel .dat reader (Linux 802.11n CSI Tool format)
# ---------------------------------------------------------------------------
def read_intel_dat(filename):
    """Read an Intel CSI .dat file.

    Returns list of dicts with keys: timestamp, frame_count, mac, csi, nrx, ntx.
    CSI is a complex array of shape (30, nrx*ntx).
    """
    data = Path(filename).read_bytes()
    pos = 0
    packets = []

    while pos < len(data) - 3:
        # Record header: 1 skip byte, 1 byte packet_length, 1 byte code
        pos += 1  # skip
        if pos + 2 > len(data):
            break
        packet_length = data[pos]
        code = data[pos + 1]
        pos += 2

        total_bytes = max(packet_length - 1, 0)

        if code == PACKET_INTEGRITY and total_bytes >= 38:
            payload = data[pos:pos + total_bytes]
            if len(payload) < 38:
                pos += total_bytes
                continue

            timestamp_low = struct.unpack_from("<I", payload, 0)[0]
            bfee_count = struct.unpack_from("<H", payload, 4)[0]
            nrx = payload[8]
            ntx = payload[9]
            rssi_a = payload[10]
            noise = payload[13]
            agc = payload[14]
            antenna_sel = payload[15]
            csi_len = struct.unpack_from("<H", payload, 16)[0]
            tv_sec = struct.unpack_from("<I", payload, 20)[0]
            tv_usec = struct.unpack_from("<I", payload, 24)[0]
            mac_bytes = payload[28:34]
            frame_count = struct.unpack_from("<I", payload, 34)[0]

            timestamp = tv_sec + tv_usec * 1e-6
            mac = ":".join(f"{b}" for b in mac_bytes)

            # Parse CSI: 30 subcarriers, each with 3 padding bits then
            # nrx*ntx channels of (8-bit real, 8-bit imag)
            channels = nrx * ntx
            csi_payload = payload[38:]
            csi = np.zeros((SUBCARRIERS, channels), dtype=np.complex128)

            bit_index = 0
            for sc in range(SUBCARRIERS):
                bit_index += 3  # padding
                for ch in range(channels):
                    byte_idx = bit_index // 8
                    remainder = bit_index % 8

                    if byte_idx + 2 < len(csi_payload):
                        # Extract 8-bit signed real
                        raw_real = ((csi_payload[byte_idx] >> remainder) |
                                    (csi_payload[byte_idx + 1] << (8 - remainder))) & 0xFF
                        # Extract 8-bit signed imag
                        raw_imag = ((csi_payload[byte_idx + 1] >> remainder) |
                                    (csi_payload[byte_idx + 2] << (8 - remainder))) & 0xFF

                        # Convert to signed int8 via array cast
                        real = np.array(raw_real, dtype=np.uint8).view(np.int8)
                        imag = np.array(raw_imag, dtype=np.uint8).view(np.int8)
                        csi[sc, ch] = complex(float(real), float(imag))

                    bit_index += 16  # 8 bits real + 8 bits imag

            packets.append({
                "timestamp": timestamp,
                "frame_count": frame_count,
                "mac": mac,
                "csi": csi,
                "nrx": nrx,
                "ntx": ntx,
            })
        else:
            pass  # skip non-CSI records

        pos += total_bytes

    return packets


def load_dat_pair(dat_dir):
    """Load csi_rx.dat + csi_tx.dat, match by frame_count, compute FRP.

    Returns (timestamps, frp) where frp is (N, 30).
    """
    rx_path = Path(dat_dir) / "csi_rx.dat"
    tx_path = Path(dat_dir) / "csi_tx.dat"

    if not rx_path.exists() or not tx_path.exists():
        sys.exit(f"Need both csi_rx.dat and csi_tx.dat in {dat_dir}")

    print(f"  Reading {rx_path}...")
    rx_packets = read_intel_dat(rx_path)
    print(f"    {len(rx_packets)} RX packets")

    print(f"  Reading {tx_path}...")
    tx_packets = read_intel_dat(tx_path)
    print(f"    {len(tx_packets)} TX packets")

    # Build lookup by frame_count
    tx_by_fc = {p["frame_count"]: p for p in tx_packets}

    timestamps = []
    frp_list = []
    for rx_pkt in rx_packets:
        fc = rx_pkt["frame_count"]
        if fc in tx_by_fc:
            tx_pkt = tx_by_fc[fc]
            # FRP = hForward * hReverse (channel 0 only)
            h_fwd = tx_pkt["csi"][:, 0]
            h_rev = rx_pkt["csi"][:, 0]
            frp_list.append(h_fwd * h_rev)
            timestamps.append(rx_pkt["timestamp"])

    print(f"    {len(timestamps)} matched pairs")
    return np.array(timestamps), np.array(frp_list)


# ---------------------------------------------------------------------------
# Nexmon .json reader (reused from demonstrate_cfo_residual.py)
# ---------------------------------------------------------------------------
def load_nexmon_json(json_path):
    """Load Nexmon JSON → (timestamps, frp) where frp = csi_self * csi_peer."""
    with open(json_path) as f:
        data = json.load(f)

    packets = data["channel_packets"]
    timestamps = []
    frp_list = []

    for seq_key in sorted(packets.keys(), key=int):
        pkt = packets[seq_key]
        timestamps.append(pkt["timestamp"])
        raw_s = base64.b64decode(pkt["csi_self_iq_b64"])
        raw_p = base64.b64decode(pkt["csi_peer_iq_b64"])
        iq_s = np.frombuffer(raw_s, dtype=np.int16)
        iq_p = np.frombuffer(raw_p, dtype=np.int16)
        cs = iq_s[0::2].astype(np.float64) + 1j * iq_s[1::2].astype(np.float64)
        cp = iq_p[0::2].astype(np.float64) + 1j * iq_p[1::2].astype(np.float64)
        frp_list.append(cs[PHYSICAL_CARRIERS] * cp[PHYSICAL_CARRIERS])

    return np.array(timestamps), np.array(frp_list)


def compute_phase_rates(timestamps, frp, sc_range=(0, 29)):
    """Compute subcarrier-averaged inter-packet phase rates."""
    dt = np.diff(timestamps)
    rates = []
    for m in range(1, len(timestamps)):
        if dt[m - 1] <= 0:
            continue
        corr = np.sum(frp[m, sc_range[0]:sc_range[1]+1] *
                       np.conj(frp[m-1, sc_range[0]:sc_range[1]+1]))
        rates.append(np.angle(corr) / dt[m - 1])
    return np.array(rates)


def main():
    parser = argparse.ArgumentParser(
        description="Compare CFO in Intel .dat vs Nexmon .json")
    parser.add_argument("--dat-dir", required=True,
                        help="Directory containing csi_rx.dat + csi_tx.dat")
    parser.add_argument("--json", required=True, help="Nexmon JSON CSI file")
    parser.add_argument("-o", "--output", default="results/cfo_dat_vs_json.png")
    parser.add_argument("--max-packets", type=int, default=5000,
                        help="Max packets per source")
    args = parser.parse_args()

    # Load .dat pair
    print("Loading Intel .dat pair...")
    dat_ts, dat_frp = load_dat_pair(args.dat_dir)
    N_dat = min(len(dat_ts), args.max_packets)
    dat_ts = dat_ts[:N_dat]
    dat_frp = dat_frp[:N_dat]

    # Load .json
    print(f"\nLoading Nexmon JSON: {args.json}...")
    json_ts, json_frp = load_nexmon_json(args.json)
    N_json = min(len(json_ts), args.max_packets)
    json_ts = json_ts[:N_json]
    json_frp = json_frp[:N_json]

    print(f"\nComputing phase rates...")

    # All subcarriers
    dat_rates = compute_phase_rates(dat_ts, dat_frp, sc_range=(0, 29))
    json_rates = compute_phase_rates(json_ts, json_frp, sc_range=(0, 29))

    # Center subcarriers (14-15)
    dat_rates_center = compute_phase_rates(dat_ts, dat_frp, sc_range=(14, 15))
    json_rates_center = compute_phase_rates(json_ts, json_frp, sc_range=(14, 15))

    print(f"  .dat  all-SC: mean={np.mean(dat_rates):.1f}, "
          f"std={np.std(dat_rates):.1f} rad/s")
    print(f"  .json all-SC: mean={np.mean(json_rates):.1f}, "
          f"std={np.std(json_rates):.1f} rad/s")
    print(f"  .dat  center: mean={np.mean(dat_rates_center):.1f}, "
          f"std={np.std(dat_rates_center):.1f} rad/s")
    print(f"  .json center: mean={np.mean(json_rates_center):.1f}, "
          f"std={np.std(json_rates_center):.1f} rad/s")

    # -----------------------------------------------------------------------
    # Plot: 2x1 — top: all subcarriers, bottom: center subcarriers
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    fig.suptitle("Inter-Packet Phase Rate: Intel .dat vs Nexmon .json\n"
                 "(Forward-Reverse Product)",
                 fontsize=14, fontweight="bold")

    for ax, dat_r, json_r, label in [
        (axes[0], dat_rates, json_rates, "All 30 subcarriers"),
        (axes[1], dat_rates_center, json_rates_center, "Center subcarriers (14-15)")
    ]:
        # Clip to reasonable range for visualization
        clip = 300
        dat_clipped = dat_r[(dat_r > -clip) & (dat_r < clip)]
        json_clipped = json_r[(json_r > -clip) & (json_r < clip)]

        bins = np.linspace(-clip, clip, 120)
        ax.hist(dat_clipped, bins=bins, alpha=0.6, color="steelblue", density=True,
                label=f".dat (Intel, N={len(dat_r)}, "
                      f"mean={np.mean(dat_r):.1f}, std={np.std(dat_r):.1f})")
        ax.hist(json_clipped, bins=bins, alpha=0.6, color="coral", density=True,
                label=f".json (Nexmon, N={len(json_r)}, "
                      f"mean={np.mean(json_r):.1f}, std={np.std(json_r):.1f})")
        ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
        ax.axvline(np.median(dat_r), color="steelblue", linewidth=2,
                   linestyle="--", label=f".dat median: {np.median(dat_r):.1f}")
        ax.axvline(np.median(json_r), color="coral", linewidth=2,
                   linestyle="--", label=f".json median: {np.median(json_r):.1f}")
        ax.set_xlabel("Phase rate (rad/s)")
        ax.set_ylabel("Density")
        ax.set_title(label)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"\nFigure saved to {args.output}")
    plt.close(fig)


if __name__ == "__main__":
    main()
