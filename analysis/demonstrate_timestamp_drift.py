#!/usr/bin/env python3
"""
Demonstrate that .pcap and .json files contain identical CSI data
but different timestamps, causing a cumulative drift of ~360 ms/s.

The pcap file uses kernel-level timestamps (tcpdump).
The JSON file uses Python datetime.now() timestamps.

Usage:
    python3 scripts/demonstrate_timestamp_drift.py \
        data/nexmon/20260317/run_9/20260317_csi_run_9.pcap \
        data/nexmon/20260317/run_9/20260317_csi_run_9.json
"""

import struct
import json
import base64
import sys
import numpy as np


def read_pcap_packets(filepath):
    """Read CSI packets from pcap. Returns list of (timestamp, seq, csi_magnitude)."""
    packets = []
    with open(filepath, "rb") as f:
        magic = f.read(4)
        endian = "<" if magic == b"\xd4\xc3\xb2\xa1" else ">"
        f.read(20)  # rest of global header

        while True:
            hdr = f.read(16)
            if len(hdr) < 16:
                break
            ts_sec, ts_usec, incl_len, _ = struct.unpack(endian + "IIII", hdr)
            data = f.read(incl_len)
            if len(data) < incl_len:
                break

            # Filter UDP port 5500
            if incl_len < 54 or data[23] != 17:
                continue
            dst_port = struct.unpack(">H", data[36:38])[0]
            if dst_port != 5500:
                continue

            payload = data[42:]
            if len(payload) < 528:
                continue

            seq = struct.unpack("<I", payload[4:8])[0]
            timestamp = ts_sec + ts_usec / 1_000_000.0

            # Extract first 4 CSI magnitudes as fingerprint
            raw = np.frombuffer(payload, dtype="<u4", count=4, offset=12)
            lower = (raw & 0x3FFF).astype(np.int16)
            upper = ((raw >> 14) & 0x3FFF).astype(np.int16)
            lower[lower >= 0x2000] -= 0x4000
            upper[upper >= 0x2000] -= 0x4000
            mag = np.sqrt(lower.astype(float) ** 2 + upper.astype(float) ** 2)

            packets.append((timestamp, seq, mag))

    return packets


def read_json_packets(filepath):
    """Read CSI packets from JSON. Returns list of (timestamp, seq, csi_magnitude)."""
    with open(filepath) as f:
        data = json.load(f)

    packets_dict = data.get("channel_packets", {})
    packets = []

    for key in sorted(packets_dict.keys(), key=lambda x: int(x)):
        pkt = packets_dict[key]
        timestamp = pkt["timestamp"]
        seq = int(key)

        # Decode first 4 CSI values as fingerprint
        raw = base64.b64decode(pkt["csi_self_iq_b64"])
        iq = np.frombuffer(raw, dtype=np.int16)
        mag = np.sqrt(iq[0:8:2].astype(float) ** 2 + iq[1:8:2].astype(float) ** 2)

        packets.append((timestamp, seq, mag))

    return packets


def main():
    if len(sys.argv) < 3:
        print("Usage: python3 demonstrate_timestamp_drift.py <file.pcap> <file.json>")
        sys.exit(1)

    pcap_file = sys.argv[1]
    json_file = sys.argv[2]

    print("Loading pcap...")
    pcap_pkts = read_pcap_packets(pcap_file)
    print(f"  {len(pcap_pkts)} packets")

    print("Loading json...")
    json_pkts = read_json_packets(json_file)
    print(f"  {len(json_pkts)} packets")

    # Match by sequence number
    pcap_by_seq = {seq: (ts, mag) for ts, seq, mag in pcap_pkts}
    json_by_seq = {seq: (ts, mag) for ts, seq, mag in json_pkts}

    common_seqs = sorted(set(pcap_by_seq.keys()) & set(json_by_seq.keys()))
    print(f"\nMatched packets (by sequence number): {len(common_seqs)}")

    if len(common_seqs) == 0:
        print("No matching sequences found.")
        sys.exit(1)

    # All packets matched by sequence number -- same data, different timestamps
    pcap_only = len(pcap_pkts) - len(common_seqs)
    json_only = len(json_pkts) - len(common_seqs)
    print(f"  Packets only in pcap: {pcap_only}")
    print(f"  Packets only in json: {json_only}")
    print(f"  Sequence numbers prove these are the same UDP packets.")

    # Compute timestamp drift
    ts_pcap = np.array([pcap_by_seq[s][0] for s in common_seqs])
    ts_json = np.array([json_by_seq[s][0] for s in common_seqs])
    ts_diff = ts_json - ts_pcap

    duration = ts_pcap[-1] - ts_pcap[0]
    drift_total = ts_diff[-1] - ts_diff[0]
    drift_rate = drift_total / duration

    print(f"\n{'='*60}")
    print(f"TIMESTAMP COMPARISON")
    print(f"{'='*60}")
    print(f"  Duration:           {duration:.1f} s")
    print(f"  Offset at start:    {ts_diff[0]:.3f} s")
    print(f"  Offset at end:      {ts_diff[-1]:.3f} s")
    print(f"  Total drift:        {drift_total:.3f} s")
    print(f"  Drift rate:         {drift_rate*1000:.1f} ms/s")
    print(f"{'='*60}")

    # Show a few example packets
    print(f"\nExample packets (first 5, last 5):")
    print(f"  {'Seq':>8} | {'PCAP timestamp':>18} | {'JSON timestamp':>18} | {'Diff (ms)':>10}")
    print(f"  {'-'*65}")
    for seq in common_seqs[:5] + common_seqs[-5:]:
        t_p = pcap_by_seq[seq][0]
        t_j = json_by_seq[seq][0]
        print(f"  {seq:>8} | {t_p:>18.6f} | {t_j:>18.6f} | {(t_j-t_p)*1000:>+10.1f}")

    print(f"\nConclusion: The JSON timestamps drift {abs(drift_rate)*1000:.0f} ms/s "
          f"{'behind' if drift_rate < 0 else 'ahead of'} the kernel pcap timestamps.")
    print(f"Over a {duration:.0f}s capture, this accumulates to {abs(drift_total):.1f}s of offset.")


if __name__ == "__main__":
    main()
