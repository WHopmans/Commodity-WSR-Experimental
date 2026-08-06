#!/usr/bin/env python3
"""
Run a stride sweep on 20260317 data to map per-packet SNR vs beamformer accuracy.
Creates configs and runs batch for each stride value.

Usage:
    python3 batch/run_packet_sweep.py
    python3 batch/run_packet_sweep.py --strides 2 4 6 8 10 15 25 35 75 150 200

"""
import json
import subprocess
import argparse
import math
import os
import statistics

TEMPLATE = "config/config_iq_pcap.json"
DATA_DIR = "./data/nexmon/20260317"
LAMBDA = 3e8 / ((5000 + 157 * 5) * 1e6)
V_NOMINAL = 0.047   # m/s, r=0.200m group
F_PKT = 829         # Hz, raw packet rate
PRODUCT_NOISE = 1.58 # rad

# Fill gaps between existing 1,3,5,20,50,100
DEFAULT_STRIDES = [2, 4, 6, 8, 10, 15, 25, 35, 75, 150, 200]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strides", nargs="+", type=int, default=DEFAULT_STRIDES)
    parser.add_argument("--dry-run", action="store_true", help="Print configs without running")
    args = parser.parse_args()

    nyquist_mm = LAMBDA / 2 * 1000

    print(f"{'Stride':>6} | {'Eff Hz':>6} | {'Pkts':>5} | {'Signal':>8} | {'SNR dB':>7} | {'Spacing':>8}")
    print("-" * 55)

    for stride in sorted(args.strides):
        eff_hz = F_PKT / stride
        approx_pkts = 10500 // stride
        sig = 4 * math.pi * V_NOMINAL / (eff_hz * LAMBDA)
        snr = 20 * math.log10(sig / PRODUCT_NOISE)
        spacing_mm = V_NOMINAL / eff_hz * 1000

        warn = " << NYQUIST" if spacing_mm > nyquist_mm else ""
        print(f"{stride:>6} | {eff_hz:>5.0f} | {approx_pkts:>5} | {sig:>8.4f} | {snr:>6.1f} | {spacing_mm:>6.1f}mm{warn}")

        # Create config if needed
        config_path = f"config/config_iq_pcap_stride{stride}.json"
        if not os.path.exists(config_path):
            base = json.load(open(TEMPLATE))
            base["subsample_stride"]["value"] = stride
            json.dump(base, open(config_path, "w"), indent=4)

        if args.dry_run:
            continue

        suffix = f"iq_pcap_stride{stride}"

        # Skip if already done (check moving runs 6-25, need at least 18)
        done = sum(1 for r in range(6, 26)
                   if os.path.exists(f"{DATA_DIR}/run_{r}/output_{suffix}/tx1_stats_run_{r}.json"))
        if done >= 18:
            print(f"  Already done ({done} runs)")
            continue

        print(f"  Running...", flush=True)
        subprocess.run([
            "bash", "batch/run_all.sh",
            "-d", DATA_DIR, "-t", config_path, "-s", suffix, "-f", "pcap"
        ], capture_output=True)
        print(f"  Done.")

    # Print results summary for all available strides
    print(f"\n{'='*100}")
    print(f"{'Stride':>6} | {'SNR dB':>7} | {'Pkts':>5} | {'Med':>6} | {'<30':>6} | {'<15':>6} | {'Std':>6} | {'Time':>6}")
    print(f"{'-'*100}")

    all_strides = sorted(set(args.strides + [1, 3, 5, 20, 50, 100]))
    for stride in all_strides:
        suffix = f"iq_pcap_stride{stride}"
        if stride == 1:
            suffix = "E1_stride1_iq"
        errs, times = [], []
        for run in range(6, 26):
            f = f"{DATA_DIR}/run_{run}/output_{suffix}/tx1_stats_run_{run}.json"
            if os.path.exists(f):
                s = json.load(open(f))
                errs.append(abs(s["d_INFO_AOA_profile"]["Top_N_peaks"]["1"]["azimuth_error"]))
                times.append(s["c_INFO_Performance"]["time(sec)"])
        if not errs:
            continue
        eff_hz = F_PKT / stride
        sig = 4 * math.pi * V_NOMINAL / (eff_hz * LAMBDA)
        snr = 20 * math.log10(sig / PRODUCT_NOISE)
        med = statistics.median(errs)
        b30 = sum(1 for e in errs if e < 30)
        b15 = sum(1 for e in errs if e < 15)
        std = statistics.stdev(errs) if len(errs) > 1 else 0
        avg_t = statistics.mean(times)
        print(f"{stride:>6} | {snr:>6.1f} | {10500//stride:>5} | {med:>5.1f} | {b30:>4}/{len(errs)} | {b15:>4}/{len(errs)} | {std:>5.1f} | {avg_t:>5.1f}s")


if __name__ == "__main__":
    main()
