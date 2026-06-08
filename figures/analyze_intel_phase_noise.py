#!/usr/bin/env python3
"""Analyze phase noise characteristics of Intel 5300 .dat files.
Compare with CYW43455 noise to quantify the hardware difference.

Usage:
    python3 scripts/analyze_intel_phase_noise.py --data-root data/single_antenna
    python3 scripts/analyze_intel_phase_noise.py --run data/single_antenna/data_10cm_1
"""

import argparse
import struct
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# Intel 5300 CSI parsing constants
BITS_PER_COMPONENT = 8
PADDING_BITS = 3
SUBCARRIERS = 30


def read_bfee_file(filename):
    """Read Intel 5300 .dat file, return list of CSI packets."""
    with open(filename, 'rb') as f:
        data = f.read()

    packets = []
    pos = 0

    while pos < len(data) - 2:
        # Field length (2 bytes, big-endian unsigned)
        field_len = struct.unpack('>H', data[pos:pos+2])[0]
        pos += 2

        if pos + field_len > len(data):
            break

        # field_len includes the 1-byte type code at offset 0; skip it.
        # 0xBB (187) is the CSI beamforming-feedback record.
        code = data[pos]
        payload = data[pos+1:pos+field_len]
        pos += field_len

        if code != 0xBB or len(payload) < 24:
            continue

        # Parse header (matches read_bfee_timestamp_mac in WSR_Util.cpp:175)
        timestamp_low = struct.unpack('<I', payload[0:4])[0]
        bfee_count = struct.unpack('<H', payload[4:6])[0]
        nrx = payload[8]
        ntx = payload[9]
        rssi_a = struct.unpack('<b', bytes([payload[10]]))[0]
        rssi_b = struct.unpack('<b', bytes([payload[11]]))[0]
        rssi_c = struct.unpack('<b', bytes([payload[12]]))[0]
        noise = struct.unpack('<b', bytes([payload[13]]))[0]
        agc = payload[14]
        antenna_sel = payload[15]
        length = struct.unpack('<H', payload[16:18])[0]
        fake_rate = struct.unpack('<H', payload[18:20])[0]
        tv_sec = struct.unpack('<I', payload[20:24])[0]
        tv_usec = struct.unpack('<I', payload[24:28])[0]
        ts_unix = tv_sec + tv_usec * 1e-6
        # MAC at 28..33, frame_count at 34..37; CSI payload begins at 38.
        frame_count = struct.unpack('<I', payload[34:38])[0]

        csi_data = payload[38:]
        if len(csi_data) < 2:
            continue

        # Extract full CSI tensor (Nrx, Ntx, 30 SC) complex.
        # Halperin read_bfee.c convention: 3 padding bits at the START of every
        # subcarrier (not just every 10 SC), i.e. 90 padding bits per packet.
        csi_full = np.zeros((nrx, ntx, SUBCARRIERS), dtype=complex)
        bit_idx = 0

        for sc in range(SUBCARRIERS):
            bit_idx += PADDING_BITS

            for tx in range(ntx):
                for rx in range(nrx):
                    byte_offset = bit_idx // 8
                    bit_offset = bit_idx % 8

                    if byte_offset + 2 > len(csi_data):
                        break

                    if byte_offset + 3 <= len(csi_data):
                        val = csi_data[byte_offset] | (csi_data[byte_offset+1] << 8) | (csi_data[byte_offset+2] << 16)
                    elif byte_offset + 2 <= len(csi_data):
                        val = csi_data[byte_offset] | (csi_data[byte_offset+1] << 8)
                    else:
                        val = csi_data[byte_offset]

                    real_val = (val >> bit_offset) & 0xFF
                    if real_val >= 128:
                        real_val -= 256

                    imag_val = (val >> (bit_offset + BITS_PER_COMPONENT)) & 0xFF
                    if imag_val >= 128:
                        imag_val -= 256

                    csi_full[rx, tx, sc] = complex(real_val, imag_val)
                    bit_idx += 2 * BITS_PER_COMPONENT

        packets.append({
            'timestamp': timestamp_low,
            'ts_unix': ts_unix,          # tv_sec + tv_usec * 1e-6, used for rx/tx pairing
            'bfee_count': bfee_count,
            'frame_count': frame_count,
            'csi_full': csi_full,        # (Nrx, Ntx, 30) complex
            'csi': csi_full[0, 0, :],    # back-compat: rx0/tx0 self channel
            'nrx': nrx,
            'ntx': ntx,
            'rssi': rssi_a,
            'noise': noise,
        })

    return packets


def pair_rx_tx_packets(rx_pkts, tx_pkts, threshold=0.001):
    """Pair rx-robot and tx-robot packets by Unix timestamp.

    Mirrors the algorithm in WSR_Util.cpp:getForwardReverseChannel_v2 — for each
    tx packet, advance through rx packets until |ts_offset - calibration| <
    threshold. Returns matched index pairs (i_rx, i_tx).
    """
    rx_ts = np.array([p['ts_unix'] for p in rx_pkts])
    tx_ts = np.array([p['ts_unix'] for p in tx_pkts])
    predef = rx_ts[0] - tx_ts[0]

    paired = []
    itr_k = itr_l = 0
    while itr_k < len(tx_pkts) and itr_l < len(rx_pkts):
        a = rx_ts[itr_l] - tx_ts[itr_k] - predef
        if abs(a) > threshold:
            if rx_ts[itr_l] > tx_ts[itr_k] + predef:
                itr_k += 1
            else:
                itr_l += 1
        else:
            paired.append((itr_l, itr_k))
            itr_k += 1
            itr_l += 1
    return paired


def analyze_phase_noise(rx_pkts, tx_pkts=None, threshold=0.001):
    """Compute per-subcarrier inter-packet phase noise on the forward-reverse
    product channel (canonical WSR-Toolbox method).

    If tx_pkts is None, falls back to self-channel only (rx0/tx0) — for
    diagnostic purposes; does NOT reproduce the canonical 0.822 rad value.

    Returns a dict with per-SC arrays for both self and product channels.
    """
    if len(rx_pkts) < 2:
        return None

    nrx = rx_pkts[0]['nrx']
    ntx = rx_pkts[0]['ntx']

    # Self channel: rx0, tx0 (single-direction channel from rx_pkts only)
    csi_self_only = np.array([p['csi_full'][0, 0, :] for p in rx_pkts])
    phases_s = np.unwrap(np.angle(csi_self_only), axis=0)
    dphase_s = np.diff(phases_s, axis=0)
    noise_per_sc_self = np.std(dphase_s, axis=0)

    # Forward-reverse product channel: pair rx and tx packets, multiply csi[0,0,:].
    # Matches WSR_Util.cpp:getForwardReverseChannel_v2 and reproduces the C++
    # toolbox's tx1_*_all_channel_data.json output byte-for-byte.
    paired = []
    if tx_pkts is not None:
        paired = pair_rx_tx_packets(rx_pkts, tx_pkts, threshold=threshold)

    if len(paired) < 2:
        noise_per_sc_prod = np.full(SUBCARRIERS, np.nan)
        dphase_prod = np.zeros((0, SUBCARRIERS))
        prod = np.zeros((0, SUBCARRIERS), dtype=complex)
        n_paired = 0
    else:
        csi_rx = np.array([rx_pkts[i_rx]['csi_full'][0, 0, :] for i_rx, _ in paired])
        csi_tx = np.array([tx_pkts[i_tx]['csi_full'][0, 0, :] for _, i_tx in paired])
        prod = csi_rx * csi_tx
        phases_p = np.unwrap(np.angle(prod), axis=0)
        dphase_prod = np.diff(phases_p, axis=0)
        noise_per_sc_prod = np.std(dphase_prod, axis=0)
        n_paired = len(paired)

    # Near-DC region matches the C++ toolbox: SC 14, 15, 16 = carriers -1, +1, +3
    near_dc = slice(14, 17)

    return {
        'n_packets_rx': len(rx_pkts),
        'n_packets_tx': len(tx_pkts) if tx_pkts is not None else 0,
        'n_paired': n_paired,
        'nrx': nrx,
        'ntx': ntx,
        'noise_per_sc_self': noise_per_sc_self,
        'noise_per_sc_prod': noise_per_sc_prod,
        'noise_per_sc': noise_per_sc_prod,         # alias: prod is canonical
        'noise_median_self': float(np.median(noise_per_sc_self)),
        'noise_median_prod': float(np.nanmedian(noise_per_sc_prod)),
        'noise_near_dc_median_prod': float(np.nanmedian(noise_per_sc_prod[near_dc])),
        'noise_near_dc_mean_prod': float(np.nanmean(noise_per_sc_prod[near_dc])),
        'noise_median': float(np.nanmedian(noise_per_sc_prod)),  # back-compat
        'noise_mean': float(np.nanmean(noise_per_sc_prod)),
        'mag_mean_per_sc_prod': np.nanmean(np.abs(prod), axis=0) if n_paired else np.zeros(SUBCARRIERS),
        'mag_overall': float(np.nanmean(np.abs(prod))) if n_paired else 0.0,
        'dphase': dphase_prod,
    }


def main():
    parser = argparse.ArgumentParser(description='Compute per-subcarrier '
        'phase noise on the forward-reverse product channel for Intel 5300 '
        'datasets, matching the WSR-Toolbox C++ pipeline.')
    parser.add_argument('--data-root', default='data/single_antenna',
                        help='Root directory with Intel .dat datasets')
    parser.add_argument('--run', default=None,
                        help='Specific run directory (e.g., data/single_antenna/data_10cm_1)')
    parser.add_argument('-o', '--output', default='results/intel_phase_noise',
                        help='Output directory')
    parser.add_argument('--threshold', type=float, default=0.001,
                        help='Timestamp pairing threshold in seconds (default 1 ms)')
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.run:
        run_dirs = [Path(args.run)]
    else:
        run_dirs = sorted(Path(args.data_root).glob('data_*'))

    all_results = []
    for run_dir in run_dirs:
        rx_files = sorted(run_dir.glob('csi_rx_*.dat'))
        tx_files = sorted(run_dir.glob('csi_tx_*.dat'))
        if not rx_files or not tx_files:
            print(f"  {run_dir.name}: missing rx or tx .dat, skipping")
            continue

        print(f"Processing {run_dir.name}...")
        rx_pkts = read_bfee_file(str(rx_files[0]))
        tx_pkts = read_bfee_file(str(tx_files[0]))
        if len(rx_pkts) < 10 or len(tx_pkts) < 10:
            print(f"  Too few packets, skipping")
            continue

        result = analyze_phase_noise(rx_pkts, tx_pkts, threshold=args.threshold)
        if result is None:
            continue

        result['name'] = run_dir.name
        all_results.append(result)
        print(f"  rx={result['n_packets_rx']}, tx={result['n_packets_tx']}, "
              f"paired={result['n_paired']}")
        print(f"  Near-DC (SC 14-16) median: {result['noise_near_dc_median_prod']:.3f} rad")
        print(f"  All-SC median:             {result['noise_median_prod']:.3f} rad")

    if not all_results:
        print("No valid datasets.")
        return

    # Aggregate across datasets
    per_sc_array = np.array([r['noise_per_sc_prod'] for r in all_results])
    per_sc_median = np.nanmedian(per_sc_array, axis=0)
    per_sc_mean = np.nanmean(per_sc_array, axis=0)
    near_dc_med = float(np.nanmedian(per_sc_median[14:17]))
    all_sc_med = float(np.nanmedian(per_sc_median))

    print(f"\n=== Aggregated across {len(all_results)} Intel datasets ===")
    print(f"  Near-DC (SC 14-16) median across datasets: {near_dc_med:.3f} rad")
    print(f"  All-SC median across datasets:             {all_sc_med:.3f} rad")
    print(f"  Uniform[-pi,pi] limit: {np.pi/np.sqrt(3):.3f} rad")

    # Save canonical results JSON for downstream figure scripts
    import json
    canonical = {
        'method': 'forward-reverse product channel (rx*tx, paired by Unix '
                  'timestamp), unwrap angle per SC, np.diff, np.std',
        'n_datasets': len(all_results),
        'subcarriers': SUBCARRIERS,
        'near_dc_indices': [14, 15, 16],
        'overall_summary': {
            'near_dc_median_rad': near_dc_med,
            'all_sc_median_rad': all_sc_med,
            'uniform_limit_rad': float(np.pi / np.sqrt(3)),
        },
        'per_sc_median_across_datasets': per_sc_median.tolist(),
        'per_sc_mean_across_datasets': per_sc_mean.tolist(),
        'per_dataset': [{
            'name': r['name'],
            'n_paired': r['n_paired'],
            'noise_per_sc_prod': r['noise_per_sc_prod'].tolist(),
            'near_dc_median': r['noise_near_dc_median_prod'],
            'all_sc_median': r['noise_median_prod'],
        } for r in all_results],
    }
    out_json = out_dir / 'intel_per_sc_canonical.json'
    with open(out_json, 'w') as f:
        json.dump(canonical, f, indent=2)
    print(f"\nSaved canonical results: {out_json}")

    # Diagnostic per-SC plot (Intel only; full Intel-vs-CYW figure built
    # separately in scripts/build_intel_vs_cyw_per_sc_figure.py)
    fig, ax = plt.subplots(figsize=(10, 5))
    sc_x = np.arange(SUBCARRIERS)
    for r in all_results:
        ax.plot(sc_x, r['noise_per_sc_prod'], alpha=0.3, lw=0.8)
    ax.plot(sc_x, per_sc_median, color='black', lw=2,
            label=f'Median across {len(all_results)} datasets')
    ax.axhline(np.pi / np.sqrt(3), color='gray', ls='--', alpha=0.5,
               label=f'Uniform limit ({np.pi/np.sqrt(3):.2f})')
    ax.axvspan(13.5, 16.5, color='blue', alpha=0.1, label='SC 14-16 (near-DC)')
    ax.set_xlabel('Subcarrier index (carrier -28 ... +28)')
    ax.set_ylabel('Inter-packet dphase std (rad)')
    ax.set_title(f'Intel 5300: per-subcarrier phase noise '
                 f'(forward-reverse product, {len(all_results)} datasets)')
    ax.legend(fontsize=9)
    ax.set_xticks(sc_x)
    fig.tight_layout()
    fig.savefig(out_dir / 'intel_per_sc_canonical.png', dpi=150)
    plt.close(fig)
    print(f"Saved diagnostic plot: {out_dir / 'intel_per_sc_canonical.png'}")


if __name__ == '__main__':
    main()
