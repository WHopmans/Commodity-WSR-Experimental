#!/usr/bin/env python3
"""Patch a baseline config for MUSIC-smoothed: full subcarrier range, no phase interp."""
import json
import sys

template_path = sys.argv[1]
output_path = sys.argv[2]
data_dir = sys.argv[3]
suffix = sys.argv[4]
debug_dir = sys.argv[5]

with open(template_path) as f:
    cfg = json.load(f)

cfg["input_TX_channel_csi_fn"]["value"]["tx1"]["csi_fn"] = f"{data_dir}/csi_tx_{suffix}.dat"
cfg["input_RX_channel_csi_fn"]["value"]["csi_fn"] = f"{data_dir}/csi_rx_{suffix}.dat"
cfg["input_displacement_csv_fn_rx"]["value"] = f"{data_dir}/rx_movement_{suffix}.csv"
cfg["output_aoa_profile_path"]["value"] = debug_dir
cfg["debug_dir"]["value"] = debug_dir
cfg["aoa_estimator"]["value"] = "music_smoothed"
cfg["scnum_start"]["value"] = 0
cfg["scnum_end"]["value"] = 29
cfg["interpolate_phase"]["value"] = False
cfg["music_subarray_size"] = {
    "desc": "Subarray size L for spatially-smoothed MUSIC",
    "value": 20,
}

with open(output_path, "w") as f:
    json.dump(cfg, f, indent=4)
