#!/usr/bin/env python3
"""
Generate MUSIC configs for 20260218 dataset, with and without CFO correction.
Creates configs20260218_music_none/ and configs20260218_music_grid/ directories.

Usage: python3 create_batch_configs_20260218_music.py
"""
import json
import os
from pathlib import Path

TEMPLATE = Path("config/config_ward.json")
DATA_DIR = Path("data/nexmon/20260218")
DATE_STR = "20260218"

with open(TEMPLATE) as f:
    base_config = json.load(f)

# Common patches for all MUSIC configs
COMMON_PATCHES = {
    "aoa_estimator": "music",
    "ntheta": 1,
    "max_packets_to_process": 2500,
    "displacement_type": "2D",
    "cfo_sign": "positive",
    "debug": True,
    "num_sources": 1,
}

VARIANTS = {
    "music_none": {"cfo_method": "none"},
    "music_grid": {"cfo_method": "grid_search"},
}

# Discover runs
run_dirs = sorted(DATA_DIR.glob("run_*"), key=lambda p: int(p.name.split("_")[1]))

for variant_name, variant_patches in VARIANTS.items():
    out_dir = Path(f"generated_configs/configs20260218_{variant_name}")
    out_dir.mkdir(exist_ok=True)
    count = 0

    for run_dir in run_dirs:
        run_name = run_dir.name
        run_num = run_name.split("_")[1]

        config = json.loads(json.dumps(base_config))

        # Apply common patches
        for key, value in COMMON_PATCHES.items():
            if key in config:
                config[key]["value"] = value

        # Apply variant-specific patches
        for key, value in variant_patches.items():
            if key in config:
                config[key]["value"] = value

        # Set per-run paths
        config["input_TX_channel_csi_fn"]["value"]["tx1"]["csi_fn"] = \
            f"./{run_dir}/{DATE_STR}_csi_{run_name}.json"
        config["input_RX_channel_csi_fn"]["value"]["csi_fn"] = \
            f"./{run_dir}/{DATE_STR}_csi_{run_name}.json"
        config["input_displacement_csv_fn_rx"]["value"] = \
            f"./{run_dir}/{DATE_STR}_odometry_{run_name}.csv"
        config["debug_dir"]["value"] = f"./{run_dir}/debug"
        config["output_aoa_profile_path"]["value"] = f"./{run_dir}/debug"

        # TX position for 20260218
        config["true_tx_positions"]["value"]["tx1"]["position"] = {
            "x": 4.65, "y": 2.30, "z": 0.08
        }

        out_file = out_dir / f"config_{run_name}.json"
        with open(out_file, "w") as f:
            json.dump(config, f, indent=4)
        count += 1

    print(f"Created {count} configs in {out_dir}/")

print("\nDone. Run with:")
print("  bash batch/run_batch_20260218.sh music_none")
print("  bash batch/run_batch_20260218.sh music_grid")
print("  bash batch/run_batch_20260218.sh music_none && bash batch/run_batch_20260218.sh music_grid")
