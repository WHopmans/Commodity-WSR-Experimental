#!/usr/bin/env python3
"""
Generate near-field Bartlett configs for 20260218 dataset.
Creates configs20260218_nearfield/ directory.

Usage: python3 batch/create_batch_configs_20260218_nearfield.py
"""
import json
from pathlib import Path

TEMPLATE = Path("config/config_ward.json")
DATA_DIR = Path("data/nexmon/20260218")
DATE_STR = "20260218"

with open(TEMPLATE) as f:
    base_config = json.load(f)

PATCHES = {
    "near_field": True,
    "nf_x_min": -3.0,
    "nf_x_max": 8.0,
    "nf_nx": 100,
    "nf_y_min": -3.0,
    "nf_y_max": 6.0,
    "nf_ny": 100,
    "aoa_estimator": "bartlett",
    "displacement_type": "2D",
    "ntheta": 1,
    "cfo_method": "none",
    "cfo_sign": "positive",
    "debug": True,
}

run_dirs = sorted(DATA_DIR.glob("run_*"), key=lambda p: int(p.name.split("_")[1]))

out_dir = Path("generated_configs/configs20260218_nearfield")
out_dir.mkdir(exist_ok=True)
count = 0

for run_dir in run_dirs:
    run_name = run_dir.name

    config = json.loads(json.dumps(base_config))

    for key, value in PATCHES.items():
        if key in config:
            config[key]["value"] = value

    config["input_TX_channel_csi_fn"]["value"]["tx1"]["csi_fn"] = \
        f"./{run_dir}/{DATE_STR}_csi_{run_name}.json"
    config["input_RX_channel_csi_fn"]["value"]["csi_fn"] = \
        f"./{run_dir}/{DATE_STR}_csi_{run_name}.json"
    config["input_displacement_csv_fn_rx"]["value"] = \
        f"./{run_dir}/{DATE_STR}_odometry_{run_name}.csv"
    config["debug_dir"]["value"] = f"./{run_dir}/debug"
    config["output_aoa_profile_path"]["value"] = f"./{run_dir}/debug"
    config["output_dir"]["value"] = f"./{run_dir}/output"

    config["true_tx_positions"]["value"]["tx1"]["position"] = {
        "x": 4.65, "y": 2.30, "z": 0.08
    }

    out_file = out_dir / f"config_{run_name}.json"
    with open(out_file, "w") as f:
        json.dump(config, f, indent=4)
    count += 1

print(f"Created {count} configs in {out_dir}/")
print("\nRun with:")
print("  bash batch/run_batch_20260218.sh nearfield")
