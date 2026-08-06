#!/usr/bin/env python3
"""
Generate Bartlett configs for 20260306 dataset.
Two variants:
  - bartlett_none:      far-field Bartlett, no CFO
  - bartlett_nearfield: near-field spherical wavefront Bartlett

TX position: (3.9, 5.0, z) where z depends on run:
  Runs 1-11, 17: z=0.08  (TX low)
  Runs 12-16:    z=0.80  (TX raised)
Runs 1-10:  v=0.05 m/s, w=0.25 rad/s  (r=0.20m, D~0.4m, R/R_ff~1.07)
Runs 11-17: v=0.075 m/s, w=0.25 rad/s (r=0.30m, D~0.6m, R/R_ff~0.48)

Usage: python3 batch/create_batch_configs_20260306.py
"""
import json
from pathlib import Path

TEMPLATE = Path("config/config_ward.json")
DATA_DIR = Path("data/nexmon/20260306")
DATE_STR = "20260306"

with open(TEMPLATE) as f:
    base_config = json.load(f)

TX_POSITION_LOW  = {"x": 3.9, "y": 5.0, "z": 0.08}  # runs 1-11, 17
TX_POSITION_HIGH = {"x": 3.9, "y": 5.0, "z": 0.80}  # runs 12-16

COMMON_PATCHES = {
    "aoa_estimator": "bartlett",
    "displacement_type": "2D",
    "ntheta": 1,
    "cfo_method": "none",
    "cfo_sign": "positive",
    "debug": True,
}

VARIANTS = {
    "bartlett_none": {
        "near_field": False,
    },
    "bartlett_nearfield": {
        "near_field": True,
        "nf_x_min": -2.0,
        "nf_x_max": 7.0,
        "nf_nx": 100,
        "nf_y_min": -2.0,
        "nf_y_max": 8.0,
        "nf_ny": 100,
    },
}

run_dirs = sorted(
    [p for p in DATA_DIR.glob("run_*") if p.is_dir()],
    key=lambda p: int(p.name.split("_")[1])
)

for variant_name, variant_patches in VARIANTS.items():
    out_dir = Path(f"generated_configs/configs{DATE_STR}_{variant_name}")
    out_dir.mkdir(exist_ok=True)
    count = 0

    for run_dir in run_dirs:
        run_name = run_dir.name

        config = json.loads(json.dumps(base_config))

        # Common patches
        for key, value in COMMON_PATCHES.items():
            if key in config:
                config[key]["value"] = value

        # Variant-specific patches
        for key, value in variant_patches.items():
            if key in config:
                config[key]["value"] = value

        # Per-run paths
        config["input_TX_channel_csi_fn"]["value"]["tx1"]["csi_fn"] = \
            f"./{run_dir}/{DATE_STR}_csi_{run_name}.json"
        config["input_RX_channel_csi_fn"]["value"]["csi_fn"] = \
            f"./{run_dir}/{DATE_STR}_csi_{run_name}.json"
        config["input_displacement_csv_fn_rx"]["value"] = \
            f"./{run_dir}/{DATE_STR}_odometry_{run_name}.csv"
        config["debug_dir"]["value"] = f"./{run_dir}/debug"
        config["output_aoa_profile_path"]["value"] = f"./{run_dir}/debug"
        config["output_dir"]["value"] = f"./{run_dir}/output"

        # TX position for 20260306
        # Old runs 12-16 had TX at 0.80m; new runs (1-5) all at 0.08m
        run_num = int(run_name.split("_")[1])
        if 12 <= run_num <= 16:
            tx_pos = TX_POSITION_HIGH
        else:
            tx_pos = TX_POSITION_LOW
        config["true_tx_positions"]["value"]["tx1"]["position"] = tx_pos

        out_file = out_dir / f"config_{run_name}.json"
        with open(out_file, "w") as f:
            json.dump(config, f, indent=4)
        count += 1

    print(f"Created {count} configs in {out_dir}/")

print("\nRun with:")
print("  bash batch/run_batch_20260306.sh bartlett_none")
print("  bash batch/run_batch_20260306.sh bartlett_nearfield")
