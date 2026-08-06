#!/usr/bin/env python3
"""
Generate 20260206 configs for EKF and no-CFO batches.
Uses the existing configs20260206/ as base, patches cfo_method and other settings.
Creates configs20260206_ekf/ and configs20260206_none/ directories.
"""
import json
import os
import shutil
from pathlib import Path

RUNS = [13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24]
SOURCE_DIR = Path("generated_configs/configs20260206")

# Settings common to both variants (3D-compatible, old TX position)
COMMON_PATCHES = {
    "aoa_estimator": "bartlett",
    "ntheta": 90,
    "max_packets_to_process": 2500,
    "displacement_type": "2D",
}

VARIANTS = {
    "ekf": {"cfo_method": "ekf"},
    "none": {"cfo_method": "none"},
}

for variant_name, variant_patches in VARIANTS.items():
    out_dir = Path(f"generated_configs/configs20260206_{variant_name}")
    out_dir.mkdir(exist_ok=True)

    for run_num in RUNS:
        src_file = SOURCE_DIR / f"config_run_{run_num}.json"
        if not src_file.exists():
            print(f"  Skipping {src_file} (not found)")
            continue

        with open(src_file) as f:
            config = json.load(f)

        # Apply common patches
        for key, value in COMMON_PATCHES.items():
            if key in config:
                config[key]["value"] = value

        # Apply variant-specific patches
        for key, value in variant_patches.items():
            if key in config:
                config[key]["value"] = value

        # Ensure TX position is the old one (4.5, 2.5)
        config["true_tx_positions"]["value"]["tx1"]["position"] = {
            "x": 4.5, "y": 2.5, "z": 0.08
        }

        out_file = out_dir / f"config_run_{run_num}.json"
        with open(out_file, "w") as f:
            json.dump(config, f, indent=4)

    print(f"Created {len(RUNS)} configs in {out_dir}/")

print("Done. Run with:")
print("  bash batch/run_batch_20260206.sh ekf")
print("  bash batch/run_batch_20260206.sh none")
