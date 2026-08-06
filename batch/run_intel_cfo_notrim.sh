#!/bin/bash
# Run all Intel configs with trim_to_moving=false, ntheta=1 for speed
set -e

CONFIG_DIR="generated_configs/configs_intel_cfo_notrim"

echo "=== Running Intel datasets (no trim, ntheta=1) ==="
for config in "$CONFIG_DIR"/config_*.json; do
    name=$(basename "$config" .json | sed 's/config_//')
    echo -n "$name: "
    ./src/wsr odom "$config" . 2>&1 | grep "Packets_Used\|azimuth_error" | head -2
done

echo ""
echo "=== Done. Run analysis: ==="
echo "python3 scripts/analyze_cfo_static.py -o results/cfo_static_analysis.png"
