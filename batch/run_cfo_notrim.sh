#!/bin/bash
# Run all CYW configs with trim_to_moving=false to capture static period
# Then run the Intel config
# Usage: bash batch/run_cfo_notrim.sh

set -e

CONFIG_DIR="generated_configs/configs20260317_cfo_notrim"
INTEL_CONFIG="config/config_cfo_investigation_intel.json"

echo "=== Running CYW runs (no trim) ==="
for config in "$CONFIG_DIR"/config_run_*.json; do
    run=$(basename "$config" .json | sed 's/config_//')
    echo "--- $run ---"
    ./src/wsr odom "$config" . 2>&1 | grep -E "(Packets_Used|azimuth_error|time\(sec\))" | head -5
done

echo ""
echo "=== Running Intel (no trim) ==="
./src/wsr odom "$INTEL_CONFIG" . 2>&1 | grep -E "(Packets_Used|azimuth_error|time\(sec\))" | head -5

echo ""
echo "=== Done. Run analysis: ==="
echo "python3 scripts/analyze_cfo_static.py"
