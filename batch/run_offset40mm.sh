#!/bin/bash
# Test antenna offset (40mm, 15mm) vs current (30mm, 15mm)
# Usage: bash batch/run_offset40mm.sh

set -e
CONFIG_DIR="generated_configs/configs20260317_offset40mm"

echo "=== Running with antenna offset (40mm, 15mm) ==="
for config in "$CONFIG_DIR"/config_run_*.json; do
    run=$(basename "$config" .json | sed 's/config_//')
    echo -n "$run: "
    ./src/wsr odom "$config" . 2>&1 | grep "azimuth_error" | head -1
done

echo ""
echo "=== Compare results ==="
echo "python3 -c \"
import json, glob
import numpy as np

# Collect offset40mm results
errors_40 = []
for f in sorted(glob.glob('data/nexmon/20260317/run_*/output_offset40mm/tx1_*.json')):
    pass  # TODO: read diagnostics

# Collect baseline stride-15 avg results
errors_30 = []
for f in sorted(glob.glob('data/nexmon/20260317/run_*/debug_stride15_avg/tx1_*_diagnostics.json')):
    pass  # TODO: read diagnostics
\""
