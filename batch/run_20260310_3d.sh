#!/bin/bash
# Batch run 20260310 with 3D elevation search (ntheta=10, theta=[80,90])
# Expected runtime: ~5-10 min per run × 21 runs ≈ 2-3.5 hours total
#
# Usage: bash batch/run_20260310_3d.sh
#        nohup bash batch/run_20260310_3d.sh > logs/20260310_3d.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/.."

RUNS=(1 2 3 4 5 6 7 8 9 10 12 13 14 15 16 21 22 23 24 26 27)
DATE=20260310
CONFIG_DIR="generated_configs/configs${DATE}_3d"

mkdir -p logs

echo "=== 3D Batch: ${DATE} (${#RUNS[@]} runs, ntheta=10) ==="
echo "Started: $(date)"
echo ""

for run in "${RUNS[@]}"; do
    config="${CONFIG_DIR}/config_run_${run}.json"
    echo "--- Run ${run} ($(date +%H:%M:%S)) ---"
    ./src/wsr odom "$config" . 2>&1 | grep -E "(Packets_Used|azimuth_error|elevation_error|estimated_azimuth|estimated_elevation|time\(sec\))" | head -12
    echo ""
done

echo "=== Finished: $(date) ==="
