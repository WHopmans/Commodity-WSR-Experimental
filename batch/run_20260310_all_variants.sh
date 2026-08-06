#!/bin/bash
# Batch run ALL experiment variants on 20260310 data
# Estimated runtime: ~3-4 hours total
#
# Usage: nohup bash batch/run_20260310_all_variants.sh > logs/20260310_all_variants.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

DATE=20260310
RUNS=(1 2 3 4 5 6 7 8 9 10 12 13 14 15 16 21 22 23 24 26 27)

echo "========================================"
echo "  20260310 Full Experiment Suite"
echo "  Started: $(date)"
echo "  Runs: ${RUNS[*]}"
echo "========================================"
echo ""

# ============================================================================
# 1. CFO grid_search (~10 min)
# ============================================================================
echo "===== [1/5] CFO grid_search (21 runs) ====="
for run in "${RUNS[@]}"; do
    echo "--- Run ${run} ($(date +%H:%M:%S)) ---"
    ./src/wsr odom "generated_configs/configs${DATE}_cfo/config_run_${run}.json" . 2>&1 \
        | grep -E "(Packets_Used|azimuth_error|estimated_azimuth|time\(sec\))" | head -6
    echo ""
done
echo "===== CFO grid_search DONE $(date +%H:%M:%S) ====="
echo ""

# ============================================================================
# 2. CFO grid_search_fast (~10 min)
# ============================================================================
echo "===== [2/5] CFO grid_search_fast (21 runs) ====="
for run in "${RUNS[@]}"; do
    echo "--- Run ${run} ($(date +%H:%M:%S)) ---"
    ./src/wsr odom "generated_configs/configs${DATE}_cfo_fast/config_run_${run}.json" . 2>&1 \
        | grep -E "(Packets_Used|azimuth_error|estimated_azimuth|time\(sec\))" | head -6
    echo ""
done
echo "===== CFO grid_search_fast DONE $(date +%H:%M:%S) ====="
echo ""

# ============================================================================
# 3. MUSIC estimator (~10 min)
# ============================================================================
echo "===== [3/5] MUSIC (21 runs) ====="
for run in "${RUNS[@]}"; do
    echo "--- Run ${run} ($(date +%H:%M:%S)) ---"
    ./src/wsr odom "generated_configs/configs${DATE}_music/config_run_${run}.json" . 2>&1 \
        | grep -E "(Packets_Used|azimuth_error|estimated_azimuth|time\(sec\))" | head -6
    echo ""
done
echo "===== MUSIC DONE $(date +%H:%M:%S) ====="
echo ""

# ============================================================================
# 4. Near-field restricted grid (~20 min)
# ============================================================================
echo "===== [4/5] Near-field restricted [5,10]x[3,8] (21 runs) ====="
for run in "${RUNS[@]}"; do
    echo "--- Run ${run} ($(date +%H:%M:%S)) ---"
    ./src/wsr odom "generated_configs/configs${DATE}_nf_far/config_run_${run}.json" . 2>&1 \
        | grep -E "(Packets_Used|azimuth_error|estimated_azimuth|time\(sec\))" | head -6
    echo ""
done
echo "===== Near-field restricted DONE $(date +%H:%M:%S) ====="
echo ""

# ============================================================================
# 5. Near-field 360° wide grid (5 representative runs, ~1 hour)
# ============================================================================
echo "===== [5/5] Near-field 360° (5 runs) ====="
for run in 1 5 8 12 23; do
    echo "--- Run ${run} ($(date +%H:%M:%S)) ---"
    ./src/wsr odom "generated_configs/configs${DATE}_nf_360/config_run_${run}.json" . 2>&1 \
        | grep -E "(Packets_Used|azimuth_error|estimated_azimuth|time\(sec\))" | head -6
    echo ""
done
echo "===== Near-field 360° DONE $(date +%H:%M:%S) ====="
echo ""

echo "========================================"
echo "  ALL DONE: $(date)"
echo "========================================"
