#!/bin/bash
# Run all 18 Intel .dat baseline datasets with MUSIC-smoothed estimator
# Usage: bash batch/run_baseline_music_smoothed.sh

set -e

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_ROOT="/home/ward/WSR_Project/Data-WSR/single_antenna"
TEMPLATE="$REPO_ROOT/generated_configs/config_baseline_10cm_2.json"
CONFIG_DIR="$REPO_ROOT/generated_configs/baseline_music_smoothed"
RESULTS_DIR="$REPO_ROOT/results/baseline_music_smoothed"

mkdir -p "$CONFIG_DIR" "$RESULTS_DIR"

DATASETS=(
    10cm_1 10cm_2 10cm_3
    30cm_1 30cm_2 30cm_3
    50cm_1 50cm_2
    70cm_1 70cm_2
    80cm_1
    90cm_1
    forward_1 forward_2 forward_3
    right_1 right_2 right_3
)

echo "=== Generating MUSIC-smoothed configs for ${#DATASETS[@]} datasets ==="

for suffix in "${DATASETS[@]}"; do
    config="$CONFIG_DIR/config_baseline_${suffix}.json"
    data_dir="$DATA_ROOT/data_${suffix}"
    debug_dir="$data_dir/debug_music_smoothed"
    mkdir -p "$debug_dir"

    python3 "$REPO_ROOT/batch/patch_config_music_smoothed.py" \
        "$TEMPLATE" "$config" "$data_dir" "$suffix" "$debug_dir"

    echo "  Generated: config_baseline_${suffix}.json"
done

echo ""
echo "=== Running MUSIC-smoothed on all ${#DATASETS[@]} datasets ==="
echo ""

summary_file="$RESULTS_DIR/all_results.json"
echo "{}" > "$summary_file"

for suffix in "${DATASETS[@]}"; do
    config="$CONFIG_DIR/config_baseline_${suffix}.json"
    echo "--- Processing: $suffix ---"

    cd "$REPO_ROOT"
    output=$("$REPO_ROOT/src/wsr" odom "$config" . 2>&1) || true

    python3 "$REPO_ROOT/batch/extract_stats.py" "$summary_file" "$suffix" "$output"
    echo ""
done

echo "=== Done. Results: $summary_file ==="
