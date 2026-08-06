#!/bin/bash
# Run all 3 estimators x 2 SC configs on all 18 Intel .dat datasets
# Produces a full 3x2 comparison matrix for apples-to-apples analysis
#
# Usage: bash batch/run_estimator_comparison.sh [COMBO...]
#   No args = run all 6 combinations
#   Selective: bash batch/run_estimator_comparison.sh bartlett_full music_full smoothed_jadhav
#
# Available combos:
#   bartlett_jadhav  bartlett_full
#   music_jadhav     music_full
#   smoothed_jadhav  smoothed_full

set -e

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_ROOT="/home/ward/WSR_Project/Data-WSR/single_antenna"
TEMPLATE="$REPO_ROOT/generated_configs/config_baseline_10cm_2.json"
RESULTS_DIR="$REPO_ROOT/results/estimator_comparison"

mkdir -p "$RESULTS_DIR"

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

# Define the 6 combinations: name|estimator|sc_start|sc_end|interp|subarray_size
ALL_COMBOS=(
    "bartlett_jadhav|bartlett|14|16|true|0"
    "bartlett_full|bartlett|0|29|false|0"
    "music_jadhav|music|14|16|true|0"
    "music_full|music|0|29|false|0"
    "smoothed_jadhav|music_smoothed|14|16|true|20"
    "smoothed_full|music_smoothed|0|29|false|20"
)

# Filter combos if args provided
if [ $# -gt 0 ]; then
    COMBOS=()
    for arg in "$@"; do
        for combo in "${ALL_COMBOS[@]}"; do
            name="${combo%%|*}"
            if [ "$name" = "$arg" ]; then
                COMBOS+=("$combo")
            fi
        done
    done
    if [ ${#COMBOS[@]} -eq 0 ]; then
        echo "Error: no matching combos. Available: bartlett_jadhav bartlett_full music_jadhav music_full smoothed_jadhav smoothed_full"
        exit 1
    fi
else
    COMBOS=("${ALL_COMBOS[@]}")
fi

echo "=== Estimator Comparison: ${#COMBOS[@]} combos x ${#DATASETS[@]} datasets ==="
echo ""

for combo in "${COMBOS[@]}"; do
    IFS='|' read -r name estimator sc_start sc_end interp subarray_size <<< "$combo"

    config_dir="$REPO_ROOT/generated_configs/comparison_${name}"
    summary_file="$RESULTS_DIR/${name}.json"
    mkdir -p "$config_dir"
    echo "{}" > "$summary_file"

    echo ">>> Combo: $name (estimator=$estimator, SC=$sc_start-$sc_end, interp=$interp)"
    echo ""

    # Generate configs
    for suffix in "${DATASETS[@]}"; do
        config="$config_dir/config_${suffix}.json"
        data_dir="$DATA_ROOT/data_${suffix}"
        debug_dir="$data_dir/debug_${name}"
        mkdir -p "$debug_dir"

        python3 -c "
import json
with open('$TEMPLATE') as f:
    cfg = json.load(f)
cfg['input_TX_channel_csi_fn']['value']['tx1']['csi_fn'] = '$data_dir/csi_tx_${suffix}.dat'
cfg['input_RX_channel_csi_fn']['value']['csi_fn'] = '$data_dir/csi_rx_${suffix}.dat'
cfg['input_displacement_csv_fn_rx']['value'] = '$data_dir/rx_movement_${suffix}.csv'
cfg['output_aoa_profile_path']['value'] = '$debug_dir'
cfg['debug_dir']['value'] = '$debug_dir'
cfg['aoa_estimator']['value'] = '$estimator'
cfg['scnum_start']['value'] = $sc_start
cfg['scnum_end']['value'] = $sc_end
cfg['interpolate_phase']['value'] = $( [ "$interp" = "true" ] && echo "True" || echo "False" )
if $subarray_size > 0:
    cfg['music_subarray_size'] = {'desc': 'Subarray size L for spatially-smoothed MUSIC', 'value': $subarray_size}
with open('$config', 'w') as f:
    json.dump(cfg, f, indent=4)
"
    done

    # Run all datasets for this combo
    for suffix in "${DATASETS[@]}"; do
        config="$config_dir/config_${suffix}.json"
        echo "  $suffix ..."

        cd "$REPO_ROOT"
        output=$("$REPO_ROOT/src/wsr" odom "$config" . 2>&1) || true

        python3 "$REPO_ROOT/batch/extract_stats.py" "$summary_file" "$suffix" "$output"
    done

    echo ""
    echo "  -> Saved: $summary_file"
    echo ""
done

echo "=== All done. Run: python3 batch/analyze_estimator_comparison.py ==="
