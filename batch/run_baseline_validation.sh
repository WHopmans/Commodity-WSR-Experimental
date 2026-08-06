#!/bin/bash
# Run all 18 Intel .dat baseline datasets and collect results
# Usage: bash batch/run_baseline_validation.sh

set -e

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_ROOT="/home/ward/WSR_Project/Data-WSR/single_antenna"
TEMPLATE="$REPO_ROOT/generated_configs/config_baseline_10cm_2.json"
CONFIG_DIR="$REPO_ROOT/generated_configs/baseline"
RESULTS_DIR="$REPO_ROOT/results/baseline_validation"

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

echo "=== Generating configs for ${#DATASETS[@]} datasets ==="

for suffix in "${DATASETS[@]}"; do
    config="$CONFIG_DIR/config_baseline_${suffix}.json"
    data_dir="$DATA_ROOT/data_${suffix}"
    debug_dir="$data_dir/debug"
    mkdir -p "$debug_dir"

    # Generate config from template by replacing paths
    python3 -c "
import json, sys

with open('$TEMPLATE') as f:
    cfg = json.load(f)

suffix = '$suffix'
data_dir = '$data_dir'

cfg['input_TX_channel_csi_fn']['value']['tx1']['csi_fn'] = f'{data_dir}/csi_tx_{suffix}.dat'
cfg['input_RX_channel_csi_fn']['value']['csi_fn'] = f'{data_dir}/csi_rx_{suffix}.dat'
cfg['input_displacement_csv_fn_rx']['value'] = f'{data_dir}/rx_movement_{suffix}.csv'
cfg['output_aoa_profile_path']['value'] = f'{data_dir}/debug'
cfg['debug_dir']['value'] = f'{data_dir}/debug'

with open('$config', 'w') as f:
    json.dump(cfg, f, indent=4)
"
    echo "  Generated: config_baseline_${suffix}.json"
done

echo ""
echo "=== Running pipeline on all ${#DATASETS[@]} datasets ==="
echo ""

# Collect all results into a JSON summary
summary_file="$RESULTS_DIR/all_results.json"
python3 -c "import json; json.dump({}, open('$summary_file','w'))"

for suffix in "${DATASETS[@]}"; do
    config="$CONFIG_DIR/config_baseline_${suffix}.json"
    echo "--- Processing: $suffix ---"

    cd "$REPO_ROOT"
    output=$("$REPO_ROOT/src/wsr" odom "$config" . 2>&1) || true

    # Extract the JSON stats block from the output
    stats_json=$(echo "$output" | python3 -c "
import sys, json
text = sys.stdin.read()
# Find the JSON block (starts with { and ends with })
brace = 0
start = -1
end = -1
for i, c in enumerate(text):
    if c == '{':
        if brace == 0:
            start = i
        brace += 1
    elif c == '}':
        brace -= 1
        if brace == 0:
            end = i + 1
            break
if start >= 0 and end > start:
    print(text[start:end])
else:
    print('{}')
" 2>/dev/null)

    # Append to summary
    python3 -c "
import json, sys
summary_file = '$summary_file'
suffix = '$suffix'
try:
    stats = json.loads('''$stats_json''')
except:
    stats = {}
with open(summary_file) as f:
    summary = json.load(f)
summary[suffix] = stats
with open(summary_file, 'w') as f:
    json.dump(summary, f, indent=2)
"
    # Print key result
    echo "$stats_json" | python3 -c "
import json, sys
try:
    d = json.load(sys.stdin)
    gt = d['a_INFO_Transmitting_robot']['groundtruth_azimuth']
    est = d['d_INFO_AOA_profile']['Top_N_peaks']['1']['estimated_azimuth']
    err = d['d_INFO_AOA_profile']['Top_N_peaks']['1']['azimuth_error']
    print(f'  GT: {gt:.1f}  Peak: {est:.1f}  Error: {err:.1f}')
except:
    print('  [failed to parse]')
" 2>/dev/null
    echo ""
done

echo "=== All results saved to: $summary_file ==="
echo "=== Run: python3 scripts/plot_baseline_validation.py to generate figures ==="
