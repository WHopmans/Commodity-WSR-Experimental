#!/bin/bash
# Run Bartlett and MUSIC side-by-side on all 18 Intel .dat baseline datasets.
# Produces two JSON result files for comparison plotting.
#
# Usage: bash batch/run_bartlett_vs_music.sh
#
# MUSIC settings differ from Bartlett:
#   - All 30 subcarriers (rank needs >> num_sources)
#   - max_packets = 200 (covariance matrix is NxN, must stay tractable)
#   - interpolate_phase = false (MUSIC needs multi-subcarrier data)

set -e

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

DATA_ROOT="/home/ward/WSR_Project/Data-WSR/single_antenna"
BASELINE_DIR="$REPO_ROOT/generated_configs/baseline"
MUSIC_DIR="$REPO_ROOT/generated_configs/baseline_music"
RESULTS_DIR="$REPO_ROOT/results/bartlett_vs_music"

mkdir -p "$MUSIC_DIR" "$RESULTS_DIR"

DATASETS=(
    10cm_1 10cm_2 10cm_3
    30cm_2 30cm_3
    50cm_1 50cm_2
    70cm_1 70cm_2
    80cm_1
    90cm_1
    forward_1 forward_2 forward_3
    right_1 right_2 right_3
)

# ---- Generate MUSIC configs from baseline Bartlett configs ----
echo "=== Generating MUSIC configs ==="
for suffix in "${DATASETS[@]}"; do
    bartlett_cfg="$BASELINE_DIR/config_baseline_${suffix}.json"
    music_cfg="$MUSIC_DIR/config_music_${suffix}.json"
    data_dir="$DATA_ROOT/data_${suffix}"
    debug_dir="$data_dir/debug_music"
    mkdir -p "$debug_dir"

    python3 -c "
import json
with open('$bartlett_cfg') as f:
    cfg = json.load(f)

# MUSIC-specific overrides
cfg['aoa_estimator']['value'] = 'music'
cfg['scnum_start']['value'] = 0
cfg['scnum_end']['value'] = 29
cfg['max_packets_to_process']['value'] = 200
cfg['interpolate_phase']['value'] = False
cfg['debug_dir']['value'] = '$debug_dir'
cfg['output_aoa_profile_path']['value'] = '$debug_dir'

with open('$music_cfg', 'w') as f:
    json.dump(cfg, f, indent=4)
"
    echo "  $music_cfg"
done

# ---- Run Bartlett on all datasets ----
echo ""
echo "=== Running Bartlett (baseline settings) on ${#DATASETS[@]} datasets ==="
echo ""

bartlett_summary="$RESULTS_DIR/bartlett_results.json"
python3 -c "import json; json.dump({}, open('$bartlett_summary','w'))"

for suffix in "${DATASETS[@]}"; do
    config="$BASELINE_DIR/config_baseline_${suffix}.json"
    echo -n "  Bartlett $suffix: "

    output=$("$REPO_ROOT/src/wsr" gt "$config" . 2>&1) || true

    stats_json=$(echo "$output" | python3 -c "
import sys
text = sys.stdin.read()
brace = 0; start = -1; end = -1
for i, c in enumerate(text):
    if c == '{':
        if brace == 0: start = i
        brace += 1
    elif c == '}':
        brace -= 1
        if brace == 0: end = i + 1; break
if start >= 0 and end > start: print(text[start:end])
else: print('{}')
" 2>/dev/null)

    python3 -c "
import json
try:
    stats = json.loads('''$stats_json''')
except:
    stats = {}
with open('$bartlett_summary') as f:
    summary = json.load(f)
summary['$suffix'] = stats
with open('$bartlett_summary', 'w') as f:
    json.dump(summary, f, indent=2)
"

    echo "$stats_json" | python3 -c "
import json, sys
try:
    d = json.load(sys.stdin)
    gt = d['a_INFO_Transmitting_robot']['groundtruth_azimuth']
    est = d['d_INFO_AOA_profile']['Top_N_peaks']['1']['estimated_azimuth']
    err = d['d_INFO_AOA_profile']['Top_N_peaks']['1']['azimuth_error']
    t = d['c_INFO_Performance']['time(sec)']
    print(f'GT={gt:.1f}  Peak={est:.1f}  Error={err:.1f}  ({t:.1f}s)')
except:
    print('[failed]')
" 2>/dev/null
done

# ---- Run MUSIC on all datasets ----
echo ""
echo "=== Running MUSIC (all 30 SC, 200 packets) on ${#DATASETS[@]} datasets ==="
echo ""

music_summary="$RESULTS_DIR/music_results.json"
python3 -c "import json; json.dump({}, open('$music_summary','w'))"

for suffix in "${DATASETS[@]}"; do
    config="$MUSIC_DIR/config_music_${suffix}.json"
    echo -n "  MUSIC $suffix: "

    output=$("$REPO_ROOT/src/wsr" gt "$config" . 2>&1) || true

    stats_json=$(echo "$output" | python3 -c "
import sys
text = sys.stdin.read()
brace = 0; start = -1; end = -1
for i, c in enumerate(text):
    if c == '{':
        if brace == 0: start = i
        brace += 1
    elif c == '}':
        brace -= 1
        if brace == 0: end = i + 1; break
if start >= 0 and end > start: print(text[start:end])
else: print('{}')
" 2>/dev/null)

    python3 -c "
import json
try:
    stats = json.loads('''$stats_json''')
except:
    stats = {}
with open('$music_summary') as f:
    summary = json.load(f)
summary['$suffix'] = stats
with open('$music_summary', 'w') as f:
    json.dump(summary, f, indent=2)
"

    echo "$stats_json" | python3 -c "
import json, sys
try:
    d = json.load(sys.stdin)
    gt = d['a_INFO_Transmitting_robot']['groundtruth_azimuth']
    est = d['d_INFO_AOA_profile']['Top_N_peaks']['1']['estimated_azimuth']
    err = d['d_INFO_AOA_profile']['Top_N_peaks']['1']['azimuth_error']
    t = d['c_INFO_Performance']['time(sec)']
    print(f'GT={gt:.1f}  Peak={est:.1f}  Error={err:.1f}  ({t:.1f}s)')
except:
    print('[failed]')
" 2>/dev/null
done

echo ""
echo "=== Done ==="
echo "Bartlett results: $bartlett_summary"
echo "MUSIC results:    $music_summary"
echo ""
echo "Plot: python3 scripts/plot_bartlett_vs_music.py"
echo -e '\a'
