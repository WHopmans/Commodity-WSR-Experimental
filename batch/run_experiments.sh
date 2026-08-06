#!/bin/bash
# Scientific experiment batch: tests each pipeline change independently.
# See docs/experimental_testing_plan.md for rationale.
#
# Usage: nohup bash batch/run_experiments.sh > logs/experiments.log 2>&1 &
#
# Each experiment:
#   1. Creates its config from config_pos_both.json
#   2. Runs all 20260317 moving runs
#   3. Collects results into experiments/<suffix>/
#
# Safe to restart: skips experiments whose summary.json already exists.

set -e
cd "$(dirname "$0")/.."

DATA_DIR="./data/nexmon/20260317"
BASE="config/config_pos_both.json"
mkdir -p logs config

run_experiment() {
    local NAME="$1"
    local CFG="$2"
    local SUFFIX="$3"

    # Skip if already completed
    if [ -f "$DATA_DIR/experiments/$SUFFIX/summary.json" ]; then
        echo ">>> SKIP $NAME (already completed)"
        echo ""
        return
    fi

    echo "========================================================"
    echo ">>> $NAME"
    echo ">>> Config: $CFG"
    echo ">>> Suffix: $SUFFIX"
    echo ">>> Started: $(date)"
    echo "========================================================"

    bash batch/run_all.sh -d "$DATA_DIR" -t "$CFG" -s "$SUFFIX"
    python3 scripts/collect_experiment.py -d "$DATA_DIR" -s "$SUFFIX"

    echo ">>> $NAME completed: $(date)"
    echo ""
}

make_config() {
    local OUT="$1"
    shift
    # Copy base and apply overrides via Python
    python3 -c "
import json, sys
with open('$BASE') as f:
    c = json.load(f)
# Apply overrides from args: key=value pairs
for arg in sys.argv[1:]:
    key, val = arg.split('=', 1)
    # Navigate nested keys with dot notation
    parts = key.split('.')
    obj = c
    for p in parts[:-1]:
        obj = obj[p] if not isinstance(obj[p], dict) or 'value' not in obj[p] else obj[p]['value']
    leaf = parts[-1]
    # Parse value type
    try:
        parsed = json.loads(val)
    except json.JSONDecodeError:
        parsed = val
    if leaf in obj and isinstance(obj[leaf], dict) and 'value' in obj[leaf]:
        obj[leaf]['value'] = parsed
    else:
        obj[leaf] = parsed
with open('$OUT', 'w') as f:
    json.dump(c, f, indent=4)
print(f'  Config: $OUT')
" "$@"
}

echo "=== Experimental Suite Started: $(date) ==="
echo "=== Base template: $BASE ==="
echo ""

# =====================================================================
# EXPERIMENT 2: Aperture Coverage (HIGHEST PRIORITY)
# Tests whether full-circle subsampling fixes the 90-degree offset
# =====================================================================

# 2a: Truncated to 2000 packets (53 deg arc) - existing baseline for comparison
make_config config/config_E2_trunc2000.json \
    max_packets_to_process=2000 \
    subsample_stride=1
run_experiment "E2a: Truncated 2000 packets (53 deg arc)" \
    config/config_E2_trunc2000.json E2_trunc2000

# 2b: Subsampled stride=5, all packets (full circle, ~2200 packets)
make_config config/config_E2_sub5.json \
    max_packets_to_process=999999 \
    subsample_stride=5
run_experiment "E2b: Subsampled stride=5 (full circle, ~2200 pkts)" \
    config/config_E2_sub5.json E2_sub5

# 2c: Truncated to 4000 packets (106 deg arc)
make_config config/config_E2_trunc4000.json \
    max_packets_to_process=4000 \
    subsample_stride=1
run_experiment "E2c: Truncated 4000 packets (106 deg arc)" \
    config/config_E2_trunc4000.json E2_trunc4000

# 2d: Subsampled stride=3, all packets (full circle, ~3700 packets)
make_config config/config_E2_sub3.json \
    max_packets_to_process=999999 \
    subsample_stride=3
run_experiment "E2d: Subsampled stride=3 (full circle, ~3700 pkts)" \
    config/config_E2_sub3.json E2_sub3

# =====================================================================
# EXPERIMENT 1: Subsampling Validation
# Verifies subsampling doesn't degrade accuracy
# Reference point: stride=2 (highest density that fits in memory)
# =====================================================================

# 1a: stride=1 -- MOVED TO END OF SCRIPT (takes ~40 hours)



# 1c: stride=3 - already run as E2d, reuse

# 1d: stride=5 - already run as E2b, reuse

# 1e: stride=10
make_config config/config_E1_stride10.json \
    max_packets_to_process=999999 \
    subsample_stride=10
run_experiment "E1e: Subsampled stride=10 (full circle, ~1100 pkts)" \
    config/config_E1_stride10.json E1_stride10

# 1f: stride=20 (aggressive, tests Nyquist margin)
make_config config/config_E1_stride20.json \
    max_packets_to_process=999999 \
    subsample_stride=20
run_experiment "E1f: Subsampled stride=20 (full circle, ~550 pkts)" \
    config/config_E1_stride20.json E1_stride20

# 1g: 2D stride=1 (all packets, ntheta=1, no memory issue - 2D ground truth)
make_config config/config_E1_2D_full.json \
    displacement_type='"2D"' \
    ntheta=1 \
    max_packets_to_process=999999 \
    subsample_stride=1
run_experiment "E1g: 2D full packets stride=1 (2D ground truth reference)" \
    config/config_E1_2D_full.json E1_2D_full

# =====================================================================
# EXPERIMENT 4: 2D vs 3D Dimensionality
# Documents the consistency improvement from elevation search
# =====================================================================

# 4a: 2D (ntheta=1) with subsampling for fair comparison
make_config config/config_E4_2D.json \
    displacement_type='"2D"' \
    ntheta=1 \
    max_packets_to_process=999999 \
    subsample_stride=5
run_experiment "E4a: 2D ntheta=1 (subsampled stride=5)" \
    config/config_E4_2D.json E4_2D

# 4b: 3D ntheta=90 - same as E2b, reuse


# =====================================================================
# EXPERIMENT 3: Antenna Offset Impact
# Quantifies effect of CYW43455 chip position correction
# =====================================================================

# 3a: No offset
make_config config/config_E3_nooffset.json \
    max_packets_to_process=999999 \
    subsample_stride=5
python3 -c "
import json
with open('config/config_E3_nooffset.json') as f:
    c = json.load(f)
c['antenna_position_offset']['odom_offset'] = [0.0, 0.0, 0.0]
with open('config/config_E3_nooffset.json', 'w') as f:
    json.dump(c, f, indent=4)
"
run_experiment "E3a: No antenna offset" \
    config/config_E3_nooffset.json E3_nooffset

# 3b: XY offset only (z=0) - same as E2b, reuse

# 3c: XY + Z offset
make_config config/config_E3_offset_z5.json \
    max_packets_to_process=999999 \
    subsample_stride=5
python3 -c "
import json
with open('config/config_E3_offset_z5.json') as f:
    c = json.load(f)
c['antenna_position_offset']['odom_offset'] = [0.03, 0.015, 0.05]
with open('config/config_E3_offset_z5.json', 'w') as f:
    json.dump(c, f, indent=4)
"
run_experiment "E3c: Antenna offset with Z=5cm" \
    config/config_E3_offset_z5.json E3_offset_z5

# =====================================================================
# NOTE ON BUG #8 (findTopN swapped indices):
# All experiments below run with the fix applied (after rebuild).
# Peak-1 is unaffected (global max, no neighborhood search).
# Peak-2+ may differ. Compare E2b peak-2 against pre-fix experiments
# (e.g. 3D_2000pkt_ant_pos_realpos) to quantify impact on best-of-N.
# =====================================================================

# =====================================================================
# EXPERIMENT 5: I/Q Swap Ablation
# Proves Bug #6 fix is essential -- thesis claims it's "most impactful"
# but lacks direct before/after comparison on same data
# =====================================================================

# 5a: force_iq_swap=true (intentionally wrong I/Q convention)
make_config config/config_E5_iq_swapped.json \
    max_packets_to_process=999999 \
    subsample_stride=5
python3 -c "
import json
with open('config/config_E5_iq_swapped.json') as f:
    c = json.load(f)
if 'force_iq_swap' in c:
    c['force_iq_swap']['value'] = True
else:
    c['force_iq_swap'] = {'desc': 'Flip I/Q convention for testing', 'value': True}
with open('config/config_E5_iq_swapped.json', 'w') as f:
    json.dump(c, f, indent=4)
"
run_experiment "E5a: I/Q swap ablation (intentionally wrong convention)" \
    config/config_E5_iq_swapped.json E5_iq_swapped

# 5b: Correct I/Q -- same as E2b, reuse for comparison

# =====================================================================
# EXPERIMENT 5c-e: Subcarrier selection (one change at a time)
# Baseline (E2b): SC 0-29, no interpolation, sum accumulation
# =====================================================================

# 5c: Middle subcarriers only (SC 14-16), no interpolation
# Tests subcarrier RANGE only. Uses product accumulation (3 SC < 5 threshold)
make_config config/config_E5_mid_sc.json \
    max_packets_to_process=999999 \
    subsample_stride=5 \
    scnum_start=14 \
    scnum_end=16
run_experiment "E5c: Middle subcarriers only (SC 14-16, no interp)" \
    config/config_E5_mid_sc.json E5_mid_sc

# 5d: All subcarriers with phase interpolation
# Tests interpolation only. Collapses 30 SC to 1 interpolated phase.
make_config config/config_E5_interp.json \
    max_packets_to_process=999999 \
    subsample_stride=5 \
    interpolate_phase=true
run_experiment "E5d: All SC with phase interpolation" \
    config/config_E5_interp.json E5_interp

# 5e: Outer subcarriers only (SC 0-10 + 20-29, skip middle null carriers)
make_config config/config_E5_outer_sc.json \
    max_packets_to_process=999999 \
    subsample_stride=5 \
    scnum_start=0 \
    scnum_end=10
run_experiment "E5e: Outer subcarriers only (SC 0-10)" \
    config/config_E5_outer_sc.json E5_outer_sc

# =====================================================================
# EXPERIMENT 6: CFO Grid Search (fast method, only untested viable option)
# Tests whether grid_search_fast improves on no-CFO baseline
# =====================================================================

make_config config/config_E6_cfo_fast.json \
    max_packets_to_process=999999 \
    subsample_stride=5 \
    cfo_method='"grid_search_fast"'
run_experiment "E6: CFO grid_search_fast" \
    config/config_E6_cfo_fast.json E6_cfo_fast

# =====================================================================
# EXPERIMENT 7: Single-device CSI (tests TX/RX role reversal hypothesis)
# If the forward-reverse product has a sign ambiguity, using only the
# self CSI (single_device_csi=true, 2pi model) should show whether
# the 180-degree offset disappears.
# =====================================================================

make_config config/config_E7_single_device.json \
    max_packets_to_process=999999 \
    subsample_stride=5 \
    single_device_csi=true
run_experiment "E7: Single device CSI (2pi model, no forward-reverse product)" \
    config/config_E7_single_device.json E7_single_device

echo "========================================================"
echo "=== Fast Experiments Complete: $(date) ==="
echo "========================================================"
echo ""
echo "Results in: $DATA_DIR/experiments/"
ls -d "$DATA_DIR"/experiments/E*/ 2>/dev/null
echo ""

# =====================================================================
# EXPERIMENT 1a: stride=1 GROUND TRUTH (runs last, ~40 hours)
# =====================================================================

# 1b: stride=2 (~5500 packets, ~2.8 GB)
make_config config/config_E1_stride2.json \
    max_packets_to_process=999999 \
    subsample_stride=2
run_experiment "E1b: Subsampled stride=2 (full circle, ~5500 pkts)" \
    config/config_E1_stride2.json E1_stride2

make_config config/config_E1_stride1.json \
    max_packets_to_process=999999 \
    subsample_stride=1
run_experiment "E1a: No subsampling stride=1 (full circle, ~11000 pkts, SLOW ~40h)" \
    config/config_E1_stride1.json E1_stride1

# MOVED TO END: adjusted toolbox required 
# 4c: 3D ntheta=45
make_config config/config_E4_3D_ntheta45.json \
    ntheta=45 \
    max_packets_to_process=999999 \
    subsample_stride=5
run_experiment "E4c: 3D ntheta=45 (subsampled stride=5)" \
    config/config_E4_3D_ntheta45.json E4_3D_ntheta45

# 4d: 3D ntheta=10
make_config config/config_E4_3D_ntheta10.json \
    ntheta=10 \
    max_packets_to_process=999999 \
    subsample_stride=5
run_experiment "E4d: 3D ntheta=10 (subsampled stride=5)" \
    config/config_E4_3D_ntheta10.json E4_3D_ntheta10



echo "========================================================"
echo "=== All Experiments Complete (including stride=1): $(date) ==="
echo "========================================================"
