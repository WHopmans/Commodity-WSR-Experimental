#!/bin/bash
# Overnight sweep: every test-related thesis comment in one go.
#
# Variants (priority order -- MUSIC FIRST so it gets the full overnight):
#   1. V_music             MUSIC, stride=15                     (#62/#137)
#   2. V_phase_interp      Bartlett, interpolate_phase=true     (#119)
#   3. V_nearfield         Bartlett, near_field=true            (#103)
#   4. VI_nearfield        Bartlett, near_field=true            (#66, #103)
#   5. VI_baseline_recheck Bartlett, baseline                   (#131)
#   6. I_controlled        Bartlett, V's params on 20260218     (#97)
#
# Tier 1 is MUSIC (~30 min/run -> ~10 h for 19 runs). Runs first overnight.
# Tier 2-6 are Bartlett sweeps (~5 min each, ~25 min total). Run after MUSIC.
#
# Logs: logs/overnight_<timestamp>/<variant>/run_<N>.log
# Summary: logs/overnight_<timestamp>/summary.txt
#
# Usage:
#   cd /home/ward/WSR_Project/Ward_Hopmans_RUG_MECH_RP_AY_25_26
#   nohup bash batch/run_overnight_thesis_tests.sh > logs/overnight_$(date +%Y%m%d_%H%M).out 2>&1 &
#   tail -f logs/overnight_*.out

set -u

REPO_ROOT="/home/ward/WSR_Project/Ward_Hopmans_RUG_MECH_RP_AY_25_26"
cd "$REPO_ROOT"

STAMP=$(date +%Y%m%d_%H%M)
LOG_ROOT="logs/overnight_${STAMP}"
mkdir -p "$LOG_ROOT"

# Run sets per dataset
RUNS_V=(6 7 8 9 10 11 12 14 15 16 17 18 19 20 21 22 23 24 25)   # 19 moving runs
RUNS_VI=(1 2 3 4 5 6 7 8 9 10)                                  # 10 runs
RUNS_I=(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19)        # 19 runs

V_BASE="generated_configs/configs20260317_stride15_avg"
VI_BASE="generated_configs/configs20260330_stride15_avg"

# ----- Helpers ---------------------------------------------------------------

# Patch a Bartlett-baseline config in place: change one or more flag values.
# Usage: patch_flag <config_file> <flag_name> <new_value>
patch_flag() {
    python3 -c "
import json, sys
path, key, val = sys.argv[1], sys.argv[2], sys.argv[3]
c = json.load(open(path))
# Coerce val to bool if the existing value is bool
existing = c[key]['value']
if isinstance(existing, bool):
    val = val.lower() in ('true','1','yes')
elif isinstance(existing, int):
    val = int(val)
elif isinstance(existing, float):
    val = float(val)
c[key]['value'] = val
json.dump(c, open(path,'w'), indent=4)
" "$1" "$2" "$3"
}

# Re-target output directories for a config to a variant suffix.
retarget() {
    local cfg="$1" suffix="$2"
    python3 -c "
import json, sys, re
path, suffix = sys.argv[1], sys.argv[2]
c = json.load(open(path))
for key in ('output_aoa_profile_path','debug_dir','output_dir'):
    val = c[key]['value']
    val = re.sub(r'/(debug|output)_[^/]+$', '/' + suffix, val)
    c[key]['value'] = val
json.dump(c, open(path,'w'), indent=4)
" "$cfg" "$suffix"
}

# Generate a Dataset I config from a Dataset V baseline.
# Swaps data paths, MAC IDs, and tx ground-truth position.
make_dataset_I_config() {
    local v_src="$1" out="$2" run="$3"
    python3 -c "
import json, sys, copy
src, out, run = sys.argv[1], sys.argv[2], int(sys.argv[3])
c = json.load(open(src))

# Dataset I uses JSON pipeline with .json CSI files
csi = f'data/nexmon/20260218/run_{run}/20260218_csi_run_{run}.json'
odom = f'data/nexmon/20260218/run_{run}/20260218_odometry_run_{run}.csv'

# MAC IDs differ between Datasets I and V
TX_MAC = '00:21:6A:C0:CB:2A'
RX_MAC = '00:21:6A:45:E1:66'

# Dataset I tx ground truth (from configs20260218_interp_phase)
tx_pos = {'x': 4.65, 'y': 2.3, 'z': 0.08}

c['input_TX_channel_csi_fn']['value'] = {'tx1': {'mac_id': TX_MAC, 'csi_fn': csi}}
c['input_RX_channel_csi_fn']['value'] = {'mac_id': RX_MAC, 'csi_fn': csi}
c['input_displacement_csv_fn_rx']['value'] = odom
c['RX_mac_ID_list']['value'] = [TX_MAC]
c['other_robot_ID']['value'] = {'tx1': {'mac_id': TX_MAC}}
c['true_tx_positions']['value']['tx1']['position'] = tx_pos

base = f'data/nexmon/20260218/run_{run}'
c['output_aoa_profile_path']['value'] = f'{base}/debug_I_controlled'
c['debug_dir']['value']               = f'{base}/debug_I_controlled'
c['output_dir']['value']              = f'{base}/output_I_controlled'

json.dump(c, open(out,'w'), indent=4)
" "$v_src" "$out" "$run"
}

run_sweep() {
    # run_sweep <variant_name> <config_dir> <run_array_name>
    local variant="$1" cfg_dir="$2" runs_var="$3"
    local -n runs_ref="$runs_var"
    local logdir="$LOG_ROOT/$variant"
    mkdir -p "$logdir"
    echo "=== Sweep: $variant ($(date +%H:%M:%S)) ==="
    for run in "${runs_ref[@]}"; do
        local cfg="$cfg_dir/config_run_${run}.json"
        if [[ ! -f "$cfg" ]]; then
            echo "  skip run_${run} (no config)"
            continue
        fi
        echo "  run_${run} starting $(date +%H:%M:%S)"
        stdbuf -oL ./src/wsr odom "$cfg" . > "$logdir/run_${run}.log" 2>&1
        local az err
        az=$(grep "estimated_azimuth"  "$logdir/run_${run}.log" | tail -1 | awk -F: '{print $NF}' | tr -d ' ')
        err=$(grep "azimuth_error"     "$logdir/run_${run}.log" | tail -1 | awk -F: '{print $NF}' | tr -d ' ')
        echo "    az=${az:-?} err=${err:-?}"
    done
}

# ----- Step 1: Generate config sets ------------------------------------------

echo "### Generating config sets ($(date +%H:%M:%S))"

# 1. V_phase_interp -- copy V baseline, flip interpolate_phase=true
V_PHASE_DIR="generated_configs/configs20260317_V_phase_interp"
mkdir -p "$V_PHASE_DIR"
for run in "${RUNS_V[@]}"; do
    src="$V_BASE/config_run_${run}.json"
    [[ -f "$src" ]] || continue
    cp "$src" "$V_PHASE_DIR/config_run_${run}.json"
    patch_flag "$V_PHASE_DIR/config_run_${run}.json" interpolate_phase true
    retarget   "$V_PHASE_DIR/config_run_${run}.json" debug_V_phase_interp
    # also fix output_dir which has a different prefix
    python3 -c "
import json
p='$V_PHASE_DIR/config_run_${run}.json'
c=json.load(open(p))
import re
c['output_dir']['value']=re.sub(r'/output_[^/]+\$','/output_V_phase_interp',c['output_dir']['value'])
json.dump(c,open(p,'w'),indent=4)
"
    mkdir -p "data/nexmon/20260317/run_${run}/debug_V_phase_interp" \
             "data/nexmon/20260317/run_${run}/output_V_phase_interp"
done

# 2. V_nearfield -- copy V baseline, set near_field=true
V_NF_DIR="generated_configs/configs20260317_V_nearfield"
mkdir -p "$V_NF_DIR"
for run in "${RUNS_V[@]}"; do
    src="$V_BASE/config_run_${run}.json"
    [[ -f "$src" ]] || continue
    cp "$src" "$V_NF_DIR/config_run_${run}.json"
    patch_flag "$V_NF_DIR/config_run_${run}.json" near_field true
    python3 -c "
import json,re
p='$V_NF_DIR/config_run_${run}.json'
c=json.load(open(p))
for k in ('output_aoa_profile_path','debug_dir'):
    c[k]['value']=re.sub(r'/debug_[^/]+\$','/debug_V_nearfield',c[k]['value'])
c['output_dir']['value']=re.sub(r'/output_[^/]+\$','/output_V_nearfield',c['output_dir']['value'])
json.dump(c,open(p,'w'),indent=4)
"
    mkdir -p "data/nexmon/20260317/run_${run}/debug_V_nearfield" \
             "data/nexmon/20260317/run_${run}/output_V_nearfield"
done

# 3. VI_nearfield -- copy VI baseline, set near_field=true
VI_NF_DIR="generated_configs/configs20260330_VI_nearfield"
mkdir -p "$VI_NF_DIR"
for run in "${RUNS_VI[@]}"; do
    src="$VI_BASE/config_run_${run}.json"
    [[ -f "$src" ]] || continue
    cp "$src" "$VI_NF_DIR/config_run_${run}.json"
    patch_flag "$VI_NF_DIR/config_run_${run}.json" near_field true
    python3 -c "
import json,re
p='$VI_NF_DIR/config_run_${run}.json'
c=json.load(open(p))
for k in ('output_aoa_profile_path','debug_dir'):
    c[k]['value']=re.sub(r'/debug_[^/]+\$','/debug_VI_nearfield',c[k]['value'])
c['output_dir']['value']=re.sub(r'/output_[^/]+\$','/output_VI_nearfield',c['output_dir']['value'])
json.dump(c,open(p,'w'),indent=4)
"
    mkdir -p "data/nexmon/20260330/run_${run}/debug_VI_nearfield" \
             "data/nexmon/20260330/run_${run}/output_VI_nearfield"
done

# 4. VI_baseline_recheck -- existing VI baseline, just re-run for #131
# (No new configs needed; reuse $VI_BASE directly.)

# 5. I_controlled -- V baseline with Dataset I data + ground truth
I_CTRL_DIR="generated_configs/configs20260218_I_controlled"
mkdir -p "$I_CTRL_DIR"
V_TEMPLATE="$V_BASE/config_run_6.json"   # any V baseline run as template
for run in "${RUNS_I[@]}"; do
    [[ -f "data/nexmon/20260218/run_${run}/20260218_csi_run_${run}.json" ]] || continue
    make_dataset_I_config "$V_TEMPLATE" "$I_CTRL_DIR/config_run_${run}.json" "$run"
    mkdir -p "data/nexmon/20260218/run_${run}/debug_I_controlled" \
             "data/nexmon/20260218/run_${run}/output_I_controlled"
done

# 6. V_music -- ensure exists (copy from baseline if needed)
V_MUSIC_DIR="generated_configs/configs20260317_stride15_avg_music"
if [[ ! -d "$V_MUSIC_DIR" || -z "$(ls -A "$V_MUSIC_DIR" 2>/dev/null)" ]]; then
    mkdir -p "$V_MUSIC_DIR"
    for run in "${RUNS_V[@]}"; do
        src="$V_BASE/config_run_${run}.json"
        [[ -f "$src" ]] || continue
        cp "$src" "$V_MUSIC_DIR/config_run_${run}.json"
        patch_flag "$V_MUSIC_DIR/config_run_${run}.json" aoa_estimator music
        python3 -c "
import json,re
p='$V_MUSIC_DIR/config_run_${run}.json'
c=json.load(open(p))
for k in ('output_aoa_profile_path','debug_dir'):
    c[k]['value']=re.sub(r'/debug_[^/]+\$','/debug_V_music_stride15',c[k]['value'])
c['output_dir']['value']=re.sub(r'/output_[^/]+\$','/output_V_music_stride15',c['output_dir']['value'])
json.dump(c,open(p,'w'),indent=4)
"
        mkdir -p "data/nexmon/20260317/run_${run}/debug_V_music_stride15" \
                 "data/nexmon/20260317/run_${run}/output_V_music_stride15"
    done
fi

# ----- Step 2: Run sweeps in priority order ----------------------------------

run_sweep V_music             "$V_MUSIC_DIR" RUNS_V    # slow -- runs first overnight
run_sweep V_phase_interp      "$V_PHASE_DIR" RUNS_V
run_sweep V_nearfield         "$V_NF_DIR"    RUNS_V
run_sweep VI_nearfield        "$VI_NF_DIR"   RUNS_VI
run_sweep VI_baseline_recheck "$VI_BASE"     RUNS_VI
run_sweep I_controlled        "$I_CTRL_DIR"  RUNS_I

# ----- Step 3: Aggregate summary ---------------------------------------------

SUMMARY="$LOG_ROOT/summary.txt"
echo "### Summary ($(date +%H:%M:%S))" | tee "$SUMMARY"
for variant in V_music V_phase_interp V_nearfield VI_nearfield VI_baseline_recheck I_controlled; do
    echo "" | tee -a "$SUMMARY"
    echo "## $variant" | tee -a "$SUMMARY"
    printf "%-10s %-12s %-12s %-10s\n" "run" "azimuth" "az_error" "time(s)" | tee -a "$SUMMARY"
    for log in "$LOG_ROOT/$variant"/run_*.log; do
        [[ -f "$log" ]] || continue
        run=$(basename "$log" .log | sed 's/run_//')
        az=$(grep "estimated_azimuth" "$log" | tail -1 | awk -F: '{print $NF}' | tr -d ' ')
        err=$(grep "azimuth_error" "$log" | tail -1 | awk -F: '{print $NF}' | tr -d ' ')
        t=$(grep "time(sec)" "$log" | tail -1 | grep -oE '[0-9.]+' | tail -1)
        printf "%-10s %-12s %-12s %-10s\n" "$run" "${az:-?}" "${err:-?}" "${t:-?}" | tee -a "$SUMMARY"
    done
done

echo "" | tee -a "$SUMMARY"
echo "Done at $(date)" | tee -a "$SUMMARY"
echo "Logs: $LOG_ROOT"
