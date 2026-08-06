#!/bin/bash
# Overnight sweep: packet counts x antenna Z offset
# Uses config_pos_both.json as base (correct TX position + antenna offset)
# Runs in series to avoid overloading WSL
#
# Usage: nohup bash batch/run_overnight_sweep.sh > logs/overnight_sweep.log 2>&1 &

set -e
cd "$(dirname "$0")/.."

DATA_DIR="./data/nexmon/20260317"
BASE_TEMPLATE="config/config_pos_both.json"
PACKETS="500 2000 4000"
# Already completed with pos_both: 3D_500pkt_ant_pos_realpos (500, z0) and 3D_2000pkt_ant_pos_realpos (2000, z0)
SKIP="500_z0 2000_z0"
mkdir -p logs config

echo "=== Overnight Sweep Started: $(date) ==="
echo "=== Template: $BASE_TEMPLATE ==="
echo ""

for PKT in $PACKETS; do
    for Z_LABEL in z0 z5; do
        if [ "$Z_LABEL" = "z0" ]; then
            Z_VAL="0.0"
        else
            Z_VAL="0.05"
        fi

        # Skip already-completed combinations
        if echo "$SKIP" | grep -q "${PKT}_${Z_LABEL}"; then
            echo "Skipping ${PKT} ${Z_LABEL} (already completed)"
            continue
        fi

        SUFFIX="3D_${PKT}pkt_offset_${Z_LABEL}"
        CFG="config/config_sweep_${PKT}_${Z_LABEL}.json"

        # Create config variant from pos_both template
        python3 -c "
import json
with open('$BASE_TEMPLATE') as f:
    c = json.load(f)
c['max_packets_to_process']['value'] = $PKT
c['antenna_position_offset']['odom_offset'] = [0.030, 0.015, $Z_VAL]
# Replace lazy_steering with steering_batch_size
if 'lazy_steering' in c:
    del c['lazy_steering']
c['steering_batch_size'] = {
    'desc': 'Number of steering matrices to hold in memory at once. 0 = all, 1-10 = batched.',
    'value': 5
}
with open('$CFG', 'w') as f:
    json.dump(c, f, indent=4)
print(f'Created: $CFG (pkt=$PKT, z=$Z_VAL, batch=5)')
"

        echo "================================================"
        echo "=== $SUFFIX (pkt=$PKT, z=$Z_VAL) ==="
        echo "=== Started: $(date) ==="
        echo "================================================"

        bash batch/run_all.sh -d "$DATA_DIR" -t "$CFG" -s "$SUFFIX"

        echo "=== $SUFFIX completed: $(date) ==="
        echo ""
    done
done

echo "=== Overnight Sweep Complete: $(date) ==="
echo ""
echo "Experiments created:"
ls -d "$DATA_DIR"/experiments/3D_*
echo ""
echo "Compare results:"
echo "  python3 scripts/collect_experiment.py -d $DATA_DIR -s <suffix>"
