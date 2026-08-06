#!/bin/bash
# Run IQ swap comparison on 20260310 and 20260306
# Uses stride=5, SC 14-16, 3D ntheta=90 (~1 min per run)
#
# Usage: nohup bash batch/run_iq_all_datasets.sh > logs/iq_all_datasets.log 2>&1 &

set -e
cd "$(dirname "$0")/.."

echo "=== IQ Swap Comparison Across Datasets ($(date)) ==="

# 20260310 (21 runs, 4 propagation conditions)
echo ""
echo "=== 20260310: SEEMOO ==="
bash batch/run_all.sh -d ./data/nexmon/20260310 -t config/config_20260310_seemoo.json -s iq_seemoo

echo ""
echo "=== 20260310: IQ Swapped ==="
bash batch/run_all.sh -d ./data/nexmon/20260310 -t config/config_20260310_swapped.json -s iq_swapped

# 20260306 (5 runs)
echo ""
echo "=== 20260306: SEEMOO ==="
bash batch/run_all.sh -d ./data/nexmon/20260306 -t config/config_20260306_seemoo.json -s iq_seemoo

echo ""
echo "=== 20260306: IQ Swapped ==="
bash batch/run_all.sh -d ./data/nexmon/20260306 -t config/config_20260306_swapped.json -s iq_swapped

echo ""
echo "=== Done ($(date)) ==="

# Collect results
for date in 20260310 20260306; do
    for suffix in iq_seemoo iq_swapped; do
        python3 scripts/collect_experiment.py -d data/nexmon/$date -s $suffix 2>/dev/null || true
    done
done
