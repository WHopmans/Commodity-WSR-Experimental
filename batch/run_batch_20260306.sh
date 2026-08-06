#!/bin/bash
# Run 20260306 batch with a specific variant and optional run range
# Usage: bash batch/run_batch_20260306.sh <variant> [start] [end]
#   bash batch/run_batch_20260306.sh bartlett_none              # all 17 runs
#   bash batch/run_batch_20260306.sh bartlett_none 1 10         # v=0.05 runs only
#   bash batch/run_batch_20260306.sh bartlett_nearfield 11 17   # v=0.075 runs only

VARIANT="${1:?Usage: $0 <variant> [start_run] [end_run]}"
RUN_START="${2:-1}"
RUN_END="${3:-999}"
BASE_DATA_DIR="./data/nexmon/20260306"
CONFIG_DIR="generated_configs/configs20260306_${VARIANT}"

if [ ! -d "$CONFIG_DIR" ]; then
    echo "Error: $CONFIG_DIR not found."
    exit 1
fi

mkdir -p logs
LOGFILE="logs/batch_${VARIANT}_20260306_run${RUN_START}-${RUN_END}_$(date +%Y%m%d_%H%M%S).log"
echo "Logging to: $LOGFILE"
echo "Variant: $VARIANT"
echo "Config dir: $CONFIG_DIR"
echo "Run range: $RUN_START to $RUN_END"

{
for run_dir in $(ls -d "$BASE_DATA_DIR"/run_* 2>/dev/null | sort -t_ -k2 -n); do
    if [ -d "$run_dir" ]; then
        run_name=$(basename "$run_dir")
        run_num=${run_name#run_}

        # Skip runs outside the requested range
        if [ "$run_num" -lt "$RUN_START" ] || [ "$run_num" -gt "$RUN_END" ]; then
            continue
        fi

        CONFIG_PATH="$CONFIG_DIR/config_${run_name}.json"

        echo "------------------------------------------------"
        echo "Processing: $run_dir (run $run_num)"

        mkdir -p "$run_dir/debug"
        mkdir -p "$run_dir/output"

        if [ -f "$CONFIG_PATH" ]; then
            ./src/wsr odom "$CONFIG_PATH" .
        else
            echo "Error: Config file not found at $CONFIG_PATH"
        fi
    fi
done
} 2>&1 | tee "$LOGFILE"

echo ""
echo "Log saved to: $LOGFILE"
echo "To plot results: python3 scripts/plot_batch_results.py $LOGFILE"
echo -e '\a'
