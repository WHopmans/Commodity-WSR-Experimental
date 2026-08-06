#!/bin/bash
# Run 20260218 batch with a specific variant and optional run range
# Usage: bash run_batch_20260218.sh <variant> [start] [end]
#   bash run_batch_20260218.sh bartlett_grid           # all runs, numerically sorted
#   bash run_batch_20260218.sh music_grid 1 6          # runs 1-6 only
#   bash run_batch_20260218.sh music_none 7 19         # runs 7-19 only

VARIANT="${1:?Usage: $0 <variant> [start_run] [end_run]}"
RUN_START="${2:-1}"
RUN_END="${3:-999}"
BASE_DATA_DIR="./data/nexmon/20260218"
CONFIG_DIR="generated_configs/configs20260218_${VARIANT}"

if [ ! -d "$CONFIG_DIR" ]; then
    echo "Error: $CONFIG_DIR not found."
    exit 1
fi

LOGFILE="logs/batch_${VARIANT}_20260218_run${RUN_START}-${RUN_END}_$(date +%Y%m%d_%H%M%S).log"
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
