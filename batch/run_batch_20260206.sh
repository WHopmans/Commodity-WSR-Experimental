#!/bin/bash
# Run 20260206 batch with a specific CFO method (ekf or none)
# Usage: bash run_batch_20260206.sh ekf
#        bash run_batch_20260206.sh none

CFO_VARIANT="${1:?Usage: $0 <ekf|none>}"
BASE_DATA_DIR="./data/nexmon/20260206"
CONFIG_DIR="generated_configs/configs20260206_${CFO_VARIANT}"

if [ ! -d "$CONFIG_DIR" ]; then
    echo "Error: $CONFIG_DIR not found. Run: python3 batch/create_batch_configs_20260206.py"
    exit 1
fi

LOGFILE="logs/batch_${CFO_VARIANT}_20260206_$(date +%Y%m%d_%H%M%S).log"
echo "Logging to: $LOGFILE"
echo "CFO method: $CFO_VARIANT"
echo "Config dir: $CONFIG_DIR"

{
for run_dir in "$BASE_DATA_DIR"/run_*; do
    if [ -d "$run_dir" ]; then
        run_name=$(basename "$run_dir")
        CONFIG_PATH="$CONFIG_DIR/config_${run_name}.json"

        echo "------------------------------------------------"
        echo "Processing: $run_dir"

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
