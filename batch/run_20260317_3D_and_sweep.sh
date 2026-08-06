#!/bin/bash
# Run 2D-ntheta90 and packet sweep experiments on 20260317 data
# Runs sequentially, one at a time, to avoid overloading WSL.
#
# Usage:
#   bash batch/run_20260317_3D_and_sweep.sh              # run everything
#   bash batch/run_20260317_3D_and_sweep.sh ntheta90      # only 2D ntheta=90
#   bash batch/run_20260317_3D_and_sweep.sh sweep         # only packet sweep
#   bash batch/run_20260317_3D_and_sweep.sh pkt500        # only one sweep level

set -e
cd "$(dirname "$0")/.."

MODE="${1:-all}"
RUNS="1 2 3 4 5 6 7 8 9 10 11 12 14 15 16 17 18 19 20 21 22 23 24 25"
PACKET_COUNTS="500 1000 2500 5000"

run_configs() {
    local label="$1"
    local config_dir="$2"
    local results_file="$3"

    echo "=== $label ==="
    echo "{}" > "$results_file"

    for r in $RUNS; do
        cfg="$config_dir/config_run_${r}.json"
        [ ! -f "$cfg" ] && continue

        echo -n "  run_$r..."
        output=$(./src/wsr odom "$cfg" . 2>&1) || true
        python3 batch/extract_stats.py "$results_file" "run_$r" "$output" 2>/dev/null || echo "  [parse error]"
    done
    echo "  Results: $results_file"
    echo ""
}

# ---- 2D ntheta=90 ----
if [ "$MODE" = "all" ] || [ "$MODE" = "ntheta90" ]; then
    mkdir -p results/20260317
    run_configs "2D ntheta=90 Bartlett (20260317)" \
        "generated_configs/configs20260317_2D_ntheta90" \
        "results/20260317/results_2D_ntheta90.json"
fi

# ---- Packet sweep ----
if [ "$MODE" = "all" ] || [ "$MODE" = "sweep" ] || echo "$MODE" | grep -q "^pkt"; then
    mkdir -p results/20260317/packet_sweep

    for npkt in $PACKET_COUNTS; do
        if echo "$MODE" | grep -q "^pkt" && [ "$MODE" != "pkt${npkt}" ]; then
            continue
        fi

        run_configs "Packet sweep: $npkt packets (20260317)" \
            "generated_configs/configs20260317_pkt${npkt}" \
            "results/20260317/packet_sweep/results_pkt${npkt}.json"
    done
fi

echo "=== Done ==="
echo "Analyze: python3 scripts/plot_packet_sweep.py"
