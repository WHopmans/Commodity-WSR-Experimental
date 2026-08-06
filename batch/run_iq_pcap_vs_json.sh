#!/bin/bash
# Compare pcap vs JSON with corrected I/Q convention
# Uses stride=5, mid SC 14-16, force_iq_swap=true
# Fast: ~1 min per run with 3 subcarriers

set -e
cd "$(dirname "$0")/.."

DATA_DIR="./data/nexmon/20260317"
RUNS="1 2 3 4 5 6 7 8 9 10 11 12 14 15 16 17 18 19 20 21 22 23 24 25"

echo "=== Pcap vs JSON with IQ swap ($(date)) ==="

# --- PCAP runs (create_config_new.py auto-selects pcap) ---
echo ""
echo "=== PCAP path ==="
bash batch/run_all.sh -d "$DATA_DIR" -t config/config_iq_pcap.json -s iq_pcap

# --- JSON runs (need to force .json extension in configs) ---
echo ""
echo "=== JSON path ==="
# Generate configs pointing to .json files instead of .pcap
for r in $RUNS; do
    run_dir="$DATA_DIR/run_$r"
    [ -d "$run_dir" ] || continue

    # Generate base config (will pick pcap)
    python3 batch/create_config_new.py -t config/config_iq_json.json -d "$run_dir" -s iq_json

    # Patch: replace .pcap with .json in the generated config
    cfg="generated_configs/configs20260317_iq_json/config_run_${r}.json"
    if [ -f "$cfg" ]; then
        python3 -c "
import json
with open('$cfg') as f:
    c = json.load(f)
for key in ['input_TX_channel_csi_fn', 'input_RX_channel_csi_fn']:
    if 'value' in c[key]:
        v = c[key]['value']
        if isinstance(v, dict) and 'csi_fn' in v:
            v['csi_fn'] = v['csi_fn'].replace('.pcap', '.json')
        elif isinstance(v, dict):
            for sub in v.values():
                if isinstance(sub, dict) and 'csi_fn' in sub:
                    sub['csi_fn'] = sub['csi_fn'].replace('.pcap', '.json')
with open('$cfg', 'w') as f:
    json.dump(c, f, indent=4)
"
    fi
done

# Now run with the patched json configs
bash batch/run_all.sh -d "$DATA_DIR" -t config/config_iq_json.json -s iq_json

echo ""
echo "=== Done ($(date)) ==="
echo "Compare:"
echo "  python3 scripts/collect_experiment.py -d $DATA_DIR -s iq_pcap"
echo "  python3 scripts/collect_experiment.py -d $DATA_DIR -s iq_json"
