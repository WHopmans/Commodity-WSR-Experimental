#!/bin/bash
# Re-summarise an overnight thesis-tests directory using PEAK-1 (top peak),
# not the last peak in the JSON. Run this after the overnight finishes.
#
# Usage: bash batch/summarize_overnight.sh logs/overnight_<timestamp>

set -u
LOG_ROOT="${1:?usage: $0 <log_root>}"
SUMMARY="$LOG_ROOT/summary_peak1.txt"

extract_peak1() {
    # Extract a field from the first ("1": {...}) block of a run log.
    # $1 = log file, $2 = field name (e.g. azimuth_error)
    python3 -c "
import json, re, sys
log, field = sys.argv[1], sys.argv[2]
text = open(log).read()
# Find the JSON object containing Top_N_peaks (last one in the file)
matches = re.findall(r'\"Top_N_peaks\"\s*:\s*\{[^{]*?\"1\"\s*:\s*\{([^}]+)\}', text, re.DOTALL)
if not matches:
    print('?')
    sys.exit()
m = re.search(r'\"' + field + r'\"\s*:\s*([\-0-9.eE]+)', matches[-1])
print(m.group(1) if m else '?')
" "$1" "$2"
}

extract_time() {
    grep "time(sec)" "$1" | tail -1 | grep -oE '[0-9.]+' | tail -1
}

echo "### Peak-1 summary ($(date))" | tee "$SUMMARY"

for variant_dir in "$LOG_ROOT"/*/; do
    variant=$(basename "$variant_dir")
    [[ "$variant" == "summary"* ]] && continue
    echo "" | tee -a "$SUMMARY"
    echo "## $variant" | tee -a "$SUMMARY"
    printf "%-10s %-12s %-12s %-10s\n" "run" "azimuth" "az_error" "time(s)" | tee -a "$SUMMARY"
    for log in "$variant_dir"run_*.log; do
        [[ -f "$log" ]] || continue
        run=$(basename "$log" .log | sed 's/run_//')
        az=$(extract_peak1  "$log" estimated_azimuth)
        err=$(extract_peak1 "$log" azimuth_error)
        t=$(extract_time    "$log")
        printf "%-10s %-12s %-12s %-10s\n" "$run" "${az:-?}" "${err:-?}" "${t:-?}" | tee -a "$SUMMARY"
    done
done

echo "" | tee -a "$SUMMARY"
echo "Median |azimuth_error| per variant:" | tee -a "$SUMMARY"
for variant_dir in "$LOG_ROOT"/*/; do
    variant=$(basename "$variant_dir")
    [[ "$variant" == "summary"* ]] && continue
    median=$(for log in "$variant_dir"run_*.log; do
        [[ -f "$log" ]] || continue
        err=$(extract_peak1 "$log" azimuth_error)
        [[ "$err" == "?" || -z "$err" ]] && continue
        python3 -c "print(abs(float('$err')))"
    done | sort -n | awk '
        { a[NR]=$1 }
        END { if (NR==0) print "?"; else if (NR%2) print a[(NR+1)/2]; else printf "%.4f\n", (a[NR/2]+a[NR/2+1])/2 }
    ')
    printf "  %-25s %s\n" "$variant" "$median" | tee -a "$SUMMARY"
done
