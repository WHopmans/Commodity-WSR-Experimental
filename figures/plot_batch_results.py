#!/usr/bin/env python3
"""
Parse batch run log files and produce summary tables + AoA error plots.

Single-method mode:
    python3 scripts/plot_batch_results.py batch_doppler.log

Multi-method comparison (for thesis):
    python3 scripts/plot_batch_results.py --compare \
        batch_grid_search.log \
        batch_doppler.log \
        -o method_comparison.png
"""

import argparse
import json
import os
import re
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def extract_runs(log_text: str) -> list[dict]:
    """Extract per-run results from the batch log text."""
    blocks = re.split(r"-{20,}", log_text)

    runs = []
    for block in blocks:
        m = re.search(r"run_(\d+)", block)
        if not m:
            continue
        run_num = int(m.group(1))

        # Find doppler debug line (optional)
        doppler = {}
        dm = re.search(
            r"log-debug \[doppler\]: phi=([\d.e+\-]+) deg, "
            r"cfo=([\d.e+\-]+) rad/s \(([\d.e+\-]+) Hz\), "
            r"\|ab\|=([\d.e+\-]+) \(expected ([\d.e+\-]+)\), "
            r"n=(\d+)",
            block,
        )
        if dm:
            doppler = {
                "phi_deg": float(dm.group(1)),
                "cfo_rad_s": float(dm.group(2)),
                "cfo_hz": float(dm.group(3)),
                "ab_mag": float(dm.group(4)),
                "ab_expected": float(dm.group(5)),
                "n_samples": int(dm.group(6)),
            }

        # Find CFO from any method
        cfo_val = 0.0
        cm = re.search(
            r"log-debug \[computeProfileBartlett\]: \w+_cfo = ([\d.e+\-]+) rad/s",
            block,
        )
        if cm:
            cfo_val = float(cm.group(1))

        # Find the JSON stats block
        json_match = re.search(r"\{[\s\S]*?\"d_INFO_AOA_profile\"[\s\S]*?\n\}", block)
        if not json_match:
            continue

        try:
            stats = json.loads(json_match.group())
        except json.JSONDecodeError:
            continue

        gt_az = stats["a_INFO_Transmitting_robot"]["groundtruth_azimuth"]
        pkts_used = stats["c_INFO_Performance"]["Packets_Used"]
        time_sec = stats["c_INFO_Performance"]["time(sec)"]

        peaks = []
        top_n = stats["d_INFO_AOA_profile"]["Top_N_peaks"]
        for k in sorted(top_n.keys(), key=lambda x: int(x)):
            p = top_n[k]
            peaks.append({
                "rank": int(k),
                "est_az": p["estimated_azimuth"],
                "az_error": p["azimuth_error"],
                "total_error": p["Total_aoaError"],
                "magnitude": p["magnitude"],
            })

        runs.append({
            "run": run_num,
            "gt_azimuth": gt_az,
            "doppler": doppler,
            "cfo": cfo_val,
            "peaks": peaks,
            "pkts_used": pkts_used,
            "time_sec": time_sec,
        })

    return sorted(runs, key=lambda r: r["run"])


def guess_method_name(logfile: str) -> str:
    """Derive a human-readable method label from the log filename."""
    base = os.path.basename(logfile).rsplit(".", 1)[0]
    # Strip common prefixes
    for prefix in ("batch_", "log_"):
        if base.startswith(prefix):
            base = base[len(prefix):]
    # Strip trailing timestamps like _20260213 or _20260213_143025
    base = re.sub(r"_\d{8}(_\d{6})?$", "", base)
    return base.replace("_", " ") if base else logfile


def print_summary(runs: list[dict], label: str = ""):
    """Print a compact summary table."""
    if label:
        print(f"\n=== {label} ===")
    print(f"\n{'Run':>4}  {'GT':>6}  {'CFO':>8}  "
          f"{'Pk1_est':>8}  {'Pk1_err':>8}  {'Best_err':>8}  {'BstPk':>5}  "
          f"{'Time':>6}")
    print("-" * 75)

    for r in runs:
        peaks = r["peaks"]
        if not peaks:
            continue
        best = min(peaks, key=lambda p: abs(p["total_error"]))
        pk1 = peaks[0]

        print(f"{r['run']:4d}  {r['gt_azimuth']:6.1f}  {r['cfo']:+8.1f}  "
              f"{pk1['est_az']:+8.1f}  {abs(pk1['total_error']):8.1f}  "
              f"{abs(best['total_error']):8.1f}  {best['rank']:5d}  "
              f"{r['time_sec']:6.1f}")

    best_errors = [abs(min(r["peaks"], key=lambda p: abs(p["total_error"]))["total_error"])
                   for r in runs if r["peaks"]]
    pk1_errors = [abs(r["peaks"][0]["total_error"]) for r in runs if r["peaks"]]
    print("-" * 75)
    print(f"{'':>4}  {'':>6}  {'':>8}  "
          f"{'mean':>8}  {np.mean(pk1_errors):8.1f}  {np.mean(best_errors):8.1f}")
    print(f"{'':>4}  {'':>6}  {'':>8}  "
          f"{'median':>8}  {np.median(pk1_errors):8.1f}  {np.median(best_errors):8.1f}")


def plot_single(runs: list[dict], output_path: str, title_suffix: str = ""):
    """Single-method plot: grouped bar chart of AoA errors per run."""
    n_runs = len(runs)
    run_labels = [f"Run {r['run']}" for r in runs]
    max_peaks = max(len(r["peaks"]) for r in runs)

    fig, axes = plt.subplots(2, 1, figsize=(max(10, n_runs * 1.2), 10),
                             gridspec_kw={"height_ratios": [3, 1]})

    ax = axes[0]
    bar_width = 0.15
    x = np.arange(n_runs)
    colors = plt.cm.Set2(np.linspace(0, 1, max_peaks))

    for pk_idx in range(max_peaks):
        errors = []
        for r in runs:
            if pk_idx < len(r["peaks"]):
                errors.append(abs(r["peaks"][pk_idx]["total_error"]))
            else:
                errors.append(0)
        offset = (pk_idx - max_peaks / 2 + 0.5) * bar_width
        ax.bar(x + offset, errors, bar_width, label=f"Peak {pk_idx+1}",
               color=colors[pk_idx], edgecolor="gray", linewidth=0.5)

        for i, r in enumerate(runs):
            if pk_idx < len(r["peaks"]):
                best_pk = min(r["peaks"], key=lambda p: abs(p["total_error"]))
                if r["peaks"][pk_idx]["rank"] == best_pk["rank"]:
                    ax.plot(x[i] + offset, errors[i] + 2, "*", color="gold",
                            markersize=10, markeredgecolor="black", markeredgewidth=0.5)

    ax.axhline(y=10, color="green", linestyle="--", alpha=0.7, label="10° target")
    ax.axhline(y=90, color="red", linestyle=":", alpha=0.5, label="90° (random)")
    ax.set_ylabel("AoA Error (degrees)")
    ax.set_title(f"AoA Error per Peak — Top 5 Peaks{title_suffix}")
    ax.set_xticks(x)
    ax.set_xticklabels(run_labels, rotation=45, ha="right")
    ax.legend(loc="upper right", fontsize=8, ncol=3)
    ax.set_ylim(0, 180)
    ax.grid(axis="y", alpha=0.3)

    # Bottom panel: CFO + timing
    ax2 = axes[1]
    cfos = [r["cfo"] for r in runs]
    times = [r["time_sec"] for r in runs]

    ax2.bar(x - 0.15, cfos, 0.3, color="tab:blue", alpha=0.6, label="CFO (rad/s)")
    ax2.set_ylabel("CFO (rad/s)", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    ax2.set_xticks(x)
    ax2.set_xticklabels(run_labels, rotation=45, ha="right")
    ax2.axhline(y=0, color="gray", linewidth=0.5)
    ax2.grid(axis="y", alpha=0.3)

    ax3 = ax2.twinx()
    ax3.bar(x + 0.15, times, 0.3, color="tab:orange", alpha=0.6, label="Time (s)")
    ax3.set_ylabel("Time (s)", color="tab:orange")
    ax3.tick_params(axis="y", labelcolor="tab:orange")

    ax2.set_title("CFO Estimate and Processing Time")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax3.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved plot to: {output_path}")


def plot_comparison(all_methods: dict[str, list[dict]], output_path: str):
    """
    Multi-method comparison plot for thesis.

    Top panel: best-peak error per run, one bar group per method.
    Bottom panel: Peak-1 error per run, one bar group per method.
    """
    method_names = list(all_methods.keys())
    n_methods = len(method_names)

    # Find the union of all run numbers across methods
    all_run_nums = sorted(set(
        r["run"] for runs in all_methods.values() for r in runs
    ))
    n_runs = len(all_run_nums)
    run_labels = [f"Run {rn}" for rn in all_run_nums]

    # Build lookup: method -> run_num -> run_data
    lookup = {}
    for mname, runs in all_methods.items():
        lookup[mname] = {r["run"]: r for r in runs}

    fig, axes = plt.subplots(2, 1, figsize=(max(12, n_runs * 1.5), 11),
                             gridspec_kw={"height_ratios": [1, 1]})

    method_colors = plt.cm.tab10(np.linspace(0, 0.5, n_methods))
    bar_width = 0.7 / max(n_methods, 1)
    x = np.arange(n_runs)

    # --- Top panel: Best-peak error ---
    ax = axes[0]
    for mi, mname in enumerate(method_names):
        best_errors = []
        for rn in all_run_nums:
            rd = lookup[mname].get(rn)
            if rd and rd["peaks"]:
                best_errors.append(
                    abs(min(rd["peaks"], key=lambda p: abs(p["total_error"]))["total_error"]))
            else:
                best_errors.append(0)
        offset = (mi - n_methods / 2 + 0.5) * bar_width
        ax.bar(x + offset, best_errors, bar_width, label=mname,
               color=method_colors[mi], edgecolor="gray", linewidth=0.5)

    ax.axhline(y=10, color="green", linestyle="--", alpha=0.7, label="10° target")
    ax.axhline(y=90, color="red", linestyle=":", alpha=0.5, label="90° (random)")
    ax.set_ylabel("AoA Error (degrees)")
    ax.set_title("Best-Peak AoA Error — Method Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(run_labels, rotation=45, ha="right")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim(0, 180)
    ax.grid(axis="y", alpha=0.3)

    # --- Bottom panel: Peak-1 error ---
    ax2 = axes[1]
    for mi, mname in enumerate(method_names):
        pk1_errors = []
        for rn in all_run_nums:
            rd = lookup[mname].get(rn)
            if rd and rd["peaks"]:
                pk1_errors.append(abs(rd["peaks"][0]["total_error"]))
            else:
                pk1_errors.append(0)
        offset = (mi - n_methods / 2 + 0.5) * bar_width
        ax2.bar(x + offset, pk1_errors, bar_width, label=mname,
                color=method_colors[mi], edgecolor="gray", linewidth=0.5)

    ax2.axhline(y=10, color="green", linestyle="--", alpha=0.7, label="10° target")
    ax2.axhline(y=90, color="red", linestyle=":", alpha=0.5, label="90° (random)")
    ax2.set_ylabel("AoA Error (degrees)")
    ax2.set_title("Peak-1 AoA Error — Method Comparison")
    ax2.set_xticks(x)
    ax2.set_xticklabels(run_labels, rotation=45, ha="right")
    ax2.legend(loc="upper right", fontsize=9)
    ax2.set_ylim(0, 180)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved comparison plot to: {output_path}")

    # Print summary statistics per method
    print(f"\n{'Method':<20}  {'Pk1 mean':>9}  {'Pk1 med':>8}  "
          f"{'Best mean':>10}  {'Best med':>9}  {'Runs':>5}")
    print("-" * 70)
    for mname in method_names:
        runs = all_methods[mname]
        pk1 = [abs(r["peaks"][0]["total_error"]) for r in runs if r["peaks"]]
        best = [abs(min(r["peaks"], key=lambda p: abs(p["total_error"]))["total_error"])
                for r in runs if r["peaks"]]
        print(f"{mname:<20}  {np.mean(pk1):9.1f}  {np.median(pk1):8.1f}  "
              f"{np.mean(best):10.1f}  {np.median(best):9.1f}  {len(runs):5d}")


def main():
    parser = argparse.ArgumentParser(
        description="Parse batch WSR run logs and plot AoA errors")
    parser.add_argument("logfiles", nargs="+",
                        help="One or more log files. Use --compare for multi-method mode.")
    parser.add_argument("-o", "--output", default=None,
                        help="Output PNG path")
    parser.add_argument("--compare", action="store_true",
                        help="Multi-method comparison mode (one log per method)")
    parser.add_argument("--labels", nargs="*", default=None,
                        help="Custom labels for each log file (must match count)")
    parser.add_argument("--title", default="",
                        help="Extra text to append to plot title (single mode only)")
    args = parser.parse_args()

    if args.compare or len(args.logfiles) > 1:
        # Multi-method comparison
        all_methods = {}
        labels = args.labels or [guess_method_name(f) for f in args.logfiles]
        if len(labels) != len(args.logfiles):
            print("Error: --labels count must match number of log files")
            sys.exit(1)

        for logfile, label in zip(args.logfiles, labels):
            with open(logfile) as f:
                log_text = f.read()
            runs = extract_runs(log_text)
            if not runs:
                print(f"Warning: no results found in {logfile}")
                continue
            all_methods[label] = runs
            print(f"Loaded {label}: {len(runs)} runs")
            print_summary(runs, label)

        if not all_methods:
            print("No results found in any log file.")
            sys.exit(1)

        output_path = args.output or "method_comparison.png"
        plot_comparison(all_methods, output_path)

    else:
        # Single-method mode
        with open(args.logfiles[0]) as f:
            log_text = f.read()

        runs = extract_runs(log_text)
        if not runs:
            print("No run results found in the log file.")
            sys.exit(1)

        label = args.labels[0] if args.labels else guess_method_name(args.logfiles[0])
        print(f"Found {len(runs)} runs: {[r['run'] for r in runs]}")
        print_summary(runs, label)

        output_path = args.output
        if output_path is None:
            stem = args.logfiles[0].rsplit(".", 1)[0] if "." in args.logfiles[0] else args.logfiles[0]
            output_path = stem + "_results.png"

        title_suffix = f" — {args.title}" if args.title else f" — {label}"
        plot_single(runs, output_path, title_suffix)


if __name__ == "__main__":
    main()
