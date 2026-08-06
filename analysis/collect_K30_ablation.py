#!/usr/bin/env python3
"""Aggregate the K=30 averaging-off ablation across the two carrier-list maps.

Assumes both batches have already been collected via:
    python3 scripts/collect_experiment.py -d data/nexmon/20260317 -s K30_asym_noavg
    python3 scripts/collect_experiment.py -d data/nexmon/20260317 -s K30_inner_noavg

Reads the per-experiment summary.json (which collect_experiment.py writes to
data/nexmon/20260317/experiments/<suffix>/summary.json) and prints median /
detection / per-run errors restricted to the 19 moving runs (6-25 except 13).
"""
import json
from pathlib import Path

import numpy as np


MOVING_RUNS = [n for n in range(6, 26) if n != 13]


def aggregate(summary_path, label):
    with open(summary_path) as f:
        s = json.load(f)
    errs = []
    missing = []
    for n in MOVING_RUNS:
        row = next((r for r in s["runs"] if r.get("run") == n), None)
        if row is None or row.get("peak1_error") is None:
            missing.append(n)
            continue
        errs.append(abs(row["peak1_error"]))
    if not errs:
        print(f"{label}: nothing collected yet")
        return None
    detected = sum(1 for e in errs if e < 30.0)
    print(f"{label}")
    print(f"  N runs           : {len(errs)} / {len(MOVING_RUNS)}  (missing: {missing})")
    print(f"  median |error|   : {np.median(errs):.2f} deg")
    print(f"  mean   |error|   : {np.mean(errs):.2f} deg")
    print(f"  std            : {np.std(errs):.2f} deg")
    print(f"  detected (<30 deg): {detected}/{len(errs)}  ({100*detected/len(errs):.0f}%)")
    print()
    return {
        "label": label,
        "n_runs": len(errs),
        "missing_runs": missing,
        "median_err_deg": float(np.median(errs)),
        "mean_err_deg": float(np.mean(errs)),
        "std_err_deg": float(np.std(errs)),
        "detected": detected,
        "per_run_err": errs,
    }


def main():
    base = Path("data/nexmon/20260317/experiments")
    cells = [
        ("K30_asym_noavg",  "K=30 asymmetric (nexmon30), averaging OFF"),
        ("K30_inner_noavg", "K=30 inner-bin   (averaged30), averaging OFF"),
        ("K30_asym_avg",    "K=30 asymmetric (nexmon30), averaging ON"),
        ("K30_inner_avg",   "K=30 inner-bin   (averaged30), averaging ON"),
    ]
    out = {}
    for suffix, label in cells:
        out[suffix] = aggregate(base / suffix / "summary.json", label)
    out_path = Path("results/k30_ablation/summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved aggregate: {out_path}")


if __name__ == "__main__":
    main()
