"""S4: stratified whole-document paired bootstrap from our own per-document counts.

Follows the procedure documented in FULL_REPRODUCTION.md section 4 and the
seed / stratum order / percentile rule of the PR #10 package
(numpy default_rng(20261119); strata = (task, length band) in first-appearance
order of the manifest; per stratum rng.choice(indices, (n_boot, n_stratum));
linear-interpolated 2.5/97.5 percentiles).  Implemented here from that
description; nothing is imported from the package.

Reads by_document.csv written by analysis_short/check_archive.py.
Writes paired.csv (every policy vs LRU, score EMA vs current score, and any
extra pairs), with baseline, numerator, denominator, unit, wins/ties/losses.
Optionally compares with the package's summary.csv / ema_increment.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

SEED = 20261119
NBOOT = 10_000


def read_counts(path, budget):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if int(r.get("budget", budget)) == budget]
    return rows


def resample_index(rows, seed=SEED, nboot=NBOOT):
    strata = {}
    for i, r in enumerate(rows):
        strata.setdefault((r["task"], r["band"]), []).append(i)
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(s, (nboot, len(s))) for s in strata.values()], axis=1), strata


def pair(rows, base, pol, index):
    a = np.array([int(r[base]) for r in rows])
    b = np.array([int(r[pol]) for r in rows])
    diff = a - b
    samples = diff[index].sum(axis=1) / a[index].sum(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return dict(baseline=base, policy=pol, unit="repeat misses, summed over 28 layers per document",
                baseline_total=int(a.sum()), policy_total=int(b.sum()),
                numerator_saved=int(diff.sum()), denominator=int(a.sum()),
                relative_drop=float(diff.sum() / a.sum()), ci_low=float(lo), ci_high=float(hi),
                wins=int((diff > 0).sum()), ties=int((diff == 0).sum()), losses=int((diff < 0).sum()),
                point_gt_10pct=bool(10 * int(diff.sum()) > int(a.sum())), ci_low_gt_10pct=bool(lo > 0.10))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("by_document", type=Path)
    ap.add_argument("--budget", type=int, default=128)
    ap.add_argument("--policies", default="rank EMA,current score,score EMA")
    ap.add_argument("--extra", default="current score:score EMA",
                    help="comma list of base:policy pairs besides X vs LRU")
    ap.add_argument("--ref-summary", type=Path)
    ap.add_argument("--ref-increment", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = read_counts(args.by_document, args.budget)
    index, strata = resample_index(rows)
    out = [pair(rows, "LRU", p, index) for p in args.policies.split(",")]
    for spec in filter(None, args.extra.split(",")):
        base, pol = spec.split(":")
        out.append(pair(rows, base, pol, index))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    report = dict(documents=len(rows), strata={f"{k[0]}/{k[1]}": len(v) for k, v in strata.items()},
                  budget=args.budget, pairs=out)
    if args.ref_summary:
        cmp = []
        with open(args.ref_summary) as f:
            for r in csv.DictReader(f):
                if r["policy"] == "LRU":
                    continue
                mine = next(o for o in out if o["baseline"] == "LRU" and o["policy"] == r["policy"])
                cmp.append(dict(policy=r["policy"],
                                saved_equal=int(r["saved"]) == mine["numerator_saved"],
                                drop_equal=abs(float(r["relative_drop"]) - mine["relative_drop"]) < 1e-12,
                                ci_low_equal=abs(float(r["ci_low"]) - mine["ci_low"]) < 1e-12,
                                ci_high_equal=abs(float(r["ci_high"]) - mine["ci_high"]) < 1e-12,
                                wtl_equal=(int(r["wins"]), int(r["ties"]), int(r["losses"])) ==
                                          (mine["wins"], mine["ties"], mine["losses"])))
        report["compare_summary"] = cmp
    if args.ref_increment:
        with open(args.ref_increment) as f:
            r = next(csv.DictReader(f))
        mine = next(o for o in out if o["baseline"] == r["baseline"] and o["policy"] == r["policy"])
        report["compare_increment"] = dict(
            saved_equal=int(r["saved"]) == mine["numerator_saved"],
            ci_low_equal=abs(float(r["ci_low"]) - mine["ci_low"]) < 1e-12,
            ci_high_equal=abs(float(r["ci_high"]) - mine["ci_high"]) < 1e-12,
            wtl_equal=(int(r["wins"]), int(r["ties"]), int(r["losses"])) ==
                      (mine["wins"], mine["ties"], mine["losses"]))
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    for o in out:
        print(f"{o['baseline']:>13} -> {o['policy']:13} saved {o['numerator_saved']:7,d} / {o['denominator']:7,d}"
              f" = {o['relative_drop']:.2%} [{o['ci_low']:.2%}, {o['ci_high']:.2%}]"
              f" W/T/L {o['wins']}/{o['ties']}/{o['losses']}")
    for k in ("compare_summary", "compare_increment"):
        if k in report:
            print(k, json.dumps(report[k]))


if __name__ == "__main__":
    main()
