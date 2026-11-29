"""Join recomputed misses.csv with the archived docs/results/longctx_dev/misses.csv by (doc, layer, config, B)
and report per-doc / per-config differences in accesses, compulsory and misses.
  python smoke/compare_ref.py NEW_MISSES_CSV [--ref docs/results/longctx_dev/misses.csv] --out OUT_CSV"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("new", type=Path)
ap.add_argument("--ref", type=Path, default=Path(__file__).resolve().parents[1] / "docs/results/longctx_dev/misses.csv")
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
new = {(r["doc"], r["layer"], r["config"], r["B"]): r for r in csv.DictReader(open(a.new))}
agg = defaultdict(lambda: [0] * 6)  # (config, doc) -> ref acc, new acc, ref comp, new comp, ref miss, new miss
exact = defaultdict(lambda: [0, 0])
for r in csv.DictReader(open(a.ref)):
    k = (r["doc"], r["layer"], r["config"], r["B"])
    if k not in new:
        continue
    n = new[k]
    x = agg[r["config"], r["doc"]]
    for i, f in enumerate(("accesses", "compulsory", "misses")):
        x[2 * i] += int(r[f]); x[2 * i + 1] += int(n[f])
    exact[r["config"]][0] += 1
    exact[r["config"]][1] += all(r[f] == n[f] for f in ("accesses", "compulsory", "misses"))
rows = [(c, d, *v) for (c, d), v in sorted(agg.items())]
with open(a.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["config", "doc", "ref_acc", "new_acc", "ref_comp", "new_comp", "ref_miss", "new_miss"])
    w.writerows(rows)
for c, (n, e) in sorted(exact.items()):
    tot = [sum(v[i] for (cc, _), v in agg.items() if cc == c) for i in range(6)]
    print(f"{c:<8} layer-rows {n}, identical {e}; acc ref {tot[0]} new {tot[1]}; miss ref {tot[4]} new {tot[5]} "
          f"rate ref {tot[4]/tot[0]:.4%} new {tot[5]/tot[1]:.4%}")
