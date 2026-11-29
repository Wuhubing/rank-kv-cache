"""D2 step 1 (CPU, 8B dev only): the fewest slots with which a policy matches LRU's misses at B = 96 per layer.

  python -m analysis_v4.d2_slots data/8b_dev --frozen splits/heldout_frozen_8b.json --out results_v4/d2_memory_batch/slots

Policies (the ones the GPU bench runs): the score EMA with the frozen 8B decay for B = 96 (alpha_96 = 0.6), uniform budget
B per layer; and per-layer allocation + the same EMA, where the allocation for a total of 36 * B slots is computed exactly as
the frozen one (heldout.freeze: greedy kvpolicy.allocate on per-layer dev EMA curves over heldout.GRID). At total 36 * 96 this
reproduces the frozen allocation (checked and written to the output). Target: LRU's total misses at B = 96 on the 14 8B dev
documents (1,511,135). B_pi = the smallest integer B (uniform) / nominal B (allocation; per-layer budgets on the grid) whose
total misses are <= the target. The 8B dev documents are tuning documents; nothing here touches a test set.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import heldout
import kvpolicy as kp
from analysis_v4.common import write_csv

TARGET_B = 96


def job(args):
    path, name, kw, budgets = args
    R, S, rid = kp.load(path)
    out = []
    for B in budgets:
        for l in range(R.shape[1]):
            c = kp.simulate(R[:, l], S[:, l], B, name, **kw)
            out.append((rid, l, B, c["misses"], c["accesses"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("traces", type=Path)
    ap.add_argument("--frozen", type=Path, default=Path("splits/heldout_frozen_8b.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--target-b", type=int, default=96, help="LRU budget per layer to match (96 or 128)")
    a = ap.parse_args()
    global TARGET_B
    TARGET_B = a.target_b
    frozen = json.loads(a.frozen.read_text())
    alpha = frozen["alpha"][str(TARGET_B)]
    paths = sorted(str(p) for p in a.traces.glob("*.npz"))
    uni = list(range(TARGET_B - 24, TARGET_B + 1))
    grid = list(heldout.GRID)
    with Pool(a.procs) as pool:
        lru = [r for part in pool.map(job, [(p, "lru", {}, [TARGET_B]) for p in paths]) for r in part]
        ema_u = [r for part in pool.map(job, [(p, "ema", dict(alpha=alpha), uni) for p in paths]) for r in part]
        ema_g = [r for part in pool.map(job, [(p, "ema", dict(alpha=alpha), grid) for p in paths]) for r in part]
    L = 1 + max(r[1] for r in lru)
    target = sum(r[3] for r in lru)
    acc = sum(r[4] for r in lru)
    rows = []
    tot = {B: sum(r[3] for r in ema_u if r[2] == B) for B in uni}
    for B in uni:
        rows.append(dict(policy="ema", nominal_B=B, slots_per_seq=L * B, misses=tot[B], lru96_misses=target,
                         meets=tot[B] <= target, alloc=""))
    curves = {l: {g: 0 for g in grid} for l in range(L)}
    for _, l, g, m, _ in ema_g:
        curves[l][g] += m
    frozen_alloc = frozen["alloc"][str(TARGET_B)]
    check = [kp.allocate(curves, L, L * TARGET_B, grid)[l] for l in range(L)]
    for B in uni:
        al = kp.allocate(curves, L, L * B, grid)
        m = sum(curves[l][al[l]] for l in range(L))
        rows.append(dict(policy="alloc+ema", nominal_B=B, slots_per_seq=sum(al.values()), misses=m, lru96_misses=target,
                         meets=m <= target, alloc=" ".join(str(al[l]) for l in range(L))))
    best = {}
    for p in ("ema", "alloc+ema"):
        ok = [r for r in rows if r["policy"] == p and r["meets"]]
        best[p] = min(ok, key=lambda r: r["slots_per_seq"]) if ok else None
    sfx = "" if TARGET_B == 96 else f"_B{TARGET_B}"
    write_csv(a.out / f"slots{sfx}.csv", rows)
    summary = dict(target_lru_B=TARGET_B, lru_misses=target, accesses=acc, layers=L, alpha=alpha,
                   recomputed_alloc_96_equals_frozen=check == frozen_alloc,
                   B_pi={p: (dict(nominal_B=b["nominal_B"], slots_per_seq=b["slots_per_seq"], misses=b["misses"],
                                  alloc=[int(x) for x in b["alloc"].split()] if b["alloc"] else None) if b else None)
                         for p, b in best.items()},
                   lru_slots_per_seq=L * TARGET_B)
    (a.out / f"slots{sfx}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
