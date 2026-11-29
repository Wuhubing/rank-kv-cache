"""evidence-v4 replay (A1, A2, A3, A6): run named configs on a trace folder, with the same policy classes,
parameters and config names as the 0.6B tables already in the repo.

  python -m analysis_v4.replay TRACES --out results_v4/replay_8b --set a_8b [--procs 32]
  python -m analysis_v4.replay TRACES --out ... --configs lru,belady,fifo --budgets 96,128

Config names resolve, in this order, to:
  analysis_v2.s4_dev.CONFIGS     fifo, lfu, lru2, arc, sieve, random:s, arkvale:2:2, infllm_eq1:d, infllm_lrus:d,
                                 ema_z:a, ema_raw:a, ema_allrank:a, holt:a:b:g, score, lru, belady, ...
  analysis_v2.fix_v3.CONFIGS     s3fifo_alg1, holt_std:a:b:g, pl_norm_kth:g, ...
  efficient_dev.CONFIGS          rank:d:b (stage 1-2 rank policy), ema:a, hybrid:w:a
  checks.EXTRA                   ema_sel:a (EMA updated on selected pages only)
so a name means exactly what it means in the 0.6B tables (s4/misses.csv.gz, fixes/misses.csv.gz,
efficient_dev/misses.csv, efficient_dev/misses_ext.csv). Output columns are those of s4_dev:
doc, layer, config, B, accesses, misses, compulsory. Nothing in the policy modules is changed.
"""
import argparse
import csv
import gzip
from multiprocessing import Pool
from pathlib import Path

import kvpolicy as kp
import kvpolicy_v2  # noqa: F401  (registers the v2 policies)
import kvpolicy_v3  # noqa: F401  (registers the v3 policies)
import checks
import efficient_dev
from analysis_v2 import fix_v3
from analysis_v2 import s4_dev as s4


def resolve(name):
    """(policy, kwargs) for a config name, using the existing registries (first match wins)."""
    if name in s4.CONFIGS:
        return s4.CONFIGS[name]
    if name in fix_v3.CONFIGS:
        pol, kw, _ = fix_v3.CONFIGS[name]
        return pol, kw
    if name in efficient_dev.CONFIGS:
        fam, kw = efficient_dev.CONFIGS[name]
        return efficient_dev.policy_of(name), kw
    if name in checks.EXTRA:
        return checks.EXTRA[name]
    raise KeyError(name)


def family(prefix, names):
    return [n for n in names if n.split(":")[0] == prefix]


ALL_NAMES = list(dict.fromkeys(list(s4.CONFIGS) + list(fix_v3.CONFIGS) + list(efficient_dev.CONFIGS)
                               + list(checks.EXTRA)))

# A1 classic baselines, A2 rank grid, A3 InfLLM grids, ArkVale 2+2 (check of the existing 8B number),
# A6 ablation families. The same names exist in the 0.6B tables.
SETS = {
    "a_8b": (["lru", "belady", "fifo", "lfu", "lru2", "arc", "sieve", "s3fifo_alg1", "arkvale:2:2", "score"]
             + [f"random:{s}" for s in range(5)]
             + family("rank", ALL_NAMES)
             + family("infllm_eq1", ALL_NAMES) + family("infllm_lrus", ALL_NAMES)
             + family("ema_z", ALL_NAMES) + family("ema_raw", ALL_NAMES) + family("ema_allrank", ALL_NAMES)
             + family("ema_sel", ALL_NAMES)
             + family("holt", ALL_NAMES) + family("holt_std", ALL_NAMES)),
}

_CACHE = {}


def load(path):
    if path not in _CACHE:
        _CACHE.clear()
        _CACHE[path] = kp.load(path)
    return _CACHE[path]


def run_job(job):
    path, config, budgets = job
    R, S, rid = load(path)
    pol, kw = resolve(config)
    out = []
    for B in budgets:
        for l in range(R.shape[1]):
            c = kp.simulate(R[:, l], S[:, l], B, pol, **dict(kw))
            out.append((rid, l, config, B, c["accesses"], c["misses"], c["compulsory"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set", choices=sorted(SETS))
    ap.add_argument("--configs", help="comma-separated config names (instead of / in addition to --set)")
    ap.add_argument("--budgets", default="96,128")
    ap.add_argument("--procs", type=int, default=32)
    args = ap.parse_args()
    names = list(SETS[args.set]) if args.set else []
    if args.configs:
        names += [c for c in args.configs.split(",") if c not in names]
    for n in names:
        resolve(n)  # fail early on unknown names
    budgets = [int(b) for b in args.budgets.split(",")]
    paths = sorted(str(p) for p in args.traces.glob("*.npz"))
    if not paths:
        raise SystemExit(f"no traces in {args.traces}")
    # heavy configs first so the pool drains evenly
    jobs = [(p, c, budgets) for c in names for p in paths]
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "misses.csv.gz"
    print(f"{len(names)} configs x {len(paths)} traces = {len(jobs)} jobs, budgets {budgets}", flush=True)
    n = 0
    with Pool(args.procs) as pool, gzip.open(out, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc", "layer", "config", "B", "accesses", "misses", "compulsory"])
        for rows in pool.imap_unordered(run_job, jobs, chunksize=1):
            w.writerows(rows)
            n += 1
            if n % 50 == 0:
                print(f"{n}/{len(jobs)} jobs", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
