"""D3: true attention as the selector (0.6B, 14 dev documents only), and eviction signals that agree / disagree with it.

  python -m analysis_v4.d3_true_attn replay data/dev_trueattn_sel --out results_v4/d3_true_attn [--procs 14]
  python -m analysis_v4.d3_true_attn summarize --out results_v4/d3_true_attn

Traces from `collect.long --selector true-attn` (top-64 pages by dense attention mass): `scores` = that mass, and
`quest_scores` = every page's Quest score at the same step. Policies read one of the two as their signal:
  signal "attn" (agrees with the selector): current score, score EMA (z, every resident page), normalised power-law kernel;
  signal "quest" (reverse control: selection by true attention, eviction by Quest's score): current score, score EMA,
  normalised power law.
LRU and Bélády need no signal. Families tuned leave-one-document-out (analysis_v4.common.lodo); B = 96 and 128;
reported as repeat-miss reduction vs LRU (main-table metric) with G.
"""
import argparse
import csv
import gzip
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import kvpolicy as kp
import kvpolicy_v3  # noqa: F401
from analysis_v4.common import Misses, boot_idx, lodo, with_ci, write_csv

BUDGETS = (96, 128)
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
CONFIGS = {"lru": ("lru", {}, None), "belady": ("belady", {}, None)}
for sig in ("attn", "quest"):
    CONFIGS[f"score_{sig}"] = ("score", {}, sig)
    for a in ALPHAS:
        CONFIGS[f"ema_{sig}:{a}"] = ("ema", dict(alpha=a, signal="z"), sig)
    for g in (0.5, 1.0, 2.0):
        CONFIGS[f"pow_{sig}:{g}"] = ("kernel", dict(kernel="power", gamma=g, normalize=True, zero="kth"), sig)
_CACHE = {}


def load(path):
    if path not in _CACHE:
        _CACHE.clear()
        R, S, rid = kp.load(path)
        with np.load(path, allow_pickle=False) as z:
            Q = z["quest_scores"].astype(np.float32)
        _CACHE[path] = R, S.astype(np.float32), Q, rid
    return _CACHE[path]


def run_job(job):
    path, cfg = job
    R, S, Q, rid = load(path)
    pol, kw, sig = CONFIGS[cfg]
    out = []
    for l in range(R.shape[1]):
        sc = None if sig is None else (S if sig == "attn" else Q)[:, l]
        for B in BUDGETS:
            c = kp.simulate(R[:, l], sc if sc is not None else S[:, l], B, pol, **kw)
            out.append((rid, l, cfg, B, c["accesses"], c["misses"], c["compulsory"]))
    return out


def cmd_replay(a):
    paths = sorted(str(p) for p in a.traces.glob("*.npz"))
    jobs = [(p, c) for c in CONFIGS for p in paths]
    a.out.mkdir(parents=True, exist_ok=True)
    with Pool(a.procs) as pool, gzip.open(a.out / "misses.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc", "layer", "config", "B", "accesses", "misses", "compulsory"])
        for i, rows in enumerate(pool.imap_unordered(run_job, jobs, chunksize=1)):
            w.writerows(rows)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)


ROWS = [("LRU", "fixed", "lru"),
        ("Current true-attention mass (agrees with the selector)", "fixed", "score_attn"),
        ("Score EMA of true attention (LODO α)", "lodo", "ema_attn"),
        ("Normalised power law of true attention (LODO γ)", "lodo", "pow_attn"),
        ("Reverse: current Quest score", "fixed", "score_quest"),
        ("Reverse: score EMA of the Quest score (LODO α)", "lodo", "ema_quest"),
        ("Reverse: normalised power law of the Quest score (LODO γ)", "lodo", "pow_quest"),
        ("Bélády", "fixed", "belady")]


def cmd_summarize(a):
    m = Misses().add_table(a.out / "misses.csv.gz")
    rows = []
    for B in BUDGETS:
        docs = m.docs(B)
        lru, opt = m.vec("lru", B, docs), m.vec("belady", B, docs)
        comp, acc = m.vec("lru", B, docs, 2), m.vec("lru", B, docs, 0)
        idx = boot_idx(len(docs))
        for label, kind, arg in ROWS:
            if kind == "fixed":
                pol, ch = m.vec(arg, B, docs), None
            else:
                pol, ch = lodo(m, m.configs(arg), B, docs)
            st = with_ci(pol, lru, opt, comp, acc, idx)
            rows.append(dict(B=B, method=label, **st, lru_miss_rate=lru.sum() / acc.sum(),
                             lodo_choice=" ".join(f"{c}x{n}" for c, n in sorted(Counter(ch).items())) if ch else ""))
    write_csv(a.out / "summary.csv", rows)
    for r in rows:
        print(r["B"], f"{r['method']:<60}", f"{100 * r['repeat_drop']:+.2f}% [{100 * r['repeat_drop_lo']:+.2f}, "
              f"{100 * r['repeat_drop_hi']:+.2f}]", f"G {r['G']:+.3f} [{r['G_lo']:+.3f}, {r['G_hi']:+.3f}]",
              f"better {r['docs_better']}/14", r["lodo_choice"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay")
    r.add_argument("traces", type=Path)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--procs", type=int, default=14)
    s = sub.add_parser("summarize")
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cmd_replay(a) if a.cmd == "replay" else cmd_summarize(a)


if __name__ == "__main__":
    main()
