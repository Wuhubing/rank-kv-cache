"""D1: another selector (ArkVale's own digest selects the pages; eviction uses the same digest), 0.6B dev, exploratory.

  python -m analysis_v4.d1_other_selector replay data/dev_arkvale_sel --out results_v4/d1_other_selector [--procs 8]
  python -m analysis_v4.d1_other_selector summarize --out results_v4/d1_other_selector

The traces were collected in replication-v2 with `collect.long --selector arkvale-mean` (1 sink + 1 recent + 62 pages by
ArkVale's cuboid-mean digest); their `scores` array is that digest, so every score-based policy here reads the
selector's own score. replay adds the normalised power-law kernel (pow_norm_kth:γ, kvpolicy_v3.Kernel, the main table's
rule), which the replication-v2 e2e table did not have, and re-runs LRU, Bélády, current score and the score EMA as a check
against that table (same stream: the sink and recent pages are forced into every step's access set, as in
analysis_v2.arkvale_full stream "page"). summarize reads the new table plus the existing e2e table
(results_v2/dev/arkvale/e2e/misses.csv.gz) for ArkVale's own rule (ark:own:1, window rule on) and reports the main
table's metric (repeat-miss reduction vs LRU), with G as a second column.
"""
import argparse
import csv
import gzip
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import kvpolicy as kp
import kvpolicy_v2 as k2
import kvpolicy_v3  # noqa: F401
from analysis_v4.common import Misses, boot_idx, lodo, pct, with_ci, write_csv

ROOT = Path(__file__).resolve().parent.parent
BUDGETS = (96, 128)
SINK, RECENT = 1, 1   # arkvale_full.STREAMS["page"]
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
CONFIGS = {"lru": ("lru", {}), "belady": ("belady", {}), "score": ("score", {})}
for a in ALPHAS:
    CONFIGS[f"ema_z:{a}"] = ("ema", dict(alpha=a, signal="z"))
for g in (0.5, 1.0, 2.0):
    CONFIGS[f"pow_norm_kth:{g}"] = ("kernel", dict(kernel="power", gamma=g, normalize=True, zero="kth"))
_CACHE = {}


def run_job(job):
    path, cfg = job
    if path not in _CACHE:
        _CACHE.clear()
        _CACHE[path] = kp.load(path)
    R, S, rid = _CACHE[path]
    pol, kw = CONFIGS[cfg]
    out = []
    for l in range(R.shape[1]):
        rows = k2.with_forced(R[:, l], S[:, l], SINK, RECENT)
        for B in BUDGETS:
            c = kp.simulate(rows, S[:, l], B, pol, **kw)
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
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)


def scoped(path, layers_from, configs=None):
    """Misses for layers >= layers_from (0 = all layers, the main-table scope; 2 = scope 'a' of 09_arkvale_full)."""
    m = Misses()
    import tempfile
    with gzip.open(path, "rt") as f, tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as t:
        r = csv.DictReader(f)
        w = csv.DictWriter(t, fieldnames=["doc", "layer", "config", "B", "accesses", "misses", "compulsory"])
        w.writeheader()
        for row in r:
            if int(row["layer"]) < layers_from:
                continue
            if "stream" in row and (row["stream"] != "page" or row["kind"] != "std"):
                continue
            if configs is not None and row["config"] not in configs:
                continue
            w.writerow({k: row[k] for k in w.fieldnames})
        name = t.name
    m.add_table(name)
    Path(name).unlink()
    return m


ROWS = [("LRU", "fixed", "lru"), ("Current digest score", "fixed", "score"),
        ("ArkVale's own rule (digest, window rule on)", "fixed", "ark:own:1"),
        ("ArkVale's rule without the window rule", "fixed", "ark:own:0"),
        ("Score EMA (z of the digest score, LODO α)", "lodo", "ema_z"),
        ("Power law, unnormalised (replication-v2 e2e, LODO γ)", "lodo", "powerlaw"),
        ("Normalised power-law kernel (LODO γ)", "lodo", "pow_norm_kth"),
        ("Bélády", "fixed", "belady")]


def cmd_summarize(a):
    old = ROOT / "results_v2/dev/arkvale/e2e/misses.csv.gz"
    rows, checks = [], []
    for scope, lf in (("all layers (main-table scope)", 0), ("layers 2+ (scope a of 09_arkvale_full)", 2)):
        m = scoped(a.out / "misses.csv.gz", lf)
        o = scoped(old, lf, configs={"lru", "belady", "score", "ark:own:1", "ark:own:0"}
                   | {f"ema_z:{x}" for x in ALPHAS} | {f"powerlaw:{g}" for g in (0.5, 1.0, 2.0)})
        for key in list(o.M):   # check: re-run configs equal the replication-v2 table
            if key in m.M:
                same = all(np.array_equal(m.M[key][d], o.M[key][d]) for d in o.M[key])
                checks.append(dict(scope=scope, config=key[0], B=key[1], equal_to_replication_v2=same))
            else:
                m.M[key] = o.M[key]
                m.src[key] = str(old)
        for B in BUDGETS:
            docs = m.docs(B)
            lru, opt = m.vec("lru", B, docs), m.vec("belady", B, docs)
            comp, acc = m.vec("lru", B, docs, 2), m.vec("lru", B, docs, 0)
            idx = boot_idx(len(docs))
            ema, _ = lodo(m, m.configs("ema_z"), B, docs)
            for label, kind, arg in ROWS:
                if kind == "fixed":
                    pol, ch = m.vec(arg, B, docs), None
                else:
                    pol, ch = lodo(m, m.configs(arg), B, docs)
                st = with_ci(pol, lru, opt, comp, acc, idx)
                rep = lru.sum() - comp.sum()
                dd = [(ema[i].sum() - pol[i].sum()) / (lru[i].sum() - comp[i].sum()) for i in idx]
                rows.append(dict(scope=scope, B=B, method=label, **st,
                                 minus_ema=(ema.sum() - pol.sum()) / rep,
                                 minus_ema_lo=np.percentile(dd, 2.5), minus_ema_hi=np.percentile(dd, 97.5),
                                 lru_miss_rate=lru.sum() / acc.sum(),
                                 lodo_choice=" ".join(f"{c}x{n}" for c, n in sorted(Counter(ch).items())) if ch else ""))
    write_csv(a.out / "summary.csv", rows)
    write_csv(a.out / "check_vs_replication_v2.csv", checks)
    for r in rows:
        print(r["scope"][:10], r["B"], f"{r['method']:<55}", f"{100 * r['repeat_drop']:+.2f}%",
              f"[{100 * r['repeat_drop_lo']:+.2f}, {100 * r['repeat_drop_hi']:+.2f}]", f"G {r['G']:.3f}",
              f"dEMA {100 * r['minus_ema']:+.2f}", r["lodo_choice"])
    print("checks equal:", sum(c["equal_to_replication_v2"] for c in checks), "/", len(checks))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay")
    r.add_argument("traces", type=Path)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--procs", type=int, default=8)
    s = sub.add_parser("summarize")
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cmd_replay(a) if a.cmd == "replay" else cmd_summarize(a)


if __name__ == "__main__":
    main()
