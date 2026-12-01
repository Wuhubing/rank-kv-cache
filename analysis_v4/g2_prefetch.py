"""G2: spend the slots the EMA saves on a prefetch buffer (CPU replay, dev documents only).

  python -m analysis_v4.g2_prefetch replay TRACES --model 06b --out results_v4/g2_prefetch/06b [--procs 10]
  python -m analysis_v4.g2_prefetch summarize --out results_v4/g2_prefetch

Per layer, B slots in total (the same as LRU): the cache is the score EMA (kvpolicy.ScoreEMA, z signal, frozen alpha for B)
with B - P slots, and a FIFO prefetch buffer holds P slots. At step t, after the step's decision:
  * a selected page in the cache is a hit; a selected page in the buffer is a **prefetch hit** (moved into the cache, no wait);
    any other selected page is a **blocking miss** (read from the host on the critical path, admitted into the cache);
  * then the m best candidates that are neither cached nor buffered are prefetched into the buffer (oldest buffered pages
    leave first when it is full). Candidates: pages ranked K+1, K+2, ... by the **current score** (variant "score"), or by a
    shadow EMA of z kept for every eligible page (variant "ema"; this needs one float per page of the context, not per slot).
Counted per (B, P, m, variant): blocking misses, prefetch hits, prefetched pages, wasted prefetches (left the buffer without
being selected; pages still buffered at the end are counted separately), accesses. Baselines: LRU and the EMA with all B
slots as cache (blocking misses = misses).
This is a replay. It shows how many waits could be avoided, not that a GPU can overlap the prefetch with compute: that needs
an asynchronous copy path, and the side-stream path (overlap=True) has a known race; no GPU implementation here.
"""
import argparse
import csv
import gzip
import json
from collections import OrderedDict, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import kvpolicy as kp
from analysis_v4.common import write_csv

ROOT = Path(__file__).resolve().parent.parent
FROZEN = {"06b": "splits/heldout_frozen_v1.json", "8b": "splits/heldout_frozen_8b.json"}
BUDGETS = (96, 128)
PS = (4, 8, 16)
MS = (2, 4, 8, 16)


def alpha_of(model, B):
    return json.loads((ROOT / FROZEN[model]).read_text())["alpha"][str(B)]


def prefetch_layer(R, S, B, P, m, alpha, variant):
    rows = [tuple(int(p) for p in r if p >= 0) for r in R]
    K = max(len(r) for r in rows)
    C = B - P
    pol = kp.ScoreEMA(K, alpha=alpha, signal="z")
    cache = set()
    buf = OrderedDict()                 # page -> True (insertion order = FIFO)
    shadow = {}
    blocking = phits = fetched = wasted = acc = 0
    for t, row in enumerate(rows):
        srow = S[t]
        pol.begin(t, row, srow.tolist())
        sel = set(row)
        hits = sel & cache
        new = sel - hits
        ph = {p for p in new if p in buf}
        for p in ph:
            del buf[p]
        phits += len(ph)
        blocking += len(new) - len(ph)
        n = len(cache) + len(new) - C
        if n > 0:
            for v in pol.evict(cache - sel, n):
                cache.discard(v)
                pol.dropped(v)
        cache |= new
        pol.admit(hits, new)
        acc += len(row)
        # prefetch for the next step
        fin = np.flatnonzero(np.isfinite(srow))
        if variant == "ema":
            kth, top = srow[row[-1]], srow[row[0]]
            z = (srow[fin] - kth) / (top - kth + 1e-6)
            for p, x in zip(fin.tolist(), z.tolist()):
                shadow[p] = alpha * shadow[p] + (1 - alpha) * x if p in shadow else x
            order = sorted(fin.tolist(), key=lambda p: (-shadow[p], p))
        else:
            order = fin[np.lexsort((fin, -srow[fin]))].tolist()      # descending score, ties by page id
        picked = 0
        for p in order:
            if picked >= m:
                break
            if p in sel or p in cache or p in buf:
                continue
            if len(buf) >= P:
                buf.popitem(last=False)
                wasted += 1
            buf[p] = True
            fetched += 1
            picked += 1
    return dict(blocking=blocking, prefetch_hits=phits, prefetched=fetched, wasted=wasted, left_in_buffer=len(buf),
                accesses=acc)


def job(args):
    path, model = args
    R, S, rid = kp.load(path)
    out = []
    for B in BUDGETS:
        a = alpha_of(model, B)
        tot = defaultdict(lambda: defaultdict(int))
        for l in range(R.shape[1]):
            r, s = R[:, l], S[:, l].astype(np.float64)
            tot["lru", 0, 0, ""]["blocking"] += kp.simulate(r, None, B, "lru")["misses"]
            tot["ema", 0, 0, ""]["blocking"] += kp.simulate(r, s, B, "ema", alpha=a)["misses"]
            for P in PS:
                for m in MS:
                    if m > P:
                        continue
                    for v in ("score", "ema"):
                        c = prefetch_layer(r, s, B, P, m, a, v)
                        for k, x in c.items():
                            tot["prefetch", P, m, v][k] += x
        for (kind, P, m, v), c in tot.items():
            out.append(dict(doc=rid, B=B, policy=kind, P=P, m=m, variant=v, **c))
    return out


def cmd_replay(a):
    paths = sorted(str(p) for p in a.traces.glob("*.npz"))
    rows = []
    with Pool(min(a.procs, len(paths))) as pool:
        for part in pool.imap_unordered(job, [(p, a.model) for p in paths]):
            rows += part
            print(len(rows), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    write_csv(a.out / "per_doc.csv", rows, ["doc", "B", "policy", "P", "m", "variant", "blocking", "prefetch_hits",
                                            "prefetched", "wasted", "left_in_buffer", "accesses"])


def cmd_summarize(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = []
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    ai = 0
    for model in ("06b", "8b"):
        f = a.out / model / "per_doc.csv"
        if not f.exists():
            continue
        tot = defaultdict(lambda: defaultdict(float))
        docs = defaultdict(lambda: defaultdict(dict))
        for r in csv.DictReader(open(f)):
            k = (int(r["B"]), r["policy"], int(r["P"]), int(r["m"]), r["variant"])
            for c in ("blocking", "prefetch_hits", "prefetched", "wasted", "left_in_buffer", "accesses"):
                v = float(r[c] or 0)
                tot[k][c] += v
                docs[k][c][r["doc"]] = v
        for B in BUDGETS:
            lru = tot[B, "lru", 0, 0, ""]["blocking"]
            ema = tot[B, "ema", 0, 0, ""]["blocking"]
            dl = list(docs[B, "lru", 0, 0, ""]["blocking"])
            rng = np.random.default_rng(0)
            idx = [rng.integers(0, len(dl), len(dl)) for _ in range(2000)]
            for k, c in tot.items():
                if k[0] != B:
                    continue
                transfer = c["blocking"] + c["prefetched"]
                d = docs[k]["blocking"]
                bl = np.array([d[x] for x in dl])
                le = np.array([docs[B, "ema", 0, 0, ""]["blocking"][x] for x in dl])
                ll = np.array([docs[B, "lru", 0, 0, ""]["blocking"][x] for x in dl])
                bs = [1 - bl[i].sum() / ll[i].sum() for i in idx]
                out.append(dict(model=model, B=B, policy=k[1], P=k[2], m=k[3], variant=k[4],
                                blocking=c["blocking"], blocking_reduction_vs_lru=1 - c["blocking"] / lru,
                                blocking_reduction_vs_lru_lo=float(np.percentile(bs, 2.5)),
                                blocking_reduction_vs_lru_hi=float(np.percentile(bs, 97.5)),
                                blocking_reduction_vs_ema=1 - c["blocking"] / ema,
                                transfer_pages=transfer, extra_transfer_vs_ema=transfer / ema - 1,
                                extra_transfer_vs_lru=transfer / lru - 1,
                                waste_rate=c["wasted"] / c["prefetched"] if c["prefetched"] else "",
                                prefetch_hit_rate=c["prefetch_hits"] / c["prefetched"] if c["prefetched"] else "",
                                miss_rate_lru=lru / c["accesses"] if c["accesses"] else ""))
            ax = axes[ai]
            ai += 1
            for v, mk in (("score", "o"), ("ema", "s")):
                pts = [r for r in out if r["model"] == model and r["B"] == B and r["variant"] == v]
                ax.scatter([100 * r["extra_transfer_vs_ema"] for r in pts], [100 * r["blocking_reduction_vs_ema"] for r in pts],
                           marker=mk, label=f"candidates by {v}")
            ax.axhline(0, color="0.6", lw=0.8)
            ax.axvline(0, color="0.6", lw=0.8)
            ax.set_title(f"{model} B={B}")
            ax.set_xlabel("extra pages transferred vs EMA (%)")
            ax.set_ylabel("blocking misses avoided vs EMA (%)")
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(a.out / "blocking_vs_transfer.png", dpi=140)
    write_csv(a.out / "summary.csv", out)
    for r in sorted(out, key=lambda r: (r["model"], r["B"], -r["blocking_reduction_vs_ema"]))[:200]:
        print(r["model"], r["B"], r["policy"], r["P"], r["m"], r["variant"], f"vsLRU {100 * r['blocking_reduction_vs_lru']:+.1f}%",
              f"vsEMA {100 * r['blocking_reduction_vs_ema']:+.1f}%", f"extra {100 * r['extra_transfer_vs_ema']:+.1f}%",
              f"waste {r['waste_rate']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["replay", "summarize"])
    ap.add_argument("traces", type=Path, nargs="?")
    ap.add_argument("--model", choices=["06b", "8b"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    cmd_replay(a) if a.cmd == "replay" else cmd_summarize(a)


if __name__ == "__main__":
    main()
