"""G1: one global slot pool shared by every request and every layer of a batch (CPU replay, dev documents only).

  python -m analysis_v4.g1_pool precompute TRACES --model 06b --out results_v4/g1_cross_request_pool/06b [--procs 30]
  python -m analysis_v4.g1_pool combos   TRACES --model 06b --out results_v4/g1_cross_request_pool/06b [--procs 30]
  python -m analysis_v4.g1_pool summarize --out results_v4/g1_cross_request_pool

Policy (cross_pool_run): the frozen P4 rule of the third held-out test (analysis_v3.c4_alloc.pool_run; semantics in
docs/v3/c4_allocation.md, "Exact pool semantics") with the candidate set extended to all requests of the batch:
- a pool of `total` slots holds (request, layer, page); within a decode step t layers are served in order 0..L-1 and, for a
  layer l, **all requests at once** (as a batched forward pass executes layer l for every request); global time u = t*L + l;
- while (t, l) is served, the current selections of layer l of every request are protected; if the misses do not fit,
  n = residents + misses - total victims are evicted at once, the n candidates with the smallest key
  (v + beta * m_{i,l}, last use, request, layer, page) (LRU: (last use, request, layer, page));
- v: EMA (alpha) of the page's percentile ("allrank") or z signal within its own request and layer, updated for every
  resident page of (i, l) at each service of (i, l) before evictions; a new page starts at its current signal;
- m_{i,l} <- 0.99 m + 0.01 * misses_{i,l} / |selection_{i,l}|, updated after the service.
With one request this is pool_run exactly (tests/test_g1_pool.py: equal misses, plus an independent reference
implementation written from the rule text, on synthetic multi-request traces).
Implementation: residents are kept per (request, layer) group in key order (within a group beta * m is a constant until
the group's next service), and victims are taken by a k-way merge of the group heads (exact, O(n log groups)).

precompute: per document, per-step misses (prefix sums give any truncation; every policy here is causal) of per-layer
LRU and EMA on a budget grid, per-layer EMA curves for the allocation, and the single-request pool (C4) on a grid of totals.
combos: R in {2, 4, 8, 14} documents x 20 random combinations (seeds 0-19; one for R = 14), truncated to the shortest
document of the combination; the cross-request pool at B = 72, 96, 128 and, per target, at B-4, B-8, ... until it misses
more than uniform LRU at the target (only the bracketing points enter the interpolation).
summarize: per (model, R, B in {72, 96, 128}): miss reduction vs uniform LRU at equal total slots for uniform LRU / uniform
EMA / allocation + EMA / single-request pool / cross-request pool, and the fewest slots per sequence with which each reaches
uniform LRU's total misses at B = 96 and 128 (linear interpolation on the grid); means over combinations with a bootstrap
95 % CI over combinations (2000, seed 0).
Frozen parameters (splits/heldout_frozen_v3.json): EMA alpha per budget, pool alpha 0.5 / signal allrank / beta per model and
budget (0.6B: 0.5 at 96, 2.0 at 128; 8B: 2.0); B = 72 uses the B = 96 values. The allocation is kvpolicy.allocate on the
per-layer EMA curves of all 14 dev documents (the frozen procedure; in-sample on dev, as the frozen allocation itself).
"""
import argparse
import heapq
import json
import pickle
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import kvpolicy as kp
import kvpolicy_v3 as k3
from analysis_v4.common import write_csv

ROOT = Path(__file__).resolve().parent.parent
GRID_U = list(range(64, 129, 4))                      # per-layer / per-sequence average budgets searched
GRID_A = [64, 72, 80, 88, 96, 104, 112, 128, 160, 192, 256]   # heldout.GRID (allocation grid)
TARGETS = (96, 128)
SAME_SLOTS = (72, 96, 128)


def frozen_cfg(model):
    f = json.loads((ROOT / "splits/heldout_frozen_v3.json").read_text())["models"][model]["budgets"]
    out = {}
    for B in (96, 128):
        kw = f[str(B)]["p4"]["kw"]
        out[B] = dict(ema_alpha=f[str(B)]["ema_alpha"], pool_alpha=kw["alpha"], signal=kw["signal"], beta=kw["beta"])
    out[72] = dict(out[96])
    return out


def cfg_for(model, b):
    """Parameters for a run at per-layer average budget b: the target budget's frozen values (b <= 96 -> 96)."""
    c = frozen_cfg(model)
    return c[96] if b <= 96 else c[128]


# ----------------------------------------------------------------------------------------------- cross-request pool

def cross_pool_run(Rs, Ss, total, kind="ema", alpha=0.5, signal="allrank", beta=0.0):
    """Rs: list of ranked [T, L, K] (same T, L), Ss: list of scores [T, L, P_i]. Returns (misses per step [T],
    misses per request, accesses)."""
    NR = len(Rs)
    T, L, _ = Rs[0].shape
    rows = [[[tuple(int(p) for p in R[t, l] if p >= 0) for l in range(L)] for t in range(T)] for R in Rs]
    G = NR * L
    gid = lambda i, l: i * L + l  # noqa: E731
    res = [set() for _ in range(G)]
    val = [dict() for _ in range(G)]
    last = [dict() for _ in range(G)]
    mr = [0.0] * G
    glist = [[] for _ in range(G)]      # sorted keys (k0, last, page) of the group's residents
    gptr = [0] * G
    nres = 0
    per_step = np.zeros(T, np.int64)
    per_req = np.zeros(NR, np.int64)
    acc = 0

    def gkey(g, p):
        if kind == "lru":
            return (last[g][p], p)
        return (val[g][p] + beta * mr[g], last[g][p], p)

    for t in range(T):
        for l in range(L):
            u = t * L + l
            xs = []
            for i in range(NR):
                g = gid(i, l)
                row = rows[i][t][l]
                x = None
                if kind == "ema":
                    srow = Ss[i][t, l]
                    kth, top = srow[row[-1]], srow[row[0]]
                    table = np.sort(srow[np.isfinite(srow)].astype(np.float64)) if signal == "allrank" else None

                    def x(p, srow=srow, kth=kth, top=top, table=table):
                        return ((srow[p] - kth) / (top - kth + 1e-6) if signal == "z"
                                else kp._allrank(table, float(srow[p])))
                    vg = val[g]
                    for p in vg:
                        vg[p] = alpha * vg[p] + (1 - alpha) * x(p)
                xs.append(x)
            sels = [set(rows[i][t][l]) for i in range(NR)]
            miss_sets = [sels[i] - res[gid(i, l)] for i in range(NR)]
            nm = sum(len(m) for m in miss_sets)
            n = nres + nm - total
            if n > 0:
                heads = []
                cur = {}
                for i in range(NR):            # current layer: residents not selected, keys with m before update
                    g = gid(i, l)
                    cur[g] = sorted(gkey(g, p) for p in res[g] if p not in sels[i])
                    gptr[g] = 0
                    glist[g] = cur[g]
                for g in range(G):
                    if gptr[g] < len(glist[g]):
                        k = glist[g][gptr[g]]
                        i_, l_ = divmod(g, L)
                        heads.append((k[:-1], i_, l_, k[-1], g))
                heapq.heapify(heads)
                for _ in range(n):
                    k, i_, l_, p, g = heapq.heappop(heads)
                    res[g].discard(p)
                    val[g].pop(p, None)
                    last[g].pop(p, None)
                    nres -= 1
                    gptr[g] += 1
                    if gptr[g] < len(glist[g]):
                        k2 = glist[g][gptr[g]]
                        heapq.heappush(heads, (k2[:-1], i_, l_, k2[-1], g))
            for i in range(NR):
                g = gid(i, l)
                row = rows[i][t][l]
                for p in miss_sets[i]:
                    res[g].add(p)
                    nres += 1
                    if kind == "ema":
                        val[g][p] = xs[i](p)
                for p in sels[i]:
                    last[g][p] = u
                mr[g] = 0.99 * mr[g] + 0.01 * (len(miss_sets[i]) / len(row))
                glist[g] = sorted(gkey(g, p) for p in res[g])
                gptr[g] = 0
                per_step[t] += len(miss_sets[i])
                per_req[i] += len(miss_sets[i])
                acc += len(row)
    return per_step, per_req, acc


# ------------------------------------------------------------------------------------------------------ precompute

def precompute_doc(args):
    path, model = args
    R, S, rid = kp.load(path)
    T, L, _ = R.shape
    out = dict(rid=rid, T=T, L=L)
    cum = {}
    for B in sorted(set(GRID_U) | set(GRID_A) | set(SAME_SLOTS)):
        tot = np.zeros(T, np.int64)
        for l in range(L):
            _, per = k3.simulate_steps(R[:, l], None, B, "lru")
            tot += per
        cum["lru", B] = np.cumsum(tot)
    for tgt in TARGETS:
        a = frozen_cfg(model)[tgt]["ema_alpha"]
        for B in sorted(set(GRID_U) | set(GRID_A)):
            perl = np.zeros((L, T), np.int64)
            for l in range(L):
                _, per = k3.simulate_steps(R[:, l], S[:, l], B, "ema", alpha=a)
                perl[l] = per
            cum["ema_layers", tgt, B] = np.cumsum(perl, axis=1)
            cum["ema", tgt, B] = cum["ema_layers", tgt, B].sum(0)
    for b in sorted(set(GRID_U) | {72}):
        c = cfg_for(model, b)
        per, _, _ = cross_pool_run([R], [S], L * b, "ema", alpha=c["pool_alpha"], signal=c["signal"], beta=c["beta"])
        cum["pool1", b] = np.cumsum(per)
    c128 = frozen_cfg(model)[128]
    for b in GRID_U:   # the 128 search uses the 128 parameters on the whole grid
        if b <= 96:
            per, _, _ = cross_pool_run([R], [S], L * b, "ema", alpha=c128["pool_alpha"], signal=c128["signal"],
                                       beta=c128["beta"])
            cum["pool1_128", b] = np.cumsum(per)
    return out, cum


def cmd_precompute(a):
    paths = sorted(str(p) for p in a.traces.glob("*.npz"))
    a.out.mkdir(parents=True, exist_ok=True)
    with Pool(min(a.procs, len(paths))) as pool:
        res = pool.map(precompute_doc, [(p, a.model) for p in paths])
    pickle.dump(dict(paths=paths, docs=res), open(a.out / "precompute.pkl", "wb"))
    print("precompute done", len(res))


# ---------------------------------------------------------------------------------------------------------- combos

def combos_for(n_docs):
    out = []
    for Rn in (2, 4, 8, 14):
        seeds = [0] if Rn == n_docs else range(20)
        for s in seeds:
            idx = sorted(np.random.default_rng(s).choice(n_docs, Rn, replace=False).tolist())
            out.append((Rn, s, idx))
    return out


def combo_job(args):
    """One combination: the cross-request pool at B = 72 / 96 / 128 (equal slots) and, per target B in {96, 128}, at
    per-sequence average budgets B-4, B-8, ... until its misses exceed uniform LRU's at B (the bracketing grid points are
    all the interpolation uses; the remaining grid points are not needed)."""
    paths, idx, model, lru_target = args
    loaded = [kp.load(paths[i]) for i in idx]
    Tm = min(x[0].shape[0] for x in loaded)
    L = loaded[0][0].shape[1]
    Rs, Ss = [x[0][:Tm] for x in loaded], [x[1][:Tm] for x in loaded]
    out = []

    def run(b, tgt):
        c = frozen_cfg(model)[tgt]
        per, per_req, acc = cross_pool_run(Rs, Ss, len(idx) * L * b, "ema", alpha=c["pool_alpha"], signal=c["signal"],
                                           beta=c["beta"])
        out.append(dict(idx=idx, b=b, tgt=tgt, Tmin=Tm, misses=int(per.sum()), per_req=per_req.tolist(), accesses=acc))
        return int(per.sum())

    run(72, 96)
    for tgt in TARGETS:
        b = tgt
        m = run(b, tgt)
        while m <= lru_target[tgt] and b - 4 >= GRID_U[0]:
            b -= 4
            m = run(b, tgt)
    return out


def cmd_combos(a):
    paths = sorted(str(p) for p in a.traces.glob("*.npz"))
    pre = pickle.load(open(a.out / "precompute.pkl", "rb"))
    assert [Path(p).name for p in pre["paths"]] == [Path(p).name for p in paths]
    jobs = []
    for Rn, s, idx in combos_for(len(paths)):
        cs = [pre["docs"][i][1] for i in idx]
        Tm = min(pre["docs"][i][0]["T"] for i in idx)
        lru_target = {tgt: int(sum(c["lru", tgt][Tm - 1] for c in cs)) for tgt in TARGETS}
        jobs.append((paths, idx, a.model, lru_target))
    jobs.sort(key=lambda j: -len(j[1]))          # big batches first
    out = []
    with Pool(a.procs) as pool:
        for i, r in enumerate(pool.imap_unordered(combo_job, jobs, chunksize=1)):
            out += r
            print(f"{i + 1}/{len(jobs)} combos", flush=True)
    pickle.dump(out, open(a.out / "combos.pkl", "wb"))
    print("combos done", len(out))


# ------------------------------------------------------------------------------------------------------- summarize

def interp_slots(grid_vals, target):
    """grid_vals: sorted [(b, misses)], misses decreasing in b. Smallest b (interpolated) with misses <= target."""
    if grid_vals[0][1] <= target:
        return float(grid_vals[0][0])           # already below target at the smallest grid point (lower bound)
    for (b0, m0), (b1, m1) in zip(grid_vals, grid_vals[1:]):
        if m1 <= target <= m0:
            return b0 + (b1 - b0) * (m0 - target) / (m0 - m1) if m0 != m1 else float(b1)
    return float("nan")


def summarize_model(d, model):
    pre = pickle.load(open(d / "precompute.pkl", "rb"))
    cmb = pickle.load(open(d / "combos.pkl", "rb"))
    docs = pre["docs"]
    L = docs[0][0]["L"]
    cross = defaultdict(dict)
    for r in cmb:
        cross[tuple(r["idx"]), r["tgt"]][r["b"]] = r
    rows = []
    # allocation curves from all documents (full length), per target alpha
    allocs = {}
    for tgt in TARGETS:
        curves = {l: {g: int(sum(c[("ema_layers", tgt, g)][l, -1] for _, c in docs)) for g in GRID_A} for l in range(L)}
        allocs[tgt] = {b: kp.allocate(curves, L, L * b, GRID_A) for b in sorted(set(GRID_U) | {72})}
    for Rn, s, idx in combos_for(len(docs)):
        cs = [docs[i][1] for i in idx]
        Tm = min(docs[i][0]["T"] for i in idx)
        full = sum(docs[i][0]["T"] for i in idx)
        at = lambda key: int(sum(c[key][Tm - 1] for c in cs))  # noqa: E731
        row = dict(model=model, R=Rn, seed=s, docs=" ".join(map(str, idx)), Tmin=Tm,
                   steps_dropped_share=1 - Rn * Tm / full)

        def alloc_m(tgt, b):
            al = allocs[tgt][b]
            return int(sum(c[("ema_layers", tgt, al[l])][l, Tm - 1] for c in cs for l in range(L))), sum(al.values())

        for B in SAME_SLOTS:
            tgt = 96 if B <= 96 else 128
            lru = at(("lru", B))
            vals = dict(ema=at(("ema", tgt, B)), alloc_ema=alloc_m(tgt, B)[0], pool_single=at(("pool1", B)),
                        pool_cross=cross[tuple(idx), tgt][B]["misses"])
            row[f"lru_misses_B{B}"] = lru
            for k, v in vals.items():
                row[f"{k}_reduction_B{B}"] = 1 - v / lru
        for tgt in TARGETS:
            lru = at(("lru", tgt))
            grid = [b for b in GRID_U if b <= tgt]
            pk = "pool1" if tgt == 96 else "pool1_128"
            curves = dict(
                ema=[(b, at(("ema", tgt, b))) for b in grid],
                alloc_ema=sorted((alloc_m(tgt, b)[1] / L, alloc_m(tgt, b)[0]) for b in grid),
                pool_single=[(b, at((pk, b)) if (pk, b) in cs[0] else at(("pool1", b))) for b in grid],
                pool_cross=sorted((b, r["misses"]) for b, r in cross[tuple(idx), tgt].items()))
            for k, cv in curves.items():
                bs = interp_slots(cv, lru)
                row[f"{k}_slots_B{tgt}"] = bs
                row[f"{k}_saving_B{tgt}"] = 1 - bs / tgt
        rows.append(row)
    return rows


def boot_mean(x, reps=2000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(x) == 1:
        return float(x[0]), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(reps)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def cmd_summarize(a):
    allrows, summ = [], []
    for model in ("06b", "8b"):
        d = a.out / model
        if not (d / "combos.pkl").exists():
            continue
        rows = summarize_model(d, model)
        allrows += rows
        for Rn in sorted({r["R"] for r in rows}):
            rr = [r for r in rows if r["R"] == Rn]
            keys = [k for k in rr[0] if k.endswith(("_reduction_B72", "_reduction_B96", "_reduction_B128",
                                                    "_saving_B96", "_saving_B128", "_slots_B96", "_slots_B128"))]
            out = dict(model=model, R=Rn, combos=len(rr),
                       steps_dropped_share=float(np.mean([r["steps_dropped_share"] for r in rr])))
            for k in keys:
                m, lo, hi = boot_mean([r[k] for r in rr])
                out[k], out[k + "_lo"], out[k + "_hi"] = m, lo, hi
            summ.append(out)
    write_csv(a.out / "per_combination.csv", allrows)
    write_csv(a.out / "summary.csv", summ)
    for s in summ:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if not k.endswith(("_lo", "_hi"))})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["precompute", "combos", "summarize"])
    ap.add_argument("traces", type=Path, nargs="?")
    ap.add_argument("--model", choices=["06b", "8b"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--procs", type=int, default=30)
    a = ap.parse_args()
    dict(precompute=cmd_precompute, combos=cmd_combos, summarize=cmd_summarize)[a.cmd](a)


if __name__ == "__main__":
    main()
