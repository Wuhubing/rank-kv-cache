"""Section 8.6: the C4 online reallocator with the capacity error fixed (analysis_v3/c4_alloc.py is frozen and unchanged).

  python -m analysis_v4.c4_alloc_fixed replay TRACES --old results_v3/c4/dev/rows.csv.gz --out results_v4/c4_online_fix/dev
  python -m analysis_v3.c4_alloc summarize --out results_v4/c4_online_fix/dev      # the frozen summary code, on the new rows

The error (Codex review R2, issue 1): `c4_alloc.online_run` moves s slots from a donor layer to a receiver layer at the end of
every N-th step by changing the two budgets only. The donor keeps its pages until its next service, so a receiver served earlier
in the next step can fill the donor's not-yet-released slots: the pages physically resident over all layers can exceed L * B.
Fix: when slots move, the donor first evicts len(resident) - new budget pages right away (with its own policy; its selection of
the step just served is protected, which is always feasible because the donor never goes below K), then the receiver gets the
slots. Everything else (ghost lists, counters, decay, tie rules, the move rule) is unchanged.

online_run_checked(..., fixed) returns (misses, final budgets, max overflow = max over services of resident pages - L*B), so
fixed=False reproduces the frozen function (same misses, tested) and shows the overflow; fixed=True has overflow <= 0.
replay writes rows.csv for the new online rows (same config names) plus the old curve and pool rows copied from --old, so the
frozen summarize can be run on it unchanged.
"""
import argparse
import csv
import gzip
from collections import OrderedDict
from multiprocessing import Pool
from pathlib import Path

import kvpolicy as kp
from analysis_v3 import c4_alloc as c4


def online_run_checked(R, S, B, alpha, N, s, decay, fixed=True):
    T, L, _ = R.shape
    rows = [[tuple(int(p) for p in R[t, l] if p >= 0) for t in range(T)] for l in range(L)]
    K = max(len(r) for lr in rows for r in lr)
    budget = [B] * L
    pols = [kp.ScoreEMA(K, alpha=alpha) for _ in range(L)]
    res = [set() for _ in range(L)]
    ghost = [OrderedDict() for _ in range(L)]
    gh = [0.0] * L
    miss = 0
    overflow = -L * B
    lastsel = [set() for _ in range(L)]

    def evict(l, cands, n):
        for v in pols[l].evict(cands, n):
            res[l].discard(v)
            pols[l].dropped(v)
            ghost[l][v] = None
            while len(ghost[l]) > s:
                ghost[l].popitem(last=False)

    for t in range(T):
        for l in range(L):
            row, pol = rows[l][t], pols[l]
            pol.begin(t, row, S[t, l].tolist())
            sel = set(row)
            hits = sel & res[l]
            misses = sel - hits
            for p in misses:
                if p in ghost[l]:
                    gh[l] += 1
                    del ghost[l][p]
            n = len(res[l]) + len(misses) - budget[l]
            if n > 0:
                evict(l, res[l] - sel, n)
            res[l] |= sel
            pol.admit(hits, misses)
            miss += len(misses)
            lastsel[l] = sel
            overflow = max(overflow, sum(len(x) for x in res) - L * B)
        if (t + 1) % N == 0:
            recv = max(range(L), key=lambda l: (gh[l], -budget[l], -l))
            cand = [l for l in range(L) if l != recv and budget[l] - s >= K]
            if cand:
                donor = min(cand, key=lambda l: (gh[l], -budget[l], l))
                if gh[recv] > gh[donor]:
                    budget[donor] -= s
                    if fixed:          # release the donor's slots before the receiver can use them
                        n = len(res[donor]) - budget[donor]
                        if n > 0:
                            evict(donor, res[donor] - lastsel[donor], n)
                    budget[recv] += s
            gh = [g * decay for g in gh]
    return miss, budget, overflow


def job(args):
    path, B, alpha, cfg = args
    R, S, rid = kp.load(path)
    m, budget, ov = online_run_checked(R, S, B, alpha, fixed=True, **cfg)
    m0, _, ov0 = online_run_checked(R, S, B, alpha, fixed=False, **cfg)
    name = f"online:{alpha}:{cfg['N']}:{cfg['s']}:{cfg['decay']}"
    return [("online", rid, name, -1, B, 0, m, 0, " ".join(map(str, budget)))], dict(
        doc=rid, config=name, B=B, misses_fixed=m, misses_old=m0, max_overflow_fixed=ov, max_overflow_old=ov0)


def cmd_replay(a):
    paths = sorted(str(p) for p in a.traces.glob("*.npz"))
    jobs = [(p, B, 0.5, cfg) for p in paths for B in c4.BUDGETS for cfg in c4.ONLINE]
    a.out.mkdir(parents=True, exist_ok=True)
    checks = []
    with gzip.open(a.old, "rt") as fo, open(a.out / "rows.csv", "w", newline="") as f:
        w = csv.writer(f)
        rd = csv.reader(fo)
        w.writerow(next(rd))
        old_online = {}
        for r in rd:
            if r[0] == "online":
                old_online[r[1], r[2], int(r[4])] = int(r[6])
            else:
                w.writerow(r)
        with Pool(a.procs) as pool:
            for n, (rows, chk) in enumerate(pool.imap_unordered(job, jobs), 1):
                for r in rows:
                    w.writerow(list(r) + [""] * (9 - len(r)))
                chk["misses_in_committed_table"] = old_online.get((chk["doc"], chk["config"], chk["B"]))
                checks.append(chk)
                if n % 50 == 0:
                    print(f"{n}/{len(jobs)}", flush=True)
    keys = list(checks[0])
    with open(a.out / "online_checks.csv", "w", newline="") as f:
        dw = csv.DictWriter(f, fieldnames=keys)
        dw.writeheader()
        dw.writerows(sorted(checks, key=lambda c: (c["B"], c["config"], c["doc"])))
    same = sum(c["misses_old"] == c["misses_in_committed_table"] for c in checks)
    print(f"old replica equals the committed online rows: {same}/{len(checks)}; "
          f"runs with overflow (old): {sum(c['max_overflow_old'] > 0 for c in checks)}; "
          f"max overflow old {max(c['max_overflow_old'] for c in checks)}, fixed {max(c['max_overflow_fixed'] for c in checks)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["replay"])
    ap.add_argument("traces", type=Path)
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    cmd_replay(a)


if __name__ == "__main__":
    main()
