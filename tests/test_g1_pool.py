"""evidence-v4 G1: the cross-request global pool. With one request it equals analysis_v3.c4_alloc.pool_run (the frozen P4
pool) miss for miss; with several requests it equals a direct reference implementation written from the rule text in
analysis_v4/g1_pool.py (no shared helpers, global nsmallest over every candidate)."""
import math

import numpy as np
import pytest

from analysis_v3 import c4_alloc as c4
from analysis_v4 import g1_pool as g1
from test_pool_spec import trace

CASES = [("lru", {}), ("ema", dict(signal="allrank", beta=0.0)), ("ema", dict(signal="allrank", beta=0.5)),
         ("ema", dict(signal="allrank", beta=2.0)), ("ema", dict(signal="z", beta=0.5, alpha=0.3))]


@pytest.mark.parametrize("ti", [(0, False), (1, True), (2, False)])
@pytest.mark.parametrize("kind,kw", CASES)
@pytest.mark.parametrize("B", [8, 10, 14])
def test_single_request_equals_pool_run(ti, kind, kw, B):
    R, S = trace(ti[0], ties=ti[1])
    L = R.shape[1]
    ref, acc = c4.pool_run(R, S, B * L, kind, **kw)
    per, per_req, acc2 = g1.cross_pool_run([R], [S], B * L, kind, **kw)
    assert int(per.sum()) == ref == int(per_req[0]) and acc2 == acc


def reference(Rs, Ss, total, kind, alpha=0.5, signal="allrank", beta=0.0):
    NR = len(Rs)
    T, L, _ = Rs[0].shape
    resident = {}                      # (i, l, p) -> [v, last]
    m = {(i, l): 0.0 for i in range(NR) for l in range(L)}
    misses = [0] * NR
    for t in range(T):
        for l in range(L):
            u = t * L + l
            sels = [[int(p) for p in Rs[i][t, l] if p >= 0] for i in range(NR)]

            def sig(i, p):
                srow = Ss[i][t, l]
                if signal == "z":
                    s1, sK = srow[sels[i][0]], srow[sels[i][-1]]
                    return (srow[p] - sK) / (s1 - sK + 1e-6)
                s = float(srow[p])
                fin = srow[np.isfinite(srow)].astype(np.float64)
                if not math.isfinite(s):
                    return 0.0
                if len(fin) == 1:
                    return 1.0
                return (int((fin < s).sum()) + (int((fin == s).sum()) - 1) / 2) / (len(fin) - 1)

            if kind == "ema":
                for (i, ll, p), e in resident.items():
                    if ll == l:
                        e[0] = alpha * e[0] + (1 - alpha) * sig(i, p)
            new = [[p for p in sels[i] if (i, l, p) not in resident] for i in range(NR)]
            n = len(resident) + sum(map(len, new)) - total
            if n > 0:
                protected = {(i, l, p) for i in range(NR) for p in sels[i]}
                cands = [q for q in resident if q not in protected]
                if kind == "lru":
                    key = lambda q: (resident[q][1], q[0], q[1], q[2])  # noqa: E731
                else:
                    key = lambda q: (resident[q][0] + beta * m[q[0], q[1]], resident[q][1], q[0], q[1], q[2])  # noqa: E731
                for q in sorted(cands, key=key)[:n]:
                    del resident[q]
            for i in range(NR):
                for p in new[i]:
                    resident[i, l, p] = [sig(i, p) if kind == "ema" else 0.0, u]
                for p in sels[i]:
                    resident[i, l, p][1] = u
                m[i, l] = 0.99 * m[i, l] + 0.01 * len(new[i]) / len(sels[i])
                misses[i] += len(new[i])
    return misses


@pytest.mark.parametrize("kind,kw", CASES)
@pytest.mark.parametrize("B", [9, 12])
def test_multi_request_equals_reference(kind, kw, B):
    tr = [trace(s, T=40, ties=(s == 4)) for s in (3, 4, 5)]
    Rs, Ss = [r for r, _ in tr], [s for _, s in tr]
    L = Rs[0].shape[1]
    total = 3 * L * B
    ref = reference(Rs, Ss, total, kind, **kw)
    _, per_req, _ = g1.cross_pool_run(Rs, Ss, total, kind, **kw)
    assert per_req.tolist() == ref


def test_pool_shares_slots_across_requests():
    """A request that needs few pages leaves slots to the others: the cross pool never misses more in total than
    giving every request its own pool of the same size, on these traces (not a theorem; a sanity check)."""
    tr = [trace(s, T=40) for s in (6, 7)]
    Rs, Ss = [r for r, _ in tr], [s for _, s in tr]
    L = Rs[0].shape[1]
    sep = sum(c4.pool_run(r, s, 10 * L, "ema", signal="allrank", beta=0.5)[0] for r, s in tr)
    _, pr, _ = g1.cross_pool_run(Rs, Ss, 2 * 10 * L, "ema", signal="allrank", beta=0.5)
    assert pr.sum() <= sep * 1.05


def test_interp_slots():
    assert g1.interp_slots([(64, 100), (68, 80), (72, 60)], 70) == pytest.approx(70.0)
    assert g1.interp_slots([(64, 10), (68, 8)], 50) == 64.0
