"""evidence-v4 D2: BatchBench2.pool_step (torch only) driven on CPU tensors with synthetic traces equals
analysis_v3.c4_alloc.pool_run miss for miss (the GPU test tests/test_pool_gpu.py checks the full path on a model)."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

import gpu_bench_batch2 as gb2  # noqa: E402
from analysis_v3 import c4_alloc as c4  # noqa: E402
from test_pool_spec import trace  # noqa: E402


def drive(traces, total, alpha, beta):
    Rn = len(traces)
    T, L, K = traces[0][0].shape
    pmax = max(s.shape[2] for _, s in traces) + 1
    b = SimpleNamespace(step=0, pool_beta=beta, src=torch.zeros((Rn, K), dtype=torch.int32),
                        dst=torch.zeros((Rn, K), dtype=torch.int32))
    b.pool = dict(L=L, total=total, layer=torch.full((Rn, total), -1, dtype=torch.long),
                  page=torch.full((Rn, total), -1, dtype=torch.long), v=torch.zeros((Rn, total), dtype=torch.float64),
                  last=torch.full((Rn, total), -1, dtype=torch.long),
                  table=torch.full((Rn, L, pmax + 1), -1, dtype=torch.long), m=torch.zeros((Rn, L), dtype=torch.float64))
    tiers = [SimpleNamespace(alpha=alpha, mgpu=torch.zeros(Rn, dtype=torch.long)) for _ in range(L)]
    for t in range(T):
        b.step = t
        for l in range(L):
            n = min(int(np.isfinite(s[t, l]).sum()) for _, s in traces)
            sc = torch.tensor(np.stack([s[t, l, :n] for _, s in traces]), dtype=torch.float32)
            ranked = torch.tensor(np.stack([r[t, l] for r, _ in traces]), dtype=torch.long)
            gb2.BatchBench2.pool_step(b, tiers[l], l, sc, ranked)
    return sum(T_.mgpu for T_ in tiers)


@pytest.mark.parametrize("seed", [0, 2, 5])
@pytest.mark.parametrize("B,beta", [(10, 0.5), (12, 2.0), (9, 0.0)])
def test_pool_step_equals_pool_run(seed, B, beta):
    R, S = trace(seed, ties=(seed == 5))
    S = S.astype(np.float32)
    L = R.shape[1]
    ok = all((R[t, l] >= 0).all() and np.isfinite(S[t, l]).sum() >= R.shape[2] for t in range(R.shape[0]) for l in range(L))
    if not ok:
        pytest.skip("trace has short rows")
    got = drive([(R, S)], B * L, 0.5, beta)
    ref, _ = c4.pool_run(R, S, B * L, "ema", alpha=0.5, signal="allrank", beta=beta)
    assert int(got[0]) == ref
