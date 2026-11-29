"""evidence-v4 C2: the full-GPU mode of gpu_bench_batch2 (no offload) selects the same pages and generates the same
tokens as the offloaded policies, moves no pages, and leaves the offloaded policies unchanged. CUDA only."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA unavailable", allow_module_level=True)

import gpu_bench_batch2 as gb2  # noqa: E402
import kvpolicy as kp  # noqa: E402
from test_gpu_bench_batch2 import model, prompts  # noqa: E402,F401


@pytest.mark.parametrize("N", [2048, 2055])
def test_fullgpu_matches_offload(model, N):  # noqa: F811
    P = prompts(3, N, seed=11)
    steps = 40          # crosses page completions
    lru = gb2.run(model, P, "lru", steps, [96, 80])
    ema = gb2.run(model, P, "ema", steps, 96, alpha=0.5)
    full = gb2.run(model, P, "fullgpu", steps, 96)
    assert np.array_equal(full["ranks"], lru["ranks"]) and np.array_equal(full["ranks"], ema["ranks"])
    assert full["gen"] == lru["gen"] == ema["gen"]
    assert int(full["misses"].sum()) == 0 and full["bytes"] == 0 and full["host_bytes"] == 0
    for r in range(3):          # the offloaded LRU still equals the simulator after the change
        for l in range(2):
            assert lru["misses"][r, l] == kp.simulate(lru["ranks"][:, r, l], None, [96, 80][l], "lru")["misses"]


def test_fullgpu_timing_mode_runs(model):  # noqa: F811
    P = prompts(2, 2050, seed=12)
    out = gb2.run(model, P, "fullgpu", 12, 96, timing=True, warmup=4)
    assert out["breakdown"].shape == (12, 7)
