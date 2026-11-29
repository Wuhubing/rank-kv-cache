"""Section 8.6: the online reallocator's capacity error and its fix. The replica with fixed=False equals the frozen
analysis_v3.c4_alloc.online_run; the reviewer's counterexample overflows there; the fixed version never holds more pages
than L * B after any service (counterexample and random small cases)."""
import numpy as np
import pytest

from analysis_v3 import c4_alloc as c4
from analysis_v4.c4_alloc_fixed import online_run_checked


def counterexample():
    S = np.random.default_rng(0).normal(size=(100, 3, 12))
    R = np.argsort(-S, axis=2)[:, :, :3]
    return R, S


def test_counterexample_overflows_in_the_frozen_rule_and_not_when_fixed():
    R, S = counterexample()
    m_frozen, b_frozen = c4.online_run(R, S, 5, 0.5, N=1, s=2, decay=0.0)
    m0, b0, ov0 = online_run_checked(R, S, 5, 0.5, 1, 2, 0.0, fixed=False)
    assert (m0, b0) == (m_frozen, b_frozen)
    assert ov0 > 0                       # e.g. 17 resident pages for 15 slots
    _, _, ov = online_run_checked(R, S, 5, 0.5, 1, 2, 0.0, fixed=True)
    assert ov <= 0


def test_reported_state_of_the_counterexample():
    """t = 3, layer 0: budgets [7, 3, 5], 15 slots, 17 resident (reviewer's numbers), reproduced by stepping the replica."""
    R, S = counterexample()
    _, _, ov = online_run_checked(R[:4], S[:4], 5, 0.5, 1, 2, 0.0, fixed=False)
    assert ov >= 2


@pytest.mark.parametrize("seed", range(12))
def test_fixed_never_exceeds_capacity_random(seed):
    rng = np.random.default_rng(seed)
    T, L, P, K = 60, int(rng.integers(2, 5)), int(rng.integers(8, 20)), int(rng.integers(2, 5))
    S = rng.normal(size=(T, L, P))
    R = np.argsort(-S, axis=2)[:, :, :K]
    B = K + int(rng.integers(1, 6))
    N, s = int(rng.integers(1, 6)), int(rng.integers(1, 3))
    m_frozen, b_frozen = c4.online_run(R, S, B, 0.5, N=N, s=s, decay=0.5)
    m0, b0, _ = online_run_checked(R, S, B, 0.5, N, s, 0.5, fixed=False)
    assert (m0, b0) == (m_frozen, b_frozen)
    m, b, ov = online_run_checked(R, S, B, 0.5, N, s, 0.5, fixed=True)
    assert ov <= 0 and sum(b) == L * B and min(b) >= K


def test_fixed_equals_frozen_without_moves():
    R, S = counterexample()
    assert online_run_checked(R, S, 5, 0.5, 10 ** 6, 2, 0.0, fixed=True)[0] == c4.online_run(R, S, 5, 0.5, N=10 ** 6, s=2, decay=0.0)[0]
