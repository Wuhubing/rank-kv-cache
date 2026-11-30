"""Hand-checked and edge-case tests for the independent short-check simulator."""
import numpy as np
import pytest

from analysis_short.refsim import POLICIES, rank_inputs, score_inputs, simulate, topk_from_scores


def test_hand_example_from_spec():
    # K=2, B=2, requests [0,1],[1,2],[0,2] -> misses 2,1,1; 3 compulsory, 1 repeat.
    R = np.array([[0, 1], [1, 2], [0, 2]])
    S = np.array([[3, 2, 1], [1, 3, 2], [3, 1, 2]], dtype=np.float32)
    for pol in POLICIES:
        out = simulate(R, S, 2, pol, trace=True)
        assert [len(s["misses"]) for s in out["steps"]] == [2, 1, 1]
        assert out["misses"] == 4 and out["compulsory"] == 3
        assert out["misses"] - out["compulsory"] == 1
        assert [s["victims"] for s in out["steps"]] == [[], [0], [1]]


def test_lru_tiebreak_miss_first_then_larger_id():
    # Step0 loads 0,1 (both miss). Step1 selects 1,2: 1 hit, 2 miss.
    # Step2 selects 3,4 with B=4: cache {0,1,2} + 2 misses -> evict 1.
    # Candidates: 0 (last 0, miss), 1 (last 1, hit), 2 (last 1, miss) -> evict 0.
    R = np.array([[0, 1], [1, 2], [3, 4]])
    out = simulate(R, None, 4, "lru", trace=True)
    assert out["steps"][2]["victims"] == [0]
    # Same last step: miss-at-that-time goes first, then larger id.
    R = np.array([[0, 1], [2, 3], [4, 5]])
    out = simulate(R, None, 4, "lru", trace=True)
    assert out["steps"][2]["victims"] == [1, 0]
    R = np.array([[0, 1], [1, 2], [3, 4], [5, 6]])
    out = simulate(R, None, 4, "lru", trace=True)
    # step3 candidates: 1 (last1 hit), 2 (last1 miss) -> 2 evicted before 1
    assert out["steps"][2]["victims"] == [0]
    assert out["steps"][3]["victims"] == [2, 1]


def test_score_ties_fall_back_to_lru_order():
    R = np.array([[0, 1], [2, 3], [4, 5]])
    S = np.ones((3, 6), dtype=np.float32)
    out = simulate(R, S, 4, "score", trace=True)
    assert out["steps"][2]["victims"] == [1, 0]
    S[2, 2] = -5  # page 2 now lowest current score -> goes first
    out = simulate(R, S, 4, "score", trace=True)
    assert out["steps"][2]["victims"][0] == 2


def test_score_input_zero_spread_is_finite():
    s = np.array([1.0, 1.0, 1.0, 0.5], dtype=np.float32)
    x = score_inputs(s, np.array([0, 1]))
    assert np.isfinite(x).all() and x[0] == 0 and x[3] < 0


def test_rank_input_values():
    x = rank_inputs(5, np.array([3, 1]))
    assert x[3] == 1.0 and x[1] == 0.5 and x[0] == 0


def test_unselected_resident_ema_still_decays():
    # B=3,K=1. Page 0 loaded at step0 (rank input 1). Page 1 at step1, page 2 at step2.
    # At step3 page 3 misses: EMAs after update: 0: 1->.5->.25->.125, 1: 1->.5->.25, 2: 1->.5
    R = np.array([[0], [1], [2], [3]])
    out = simulate(R, None, 3, "rank_ema", trace=True)
    assert out["steps"][3]["victims"] == [0]


def test_evicted_page_reinitialises_on_reload():
    R = np.array([[0], [1], [2], [0], [3]])
    out = simulate(R, None, 2, "rank_ema", trace=True)
    # step2 evicts 0 (oldest, lowest EMA); step3 reloads 0 fresh at 1.0, evicting 1;
    # step4: EMAs 2: .5*.5=.25 ... 0: 1.0 -> evict 2 not 0.
    assert out["steps"][2]["victims"] == [0]
    assert out["steps"][4]["victims"] == [2]


def test_budget_larger_than_k():
    rng = np.random.default_rng(0)
    T, P, K = 60, 40, 4
    S = rng.normal(size=(T, P)).astype(np.float32)
    R = np.stack([np.argsort(-S[t], kind="stable")[:K] for t in range(T)])
    for pol in POLICIES:
        for B in (K, 6, 10, P):
            out = simulate(R, S, B, pol)
            assert out["compulsory"] <= out["misses"] <= out["accesses"]
    assert simulate(R, S, P, "lru")["misses"] == len(np.unique(R))


@pytest.mark.parametrize("pol", ["lru", "rank_ema", "score", "score_ema"])
def test_decisions_do_not_depend_on_future(pol):
    rng = np.random.default_rng(1)
    T, P, K = 40, 30, 4
    S = rng.normal(size=(T, P)).astype(np.float32)
    R = np.stack([np.argsort(-S[t], kind="stable")[:K] for t in range(T)])
    base = simulate(R, S, 7, pol, trace=True)["steps"]
    S2 = S.copy(); S2[25:] = rng.normal(size=(T - 25, P))
    R2 = R.copy(); R2[25:] = np.stack([np.argsort(-S2[t], kind="stable")[:K] for t in range(25, T)])
    alt = simulate(R2, S2, 7, pol, trace=True)["steps"]
    assert base[:25] == alt[:25]


def test_belady_is_lower_bound():
    rng = np.random.default_rng(2)
    T, P, K = 80, 50, 6
    S = rng.normal(size=(T, P)).astype(np.float32) + np.linspace(2, 0, P)
    R = np.stack([np.argsort(-S[t], kind="stable")[:K] for t in range(T)])
    opt = simulate(R, S, 12, "belady")["misses"]
    for pol in POLICIES:
        assert simulate(R, S, 12, pol)["misses"] >= opt


def test_topk_stable_ties_prefer_smaller_id():
    s = np.array([1, 3, 3, 2, np.nan], dtype=np.float32)
    assert topk_from_scores(s, 4, 3).tolist() == [1, 2, 3]
