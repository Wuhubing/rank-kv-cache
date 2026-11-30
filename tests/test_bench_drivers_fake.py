"""Section 8.9: the main loops of analysis_v3.e_bench and analysis_v4.d2_bench run end to end on CPU with a fake
gpu_bench_batch2.run (synthetic selections and scores; misses computed by the simulators, so the correctness checks hold),
a fake card probe and fake prompts: v1/v2 pairing within each round, the pool's frozen P4 parameters, run records, unclean
attempts going to discarded_runs, missing cells and exit codes."""
import json
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import kvpolicy as kp  # noqa: E402
from analysis_v3 import c4_alloc as c4  # noqa: E402

L, K, P0 = 2, 4, 24
CALLS = []


def synth(R, steps, seed=0):
    rng = np.random.default_rng(seed)
    T = steps
    S = np.full((T, R, L, P0 + T), np.nan, np.float32)
    ranks = np.zeros((T, R, L, K), np.int64)
    base = rng.normal(size=(R, L, P0 + T))
    for t in range(T):
        n = P0 + t // 4
        cur = base[:, :, :n] + rng.normal(0, 0.3, size=(R, L, n))
        S[t, :, :, :n] = cur
        ranks[t] = np.argsort(-cur, axis=2)[:, :, :K]
    return ranks, S


def fake_run(model, prompts, policy, steps, budgets, alpha=0.0, K_=K, nxt=None, warmup=8, timing=False,
             delay_ns_per_byte=0.0, record_scores=False, overlap=False, policy_impl="v2", pool_beta=0.5, **kw):
    CALLS.append(dict(policy=policy, impl=policy_impl, alpha=alpha, pool_beta=pool_beta, R=len(prompts), steps=steps))
    R = len(prompts)
    if isinstance(budgets, int):
        budgets = [budgets] * L
    ranks, S = synth(R, steps)
    misses = np.zeros((R, L), np.int64)
    for r in range(R):
        if policy == "pool":
            Sr = S[:, r]
            per, _ = c4.pool_run(ranks[:, r], Sr, sum(budgets), "ema", alpha=alpha, signal="allrank", beta=pool_beta)
            misses[r, 0] = per
            continue
        for l in range(L):
            name = {"lru": "lru", "belady": "belady", "ema": "ema", "fullgpu": "lru", "allmiss": "lru",
                    "nofetch": "lru"}[policy]
            kwp = dict(alpha=alpha) if name == "ema" else {}
            misses[r, l] = kp.simulate(ranks[:, r, l], S[:, r, l] if name == "ema" else None, budgets[l], name, **kwp)["misses"]
    sm = np.zeros(steps, np.int64)
    sm[0] = misses.sum()
    scores = [[S[t, :, l][:, ~np.isnan(S[t, 0, l])] for l in range(L)] for t in range(steps)] if record_scores else None
    return dict(lat=np.full(steps, 0.01), ranks=ranks, gen=[[1, 2, 3]] * R, misses=misses, bytes=int(misses.sum()) * 1024,
                page_bytes=1024, step_misses=sm, page_step=np.zeros(steps, bool),
                breakdown=np.zeros((steps, 7)) if timing else None, peak_prefill_forward=1, peak_migration=1,
                mem_start=1, peak_decode_warmup=1, peak_decode_steady=1, host_bytes=1, scores=scores)


def install_fakes(monkeypatch, foreign=lambda: []):
    gb2 = types.ModuleType("gpu_bench_batch2")
    gb2.run = fake_run
    gb2.PS = 16
    gbb = types.ModuleType("gpu_bench_batch")
    gbb.next_use_batch = lambda ranks: np.zeros(1)
    monkeypatch.setitem(sys.modules, "gpu_bench_batch2", gb2)
    monkeypatch.setitem(sys.modules, "gpu_bench_batch", gbb)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    from analysis_v4 import run_guard as rg
    monkeypatch.setattr(rg, "card_pids", foreign)
    monkeypatch.setattr(rg, "own_pids", lambda: [])      # never touch real processes from a test
    monkeypatch.setattr(rg, "pane_roots", lambda: [])
    orig_init = rg.Pauser.__init__
    monkeypatch.setattr(rg.Pauser, "__init__", lambda self, scan=None, recheck=60.0, path=None, log=None, roots=None:
                        orig_init(self, scan=lambda: [], recheck=recheck, path=path, log=lambda m: None, roots=lambda: []))
    state = lambda: dict(other_pids=foreign(), loadavg1=24.0, cpu_contended=True, top_other_cpu=[])  # noqa: E731
    return state


class FakeModel:
    class config:
        num_hidden_layers = L


def test_ebench_pairs_v1_v2_and_uses_frozen_p4(monkeypatch, tmp_path):
    from analysis_v3 import e_bench as eb
    state = install_fakes(monkeypatch)
    monkeypatch.setattr(eb, "gpu_state", state)
    monkeypatch.setattr(eb, "load_prompts", lambda split, sub, n: (None, None, FakeModel, [(f"r{i}", [1] * 40) for i in range(4)]))
    monkeypatch.setattr(eb, "frozen", lambda f: ({96: 0.6}, {96: [96] * L}))
    CALLS.clear()
    out = tmp_path / "o"
    monkeypatch.setattr(sys, "argv", ["e_bench", "--out", str(out), "--split", "splits/longctx_8b_v1.json", "--batches", "2",
                                      "--rounds", "2", "--steps", "12", "--warmup", "2", "--tokens", "8", "--top-k", str(K),
                                      "--policies", "lru", "ema", "pool", "--policy-impls", "v1", "v2", "--wait-clean"])
    eb.main()
    b = json.loads((out / "batch2.json").read_text())
    meta = json.loads((out / "meta.json").read_text())
    assert meta["p4"]["model"] == "8b" and meta["p4"]["beta"] == 2.0 and meta["p4"]["alpha"] == 0.5
    combos = {(r["policy"], r["impl"]) for r in b["runs"]}
    assert combos == {("lru", "v1"), ("lru", "v2"), ("ema", "v1"), ("ema", "v2"), ("pool", "torch")}
    for rnd in range(2):     # every combination inside every round
        assert {(r["policy"], r["impl"]) for r in b["runs"] if r["round"] == rnd} == combos
    pool_calls = [c for c in CALLS if c["policy"] == "pool"]
    assert pool_calls and all(c["alpha"] == 0.5 and c["pool_beta"] == 2.0 for c in pool_calls)
    assert all(r["clean"] and r["cpu_contended"] and r["simulator_equal"] in (True, None) for r in b["runs"])
    assert b["missing"] == [] and b["check_failures"] == [] and meta["exit_code"] == 0


def test_ebench_unclean_card_gives_missing_cells_and_nonzero_exit(monkeypatch, tmp_path):
    from analysis_v3 import e_bench as eb
    state = install_fakes(monkeypatch, foreign=lambda: [999])
    monkeypatch.setattr(eb, "gpu_state", state)
    monkeypatch.setattr(eb, "load_prompts", lambda split, sub, n: (None, None, FakeModel, [(f"r{i}", [1] * 40) for i in range(4)]))
    monkeypatch.setattr(eb, "frozen", lambda f: ({96: 0.6}, {96: [96] * L}))
    out = tmp_path / "o"
    monkeypatch.setattr(sys, "argv", ["e_bench", "--out", str(out), "--batches", "2", "--rounds", "1", "--steps", "10",
                                      "--warmup", "2", "--tokens", "8", "--top-k", str(K), "--policies", "lru"])
    with pytest.raises(SystemExit) as e:
        eb.main()
    assert e.value.code == 3
    assert not any(json.loads((out / "batch2.json").read_text()).get("runs", []))


def test_d2_bench_checks_and_records(monkeypatch, tmp_path):
    from analysis_v4 import d2_bench as d2
    state = install_fakes(monkeypatch)
    monkeypatch.setattr(d2, "gpu_state", state)
    monkeypatch.setattr(d2, "load_prompts", lambda split, sub, n: (None, None, FakeModel, [(f"r{i}", [1] * 40) for i in range(3)]))
    monkeypatch.setattr(d2, "frozen", lambda f: ({96: 0.6}, {}))
    slots = tmp_path / "slots.json"
    slots.write_text(json.dumps(dict(target_lru_B=96, layers=L, alpha=0.6,
                                     B_pi={"ema": dict(nominal_B=60, slots_per_seq=120), "alloc+ema": dict(alloc=[64, 64]),
                                           "pool": dict(nominal_B=64, slots_per_seq=128)})))
    out = tmp_path / "d2"
    monkeypatch.setattr(sys, "argv", ["d2_bench", "--slots", str(slots), "--target-b", "96", "--lru-batch", "2",
                                      "--out", str(out), "--rounds", "2", "--steps", "12", "--warmup", "2", "--tokens", "8",
                                      "--wait-clean"])
    d2.main()
    runs = json.loads((out / "runs.json").read_text())
    meta = json.loads((out / "meta.json").read_text())
    assert meta["exit_code"] == 0
    assert all(c["gpu_equals_simulator"] for c in runs["checks"].values())
    roles = {r["role"] for r in runs["runs"]}
    assert "main" in roles and any("out of budget" in x for x in roles)
    assert runs["equal_miss"] and all("miss_rate_timed" in v for v in runs["equal_miss"].values())
    assert {r["config"] for r in runs["runs"] if r["round"] == 0} == set(meta["configs"])


def test_d2_prep_on_second_card_then_reused(monkeypatch, tmp_path):
    """Section 8.11: --prep-only saves the untimed preparation runs and checks; --prep-from reuses them (same arguments),
    skipping the preparation runs; different arguments -> not reused."""
    from analysis_v4 import d2_bench as d2
    state = install_fakes(monkeypatch)
    monkeypatch.setattr(d2, "gpu_state", state)
    monkeypatch.setattr(d2, "load_prompts", lambda split, sub, n: (None, None, FakeModel, [(f"r{i}", [1] * 40) for i in range(3)]))
    monkeypatch.setattr(d2, "frozen", lambda f: ({96: 0.6}, {}))
    slots = tmp_path / "slots.json"
    slots.write_text(json.dumps(dict(target_lru_B=96, layers=L, alpha=0.6,
                                     B_pi={"ema": dict(nominal_B=60, slots_per_seq=120), "alloc+ema": dict(alloc=[64, 64])})))
    base = ["d2_bench", "--slots", str(slots), "--target-b", "96", "--lru-batch", "2", "--steps", "12", "--warmup", "2",
            "--tokens", "8", "--wait-clean"]
    prep = tmp_path / "prep"
    monkeypatch.setattr(sys, "argv", base + ["--out", str(prep), "--prep-only"])
    CALLS.clear()
    d2.main()
    n_prep = len(CALLS)
    saved = json.loads((prep / "prep.json").read_text())
    assert n_prep == len(saved["prep_misses"]) and not (prep / "runs.json").exists()
    out = tmp_path / "timed"
    monkeypatch.setattr(sys, "argv", base + ["--out", str(out), "--rounds", "1", "--prep-from", str(prep)])
    CALLS.clear()
    d2.main()
    runs = json.loads((out / "runs.json").read_text())
    full_steps = [c for c in CALLS if c["steps"] == 12]
    assert len(full_steps) == len(saved["prep_misses"])          # only the timed runs, no preparation runs
    assert all(v.startswith("second card") for v in runs["prep_source"].values())
    assert all(r["tokens_equal_prep"] and r["ranks_equal_prep"] for r in runs["runs"])
    assert runs["equal_miss"] and runs["checks"] == saved["checks"]
    out2 = tmp_path / "timed2"                                       # different --steps: saved preparation not used
    monkeypatch.setattr(sys, "argv", [x if x != "12" else "14" for x in base] + ["--out", str(out2), "--rounds", "1",
                                                                                  "--prep-from", str(prep)])
    d2.main()
    assert all(v == "this card" for v in json.loads((out2 / "runs.json").read_text())["prep_source"].values())
