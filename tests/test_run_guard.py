"""Section 8.9.1: run validity helpers (strict wait, in-run monitor, unclean detection, paused-state snapshot), the
completeness check used by the queue, and D2's configuration set (8.9.4)."""
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from analysis_v4 import check_outputs as co
from analysis_v4 import run_guard as rg


def test_wait_clean_strict():
    assert rg.wait_clean_strict(5, poll=0.01, probe=lambda: []) == 0
    with pytest.raises(rg.UncleanCard):
        rg.wait_clean_strict(0, poll=0.01, probe=lambda: [123])
    seq = iter([[1], [1], []])
    assert rg.wait_clean_strict(5, poll=0.01, probe=lambda: next(seq)) >= 0


def test_guarded_detects_a_process_appearing_during_the_run():
    box = {"pids": []}
    state = lambda: {"other_pids": [], "cpu_contended": False}  # noqa: E731

    def work():
        time.sleep(0.3)
        box["pids"] = [4242]          # another process appears on the card during the run
        time.sleep(0.5)
        box["pids"] = []
        return "done"
    res, rec = rg.guarded(work, state, wait_max=1, poll=0.05, probe=lambda: list(box["pids"]))
    assert res == "done" and rec["clean"] is False and 4242 in rec["monitor_foreign_pids"]
    res, rec = rg.guarded(lambda: "ok", state, wait_max=1, poll=0.05, probe=lambda: [])
    assert rec["clean"] is True and rec["monitor_polls"] >= 1 and "cpu_s" in rec and "vol_ctx_switches" in rec


def test_guarded_refuses_to_start_on_a_busy_card():
    ran = []
    with pytest.raises(rg.UncleanCard):
        rg.guarded(lambda: ran.append(1), lambda: {"other_pids": [9]}, wait_max=0, probe=lambda: [9])
    assert ran == []


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /proc")
def test_paused_states(tmp_path):
    p = subprocess.Popen(["sleep", "60"])
    try:
        os.kill(p.pid, signal.SIGSTOP)
        time.sleep(0.2)
        f = tmp_path / "paused"
        f.write_text(f"{p.pid}\n")
        assert rg.paused_states(str(f)) == {p.pid: "T"}
        os.kill(p.pid, signal.SIGCONT)
    finally:
        p.kill()


def _ebench_dir(d, combos, runs, missing=(), failures=()):
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps(dict(combos=combos)))
    (d / "batch16.json").write_text(json.dumps(dict(runs=runs, missing=list(missing), check_failures=list(failures),
                                                    lru_misses_equal_simulator=True)))


def test_check_outputs_ebench(tmp_path):
    combos = [["lru", "v1"], ["lru", "v2"], ["pool", "torch"]]
    good = [dict(policy=p, impl=i, clean=True) for p, i in combos for _ in range(5)]
    _ebench_dir(tmp_path / "ok", combos, good)
    assert co.check_ebench(tmp_path / "ok", [16], 5) == []
    _ebench_dir(tmp_path / "short", combos, good[:-1])
    assert any("4 valid runs" in p for p in co.check_ebench(tmp_path / "short", [16], 5))
    _ebench_dir(tmp_path / "miss", combos, good, missing=[dict(round=0)])
    assert any("missing" in p for p in co.check_ebench(tmp_path / "miss", [16], 5))
    _ebench_dir(tmp_path / "fail", combos, good, failures=[dict(round=0)])
    assert any("correctness" in p for p in co.check_ebench(tmp_path / "fail", [16], 5))


def test_d2_configs_budget_candidates_and_diagnostics():
    from analysis_v4.d2_bench import PAGE, build_configs
    pol = {"lru": dict(slots=3456), "ema": dict(slots=3312), "alloc_ema": dict(slots=3240)}
    M = 32 * 3456 * PAGE
    c = build_configs(pol, M)
    assert c["lru@32"]["role"] == "main" and c["ema@33"]["role"] == "main" and c["alloc_ema@34"]["role"] == "main"
    assert c["ema@32"]["role"] == "candidate" and c["alloc_ema@33"]["role"] == "candidate"
    assert c["alloc_ema@32"]["in_budget"] is True
    assert c["lru@33"]["in_budget"] is False and "out of budget" in c["lru@33"]["role"]
    assert c["lru@34"]["in_budget"] is False
    assert all(v["in_budget"] for k, v in c.items() if not k.startswith("lru@3") or k == "lru@32")


def test_second_card_job_is_recorded(tmp_path, monkeypatch):
    """Section 8.11 #4: every guarded run records whether a second-card job of ours (GPU2 lock) was running."""
    from analysis_v4 import run_guard as rg
    lock = tmp_path / "GPU2_LOCK"
    monkeypatch.setenv("RKV_GPU2_LOCK", str(lock))
    st = lambda: {"other_pids": [], "cpu_contended": False}  # noqa: E731
    _, rec = rg.guarded(lambda: 1, st, wait_max=1, poll=0.05, probe=lambda: [])
    assert rec["second_card_job_present"] in (False, True)     # True only if a real wb-rkv-gpu2-* session exists
    assert rec["second_card_job_before"]["lock_owner"] is None
    lock.mkdir()
    (lock / "owner").write_text("rkv-pr10 1 2026-11-30T14:00:00Z\n")
    _, rec = rg.guarded(lambda: 1, st, wait_max=1, poll=0.05, probe=lambda: [])
    assert rec["second_card_job_present"] is True
    assert rec["second_card_job_before"]["lock_owner"].startswith("rkv-pr10 1")
