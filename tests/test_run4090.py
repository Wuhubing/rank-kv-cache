"""run-4090 helper and runner (CPU only): memory plan, machine.json, self-check, D2 budget plan, completeness checks,
pool B_pi, and runs/run_4090.sh --dry-run (prints commands, writes nothing)."""
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from analysis_v4 import run4090 as h
from analysis_v4.d2_slots_pool import pool_bpi

ROOT = Path(__file__).resolve().parents[1]
GiB = h.GiB


def test_memory_model_matches_code():
    # pmax as in gpu_bench_batch2.run; one layer tensor = R * pmax * 8 * 16 * 128 * 2 bytes
    assert h.pmax(16384, 264) == 1041
    assert h.tensor_bytes(16, 16384, 264) == 16 * 1041 * 32768
    assert h.pow2ceil(16 * 1041 * 32768) == GiB
    assert h.pinned_bytes(16, 16384) == 56 * GiB                 # 28 layers x K,V x 1 GiB blocks
    assert h.pinned_bytes(32, 16384) == 112 * GiB
    assert abs(h.naive_kv_bytes(16, 16384) / 1e9 - 30.06) < 0.01  # the simple estimate (~1.9 GB per sequence)
    assert h.pinned_bytes(8, 7680) == 7 * GiB                    # 128 MiB blocks
    assert h.pinned_bytes(8, 12288) == 14 * GiB
    # one process with two batches whose blocks round differently keeps both sizes
    assert h.pinned_bytes([7, 8], 8192) == h.pinned_bytes(7, 8192) + h.pinned_bytes(8, 8192)
    assert h.pinned_bytes(8, 12288, rounding="none") == 2 * 28 * h.tensor_bytes(8, 12288, 264)


@pytest.mark.parametrize("total,gpu,tokens,b5", [
    (24, 23.6, 7680, [8]),          # the teammate's machine (24 GB RAM, RTX 4090)
    (128, 23.6, 16384, [16]),
    (503, 47.5, 16384, [16, 32]),   # wulab2-like
])
def test_choose(total, gpu, tokens, b5):
    p = h.choose(h.pin_budget(total * GiB, (total - 2) * GiB), gpu * GiB)
    assert p["tokens"] == tokens and p["b5_batches"] == b5 and p["d4_batch"] == max(b5)
    assert not p["fallback"]
    assert all(v <= p["pin_budget_bytes"] for v in p["pinned_bytes"].values())


def test_choose_fallback_and_none():
    p = h.choose(int(3.6 * GiB), 23.6 * GiB)
    assert p["fallback"] and p["batch"] < 8
    assert h.choose(0, None) is None


def test_plan_cli_shell(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MEM_TOTAL_GB", "24")
    monkeypatch.setenv("MEM_AVAIL_GB", "22")
    monkeypatch.setenv("GPU_MEM_GB", "23.6")
    monkeypatch.setenv("PIN_ROUNDING", "pow2")
    f = tmp_path / "plan.json"
    assert h.main(["plan", "--shell", "--plan-file", str(f)]) == 0
    out = capsys.readouterr().out
    assert "TOKENS=7680" in out and "BATCH=8" in out and "B5_BATCHES='8'" in out
    p = json.loads(f.read_text())
    monkeypatch.setenv("MEM_TOTAL_GB", "128")                   # --reuse keeps the shared plan
    h.main(["plan", "--shell", "--plan-file", str(f), "--reuse"])
    assert "TOKENS=7680" in capsys.readouterr().out
    h.main(["plan", "--shell", "--plan-file", str(f), "--shrink", "0.5"])   # downgrade path
    assert json.loads(f.read_text())["shrink"] == 0.5 and json.loads(f.read_text())["batch"] <= p["batch"]


def fake_gpu(apps=()):
    return {"name": "NVIDIA GeForce RTX 4090", "uuid": "GPU-test", "driver_version": "550.0", "memory.total": "24564",
            "memory.used": "300", "pcie.link.gen.current": "1", "pcie.link.gen.max": "4", "pcie.link.width.current": "16",
            "pcie.link.width.max": "16", "display_active": "Disabled", "temperature.gpu": "35", "power.limit": "450",
            "cuda_driver_version": "12.4", "compute_apps": list(apps)}


def test_machine_json(monkeypatch, tmp_path):
    monkeypatch.setattr(h, "gpu_info", lambda idx=None: fake_gpu())
    monkeypatch.setenv("MEM_TOTAL_GB", "24")
    d = h.write_machine(tmp_path / "b5", "start", "b5", plan={"tokens": 7680})
    d = h.write_machine(tmp_path / "b5", "end", "b5", plan={"tokens": 7680})
    m = json.loads((tmp_path / "b5" / "machine.json").read_text())
    assert set(m) >= {"start", "end"}
    for k in ("gpu", "cpu_model", "cpu_count", "mem_total_bytes", "host_os", "loadavg", "time_utc", "packages", "plan"):
        assert k in m["start"]
    assert m["start"]["gpu"]["pcie.link.width.max"] == "16" and m["start"]["mem_total_bytes"] == 24 * GiB
    h.write_machine(tmp_path / "b5", "start", "b5")             # re-run keeps the earlier record
    m = json.loads((tmp_path / "b5" / "machine.json").read_text())
    assert len(m["earlier_starts"]) == 1 and "end" not in m


def test_selfcheck(monkeypatch):
    monkeypatch.setenv("MEM_TOTAL_GB", "24")
    monkeypatch.setenv("MEM_AVAIL_GB", "20")
    monkeypatch.setattr(h, "gpu_info", lambda idx=None: fake_gpu())
    ok, lines = h.selfcheck(need_bytes=7 * GiB, min_disk_gb=0)
    assert ok, lines
    ok, lines = h.selfcheck(need_bytes=19 * GiB, min_disk_gb=0)     # other programs hold the memory
    assert not ok and any("close other programs" in x for x in lines)
    monkeypatch.setattr(h, "gpu_info", lambda idx=None: fake_gpu(["1234, python, 900 MiB"]))
    ok, lines = h.selfcheck(need_bytes=GiB, min_disk_gb=0)
    assert not ok and any("other compute processes" in x for x in lines)
    monkeypatch.setattr(h, "gpu_info", lambda idx=None: None)
    assert not h.selfcheck(min_disk_gb=0)[0]


def slots(L=28, TB=128, ema=121, al=114, pool=115):
    s = dict(layers=L, target_lru_B=TB, B_pi={"ema": {"slots_per_seq": L * ema}, "alloc+ema": {"slots_per_seq": L * al}})
    if pool:
        s["B_pi"]["pool"] = {"slots_per_seq": L * pool}
    return s


def test_d2_plan_scales_with_memory():
    small = h.d2_plan(slots(), 128, 7680, int(12.2 * GiB))        # 24 GB machine: no budget gains a sequence
    assert small["ms"] == [] and small["cap"] == 8 and small["curve"][-1] == 8
    assert h.pinned_bytes(small["curve"], 7680, steps=(264, 24)) <= 12.2 * GiB
    short = h.d2_plan(slots(), 128, 4096, int(12.2 * GiB))        # shorter context: +1 sequence for allocation / pool
    assert short["ms"] and all(x["batches"]["alloc_ema"] > x["batches"]["lru"] for x in short["ms"])
    big = h.d2_plan(slots(TB=96, ema=92, al=90, pool=None), 96, 16384, 347 * GiB)
    assert big["ms"] and all(x["need_gib"] <= 347 for x in big["ms"])


def test_c2_batches():
    assert h.c2_batches(7680, int(12.2 * GiB), gpu_mem=23.6 * GiB) == [1, 4, 8]
    assert 8 not in h.c2_batches(16384, 85 * GiB, gpu_mem=23.6 * GiB)    # 8 x 16K full KV does not fit in 24 GB


def test_check_dir_d4_d2(tmp_path):
    d = tmp_path / "d4"
    d.mkdir()
    runs = [dict(level=l, policy=p, clean=True) for l in ("control", "25", "50", "75")
            for p in ("lru", "ema", "alloc_ema", "belady") for _ in range(5)]
    (d / "runs.json").write_text(json.dumps(dict(runs=runs, missing=[], lru_misses_equal_simulator=True)))
    assert h.check_dir("d4", d) == []
    (d / "runs.json").write_text(json.dumps(dict(runs=runs[1:], missing=[])))
    assert h.check_dir("d4", d)
    e = tmp_path / "d2"
    e.mkdir()
    (e / "meta.json").write_text(json.dumps(dict(configs={"lru@8": {}, "ema@8": {}})))
    (e / "runs.json").write_text(json.dumps(dict(runs=[dict(config=c) for c in ("lru@8", "ema@8") for _ in range(5)],
                                                 checks={"lru@8": dict(gpu_equals_simulator=True)}, missing=[])))
    assert h.check_dir("d2", e) == []
    assert h.check_dir("c1b", tmp_path) != []


def fake_precompute(L=2, lru=100, pool=None):
    import numpy as np
    pool = pool or {b: 200 - b for b in h_grid()}
    c = {("lru", 128): np.array([lru // 2, lru]), ("lru", 96): np.array([0, lru + 50])}
    for b, m in pool.items():
        c["pool1_128" if b <= 96 else "pool1", b] = np.array([0, m])
        if b <= 96:
            c["pool1", b] = np.array([0, m + 10])
    return dict(paths=["x"], docs=[(dict(rid="x", T=2, L=L), c)])


def h_grid():
    from analysis_v4.d2_slots_pool import GRID_U
    return GRID_U


def test_pool_bpi_rule():
    pytest.importorskip("numpy")
    r = pool_bpi(fake_precompute(), 128)           # misses 200 - b <= 100 first at b = 100
    assert r["best"]["nominal_B"] == 100 and r["best"]["slots_per_seq"] == 200
    r = pool_bpi(fake_precompute(), 96)            # target 150, pool1 at b<=96: 210 - b <= 150 at b = 60 -> first grid 64
    assert r["best"]["nominal_B"] == 64


@pytest.mark.skipif(not (ROOT / "results_v4/g1_cross_request_pool/8b/precompute.pkl").exists() and
                    not os.environ.get("RKV_G1_8B_PKL"), reason="8B G1 precompute file not here (wulab2 only)")
def test_pool_bpi_reproduces_8b():
    f = os.environ.get("RKV_G1_8B_PKL") or ROOT / "results_v4/g1_cross_request_pool/8b/precompute.pkl"
    r = pool_bpi(pickle.load(open(f, "rb")), 128)
    committed = json.loads((ROOT / "results_v4/d2_memory_batch/slots/slots_B128.json").read_text())
    assert r["target"] == committed["lru_misses"]
    assert r["best"]["slots_per_seq"] == committed["B_pi"]["pool"]["slots_per_seq"] == 4176
    assert r["best"]["misses"] == committed["B_pi"]["pool"]["misses"]


def test_d2_bench_has_p4_model():
    out = subprocess.run([sys.executable, "-m", "analysis_v4.d2_bench", "--help"], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0 and "--p4-model" in out.stdout


def test_run_4090_dry_run(tmp_path):
    env = dict(os.environ, PY=sys.executable, MEM_TOTAL_GB="24", MEM_AVAIL_GB="22", GPU_MEM_GB="23.6", PIN_ROUNDING="pow2",
               TMPDIR=str(tmp_path))
    before = (ROOT / "results_4090").exists() and sorted(p.name for p in (ROOT / "results_4090").rglob("*"))
    logs_before = (ROOT / "logs_4090").exists()
    out = subprocess.run(["bash", "runs/run_4090.sh", "--dry-run", "all"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    s = out.stdout
    assert "analysis_v4.c1b_pcie --out results_4090/c1b" in s
    assert "--tokens 7680 --batches 8 --timing --steps 72 --policies lru score ema alloc_ema belady pool" in s
    assert "--policy-impls v1 v2" in s and "--p4-model 06b" in s and "--split splits/longctx_v1.json" in s
    assert "--policies lru ema alloc_ema pool allmiss nofetch" in s
    assert "analysis_v4.d4_bench --peak-gbps" in s and "--batch 8 --tokens 7680" in s
    assert "analysis_v4.d2_bench" in s and "--policies lru ema fullgpu" in s
    assert "tests/test_pool_gpu.py" in s
    after = (ROOT / "results_4090").exists() and sorted(p.name for p in (ROOT / "results_4090").rglob("*"))
    assert before == after and (ROOT / "logs_4090").exists() == logs_before     # dry-run writes nothing
    bad = subprocess.run(["bash", "runs/run_4090.sh", "--dry-run", "nonsense"], cwd=ROOT, env=env, capture_output=True,
                         text=True)
    assert bad.returncode == 0 and "Environment" in bad.stdout
