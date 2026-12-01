"""evidence-v4 analysis helpers: config resolution, pooling, LODO, metrics, analytic system counts, shingles."""
import csv
import gzip

import numpy as np
import pytest

import kvpolicy as kp
from analysis_v4 import b_systems, common, replay
from test_kvpolicy_v2 import TRACES


def test_resolve_uses_existing_registries():
    from analysis_v2 import fix_v3, s4_dev
    import checks
    import efficient_dev
    assert replay.resolve("fifo") == s4_dev.CONFIGS["fifo"]
    assert replay.resolve("random:3") == s4_dev.CONFIGS["random:3"]
    assert replay.resolve("infllm_eq1:0.3") == s4_dev.CONFIGS["infllm_eq1:0.3"]
    assert replay.resolve("s3fifo_alg1") == fix_v3.CONFIGS["s3fifo_alg1"][:2]
    assert replay.resolve("holt_std:0.4:0.2:0.5") == fix_v3.CONFIGS["holt_std:0.4:0.2:0.5"][:2]
    assert replay.resolve("rank:4:2") == ("rank", efficient_dev.CONFIGS["rank:4:2"][1])
    assert replay.resolve("ema_sel:0.5") == checks.EXTRA["ema_sel:0.5"]
    with pytest.raises(KeyError):
        replay.resolve("no_such_policy")


def test_a8b_set_has_the_grids_of_the_06b_tables():
    s = replay.SETS["a_8b"]
    assert len([c for c in s if c.startswith("rank:")]) == 9
    assert len([c for c in s if c.startswith("infllm_eq1:")]) == 7
    assert len([c for c in s if c.startswith("infllm_lrus:")]) == 7
    assert len([c for c in s if c.startswith("random:")]) == 5
    assert len([c for c in s if c.startswith("holt:")]) == 80 and len([c for c in s if c.startswith("holt_std:")]) == 80
    for c in ("fifo", "lfu", "lru2", "sieve", "s3fifo_alg1", "arc", "arkvale:2:2", "lru", "belady"):
        assert c in s
    assert len(s) == len(set(s))


def test_every_a8b_config_simulates():
    R, S = TRACES[0]
    for c in replay.SETS["a_8b"][::7]:
        pol, kw = replay.resolve(c)
        out = kp.simulate(R, S, 8, pol, **dict(kw))
        assert out["accesses"] > 0 and 0 <= out["misses"] <= out["accesses"]


def _table(path, rows):
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc", "layer", "config", "B", "accesses", "misses", "compulsory"])
        w.writerows(rows)


def test_misses_pools_layers_and_checks_lru(tmp_path):
    p = tmp_path / "a.csv.gz"
    _table(p, [("d1", 0, "lru", 96, 100, 10, 2), ("d1", 1, "lru", 96, 100, 12, 3), ("d1", 0, "x:1", 96, 100, 8, 2),
               ("d1", 1, "x:1", 96, 100, 9, 3), ("d1", 0, "lru_fine", 104, 100, 7, 2)])
    m = common.Misses().add_table(p)
    assert list(m.M["lru", 96]["d1"]) == [200, 22, 5]
    assert m.has("lru", 104)              # lru_fine is read as lru
    q = tmp_path / "b.csv.gz"
    _table(q, [("d1", 0, "lru", 96, 100, 11, 2), ("d1", 1, "lru", 96, 100, 12, 3)])
    with pytest.raises(ValueError):
        common.Misses().add_table(p).add_table(q)   # conflicting LRU totals
    r = tmp_path / "c.csv.gz"
    _table(r, [("d1", 0, "x:1", 96, 100, 1, 2)])
    m2 = common.Misses().add_table(p).add_table(r)
    assert m2.M["x:1", 96]["d1"][1] == 17      # the first table listed stays the source


def test_lodo_picks_on_the_other_documents_with_name_ties():
    m = common.Misses()
    docs = ["a", "b", "c"]
    vals = {"f:1": [10, 10, 1], "f:2": [5, 5, 50], "f:0": [10, 10, 1]}
    for c, v in vals.items():
        for d, x in zip(docs, v):
            m.M[c, 96][d] = np.array([100, x, 0])
    out, ch = common.lodo(m, ["f:0", "f:1", "f:2"], 96, docs)
    # held out a: train b, c -> f:0 (11, tie with f:1 broken by name) ; b: same ; c: train a, b -> f:2 (10)
    assert ch == ["f:0", "f:0", "f:2"]
    assert list(out) == [10, 10, 50]


def test_metrics_definitions():
    lru, opt, comp, acc = np.array([100.0]), np.array([40.0]), np.array([20.0]), np.array([1000.0])
    r = common.metrics(np.array([70.0]), lru, opt, comp, acc)
    assert r["G"] == pytest.approx(0.5)
    assert r["repeat_drop"] == pytest.approx((80 - 50) / 80)
    assert r["miss_rate"] == pytest.approx(0.07)
    assert common.metrics(opt, lru, opt, comp, acc)["G"] == 1
    assert common.pct(-0.413) == "−41.3 %"


def test_b2_b3_counts_match_existing_flops_table():
    # selector MACs per token in results_v2/gpu/flops.csv: 0.6B 16K 117 440 512, 8B 16K 301 989 888 (all layers)
    rows = {(r["model"], r["context"], r["batch"]): r for r in b_systems.b2()}
    q06 = rows["Qwen3-0.6B", 16384, 1]
    assert q06["quest_flops_layer"] * 28 // 2 == 117440512
    assert rows["Qwen3-8B", 16384, 1]["quest_flops_layer"] * 36 // 2 == 301989888
    assert q06["attn_flops_layer"] * 28 // 2 == 118358016       # sparse_attention_macs in flops.csv
    assert q06["ema_ops_step"] == 8064                          # ema_update_ops in flops.csv (B = 96)
    mem = {(r["model"], r["context"], r["batch"]): r for r in b_systems.b3()}
    # 96 pages x 16 tokens x (K, V) x 8 heads x 128 dims x 2 bytes x 28 layers
    assert mem["Qwen3-0.6B", 16384, 1]["gpu_kv_slots_bytes"] == 96 * 16 * 2 * 8 * 128 * 2 * 28
    assert mem["Qwen3-0.6B", 16384, 1]["ema_state_bytes"] == 96 * 4 * 28


def test_shingles_detect_containment():
    from analysis_v4 import f2_overlap as f2
    a = " ".join(f"w{i}" for i in range(200))
    b = " ".join(f"w{i}" for i in range(100, 400))
    sa, sb = f2.shingles(a), f2.shingles(b)
    c = len(sa & sb) / min(len(sa), len(sb))
    assert 0.45 < c < 0.5
    assert f2.shingles("A b, C d e f g h") == f2.shingles("a B c d E f g h")


def test_vec_raises_on_missing_document():
    m = common.Misses()
    m.M["x:1", 96]["a"] = np.array([10, 1, 0])
    assert list(m.vec("x:1", 96, ["a"])) == [1.0]
    with pytest.raises(KeyError):
        m.vec("x:1", 96, ["a", "b"])
    with pytest.raises(KeyError):
        m.vec("y", 96, ["a"])


def test_claims_numbers_match_the_main_table_csv():
    """Section 8.3 #1: the main-table numbers quoted in CLAIMS.md and A1.md are the CSV's (generated blocks up to date)."""
    from analysis_v4 import claims_numbers
    assert claims_numbers.main(["--check"]) == 0


def test_top_other_cpu_excludes_me_and_has_no_command_lines():
    from analysis_v3.e_bench import top_other_cpu
    rows = top_other_cpu(n=5, me="nobody-such-user")
    assert all(set(r) == {"user", "pcpu"} for r in rows)
    import getpass
    assert all(r["user"] != getpass.getuser() for r in top_other_cpu(n=5))


def test_write_csv_keeps_keys_missing_from_the_first_row(tmp_path):
    import csv
    from analysis_v4.common import write_csv
    write_csv(tmp_path / "x.csv", [dict(a=1, v1=2.0), dict(a=2, v2=3.0)])
    rows = list(csv.DictReader(open(tmp_path / "x.csv")))
    assert list(rows[0]) == ["a", "v1", "v2"] and rows[1]["v2"] == "3"


def test_claims_phase2_block_matches_the_csvs():
    """docs/v4/CLAIMS.md phase-2 rows are exactly what analysis_v4.claims_phase2 generates from the summary CSVs."""
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-m", "analysis_v4.claims_phase2", "--check"], capture_output=True)
    assert r.returncode == 0, "run: python -m analysis_v4.claims_phase2"
