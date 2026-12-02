#!/usr/bin/env python3
"""Extract every number the poster_demo draft uses, from summarised CSV/JSON files only.

Source: ~/work/rkv-replication/repo, read with `git show e70636c:<path>` (evidence-v4 head,
the commit PAPER_CLAIMS v5 cites). No checkout, no raw traces, no held-out trace files.
Writes tidy CSVs + data/numbers.json into poster_demo/data/. Each assert pins the value to the
number PAPER_CLAIMS states, so a silent drift in the evidence would stop the build.

Run:  .venv/bin/python scripts/extract_data.py
"""
import csv
import io
import json
import subprocess
from pathlib import Path

REPO = Path.home() / "work/rkv-replication/repo"
COMMIT = "e70636c"
H = Path(__file__).resolve().parent.parent
OUT = H / "data"

F = {
    "mt96": "results_v4/main_table/main_table_B96.csv",
    "mt128": "results_v4/main_table/main_table_B128.csv",
    "final": "results_v4/final_tests/final_tests.csv",
    "b7_06b": "results_v3/b7/b7_dev/summary.csv",
    "b7_8b": "results_v3/b7/b7_8b/summary.csv",
    "slots96": "results_v4/d2_memory_batch/slots/slots.json",
    "slots128": "results_v4/d2_memory_batch/slots/slots_B128.json",
    "c1": "results_v4/b_systems/c1_bandwidth.csv",
    "b1": "results_v4/b_systems/b1_correctness.csv",
    "tp_06b": "results_v3/e/batch_06b/summary/throughput.csv",
    "tp_rest": "results_v3/e/rest/summary/throughput.csv",
    "tp_8bre": "results_v3/e/batch_8b_rerun/summary/throughput.csv",
    "slow": "results_v3/e/slow_06b/summary/speedup_curve.csv",
    "d2_budget": "results_v4/d2_memory_batch/results/budget.csv",
    "d2_equal": "results_v4/d2_memory_batch/results/equal_miss.csv",
    "d2_checks": "results_v4/d2_memory_batch/results/checks.csv",
    "d4": "results_v4/d4_contention/summary/d4_summary.csv",
    "c3": "results_v4/c3_long_context/summary/c3_summary.csv",
    "b5_tp": "results_v4/b5/throughput.csv",
    "pcie_curve": "results_v3/e/batch_06b/summary/speedup_curve.csv",
}


def show(p):
    return subprocess.run(["git", "-C", str(REPO), "show", f"{COMMIT}:{p}"],
                          check=True, capture_output=True, text=True).stdout


def rows(k):
    return list(csv.DictReader(io.StringIO(show(F[k]))))


def write(name, rs):
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)


def close(a, b, tol=0.051):
    return abs(a - b) <= tol


MODELS = ("Qwen3-0.6B", "Qwen3-8B")
nums = {"_source": f"{REPO}@{COMMIT}", "_files": F}

# ---------- 1. Motivation + main figure: dev-document main tables (B96, B128) ----------
# hit rate = 1 - miss_rate; miss_rate counts every miss incl. first loads (policy-independent).
POL = [  # (poster label, method in file, group)
    ("LRU", "LRU", "classical"),
    ("FIFO", "FIFO", "classical"),
    ("LFU", "LFU", "classical"),
    ("LRU-2", "LRU-2", "classical"),
    ("SIEVE", "SIEVE", "classical"),
    ("ARC", "ARC", "classical"),
    ("InfLLM (port)", "InfLLM (paper Eq. 1)", "kv-port"),
    ("ArkVale (port)", "ArkVale (2 + 2 pinned pages)", "kv-port"),
    ("STEER (score EMA)", "Score EMA (ours)", "ours"),
    ("Bélády (offline optimum)", "Bélády (offline optimum)", "oracle"),
]
mt = {96: rows("mt96"), 128: rows("mt128")}
main = []
for B in (96, 128):
    for model in MODELS:
        for lab, meth, grp in POL:
            r = [x for x in mt[B] if x["model"] == model and x["B"] == str(B) and x["method"] == meth]
            assert len(r) == 1, (B, model, meth)
            r = r[0]
            mr = float(r["miss_rate"])
            main.append({"B": B, "model": model, "label": lab, "group": grp, "method_in_file": meth,
                         "miss_rate_pct": round(100 * mr, 3), "hit_rate_pct": round(100 * (1 - mr), 3),
                         "repeat_drop_pct": round(100 * float(r["repeat_drop"]), 1),
                         "G": round(float(r["G"]), 3), "docs": 14,
                         "source": F[f"mt{B}"]})
write("main_hit.csv", main)


def m(B, model, lab, key):
    return [x for x in main if x["B"] == B and x["model"] == model and x["label"] == lab][0][key]


# pin to PAPER_CLAIMS C1.9 / C1.10 (B96 repeat-miss reduction, %)
for lab, v in [("FIFO", (-41.3, -45.5)), ("LFU", (-35.5, -40.9)), ("LRU-2", (-2.2, -2.8)), ("SIEVE", (-0.8, -1.4)),
               ("ARC", (-0.5, -0.8)), ("InfLLM (port)", (1.1, 1.0)), ("ArkVale (port)", (8.9, 7.8)),
               ("STEER (score EMA)", (11.6, 10.9)), ("Bélády (offline optimum)", (41.5, 40.2))]:
    for model, want in zip(MODELS, v):
        assert close(m(96, model, lab, "repeat_drop_pct"), want), (lab, model, m(96, model, lab, "repeat_drop_pct"), want)
nums["C1.9_C1.10_B96_repeat_drop_pct"] = {f"{x['label']} | {x['model']}": x["repeat_drop_pct"] for x in main if x["B"] == 96}
nums["NEW_hit_rate_pct"] = {f"B{x['B']} | {x['label']} | {x['model']}": x["hit_rate_pct"] for x in main}
nums["NEW_miss_rate_pct_B96"] = {f"{x['label']} | {x['model']}": x["miss_rate_pct"] for x in main if x["B"] == 96}

# ---------- 2. Held-out (preregistered) sets, B96: final_tests.csv ----------
SETS = [("v1 · 0.6B", "Held-out v1 (0.6B, 21 docs; L4, 2026-11-23)"),
        ("8B", "Held-out 8B (21 docs)"),
        ("v3 · 0.6B", "Held-out v3, 0.6B (21 docs, 2026-11-26)"),
        ("v3 · 8B", "Held-out v3, 8B (21 docs, 2026-11-26)")]
ft = rows("final")
held = []
for lab, s in SETS:
    for c in ("ema", "p2", "alloc_ema", "p4", "belady"):
        r = [x for x in ft if x["set"] == s and x["B"] == "96" and x["config"] == c]
        if not r:
            continue
        r = r[0]
        held.append({"set": lab, "config": c, "repeat_drop_pct": round(100 * float(r["repeat_drop"]), 1),
                     "lo_pct": round(100 * float(r["repeat_drop_lo"]), 1),
                     "hi_pct": round(100 * float(r["repeat_drop_hi"]), 1),
                     "G": round(float(r["G"]), 3), "docs": r["docs"], "docs_better": r["docs_better"],
                     "docs_worse": r["docs_worse"], "source": F["final"]})
write("heldout.csv", held)
hv = {(h["set"], h["config"]): h["repeat_drop_pct"] for h in held}
for c, want in [("ema", (11.6, 10.9, 11.4, 11.1)), ("alloc_ema", (16.6, 21.0, 16.5, 21.4)),
                ("belady", (41.3, 40.1, 40.6, 40.1))]:
    for (lab, _), w in zip(SETS, want):
        assert close(hv[lab, c], w), (lab, c, hv[lab, c], w)  # C1.0 / C4.1
assert close(hv["v3 · 0.6B", "p4"], 16.3) and close(hv["v3 · 8B", "p4"], 20.5)  # C4.2
assert close(hv["v3 · 0.6B", "p2"], 13.3) and close(hv["v3 · 8B", "p2"], 12.8)  # C1.1
assert all(h["docs_better"] == "21" for h in held), "21/21 better than LRU (C1.0, C1.1, C4.1, C4.2)"
nums["heldout_B96_repeat_drop_pct"] = {f"{k[0]} | {k[1]}": v for k, v in hv.items()}
nums["heldout_ema_G"] = {h["set"]: h["G"] for h in held if h["config"] == "ema"}

# ---------- 3. Refresh-rule ablation (b7, dev, B96): G = share of LRU->Bélády gap closed ----------
REF = [("Selected pages only", "scope_z_sel_M0(lodo)"),
       ("Selected + 16 highest-score", "scope_z_top_M16(lodo)"),
       ("Selected + 16 lowest-score", "scope_z_bottom_M16(lodo)"),
       ("All resident pages (STEER)", "ema_z(lodo)")]
refresh = []
for model, k in zip(MODELS, ("b7_06b", "b7_8b")):
    b7 = {x["policy"]: x for x in rows(k) if x["B"] == "96"}
    for lab, pol in REF:
        refresh.append({"model": model, "label": lab, "policy_in_file": pol, "G": round(float(b7[pol]["G"]), 3),
                        "source": F[k]})
    rnd = [x for x in mt[96] if x["model"] == model and x["method"] == "Random (5 seeds, mean)"][0]
    refresh.append({"model": model, "label": "Random eviction", "policy_in_file": "Random (5 seeds, mean)",
                    "G": round(float(rnd["G"]), 3), "source": F["mt96"]})
write("refresh.csv", refresh)
rv = {(r["model"], r["label"]): r["G"] for r in refresh}
for lab, want in [("Selected pages only", (-1.63, -2.15)), ("Selected + 16 highest-score", (-1.09, -1.22)),
                  ("Selected + 16 lowest-score", (0.254, 0.249)), ("All resident pages (STEER)", (0.279, 0.272)),
                  ("Random eviction", (-0.63, -0.72))]:
    for model, w in zip(MODELS, want):
        assert close(rv[model, lab], w, 0.006), (lab, model, rv[model, lab], w)  # C1.2 / C1.3
nums["C1.3_share_kept_pct"] = {mo: round(100 * rv[mo, "Selected + 16 lowest-score"] / rv[mo, "All resident pages (STEER)"])
                               for mo in MODELS}
assert list(nums["C1.3_share_kept_pct"].values()) == [91, 92]
nums["C1.2_C1.3_G"] = {f"{k[1]} | {k[0]}": v for k, v in rv.items()}

# ---------- 4. Memory: slots for equal-or-fewer misses (C2.7 algorithm 2 / C2.8), 8B ----------
mem = []
page_bytes = {int(x["page_bytes"]) for x in rows("c1") if x["config"] == "batch_8b_rerun"}
assert page_bytes == {65536}
for B, k in ((96, "slots96"), (128, "slots128")):
    s = json.loads(show(F[k]))
    lru = s["lru_slots_per_seq"]
    for key, lab in (("ema", "STEER"), ("alloc+ema", "Static alloc. + STEER")):
        sl = s["B_pi"][key]["slots_per_seq"]
        mem.append({"B": B, "policy": lab, "lru_slots": lru, "slots": sl,
                    "fewer_slots_pct": round(100 * (lru - sl) / lru, 2),
                    "saved_MiB_per_seq": (lru - sl) * 65536 / 2 ** 20, "lru_MiB_per_seq": lru * 65536 / 2 ** 20,
                    "source": F[k]})
write("memory.csv", mem)
assert [x["fewer_slots_pct"] for x in mem] == [4.17, 6.25, 5.47, 11.81]  # C2.7: 4.2 / 6.25 / 5.5 / 11.8
nums["C2.7_fewer_slots_pct"] = {f"B{x['B']} | {x['policy']}": x["fewer_slots_pct"] for x in mem}
nums["C2.8_saved_MiB"] = {f"B{x['B']} | {x['policy']}": x["saved_MiB_per_seq"] for x in mem}

# ---------- 5. C2.9 (v5): fixed KV-slot budget on the GPU ----------
eq = rows("d2_equal")
ok = [x for x in eq if x["policy_not_above_lru_all"] == "True" and x["policy_not_above_lru_timed"] == "True"]
chk = rows("d2_checks")
bud = [x for x in rows("d2_budget") if x["policy"] in ("ema", "alloc_ema")]
ratios = [float(x["ratio_vs_lru"]) for x in bud]
nums["C2.9"] = {"equal_miss_ok": len(ok), "equal_miss_total": len(eq),
                "gpu_equals_sim": sum(x["gpu_equals_simulator"] == "True" for x in chk), "checks_total": len(chk),
                "budget_ratio_min": round(min(ratios), 3), "budget_ratio_max": round(max(ratios), 3)}
assert (len(ok), len(eq), nums["C2.9"]["gpu_equals_sim"], len(chk)) == (37, 41, 64, 64)
assert (nums["C2.9"]["budget_ratio_min"], nums["C2.9"]["budget_ratio_max"]) == (0.998, 1.025)

# ---------- 6. C2.1: token-identical outputs ----------
b1 = rows("b1")
nums["C2.1"] = {k: sum(int(x[k]) for x in b1) for k in ("runs", "ranks_equal", "tokens_equal", "tokens_unequal")}
assert nums["C2.1"] == {"runs": 607, "ranks_equal": 607, "tokens_equal": 607, "tokens_unequal": 0}

# ---------- 7. C3.1 transfer share (batch >= 16) and C3.2 clean PCIe range ----------
c1 = [x for x in rows("c1") if int(x["batch"]) >= 16]
sh = [float(x["lru_transfer_share"]) for x in c1]
nums["C3.1_share_pct"] = [round(100 * min(sh), 1), round(100 * max(sh), 1)]
assert nums["C3.1_share_pct"] == [5.2, 11.4], nums["C3.1_share_pct"]
tp = []
for k in ("tp_06b", "tp_rest", "tp_8bre"):
    tp += [dict(x, _file=F[k]) for x in rows(k)]
ema_clean = [x for x in tp if x["policy"] == "ema" and int(x["R"]) >= 16 and x["clean"] == "True"
             and x["simulated"] == "False"]
er = [100 * (float(x["ratio_vs_lru"]) - 1) for x in ema_clean]
nums["C3.2_ema_clean_bge16_pct"] = [round(min(er), 1), round(max(er), 1)]
nums["C3.2_ema_clean_rows"] = [(x["config"], x["R"], round(100 * (float(x["ratio_vs_lru"]) - 1), 2)) for x in ema_clean]
assert nums["C3.2_ema_clean_bge16_pct"] == [-0.5, 0.8], nums["C3.2_ema_clean_bge16_pct"]

# C3.7 (v5): transfer share under real PCIe contention
d4s = sorted({round(100 * float(x["lru_transfer_share"]), 1) for x in rows("d4")})
nums["C3.7_share_pct"] = [d4s[0], d4s[-1]]
assert nums["C3.7_share_pct"] == [11.4, 12.1]

# ---------- 8. C3.4 simulated slow link (0.6B batch 32) ----------
slow = [x for x in rows("slow") if x["R"] == "32" and x["policy"] in ("ema", "alloc_ema")]
sl_rows = [{"share_pct": round(100 * float(x["transfer_share_lru"]), 1), "policy": x["policy"],
            "gain_pct": round(100 * (float(x["ratio"]) - 1), 1), "source": F["slow"]} for x in slow]
write("slowlink.csv", sl_rows)
# C3.3: the same configuration (0.6B batch 32) on plain PCIe, no injected delay -> the "PCIe" points of the small chart
pc = [x for x in rows("pcie_curve") if x["R"] == "32" and x["policy"] in ("ema", "alloc_ema")]
pcie_rows = [{"share_pct": round(100 * float(x["transfer_share_lru"]), 1), "policy": x["policy"],
              "gain_pct": round(100 * (float(x["ratio"]) - 1), 1), "source": F["pcie_curve"]} for x in pc]
assert sorted((r["policy"], r["share_pct"], r["gain_pct"]) for r in pcie_rows) == [("alloc_ema", 11.4, 0.6), ("ema", 11.4, 0.1)], pcie_rows
write("pcie_point.csv", pcie_rows)
nums["C3.3_pcie_b32"] = {r["policy"]: [r["share_pct"], r["gain_pct"]] for r in pcie_rows}
shares = [r["share_pct"] for r in sl_rows]
g = {p: [r["gain_pct"] for r in sl_rows if r["policy"] == p] for p in ("ema", "alloc_ema")}
nums["C3.4"] = {"share_pct": [min(shares), max(shares)], "ema_gain_pct": [min(g["ema"]), max(g["ema"])],
                "alloc_gain_pct": [min(g["alloc_ema"]), max(g["alloc_ema"])]}
assert round(min(shares)) == 21 and round(max(shares)) == 69, shares
assert nums["C3.4"]["ema_gain_pct"] == [1.3, 7.2] and nums["C3.4"]["alloc_gain_pct"] == [2.3, 11.3], nums["C3.4"]

# ---------- 9. Long-context all-miss row (C3.10 file; the allmiss ratio itself is not quoted in PAPER_CLAIMS) ----------
am = [float(x["ratio_vs_lru"]) for x in rows("c3") if x["policy"] == "allmiss"]
nums["NEW_C3.10file_allmiss_ratio"] = [round(min(am), 2), round(max(am), 2)]

# ---------- 10. C1.9: the seven classical policies tested, all worse than LRU at B96 ----------
CL = ["FIFO", "LFU", "Random (5 seeds, mean)", "S3-FIFO (Algorithm 1, fixed)", "LRU-2", "SIEVE", "ARC"]
cl = {c: [float(x["repeat_drop"]) for x in mt[96] if x["method"] == c] for c in CL}
assert all(len(v) == 2 and max(v) < 0 for v in cl.values())
nums["C1.9_n_classical_all_worse"] = len(cl)

# ---------- 11. C4.5 (v5): global pool, current Torch GPU path, throughput / LRU in B5 ----------
pool = [float(x["ratio_vs_lru"]) for x in rows("b5_tp") if x["policy"] == "pool"]
nums["C4.5_pool_b5_ratio"] = [round(min(pool), 2), round(max(pool), 2)]
assert len(pool) == 8 and nums["C4.5_pool_b5_ratio"] == [0.49, 0.79], pool

# ---------- 12. C4.2: global pool's share of static allocation's extra gain over STEER alone (B96) ----------
sh = {}
for m, key in (("Qwen3-0.6B", "06b"), ("Qwen3-8B", "8b")):
    sh[m] = round(100 * json.loads(show(f"results_v3/f3/{key}/criteria.json"))["budgets"]["96"]["p4_share_of_offline_gain"])
nums["C4.2_pool_share_of_offline_gain_pct_B96"] = sh
assert sh == {"Qwen3-0.6B": 96, "Qwen3-8B": 91}, sh

(OUT / "numbers.json").write_text(json.dumps(nums, indent=1, ensure_ascii=False))
print(json.dumps({k: v for k, v in nums.items() if not k.startswith("_") and "hit_rate" not in k}, indent=1,
                 ensure_ascii=False))
