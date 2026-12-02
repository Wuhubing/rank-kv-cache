#!/usr/bin/env python3
"""Hit rate vs slots/layer on the 14 tuning (dev) documents per model -> data/curves.csv.

Replay of fixed Quest selection traces (tuning-stage analysis). Reuses the evidence repo's own loaders
(analysis_v4.main_table.load_06b / load_8b, same table-override order and the same LODO alpha choice), read
from the evidence-v4 worktree at e70636c (asserted clean). Inputs are per-document x per-layer miss-count
tables (misses.csv.gz) and results_v3/c4/{dev,8b}/summary.csv -- summarised counts, not traces.
Static allocation + STEER = `alloc_offline_lodo+ema` (offline per-layer budgets fit leave-one-document-out);
the `online(lodo)` rows are NOT used (they carry the fixed C4 online-branch bug).
No interpolation: a policy is plotted only at budgets where every document has a row.

Run:  .venv/bin/python scripts/extract_curves.py
"""
import csv
import subprocess
import sys
from pathlib import Path

WT = Path.home() / "work/rkv-replication/repo/.claude/worktrees/v4"
H = Path(__file__).resolve().parent.parent
head = subprocess.run(["git", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout
assert head.startswith("e70636c"), head
dirty = subprocess.run(["git", "-C", str(WT), "status", "--porcelain", "--", "analysis_v4", "results_v2", "results_v3",
                        "results_v4"], capture_output=True, text=True, check=True).stdout
assert dirty.strip() == "", dirty
sys.path.insert(0, str(WT))
from analysis_v4.main_table import cell, load_06b, load_8b  # noqa: E402

BUDGETS = [64, 80, 96, 128, 192, 256, 384, 512]
POL = [("LRU", "fixed", "lru"), ("LFU", "fixed", "lfu"), ("ARC", "fixed", "arc"), ("SIEVE", "fixed", "sieve"),
       ("InfLLM (port)", "lodo", "infllm_eq1"), ("STEER", "lodo", "ema_z"),
       ("Normalised power law", "lodo", "pow_norm_kth"),
       ("Bélády", "fixed", "belady")]
C4 = {"Qwen3-0.6B": "results_v3/c4/dev/summary.csv", "Qwen3-8B": "results_v3/c4/8b/summary.csv"}

out = []
# Supplementary dev-trace replays at 64-512 (manager-run on wulab2, committed to the evidence repo as
# extra-replay-poster@c720730, results_v4/extra_replay_poster/). Read with `git show c720730:...` into build/, and
# checked byte-for-byte (decompressed) against the copies first delivered in data/extra_replay/ when present.
# Added AFTER the committed e70636c tables: Misses.add_table never overwrites an existing (config, B) and raises if
# its lru / belady rows differ, so B96/B128 and every overlapping budget keep the e70636c values.
import gzip  # noqa: E402
REPO = WT.parent.parent.parent
XC = "c720730"
XD = H / "build" / f"extra_{XC}"
XD.mkdir(parents=True, exist_ok=True)
XF = {"replay_8b_budgets_misses.csv.gz": "replay_8b_budgets.csv.gz", "b1_budgets_06b_misses.csv.gz": "b1_budgets_06b.csv",
      "b1_budgets_8b_misses.csv.gz": "b1_budgets_8b.csv"}
for name, local in XF.items():
    raw = subprocess.run(["git", "-C", str(REPO), "show", f"{XC}:results_v4/extra_replay_poster/{name}"],
                         capture_output=True, check=True).stdout
    (XD / name).write_bytes(raw)
    lp = H / "data/extra_replay" / local
    if lp.exists():
        lb = lp.read_bytes()
        lb = gzip.decompress(lb) if local.endswith(".gz") else lb
        assert gzip.decompress(raw) == lb, f"{name} differs from data/extra_replay/{local}"
EXTRA = {"Qwen3-8B": [XD / "replay_8b_budgets_misses.csv.gz", XD / "b1_budgets_8b_misses.csv.gz"],
         "Qwen3-0.6B": [XD / "b1_budgets_06b_misses.csv.gz"]}
UNCOMMITTED = set()


def with_extra(model, m):
    for f in EXTRA[model]:
        if f.exists():
            before = set(m.M)
            m.add_table(f)
            UNCOMMITTED.update((model, c, B) for (c, B) in set(m.M) - before)
    return m


for model, m in (("Qwen3-0.6B", with_extra("Qwen3-0.6B", load_06b())), ("Qwen3-8B", with_extra("Qwen3-8B", load_8b()))):
    c4 = list(csv.DictReader(open(WT / C4[model])))
    for B in BUDGETS:
        if not m.has("lru", B):
            continue
        docs = m.docs(B)
        acc = m.vec("lru", B, docs, 0).sum()
        comp = int(m.vec("lru", B, docs, 2).sum())
        lru_m = m.vec("lru", B, docs).sum()
        for lab, kind, arg in POL:
            try:
                v, _ = cell(m, kind, arg, B, docs)
            except KeyError:
                v = None
            if v is None:
                continue
            out.append(dict(model=model, B=B, policy=lab, docs=len(docs), misses=int(v.sum()), accesses=int(acc), compulsory=comp,
                            miss_rate_pct=round(100 * v.sum() / acc, 4), hit_rate_pct=round(100 * (1 - v.sum() / acc), 4),
                            source="misses tables via analysis_v4.main_table." + ("load_06b" if "0.6" in model else "load_8b")
                            + (f" + extra-replay-poster@{XC}" if any((model, c, B) in UNCOMMITTED
                               for c in ([arg] if kind == "fixed" else [k for (k, b) in m.M if b == B and k.split(":")[0] == arg])) else "")))
        r = [x for x in c4 if x["B"] == str(B) and x["policy"] == "alloc_offline_lodo+ema"]
        if r:
            lu = [x for x in c4 if x["B"] == str(B) and x["policy"] == "lru_uniform"][0]
            assert int(lu["misses"]) == lru_m, (model, B, lu["misses"], lru_m)  # same LRU replay -> same denominator
            mi = int(r[0]["misses"])
            out.append(dict(model=model, B=B, policy="Static alloc. + STEER", docs=len(docs), misses=mi, accesses=int(acc), compulsory=comp,
                            miss_rate_pct=round(100 * mi / acc, 4), hit_rate_pct=round(100 * (1 - mi / acc), 4),
                            source=C4[model] + " (alloc_offline_lodo+ema)"))

# 8B STEER at B80 / B256: the main-table loader has the ema_z family only at 96 / 128 (replay_8b). The b7 replay
# (results_v3/b7/b7_8b/summary.csv, row ema_z(lodo), same LODO rule) has 80 / 96 / 128 / 256; use it for 80 / 256
# after checking it reproduces the main-table STEER misses exactly at 96 and 128.
B7 = {"Qwen3-0.6B": "results_v3/b7/b7_dev/summary.csv", "Qwen3-8B": "results_v3/b7/b7_8b/summary.csv"}
for model in B7:
    b7 = {int(x["B"]): x for x in csv.DictReader(open(WT / B7[model])) if x["policy"] == "ema_z(lodo)"}
    have = {o["B"]: o for o in out if o["model"] == model and o["policy"] == "STEER"}
    for B, x in b7.items():
        if B in have:
            assert int(x["misses"]) == have[B]["misses"], (model, B, x["misses"], have[B]["misses"])
        else:
            acc = int(x["accesses"])
            assert acc == [o for o in out if o["model"] == model and o["B"] == B and o["policy"] == "LRU"][0]["accesses"]
            out.append(dict(model=model, B=B, policy="STEER", docs=int(x["n_docs"]), misses=int(x["misses"]),
                            accesses=acc, compulsory=[o for o in out if o["model"] == model and o["B"] == B and o["policy"] == "LRU"][0]["compulsory"], miss_rate_pct=round(100 * int(x["misses"]) / acc, 4),
                            hit_rate_pct=round(100 * (1 - int(x["misses"]) / acc), 4),
                            source=B7[model] + " (ema_z(lodo))"))
out.sort(key=lambda o: (o["model"], o["B"]))

# must reproduce the main tables at B96 / B128
for B in (96, 128):
    mt = list(csv.DictReader(open(WT / f"results_v4/main_table/main_table_B{B}.csv")))
    name = {"LRU": "LRU", "LFU": "LFU", "ARC": "ARC", "SIEVE": "SIEVE", "InfLLM (port)": "InfLLM (paper Eq. 1)",
            "STEER": "Score EMA (ours)", "Bélády": "Bélády (offline optimum)",
            "Normalised power law": "Normalised power-law kernel (ours)"}
    for o in out:
        if o["B"] == B and o["policy"] in name:
            r = [x for x in mt if x["model"] == o["model"] and x["method"] == name[o["policy"]]][0]
            assert abs(float(r["miss_rate"]) * 100 - o["miss_rate_pct"]) < 1e-3, (o, r["miss_rate"])
with open(H / "data/curves.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
# gap closed = (LRU - policy) / (LRU - Bélády) misses, per model and budget (not at 64: all policies tie there)
gap = []
for model in ("Qwen3-0.6B", "Qwen3-8B"):
    for B in BUDGETS:
        row = {o["policy"]: o for o in out if o["model"] == model and o["B"] == B}
        lru, bel = row["LRU"]["misses"], row["Bélády"]["misses"]
        if lru == bel:
            assert B == 64, (model, B)
            continue
        for p, o in row.items():
            if p in ("LRU", "Bélády"):
                continue
            gap.append(dict(model=model, B=B, policy=p, gap_closed_pct=round(100 * (lru - o["misses"]) / (lru - bel), 2),
                            lru_minus_belady_misses=lru - bel, source=o["source"]))
with open(H / "data/gap_closed.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(gap[0]))
    w.writeheader()
    w.writerows(gap)
for model in ("Qwen3-0.6B", "Qwen3-8B"):
    print(model, "STEER gap closed:", [(g["B"], round(g["gap_closed_pct"])) for g in gap if g["model"] == model and g["policy"] == "STEER"])
cov = {}
for o in out:
    cov.setdefault((o["model"], o["policy"]), []).append(o["B"])
for k, v in cov.items():
    print(k, v)
