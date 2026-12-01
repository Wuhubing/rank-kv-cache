"""A: main result table (repeat-miss reduction vs LRU), Qwen3-0.6B and Qwen3-8B, 14 dev documents, all layers pooled.

  python -m analysis_v4.main_table            # writes docs/v4/main_table.md and results_v4/main_table/*.csv

Cell = (LRU repeat misses - policy repeat misses) / LRU repeat misses, repeat = total - first (compulsory) misses,
pooled over the 14 dev documents and all layers. Families with parameters are tuned leave-one-document-out
(analysis_v4.common.lodo). Sources are the misses tables listed in SOURCES (existing tables only read; the 8B
baselines added in evidence-v4 come from results_v4/replay_8b, produced by analysis_v4.replay).
"""
import argparse
from pathlib import Path

import numpy as np

from analysis_v4.common import Misses, boot_idx, lodo, pct, with_ci, write_csv

ROOT = Path(__file__).resolve().parent.parent
BUDGETS = (96, 128)
REF_06B = {"FIFO": -41.3, "LFU": -35.5, "Random (5 seeds, mean)": -26.3, "S3-FIFO (Algorithm 1, fixed)": -4.0,
           "LRU-2": -2.2, "SIEVE": -0.8, "ARC": -0.5, "InfLLM (paper Eq. 1)": 1.1, "Rank policy (appendix only)": 1.2,
           "ArkVale (2 + 2 pinned pages)": 8.9, "Linear imitation (7 features)": 12.4, "Score EMA (ours)": 11.6,
           "Normalised power-law kernel (ours)": 13.3, "Bélády (offline optimum)": 41.5}
REF_8B = {"ARC": -0.8, "ArkVale (2 + 2 pinned pages)": 7.8, "Score EMA (ours)": 10.9,
          "Normalised power-law kernel (ours)": 12.8, "Bélády (offline optimum)": 40.2,
          "Linear imitation (13 features, DAgger)": 12.4}


def load_06b():
    r = ROOT
    m = Misses()
    m.add_table(r / "results_v2/dev/s4/misses.csv.gz")
    m.add_table(r / "results_v2/dev/fixes/misses.csv.gz", configs={"lru", "belady", "s3fifo_alg1"},
                prefixes={"holt_std"})
    m.add_table(r / "results_v2/dev/efficient_dev/misses.csv", configs={"lru", "belady"}, prefixes={"rank"})
    m.add_table(r / "results_v2/dev/efficient_dev/misses_ext.csv", prefixes={"ema_sel", "ema_rank"})
    m.add_table(r / "results_v3/b1/b1_dev/misses.csv.gz", configs={"lru", "belady"}, prefixes={"pow_norm_kth"})
    m.add_learned(r / "results_v3/learn/linear_dev/learned.csv", "linear13", "misses_dagger")
    m.add_learned(r / "results_v2/dev/efficient_dev/learned.csv", "linear7", "misses", model="dagger")
    return m


def load_8b():
    r = ROOT
    m = Misses()
    m.add_table(r / "results_v4/replay_8b/misses.csv.gz")
    if (r / "results_v4/replay_8b_emarank/misses.csv.gz").exists():   # 8.3 #3: rank-only EMA, added later
        m.add_table(r / "results_v4/replay_8b_emarank/misses.csv.gz")
    m.add_table(r / "results_v3/b1/b1_8b/misses.csv.gz", configs={"lru", "belady", "ema_z"},
                prefixes={"pow_norm_kth"})
    m.add_table(r / "results_v2/ext/8b_dev/misses.csv.gz", configs={"lru", "belady"})
    m.add_learned(r / "results_v3/learn/linear_8b/learned.csv", "linear13", "misses_dagger")
    return m


# (label, kind, arg): kind fixed = one config; mean = average misses over configs; lodo = family tuned LODO
ROWS = [
    ("FIFO", "fixed", "fifo"),
    ("LFU", "fixed", "lfu"),
    ("Random (5 seeds, mean)", "mean", [f"random:{s}" for s in range(5)]),
    ("S3-FIFO (Algorithm 1, fixed)", "fixed", "s3fifo_alg1"),
    ("LRU-2", "fixed", "lru2"),
    ("SIEVE", "fixed", "sieve"),
    ("ARC", "fixed", "arc"),
    ("**LRU**", "fixed", "lru"),
    ("InfLLM (paper Eq. 1)", "lodo", "infllm_eq1"),
    ("ArkVale (2 + 2 pinned pages)", "fixed", "arkvale:2:2"),
    ("Linear imitation (13 features, DAgger)", "fixed", "linear13"),
    ("**Score EMA (ours)**", "lodo", "ema_z"),
    ("**Normalised power-law kernel (ours)**", "lodo", "pow_norm_kth"),
    ("Bélády (offline optimum)", "fixed", "belady"),
]
APPENDIX_ROWS = [
    ("Rank policy (appendix only)", "lodo", "rank"),
    ("Linear imitation (7 features)", "fixed", "linear7"),
    ("InfLLM (code, lru-s)", "lodo", "infllm_lrus"),
    ("Current score only", "fixed", "score"),
]


def plain(label):
    return label.replace("*", "")


def cell(m, kind, arg, B, docs):
    """Per-document misses vector for one row, or None if the model lacks it; plus LODO choices."""
    if kind == "fixed":
        if not m.has(arg, B):
            return None, None
        return m.vec(arg, B, docs), None
    if kind == "mean":
        if not all(m.has(c, B) for c in arg):
            return None, None
        return np.mean([m.vec(c, B, docs) for c in arg], axis=0), None
    cfgs = m.configs(arg)
    if not any(m.has(c, B) for c in cfgs):
        return None, None
    return lodo(m, cfgs, B, docs)


def build(models, B):
    rows, choices, base = [], [], {}
    for name, m in models.items():
        docs = m.docs(B)
        lru, opt = m.vec("lru", B, docs), m.vec("belady", B, docs)
        comp, acc = m.vec("lru", B, docs, 2), m.vec("lru", B, docs, 0)
        base[name] = dict(docs=len(docs), accesses=acc.sum(), lru_miss_rate=lru.sum() / acc.sum(),
                          first_share=comp.sum() / acc.sum(), opt_miss_rate=opt.sum() / acc.sum(),
                          lru_misses=lru.sum(), opt_misses=opt.sum())
        idx = boot_idx(len(docs))
        for label, kind, arg in ROWS + APPENDIX_ROWS:
            pol, ch = cell(m, kind, arg, B, docs)
            if pol is None:
                rows.append(dict(model=name, B=B, method=plain(label), source="missing"))
                continue
            st = with_ci(pol, lru, opt, comp, acc, idx)
            if ch is not None:
                from collections import Counter
                cnt = Counter(ch)
                st["lodo_choice"] = " ".join(f"{c}x{n}" for c, n in sorted(cnt.items()))
                choices += [dict(model=name, B=B, method=plain(label), doc=d, chosen=c) for d, c in zip(docs, ch)]
            src = sorted({m.src.get((c, B), "") for c in ([arg] if kind == "fixed" else
                                                            arg if kind == "mean" else set(ch))})
            rows.append(dict(model=name, B=B, method=plain(label), kind=kind, **st,
                             source=";".join(str(Path(s).relative_to(ROOT)) for s in src if s)))
    return rows, choices, base


def table_md(rows, base, B, models):
    by = {(r["model"], r["method"]): r for r in rows}
    main = [plain(l) for l, _, _ in ROWS]
    order = sorted(main, key=lambda l: by[(list(models)[0], l)].get("repeat_drop", np.inf))
    lab = {plain(l): l for l, _, _ in ROWS}
    out = [f"| Method | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for l in order:
        cells = []
        for name in models:
            r = by[(name, l)]
            cells.append("–" if r["source"] == "missing" else
                         ("0 (reference)" if l == "LRU" else pct(r["repeat_drop"])))
        out.append(f"| {lab[l]} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def check_refs(rows, B):
    lines, ok = [], True
    for name, ref in (("Qwen3-0.6B", REF_06B), ("Qwen3-8B", REF_8B)):
        by = {r["method"]: r for r in rows if r["model"] == name and r["B"] == B}
        for k, v in ref.items():
            r = by.get(k)
            got = 100 * r["repeat_drop"] if r and r.get("source") != "missing" else float("nan")
            good = abs(round(got, 1) - v) <= 0.1 + 1e-9  # references are rounded to 0.1 pt
            ok &= bool(good)
            lines.append(f"| {name} | {k} | {v:+.1f} % | {got:+.2f} % | {'ok' if good else 'DIFF'} |")
    return ok, lines


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--md", type=Path, default=ROOT / "docs/v4/main_table.md")
    ap.add_argument("--out", type=Path, default=ROOT / "results_v4/main_table")
    args = ap.parse_args()
    models = {"Qwen3-0.6B": load_06b(), "Qwen3-8B": load_8b()}
    md = {}
    allrows = []
    for B in BUDGETS:
        rows, choices, base = build(models, B)
        allrows += rows
        write_csv(args.out / f"main_table_B{B}.csv", rows,
                  ["model", "B", "method", "kind", "repeat_drop", "repeat_drop_lo", "repeat_drop_hi", "miss_rate",
                   "miss_rate_lo", "miss_rate_hi", "G", "G_lo", "G_hi", "misses", "docs_better", "docs_worse",
                   "lodo_choice", "source"])
        write_csv(args.out / f"lodo_choices_B{B}.csv", choices)
        md[B] = (table_md(rows, base, B, models), base)
    ok, ref_lines = check_refs(allrows, 96)
    b96 = md[96][1]
    notes = []
    for name, b in b96.items():
        notes.append(f"{name}: LRU miss rate {100 * b['lru_miss_rate']:.2f} % of {int(b['accesses']):,} page accesses "
                     f"(Bélády {100 * b['opt_miss_rate']:.2f} %); first (compulsory) misses are "
                     f"{100 * b['first_share']:.2f} % of accesses")
    b128 = md[128][1]
    notes128 = [f"{n}: LRU miss rate {100 * b['lru_miss_rate']:.2f} %, Bélády {100 * b['opt_miss_rate']:.2f} %"
                for n, b in b128.items()]
    text = f"""# Main result table (A)

Generated by `python -m analysis_v4.main_table` (do not edit by hand). Appendix with miss rates, gap closed (G) and
95 % document-bootstrap CIs: `results_v4/main_table/main_table_B96.csv`, `main_table_B128.csv`; LODO choices per
held-out document: `lodo_choices_B*.csv`.

**Each cell: reduction of repeat misses relative to LRU**, (LRU repeat misses − policy repeat misses) / LRU repeat
misses, where repeat misses = total misses − first misses. 14 dev documents, all layers pooled, rows ordered by the
0.6B value.

## B = 96 pages per layer (B/K = 1.5)

{md[96][0]}

## B = 128 pages per layer (B/K = 2)

{md[128][0]}

## Notes
- Base rates at B = 96: {'; '.join(notes)}. At B = 128: {'; '.join(notes128)}. First misses do not depend on the
  policy; they are removed from both numerator and denominator.
- LRU tie rule: when several resident pages have the same last-use step (all pages selected on one step), the page that
  was a miss on that step is evicted first (`kvpolicy.LRU`, replay convention). The hit-first rule (HiSparse) is
  1.8 % worse in repeat misses on 0.6B (`docs/rerun/s4/01_existing_baselines.md`).
- The rank policy of the earlier study (+1.2 % / +1.2 % at B = 96) is listed only in the appendix CSV (user decision 2026-11-29).
- Parameter selection: rows with parameters (InfLLM decay d ∈ {{0, 0.1, 0.3, 0.5, 0.8, 0.9, 0.95}}; rank policy (appendix)
  δ ∈ {{0, 4, 8}} × β ∈ {{0, 2, 4}}; score-EMA α ∈ {{0, 0.1, …, 0.9, 0.95, 0.99}}; power-law γ ∈ {{0.5, 1, 2}}) are tuned
  leave-one-document-out: each document uses the setting with the fewest pooled misses on the other 13 (ties by name).
  The linear imitation policy (13 features, `analysis_v3/learn.py`, ridge + 2 DAgger rounds) is trained
  leave-one-document-out the same way. FIFO, LFU, LRU-2, ARC, SIEVE, S3-FIFO, ArkVale and Bélády have no tuned parameters;
  Random is the mean of 5 seeds.
- Selector: Quest-style page scores, top-64 pages per step and layer, 16-token pages; every selected page must be resident
  (HiSparse semantics). The same traces are used for every row (0.6B: `data/dev`, 8B: `data/8b_dev`).
- Policies: S3-FIFO is Algorithm 1 of the SOSP'23 paper with the followup-v3 fix; ArkVale pins 2 sink + 2 recent
  pages and evicts the lowest current score (simplified version, `kvpolicy_v2.ArkVale`); InfLLM is the paper's Eq. 1
  with a softmax proxy over the selected pages (the code's `lru-s` rule is in the appendix CSV).
- Status of the evidence: all rows are dev-set (tuning-stage) analyses; the preregistered held-out tests are in
  `final_tests.md`.

## Check against the reference values in the task (B = 96)

| Model | Method | Reference | Recomputed | |
|---|---|---|---|---|
{chr(10).join(ref_lines)}

All within 0.1 point of the rounded references: **{'yes' if ok else 'NO'}**.
"""
    args.md.parent.mkdir(parents=True, exist_ok=True)
    args.md.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
