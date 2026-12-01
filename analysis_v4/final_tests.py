"""A5: the three preregistered held-out tests, re-expressed as repeat-miss reduction vs LRU.

  python -m analysis_v4.final_tests      # writes docs/v4/final_tests.md and results_v4/final_tests/final_tests.csv

Same evaluation, different metric: this script only reads the miss tables that the preregistered evaluations wrote
(docs/results/longctx_heldout (v1, L4 original), results_v2/ext/8b_heldout/eval, results_v3/f3/{06b,8b}; plus the
replication-v2 re-collection of v1, results_v2/heldout/eval); nothing is replayed, no
parameter is chosen. Repeat misses = total − first misses, pooled over documents and layers; the reference is LRU with
the same per-layer budget B in every layer (equal total slots for the allocation / pool rows).
"""
import argparse
from pathlib import Path

from analysis_v4.common import Misses, boot_idx, pct, with_ci, write_csv

ROOT = Path(__file__).resolve().parent.parent

SETS = [
    ("Held-out v1 (0.6B, 21 docs; L4, 2026-11-23)", "docs/results/longctx_heldout/misses.csv",
     "docs/heldout_results.md, splits/heldout_frozen_v1.json"),
    ("Held-out v1 re-collected (RTX 6000 Ada, replication-v2)", "results_v2/heldout/eval/misses.csv",
     "docs/rerun/s5_replication.md (same frozen configs, same 21 documents, traces re-collected)"),
    ("Held-out 8B (21 docs)", "results_v2/ext/8b_heldout/eval/misses.csv",
     "docs/preregistration_8b.md, splits/heldout_frozen_8b.json"),
    ("Held-out v3, 0.6B (21 docs, 2026-11-26)", "results_v3/f3/06b/misses.csv.gz",
     "docs/v3/f3_heldout.md, docs/preregistration_v3.md"),
    ("Held-out v3, 8B (21 docs, 2026-11-26)", "results_v3/f3/8b/misses.csv.gz",
     "docs/v3/f3_heldout.md, docs/preregistration_v3.md"),
]
LABELS = {
    "ema": "Score EMA (frozen α), uniform budgets",
    "p2": "Normalised power-law kernel (P2), uniform budgets",
    "alloc_ema": "Per-layer allocation (frozen offline) + EMA, equal total slots",
    "p4": "Global percentile pool (P4), equal total slots",
    "linear": "Linear imitation (frozen, 7 features)",
    "score": "Current score only",
    "dsum": "Decayed softmax sum (InfLLM-style, all residents)",
    "dcount": "Decayed count",
    "lru_same_alloc": "LRU at the offline allocation's per-layer budgets",
    "belady_same_alloc": "Bélády at the offline allocation's per-layer budgets",
    "belady": "Bélády, uniform budgets",
}
PRIMARY = ["ema", "p2", "alloc_ema", "p4"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--md", type=Path, default=ROOT / "docs/v4/final_tests.md")
    ap.add_argument("--out", type=Path, default=ROOT / "results_v4/final_tests/final_tests.csv")
    args = ap.parse_args()
    rows = []
    for name, path, prereg in SETS:
        m = Misses().add_table(ROOT / path)
        for B in (96, 128):
            docs = m.docs(B)
            lru, opt = m.vec("lru", B, docs), m.vec("belady", B, docs)
            comp, acc = m.vec("lru", B, docs, 2), m.vec("lru", B, docs, 0)
            idx = boot_idx(len(docs))
            for c in LABELS:
                if not m.has(c, B):
                    continue
                st = with_ci(m.vec(c, B, docs), lru, opt, comp, acc, idx)
                rows.append(dict(set=name, B=B, config=c, method=LABELS[c], docs=len(docs),
                                 lru_miss_rate=lru.sum() / acc.sum(), first_share=comp.sum() / acc.sum(),
                                 **st, source=path, preregistration=prereg))
    write_csv(args.out, rows, ["set", "B", "config", "method", "docs", "repeat_drop", "repeat_drop_lo",
                               "repeat_drop_hi", "G", "G_lo", "G_hi", "miss_rate", "docs_better", "docs_worse",
                               "lru_miss_rate", "first_share", "source", "preregistration"])

    def fmt(r):
        return f"{pct(r['repeat_drop'])} [{pct(r['repeat_drop_lo'])[:-2]}, {pct(r['repeat_drop_hi'])[:-2]}]"

    by = {(r["set"], r["B"], r["config"]): r for r in rows}
    sets = [s for s, _, _ in SETS]
    lines = []
    for B in (96, 128):
        lines.append(f"\n## B = {B} pages per layer\n")
        lines.append("| Policy | " + " | ".join(sets) + " |")
        lines.append("|---|" + "---|" * len(sets))
        for c in PRIMARY + [c for c in LABELS if c not in PRIMARY]:
            if not any((s, B, c) in by for s in sets):
                continue
            cells = [fmt(by[(s, B, c)]) + f" ({by[(s, B, c)]['docs_better']}/{by[(s, B, c)]['docs']})"
                     if (s, B, c) in by else "–" for s in sets]
            lines.append(f"| {LABELS[c]} | " + " | ".join(cells) + " |")
        base = [f"{s}: LRU miss rate {100 * by[(s, B, 'ema')]['lru_miss_rate']:.2f} %, first misses "
                f"{100 * by[(s, B, 'ema')]['first_share']:.2f} % of accesses" for s in sets]
        lines.append("\nBase rates: " + "; ".join(base) + ".")
    text = f"""# Final (preregistered) tests, as repeat-miss reduction vs LRU (A5)

**Same evaluation, different metric.** Every number below is computed from the miss tables written by the three
preregistered held-out evaluations (each run once). Nothing was replayed or re-tuned and no parameter was chosen here;
the pass/fail decisions remain the ones made with the preregistered metric (gap closed, G) in the original reports.

Generated by `python -m analysis_v4.final_tests`; CSV with G and CIs: `results_v4/final_tests/final_tests.csv`.

Cell: reduction of repeat misses relative to LRU with the same budget in every layer [95 % document-bootstrap CI,
2000 reps, seed 0] (documents with fewer misses than LRU / documents). Repeat misses = total − first misses, pooled over
documents and layers. The allocation and pool rows use the same total number of slots as the uniform rows but different
per-layer budgets, so their reference is still uniform-budget LRU; "LRU / Bélády at the offline allocation's budgets"
are listed (third set only) so that the allocation's own effect and the remaining gap under that allocation are visible.
{chr(10).join(lines)}

## Notes
- The v1 test was run once on an L4 (2026-11-23, `docs/heldout_results.md`); replication-v2 re-collected the same 21 documents on
  an RTX 6000 Ada and re-ran the same frozen evaluation (EMA G 0.279 instead of 0.281, `docs/rerun/s5_replication.md`); both are
  shown.
- Which policies each evaluation contains: held-out v1 and 8B evaluated the EMA, the allocation + EMA, the 7-feature linear
  policy and three secondary rules; held-out v3 evaluated the EMA, the normalised power-law kernel (P2), the allocation + EMA
  and the global percentile pool (P4). The power law and the pool exist only on the third set.
- Sources and preregistrations: {'; '.join(f'{s}: `{p}` ({q})' for s, p, q in SETS)}.
- All three held-out sets are used up; none of them may be used for any further choice.
"""
    args.md.parent.mkdir(parents=True, exist_ok=True)
    args.md.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
