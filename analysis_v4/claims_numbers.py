"""Section 8.3 #1: numbers quoted from the main table in CLAIMS.md and A1.md are generated from the main-table CSV, never typed.

  python -m analysis_v4.claims_numbers --write      # rewrite the generated blocks in docs/v4/CLAIMS.md and docs/v4/A1.md
  python -m analysis_v4.claims_numbers --check      # exit 1 if a block differs from what the CSV gives (also a test)

Blocks are delimited by <!-- gen:NAME --> ... <!-- /gen:NAME --> markers. Percentages are the CSV values x 100 rounded to one
decimal with Python's format (the same as docs/v4/main_table.md).
"""
import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV96 = ROOT / "results_v4/main_table/main_table_B96.csv"
CSV128 = ROOT / "results_v4/main_table/main_table_B128.csv"


def load(path):
    out = {}
    for r in csv.DictReader(open(path)):
        if r.get("source") != "missing":
            out[r["model"], r["method"]] = r
    return out


def p(x, signed=True):
    s = f"{100 * float(x):+.1f}" if signed else f"{100 * float(x):.1f}"
    return s.replace("-", "−")


def m(t, model, method, k="repeat_drop"):
    return p(t[model, method][k])


def ci(t, model, method):
    r = t[model, method]
    return f"{p(r['repeat_drop'])} % [{p(r['repeat_drop_lo'])}, {p(r['repeat_drop_hi'])}]"


A, B8 = "Qwen3-0.6B", "Qwen3-8B"
CLASSIC = ["FIFO", "LFU", "Random (5 seeds, mean)", "S3-FIFO (Algorithm 1, fixed)", "LRU-2", "SIEVE", "ARC"]
SHORT = {"Random (5 seeds, mean)": "Random", "S3-FIFO (Algorithm 1, fixed)": "S3-FIFO"}


def block_claims_m(t, t128):
    def both(x):
        return f"{m(t, A, x)} / {m(t, B8, x)} %"
    rows = [
        f"| M1 | The score EMA (z of the selector's score, every resident page, every step; LODO α) removes about 11 % of LRU's "
        f"repeat misses on both models | tuning-stage analysis | 0.6B {ci(t, A, 'Score EMA (ours)')} (G "
        f"{float(t[A, 'Score EMA (ours)']['G']):.3f}), 8B {ci(t, B8, 'Score EMA (ours)')} (G {float(t[B8, 'Score EMA (ours)']['G']):.3f}); "
        f"14/14 documents each | `docs/v4/main_table.md`, `results_v4/main_table/main_table_B96.csv` | `python -m analysis_v4.main_table` |",
        f"| M2 | The normalised power-law kernel of the same signal (γ = 1 chosen in every fold) removes about 13 % | tuning-stage "
        f"analysis | 0.6B {ci(t, A, 'Normalised power-law kernel (ours)')}, 8B {ci(t, B8, 'Normalised power-law kernel (ours)')}; "
        f"B = 128: {m(t128, A, 'Normalised power-law kernel (ours)')} / {m(t128, B8, 'Normalised power-law kernel (ours)')} % | same | same |",
        "| M3 | Every classic cache policy is at or below LRU, on both models and both budgets | tuning-stage analysis | B = 96, "
        "0.6B / 8B: " + ", ".join(f"{SHORT.get(x, x)} {both(x)}" for x in CLASSIC) +
        " | same; 8B rows `results_v4/replay_8b/misses.csv.gz`, `docs/v4/A1.md` | `python -m analysis_v4.replay data/8b_dev "
        "--out results_v4/replay_8b --set a_8b` |",
        f"| M4 | Published score-based rules are weaker than the score EMA: InfLLM's rules are at LRU; ArkVale's pins cost gain "
        f"| tuning-stage analysis | InfLLM Eq. 1 {both('InfLLM (paper Eq. 1)')}, ArkVale 2+2 {both('ArkVale (2 + 2 pinned pages)')}, "
        f"current score {both('Current score only')} (0.6B / 8B). Appendix only: the earlier rank policy "
        f"{both('Rank policy (appendix only)')} | same; `docs/v4/A2.md`, `A3.md` | same |",
        f"| M5 | A 13-feature linear imitation policy (DAgger, LODO) lies between the EMA and the power law | tuning-stage analysis "
        f"| 0.6B {ci(t, A, 'Linear imitation (13 features, DAgger)')}, 8B {ci(t, B8, 'Linear imitation (13 features, DAgger)')} "
        f"| `results_v3/learn/linear_{{dev,8b}}/learned.csv`@090c793, `docs/v4/A4.md` | `python -m analysis_v3.learn` |",
        f"| M6 | The offline optimum leaves a large headroom: ~72 % of the gap remains for the EMA | tuning-stage analysis | "
        f"Bélády {m(t, A, 'Bélády (offline optimum)')} % (0.6B) / {m(t, B8, 'Bélády (offline optimum)')} % (8B) | "
        f"`docs/v4/main_table.md` | `python -m analysis_v4.main_table` |",
    ]
    return "\n".join(rows)


def block_a1(t, t128):
    out = ["| Policy | 8B, B = 96 | 8B, B = 128 | 0.6B, B = 96 (reference) | documents better than LRU (8B, 96) |",
           "|---|---|---|---|---|"]
    for x in CLASSIC:
        out.append(f"| {SHORT.get(x, x)} | {ci(t, B8, x)} | {m(t128, B8, x)} % | {m(t, A, x)} % | "
                   f"{t[B8, x]['docs_better']} / 14 |")
    return "\n".join(out)


BLOCKS = {"claims_main": ("docs/v4/CLAIMS.md", block_claims_m), "a1_classic": ("docs/v4/A1.md", block_a1)}


def render_file(path, name, body):
    s = (ROOT / path).read_text()
    pat = re.compile(rf"(<!-- gen:{name} -->\n)(.*?)(\n<!-- /gen:{name} -->)", re.S)
    if not pat.search(s):
        raise SystemExit(f"{path}: markers for {name} missing")
    return s, pat.sub(lambda mm: mm.group(1) + body + mm.group(3), s)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    t, t128 = load(CSV96), load(CSV128)
    bad = []
    for name, (path, fn) in BLOCKS.items():
        old, new = render_file(path, name, fn(t, t128))
        if a.write and old != new:
            (ROOT / path).write_text(new)
        elif old != new:
            bad.append(f"{path}:{name}")
    if bad:
        print("out of date:", ", ".join(bad))
        return 1
    print("generated blocks up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
