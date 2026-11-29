"""Markdown tables for docs/learn/ceiling.md, generated from results_learn (no hand-copied numbers).

  python -m analysis_learn.report --res results_learn --out results_learn/summary

Writes results_learn/summary/{main_B96.md, main_B128.md, rounds.md, ablation.md, ablation.csv, judgement.json}.
Ablation rows are replays of the held-out documents by models trained on the fixed round-0..2 data of the full model's
fold (analysis_learn.run ablate); `all` is the same protocol with every group, the reference for the ablation deltas.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis_learn import summary as S

MAIN = ["lru", "ema_z:0.5", "pow_norm_kth:1.0", "v3_linear", "v3_gbdt", "gbdt", "mlp_reg", "mlp_cls", "gru_reg", "gru_cls",
        "set", "set_tie", "belady"]
ABL = ["all", "all_h16", "no_g1", "no_g2", "no_g3", "no_g4", "g0", "g0_g1", "g0_g2", "g0_g3", "g0_g4"]
ABL_LABEL = {"all": "all groups (g0–g4, H = 64)", "all_h16": "all groups, H = 16", "no_g1": "− g1 history",
             "no_g2": "− g2 cross-layer", "no_g3": "− g3 neighbours", "no_g4": "− g4 global", "g0": "g0 only",
             "g0_g1": "g0 + g1", "g0_g2": "g0 + g2", "g0_g3": "g0 + g3", "g0_g4": "g0 + g4"}


def fmt(x, d=3):
    return f"{x:.{d}f}"


def main_table(rows, B):
    by = {(r["corpus"], r["method"]): r for r in rows if r["B"] == B}
    out = [f"| method (B = {B}) | Qwen3-0.6B | Qwen3-8B |", "|---|---|---|"]
    for m in MAIN:
        cells = []
        for c in ("dev", "8b_dev"):
            r = by.get((c, m))
            cells.append("—" if r is None else f"{100 * r['rd']:.1f} %")
        if cells != ["—", "—"]:
            out.append(f"| {S.LABEL.get(m, m)} | " + " | ".join(cells) + " |")
    out += ["", f"Gap filled G [95 % CI] and paired ΔG against the normalised power law [95 % CI] (documents with fewer "
                f"misses than the power law), B = {B}:", "",
            "| method | 0.6B G | 0.6B ΔG vs power law | 8B G | 8B ΔG vs power law |", "|---|---|---|---|---|"]
    for m in MAIN:
        cells = []
        for c in ("dev", "8b_dev"):
            r = by.get((c, m))
            if r is None:
                cells += ["—", "—"]
            else:
                cells += [f"{fmt(r['G'])} [{fmt(r['G_lo'])}, {fmt(r['G_hi'])}]",
                          f"{r['dG_pw']:+.3f} [{r['dG_lo']:+.3f}, {r['dG_hi']:+.3f}] ({r['docs_better_pw']}/{r['n_docs']})"]
        if cells != ["—"] * 4:
            out.append(f"| {S.LABEL.get(m, m)} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def ablation(res, v3root):
    out_rows = []
    base = Path(res) / "dev" / "ablation"
    for mdir in sorted(base.glob("*")) if base.exists() else []:
        for bdir in sorted(mdir.glob("B*")):
            B = int(bdir.name[1:])
            M, C = S.ref_counts(Path(v3root) / "b1" / "b1_dev" / "misses.csv.gz", [B])
            docs = sorted(M["lru", B])
            lru = np.array([M["lru", B][d] for d in docs], float)
            bel = np.array([M["belady", B][d] for d in docs], float)
            pw = np.array([M["pow_norm_kth:1.0", B][d] for d in docs], float)
            idx = np.random.default_rng(0).integers(0, len(docs), (2000, len(docs)))
            G = lambda v, i=slice(None): (lru[i].sum() - v[i].sum()) / (lru[i].sum() - bel[i].sum())
            V = {}
            for tag in ABL:
                folds = sorted((bdir / tag).glob("fold*"))
                if len(folds) != 7 or not all((f / "DONE").exists() for f in folds):
                    continue
                m = defaultdict(int)
                for f in folds:
                    for r in csv.DictReader(open(f / "counts.csv")):
                        m[r["doc"]] += int(r["misses"])
                V[tag] = np.array([m[d] for d in docs], float)
            ref = V.get("all")
            for tag, v in V.items():
                gs = np.array([G(v, i) for i in idx])
                row = dict(model=mdir.name, B=B, variant=tag, G=G(v), G_lo=np.percentile(gs, 2.5),
                           G_hi=np.percentile(gs, 97.5), dG_pw=G(v) - G(pw))
                d = gs - np.array([G(pw, i) for i in idx])
                row.update(dG_pw_lo=np.percentile(d, 2.5), dG_pw_hi=np.percentile(d, 97.5))
                if ref is not None:
                    d = gs - np.array([G(ref, i) for i in idx])
                    row.update(dG_all=G(v) - G(ref), dG_all_lo=np.percentile(d, 2.5), dG_all_hi=np.percentile(d, 97.5))
                out_rows.append(row)
    return out_rows


def ablation_md(rows):
    out = []
    for (model, B) in sorted({(r["model"], r["B"]) for r in rows}, key=lambda x: (x[0], -x[1])):
        out += [f"**{S.LABEL.get(model, model)}, Qwen3-0.6B, B = {B}** (7 folds, same training data and "
                f"hyperparameters per fold)", "",
                "| variant | G [95 % CI] | Δ vs all groups [CI] | Δ vs power law [CI] |", "|---|---|---|---|"]
        rr = {r["variant"]: r for r in rows if r["model"] == model and r["B"] == B}
        for tag in ABL:
            r = rr.get(tag)
            if r is None:
                continue
            da = (f"{r['dG_all']:+.3f} [{r['dG_all_lo']:+.3f}, {r['dG_all_hi']:+.3f}]" if "dG_all" in r and tag != "all"
                  else "—")
            out.append(f"| {ABL_LABEL[tag]} | {fmt(r['G'])} [{fmt(r['G_lo'])}, {fmt(r['G_hi'])}] | {da} | "
                       f"{r['dG_pw']:+.3f} [{r['dG_pw_lo']:+.3f}, {r['dG_pw_hi']:+.3f}] |")
        out.append("")
    return "\n".join(out)


def cheap_md(res, v3root):
    """L5 rows: cheap models per budget (7 folds), G, ΔG vs power law and vs the full M2-classification model, the
    columns chosen (how many folds picked each), and operations per page from results_learn/dev/cheap/cost.csv."""
    out, rows = [], []
    base = Path(res) / "dev" / "cheap"
    for B in (128, 96):
        M, C = S.ref_counts(Path(v3root) / "b1" / "b1_dev" / "misses.csv.gz", [B])
        docs = sorted(M["lru", B])
        if not docs or not (base / f"B{B}").exists():
            continue
        lru = np.array([M["lru", B][d] for d in docs], float)
        bel = np.array([M["belady", B][d] for d in docs], float)
        pw = np.array([M["pow_norm_kth:1.0", B][d] for d in docs], float)
        full, _ = S.learned_counts(res, "dev")
        fm = full.get(("mlp_cls", B))
        full_v = np.array([fm[d] for d in docs], float) if fm else None
        idx = np.random.default_rng(0).integers(0, len(docs), (2000, len(docs)))
        G = lambda v, i=slice(None): (lru[i].sum() - v[i].sum()) / (lru[i].sum() - bel[i].sum())
        block = [f"**B = {B}**", "", "| cheap model | parameters | G [95 % CI] | Δ vs power law [CI] (docs better) | "
                 "Δ vs full M2-cls [CI] | ops / page / step |", "|---|---|---|---|---|---|"]
        cost = {}
        cp = base / "cost.csv"
        if cp.exists():
            for r in csv.DictReader(open(cp)):
                if int(r["B"]) == B:
                    cost[r["model"]] = float(r["ops_per_page"])
        for kind in ("lin", "mlp"):
            for k in (8, 16):
                tag = f"{kind}_k{k}"
                folds = sorted(base.glob(f"B{B}/fold*/{tag}"))
                if len(folds) != 7 or not all((f / "DONE").exists() for f in folds):
                    continue
                m = defaultdict(int)
                cols = defaultdict(int)
                npar = []
                for f in folds:
                    for r in csv.DictReader(open(f / "counts.csv")):
                        m[r["doc"]] += int(r["misses"])
                    lg = json.loads((f / "log.json").read_text())
                    npar.append(lg["n_params"])
                    for c in lg["cols"]:
                        cols[c] += 1
                v = np.array([m[d] for d in docs], float)
                gs = np.array([G(v, i) for i in idx])
                dp = gs - np.array([G(pw, i) for i in idx])
                row = dict(B=B, model=tag, G=G(v), G_lo=np.percentile(gs, 2.5), G_hi=np.percentile(gs, 97.5),
                           dG_pw=G(v) - G(pw), dG_pw_lo=np.percentile(dp, 2.5), dG_pw_hi=np.percentile(dp, 97.5),
                           docs_better_pw=int((v < pw).sum()), n_params=int(np.max(npar)),
                           cols=dict(sorted(cols.items(), key=lambda x: -x[1])))
                da = "—"
                if full_v is not None:
                    df = gs - np.array([G(full_v, i) for i in idx])
                    row.update(dG_full=G(v) - G(full_v), dG_full_lo=np.percentile(df, 2.5), dG_full_hi=np.percentile(df, 97.5))
                    da = f"{row['dG_full']:+.3f} [{row['dG_full_lo']:+.3f}, {row['dG_full_hi']:+.3f}]"
                rows.append(row)
                block.append(f"| {'logistic' if kind == 'lin' else 'MLP 32 hidden'}, top {k} columns | {row['n_params']} | "
                             f"{fmt(row['G'])} [{fmt(row['G_lo'])}, {fmt(row['G_hi'])}] | {row['dG_pw']:+.3f} "
                             f"[{row['dG_pw_lo']:+.3f}, {row['dG_pw_hi']:+.3f}] ({row['docs_better_pw']}/14) | {da} | "
                             f"{cost.get(tag, float('nan')):.0f} |")
        out += block + [""]
        for r in rows:
            if r["B"] == B and r["model"].endswith("k16") and r["model"].startswith("mlp"):
                out.append(f"Columns chosen at B = {B} (top 16, number of folds of 7): " +
                           ", ".join(f"`{c}` {n}" for c, n in r["cols"].items()) + "")
                out.append("")
    return "\n".join(out), rows


def rounds_md(allrows):
    names = ["gbdt", "mlp_reg", "mlp_cls", "gru_reg", "gru_cls", "set", "set_tie"]
    out = ["| model | corpus | B | round 0 (behaviour cloning on EMA) | round 1 | round 2 (result) |", "|---|---|---|---|---|---|"]
    by = {(r["corpus"], r["B"], r["method"], r["round"]): r for r in allrows}
    for c in ("dev", "8b_dev"):
        for B in (96, 128):
            for n in names:
                g = [by.get((c, B, n, k)) for k in (0, 1, 2)]
                if all(x is None for x in g):
                    continue
                out.append(f"| {S.LABEL.get(n, n)} | {S.CORPORA[c][0]} | {B} | " +
                           " | ".join("—" if x is None else fmt(x["G"]) for x in g) + " |")
    return "\n".join(out) + "\n"


def judgement(allrows, best2):
    """L5: a model counts when, on both models, ΔG vs power law > 0.03 and the CI lower bound > 0 (per budget)."""
    out = {}
    for B in (96, 128):
        res = {}
        for m in best2:
            rs = [r for r in allrows if r["B"] == B and r["round"] == 2 and r["method"] == m]
            got = {r["corpus"]: r for r in rs}
            ok = all(c in got and got[c]["dG_pw"] > 0.03 and got[c]["dG_lo"] > 0 for c in ("dev", "8b_dev"))
            res[m] = dict(ok=ok, **{c: dict(dG=round(got[c]["dG_pw"], 4), lo=round(got[c]["dG_lo"], 4),
                                            hi=round(got[c]["dG_hi"], 4)) for c in got})
        out[B] = res
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", default="results_learn")
    ap.add_argument("--out", default="results_learn/summary")
    ap.add_argument("--v3", default="results_v3")
    ap.add_argument("--best2", nargs=2, default=["mlp_cls", "gru_cls"])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    allrows = []
    for B in (96, 128):
        for c in S.CORPORA:
            for rnd in (0, 1, 2):
                for r in S.table(a.res, c, B, a.v3, rnd):
                    r["round"] = rnd
                    allrows.append(r)
    for B in (96, 128):
        (out / f"main_B{B}.md").write_text(main_table([r for r in allrows if r["round"] == 2], B))
    (out / "rounds.md").write_text(rounds_md(allrows))
    ab = ablation(a.res, a.v3)
    if ab:
        with open(out / "ablation.csv", "w", newline="") as f:
            w = csv.DictWriter(f, sorted({k for r in ab for k in r}))
            w.writeheader()
            w.writerows([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in ab])
        (out / "ablation.md").write_text(ablation_md(ab))
    (out / "judgement.json").write_text(json.dumps(judgement(allrows, a.best2), indent=1))
    cm, crow = cheap_md(a.res, a.v3)
    if crow:
        (out / "cheap.md").write_text(cm)
        (out / "cheap.json").write_text(json.dumps(crow, indent=1, default=float))
    print((out / "main_B96.md").read_text())
    print((out / "main_B128.md").read_text())
    print(json.dumps(judgement(allrows, a.best2), indent=1))


if __name__ == "__main__":
    main()
