"""L3 tables: learned models next to the existing rows, per budget, with document-bootstrap CIs.

  python -m analysis_learn.summary --res results_learn --out results_learn/summary

Rows: LRU, score EMA (alpha 0.5), normalised power law (gamma 1), 13-feature linear and boosted trees of
analysis_v3.learn (DAgger, LODO), M1-M4 of this task (round 2, 7 folds) and the offline optimum. Reference counts come
from results_v3/b1/b1_{dev,8b}/misses.csv.gz and results_v3/learn/{linear,gbdt}_{dev,8b}/learned.csv (same tuning
documents, same replay). Per cell:
  rd   repeat-miss reduction vs LRU   (LRU - pol) / (LRU - compulsory), summed over documents (main table)
  G    gap filled                     (LRU - pol) / (LRU - offline optimum)
CIs: 2000 resamples of the 14 documents with replacement (numpy default_rng(0)), percentile 2.5/97.5. Paired
difference to the power law: dG = G(model) - G(power law) on the same resample; `docs_better` counts documents with
fewer misses than the power law.
"""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CORPORA = {"dev": ("Qwen3-0.6B", "b1_dev", "dev"), "8b_dev": ("Qwen3-8B", "b1_8b", "8b")}
REF = {"lru": "LRU", "ema_z:0.5": "score EMA (α 0.5)", "pow_norm_kth:1.0": "normalised power law (γ 1)",
       "belady": "offline optimum"}
LEARN = {"mlp_reg": "M2 MLP (regression)", "mlp_cls": "M2 MLP (16-step classification)",
         "gbdt": "M1 boosted trees (all groups)", "gru_reg": "M3 GRU (regression)", "gru_cls": "M3 GRU (classification)",
         "set": "M4 candidate-set Transformer (rank)", "set_tie": "M4 candidate-set Transformer (rank, tie-aware)"}
ORDER = ["lru", "ema_z:0.5", "pow_norm_kth:1.0", "v3_linear", "v3_gbdt", "gbdt", "mlp_reg", "mlp_cls", "gru_reg",
         "gru_cls", "set", "set_tie", "belady"]
LABEL = dict(REF, **LEARN, v3_linear="13-feature linear (v3, DAgger)", v3_gbdt="boosted trees (v3, 15 features)")


def ref_counts(b1, Bs):
    M = defaultdict(lambda: defaultdict(int))
    C = defaultdict(lambda: defaultdict(int))
    with gzip.open(b1, "rt") as f:
        for r in csv.DictReader(f):
            if r["config"] in REF and int(r["B"]) in Bs:
                M[r["config"], int(r["B"])][r["doc"]] += int(r["misses"])
                if r["config"] == "lru":
                    C[int(r["B"])][r["doc"]] += int(r["compulsory"])
    return M, C


def learned_counts(res, corpus, rnd=2):
    """{(name, B): {doc: misses}} for complete runs (every fold DONE) of this task."""
    out, info = {}, {}
    base = Path(res) / corpus
    if not base.exists():
        return out, info
    for mdir in sorted(base.iterdir()):
        if not mdir.is_dir() or mdir.name in ("ablation", "summary"):
            continue
        for bdir in sorted(mdir.glob("B*")):
            folds = sorted(bdir.glob("fold*"))
            if len(folds) != 7 or not all((f / "DONE").exists() for f in folds):
                continue
            m = defaultdict(int)
            for f in folds:
                for r in csv.DictReader(open(f / "counts.csv")):
                    if int(r["round"]) == rnd:
                        m[r["doc"]] += int(r["misses"])
            out[mdir.name, int(bdir.name[1:])] = dict(m)
            info[mdir.name, int(bdir.name[1:])] = [json.loads((f / "hp.json").read_text())["chosen"] for f in folds]
    return out, info


def v3_counts(learn_dir):
    out = defaultdict(dict)
    p = Path(learn_dir) / "learned.csv"
    if p.exists():
        for r in csv.DictReader(open(p)):
            out[int(r["B"])][r["doc"]] = int(r["misses_dagger"])
    return out


def table(res, corpus, B, v3root="results_v3", rnd=2, extra=None):
    """Rows for one corpus and budget: list of dicts (method, rd, rd CI, G, G CI, dG vs power law, CI, docs_better)."""
    _, b1, tag = CORPORA[corpus]
    M, C = ref_counts(Path(v3root) / "b1" / b1 / "misses.csv.gz", [B])
    docs = sorted(M["lru", B])
    if not docs:
        return []
    learned, _ = learned_counts(res, corpus, rnd)
    rows = {k: [M[k, B][d] for d in docs] for k in REF}
    for k, name in (("v3_linear", "linear"), ("v3_gbdt", "gbdt")):
        v = v3_counts(Path(v3root) / "learn" / f"{name}_{tag}")[B]
        if len(v) == len(docs):
            rows[k] = [v[d] for d in docs]
    for (name, b), m in learned.items():
        if b == B and set(m) == set(docs):
            rows[name] = [m[d] for d in docs]
    for name, m in (extra or {}).items():
        if set(m) == set(docs):
            rows[name] = [m[d] for d in docs]
    A = {k: np.array(v, float) for k, v in rows.items()}
    comp = np.array([C[B][d] for d in docs], float)
    lru, bel, pw = A["lru"], A["belady"], A["pow_norm_kth:1.0"]
    idx = np.random.default_rng(0).integers(0, len(docs), (2000, len(docs)))

    def G(v, i=slice(None)):
        return (lru[i].sum() - v[i].sum()) / (lru[i].sum() - bel[i].sum())

    def RD(v, i=slice(None)):
        return (lru[i].sum() - v[i].sum()) / (lru[i].sum() - comp[i].sum())
    out = []
    keys = [k for k in ORDER if k in A] + sorted(k for k in A if k not in ORDER)
    for k in keys:
        v = A[k]
        gs = np.array([G(v, i) for i in idx])
        rds = np.array([RD(v, i) for i in idx])
        dg = gs - np.array([G(pw, i) for i in idx])
        out.append(dict(corpus=corpus, B=B, method=k, label=LABEL.get(k, k), misses=int(v.sum()),
                        rd=RD(v), rd_lo=np.percentile(rds, 2.5), rd_hi=np.percentile(rds, 97.5),
                        G=G(v), G_lo=np.percentile(gs, 2.5), G_hi=np.percentile(gs, 97.5),
                        dG_pw=G(v) - G(pw), dG_lo=np.percentile(dg, 2.5), dG_hi=np.percentile(dg, 97.5),
                        docs_better_pw=int((v < pw).sum()), n_docs=len(docs)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", default="results_learn")
    ap.add_argument("--out", default="results_learn/summary")
    ap.add_argument("--v3", default="results_v3")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    allrows = []
    for B in (96, 128):
        for corpus in CORPORA:
            for rnd in (0, 1, 2):
                rows = table(a.res, corpus, B, a.v3, rnd)
                for r in rows:
                    r["round"] = rnd
                allrows += rows
    fields = ["corpus", "B", "round", "method", "label", "misses", "rd", "rd_lo", "rd_hi", "G", "G_lo", "G_hi",
              "dG_pw", "dG_lo", "dG_hi", "docs_better_pw", "n_docs"]
    with open(out / "all.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for r in allrows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for B in (96, 128):
        print(f"\nB={B} (round 2): repeat-miss reduction vs LRU | G [CI] | dG vs power law [CI] (docs better)")
        for r in allrows:
            if r["B"] == B and r["round"] == 2:
                print(f"{r['corpus']:7s} {r['label']:40s} rd {r['rd']:.3f}  G {r['G']:.3f} [{r['G_lo']:.3f}, "
                      f"{r['G_hi']:.3f}]  dG {r['dG_pw']:+.3f} [{r['dG_lo']:+.3f}, {r['dG_hi']:+.3f}] "
                      f"({r['docs_better_pw']}/{r['n_docs']})")


if __name__ == "__main__":
    main()
