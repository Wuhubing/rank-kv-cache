"""L5: a cheap version of the best large model, and its compute per candidate.

  python -m analysis_learn.cheap importance --B 128 --fold 0          # per fold, training documents only
  python -m analysis_learn.cheap fit --B 128 --fold 0 --k 8 --kind lin  # lin | mlp (one hidden layer, <= 1000 params)
  python -m analysis_learn.cheap cost                                  # operations per candidate, share of Quest + attention

importance: the fold's round-2 model of the best large model (M2 MLP, 16-step classification) is scored on 200 k rows of
its own training data (round-0 moments of the 12 training documents); each column is permuted in turn and the increase of
the binary cross-entropy on "selected within 16 steps" is its importance. The held-out documents are not used.
fit: the k most important columns of that fold; a logistic regression (`lin`, k + 1 parameters) or an MLP with one hidden
layer of 32 units (`mlp`, 32k + 65 parameters: 321 for k = 8, 577 for k = 16), trained with the same target on the same
round-0..2 data as the large model of the fold (no extra DAgger rounds), replayed in full on the held-out documents.
cost: operations per resident page and decode step for the chosen columns plus the model, against (a) Quest scoring and
(b) sparse attention per layer and step as in rkv-v4 B2 (4·P·H_q·d and 4·(16·K + 8)·H_q·d operations).
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from analysis_learn import dataset as D
from analysis_learn import features as F
from analysis_learn import run as RUN
from analysis_learn.models import Model

BEST = ("mlp", "cls", "mlp_cls")


def _paths(a):
    return Path(a.out) / BEST[2] / f"B{a.B}" / f"fold{a.fold}", Path(a.out) / "cheap" / f"B{a.B}" / f"fold{a.fold}"


def importance(a):
    base, out = _paths(a)
    out.mkdir(parents=True, exist_ok=True)
    held, val, train = RUN.split(14, a.fold)
    m = Model.loads((base / "model_r2.pkl").read_bytes())
    d = D.concat([D.load(Path(a.cache) / f"B{a.B}" / "r0" / f"{i:02d}.npz") for i in train])
    rng = np.random.default_rng(a.fold)
    idx = np.sort(rng.choice(len(d["logd"]), min(200_000, len(d["logd"])), replace=False))
    X = d["X"][idx].copy()
    y = d["in16"][idx].astype(np.float64)

    def bce(Xs):
        z = m.keep(Xs)
        return float(np.mean(np.logaddexp(0, z) - y * z))
    b0 = bce(X)
    imp = {}
    for c in m.cols:
        Xp = X.copy()
        Xp[:, c] = Xp[rng.permutation(len(Xp)), c]
        imp[F.COLS[c]] = bce(Xp) - b0
    rank = sorted(imp, key=lambda k: -imp[k])
    (out / "importance.json").write_text(json.dumps(dict(base_bce=b0, rows=int(len(idx)), train=train,
                                                         ranking=rank, importance=imp), indent=1))
    (out / "IMP_DONE").write_text("")


def fit(a):
    base, out = _paths(a)
    held, val, train = RUN.split(14, a.fold)
    for _ in range(120):                       # the fold's importance job may still be running
        if (out / "IMP_DONE").exists():
            break
        time.sleep(30)
    rank = json.loads((out / "importance.json").read_text())["ranking"]
    cols = [F.COLS.index(c) for c in rank[:a.k]]
    data = [D.load(Path(a.cache) / f"B{a.B}" / "r0" / f"{i:02d}.npz") for i in train]
    for r in (1, 2):
        data += [D.load(Path(a.cache) / BEST[2] / f"B{a.B}" / f"fold{a.fold}" / f"r{r}" / f"{i:02d}.npz") for i in train]
    agg = D.concat(data)
    del data
    hp = dict(hidden=32, depth=1) if a.kind == "mlp" else dict(hidden=1, depth=0)
    t0 = time.time()
    m = Model("mlp", "cls", hp, seed=2, cols=cols).fit(agg)
    del agg
    tag = f"{a.kind}_k{a.k}"
    o = out / tag
    o.mkdir(parents=True, exist_ok=True)
    with open(o / "counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "doc_idx", "doc", "layer", "accesses", "misses", "compulsory"])
        RUN.evaluate(D.doc_paths(a.data), held, a.B, m, 2, w, None)
    (o / "model.pkl").write_bytes(m.dumps())
    (o / "log.json").write_text(json.dumps(dict(cols=[F.COLS[c] for c in cols], hp=hp, n_params=m.n_params(),
                                                fit=m.log, seconds=round(time.time() - t0, 1)), indent=1))
    (o / "DONE").write_text("")


# ---------------------------------------------------------------------------------------------------------- cost
# Operations per resident page and step to produce each column (1 multiply-add = 2 operations; comparisons, gathers and
# stores of values the selector already produced count 1). Conventions follow C5 / rkv-v4 B2: z of a page = 3
# operations; EMA update = 3; normalised power-law state = 35.
def col_cost(name):
    if name == "z":
        return 3
    if name == "ema":
        return 3
    if name == "pw":
        return 35
    if name in ("age", "resid", "cnt"):
        return 2          # counter update + a log/table lookup
    if name == "lru":
        return 1          # rank among candidates from the existing LRU order
    if name.startswith(("zh", "sh")):
        return 1          # read one entry of a per-page ring buffer of past z / selection (store: 1 per step)
    if name.startswith(("xz", "xs", "xv")):
        return 1          # read another layer's z / selection of the page
    if name.startswith(("nz", "ns", "nv")):
        return 1
    if name.startswith(("nzm", "nsf")):
        return 2          # running mean over 8 steps: add new, subtract old
    return 0              # g4 globals: once per layer and step, shared by all pages


def cost(a):
    rows = []
    for B in (96, 128):
        for k in (8, 16):
            for kind in ("lin", "mlp"):
                logs = sorted((Path(a.out) / "cheap" / f"B{B}").glob(f"fold*/{kind}_k{k}/log.json"))
                if not logs:
                    continue
                per = []
                for lp in logs:
                    lg = json.loads(lp.read_text())
                    feat = sum(col_cost(c) for c in lg["cols"]) + 2 * k          # + standardisation (1 multiply-add)
                    model = 2 * k + 1 if kind == "lin" else 2 * 32 * k + 32 + 32 + 2 * 32 + 1   # MACs, bias, ReLU, output
                    per.append(feat + model)
                ops = float(np.mean(per))
                for name, (L, Hq, d) in {"Qwen3-0.6B": (28, 16, 128), "Qwen3-8B": (36, 32, 128)}.items():
                    for ctx in (16384, 32768):
                        P, K = ctx // 16, 64
                        qa = 4 * P * Hq * d + 4 * (16 * K + 8) * Hq * d
                        rows.append(dict(B=B, model=f"{kind}_k{k}", llm=name, context=ctx, ops_per_page=round(ops, 1),
                                         ops_per_layer_step=round(ops * B), quest_attn_per_layer_step=qa,
                                         share_pct=round(100 * ops * B / qa, 4)))
    out = Path(a.out) / "cheap" / "cost.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["importance", "fit", "cost"])
    ap.add_argument("--data", default="data/dev")
    ap.add_argument("--cache", default="cache/dev")
    ap.add_argument("--out", default="results_learn/dev")
    ap.add_argument("--B", type=int, default=128)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--kind", choices=["lin", "mlp"], default="lin")
    a = ap.parse_args()
    dict(importance=importance, fit=fit, cost=cost)[a.cmd](a)


if __name__ == "__main__":
    main()
