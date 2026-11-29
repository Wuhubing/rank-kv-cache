"""L2/L4 fold jobs: hyperparameter choice, DAgger and held-out replay for one (corpus, model, budget, fold).

  python -m analysis_learn.run fold --data data/dev --cache CACHE/dev --out results_learn/dev --B 96 \
      --model mlp --target reg --fold 0 [--groups g0 g1 g2 g3 g4] [--h 64]
  python -m analysis_learn.run ablate --data data/dev --cache CACHE/dev --out results_learn/dev --B 96 \
      --model mlp --target reg --fold 0 --groups g0 g2 --tag no_g1

Folds: the 14 documents sorted by file name; fold k (k = 0..6) holds out documents k and k+7. The held-out documents
enter nothing but the final replay. Inside the 12 training documents, documents of fold (k+1) mod 7 are the inner
validation split used once (round 0) to choose one point of models.GRIDS by `agreement`; the model is then refitted on
all 12 training documents.
DAgger: round 0 trains on the score-EMA replays (dataset.py cache, <cache>/B<B>/r0); round r = 1, 2 replays the 12
training documents with the round r-1 model as the behaviour policy (same moment sampling) and adds those moments.
The held-out documents are replayed in full (every layer, every eviction, no sampling) after rounds 0, 1, 2; the
round-2 replay is the result (fixed in advance; rounds 0 and 1 are reported for information).
Ablation (L4): trains on the round-0..2 data of the full model's fold (no new DAgger rounds), with the same
hyperparameter point, and replays the held-out documents in full.
Outputs under <out>/<model>[_<target>]/B<B>/fold<k>/: counts.csv (per round, document, layer), hp.json, log.json,
model_r2.pkl, pred_r2.csv.gz (2 % of held-out moments: keep and labels).
"""
import argparse
import csv
import gzip
import json
import os
import time
from pathlib import Path

import numpy as np

from analysis_learn import dataset as D
from analysis_learn import features as F
from analysis_learn.models import ALL, GRIDS, Model, agreement

NFOLD = 7
SAMPLE = 0.1
PRED_SAMPLE = 0.02


def split(n_docs, fold):
    half = n_docs // 2
    held = [fold, fold + half]
    v = (fold + 1) % NFOLD
    val = [v, v + half]
    train = [i for i in range(n_docs) if i not in held]
    return held, val, train


def name_of(model, target):
    if model == "set":
        return "set_tie" if target == "tie" else "set"
    return model if model == "gbdt" and target == "reg" else f"{model}_{target}"


def model_target(model, target):
    if model == "set":
        return "ranktie" if target == "tie" else "rank"
    return target


def stop_requested():
    return os.path.exists("/data/weibing/projects/rank-kv-cache/STOP")


def evaluate(paths, held, B, model, rnd, writer, pred_rows):
    for i in held:
        doc = F.Doc(paths[i])
        mom = []
        counts = F.replay(doc, B, scorer=model.scorer(), collect=mom, sample=PRED_SAMPLE, seed=10_000 + i)
        for l, c in counts.items():
            writer.writerow([rnd, i, doc.rid, l, c["accesses"], c["misses"], c["compulsory"]])
        if pred_rows is not None:
            d = F.pack(doc, mom)
            for j in range(len(d["logd"])):
                l, t = d["mom"][d["mid"][j], :2]
                pred_rows.append([i, l, t, d["page"][j], round(float(d["keep"][j]), 5), round(float(d["logd"][j]), 4),
                                  d["in16"][j], d["bel"][j]])
        del doc


def fold_job(a):
    paths = D.doc_paths(a.data)
    held, val, train = split(len(paths), a.fold)
    name = name_of(a.model, a.target)
    out = Path(a.out) / name / f"B{a.B}" / f"fold{a.fold}"
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache)
    log = dict(start=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), held=held, val=val, train=train,
               docs=[Path(p).name for p in paths], sample=SAMPLE, groups=list(a.groups), h=a.h)
    t0 = time.time()
    r0 = {i: D.load(cache / f"B{a.B}" / "r0" / f"{i:02d}.npz") for i in train}
    tr10 = D.concat([r0[i] for i in train if i not in val])
    va = D.concat([r0[i] for i in val])
    target = model_target(a.model, a.target)
    grid = []
    for hp in GRIDS[a.model]:
        m = Model(a.model, target, hp, a.groups, a.h, seed=0).fit(tr10, cap_scale=1 / 3)
        grid.append(dict(hp=hp, agreement=agreement(m.keep_batched(va), va), fit=m.log[-1]))
        print(name, a.B, a.fold, "grid", grid[-1], flush=True)
    del tr10, va
    best = max(grid, key=lambda g: g["agreement"])["hp"]
    (out / "hp.json").write_text(json.dumps(dict(grid=grid, chosen=best), indent=1))
    data = [r0[i] for i in train]
    del r0
    fcounts = open(out / "counts.csv", "w", newline="")
    w = csv.writer(fcounts)
    w.writerow(["round", "doc_idx", "doc", "layer", "accesses", "misses", "compulsory"])
    log["rounds"] = []
    for rnd in range(3):
        if stop_requested():
            raise SystemExit("STOP file present")
        agg = D.concat(data)
        m = Model(a.model, target, best, a.groups, a.h, seed=rnd).fit(agg)
        rows_train = int(len(agg["logd"]))
        del agg
        preds = [] if rnd == 2 else None
        evaluate(paths, held, a.B, m, rnd, w, preds)
        fcounts.flush()
        info = dict(round=rnd, train_rows=rows_train, fit=m.log, n_params=m.n_params(),
                    seconds=round(time.time() - t0, 1))
        if rnd < 2:
            cdir = cache / name / f"B{a.B}" / f"fold{a.fold}" / f"r{rnd + 1}"
            for i in train:
                d, _ = D.collect_doc(paths[i], a.B, scorer=m.scorer(), sample=SAMPLE, seed=1000 * (rnd + 1) + i)
                D.save(cdir / f"{i:02d}.npz", d)
                data.append(d)
            info["rollout_seconds"] = round(time.time() - t0, 1)
        else:
            (out / "model_r2.pkl").write_bytes(m.dumps())
            with gzip.open(out / "pred_r2.csv.gz", "wt", newline="") as f:
                pw = csv.writer(f)
                pw.writerow(["doc_idx", "layer", "t", "page", "keep", "logd", "in16", "belady"])
                pw.writerows(preds)
        log["rounds"].append(info)
        print(name, a.B, a.fold, "round", rnd, json.dumps(info), flush=True)
        (out / "log.json").write_text(json.dumps(log, indent=1))
    fcounts.close()
    log["end"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    log["seconds"] = round(time.time() - t0, 1)
    (out / "log.json").write_text(json.dumps(log, indent=1))
    (out / "DONE").write_text("")


def ablate_job(a):
    """Train a group subset on the full model's round-0..2 data of this fold and replay the held-out documents."""
    paths = D.doc_paths(a.data)
    held, val, train = split(len(paths), a.fold)
    name = name_of(a.model, a.target)
    base = Path(a.out) / name / f"B{a.B}" / f"fold{a.fold}"
    out = Path(a.out) / "ablation" / name / f"B{a.B}" / a.tag / f"fold{a.fold}"
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache)
    best = json.loads((base / "hp.json").read_text())["chosen"]
    data = [D.load(cache / f"B{a.B}" / "r0" / f"{i:02d}.npz") for i in train]
    for r in (1, 2):
        data += [D.load(cache / name / f"B{a.B}" / f"fold{a.fold}" / f"r{r}" / f"{i:02d}.npz") for i in train]
    target = model_target(a.model, a.target)
    t0 = time.time()
    agg = D.concat(data)
    del data
    m = Model(a.model, target, best, a.groups, a.h, seed=2).fit(agg)
    del agg
    with open(out / "counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "doc_idx", "doc", "layer", "accesses", "misses", "compulsory"])
        evaluate(paths, held, a.B, m, 2, w, None)
    (out / "log.json").write_text(json.dumps(dict(groups=list(a.groups), h=a.h, hp=best, fit=m.log,
                                                  n_params=m.n_params(), seconds=round(time.time() - t0, 1)),
                                             indent=1))
    (out / "DONE").write_text("")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fold", "ablate", "importance", "cheapfit"],
                    help="importance / cheapfit: analysis_learn.cheap (L5), run through this module so the queue counts them")
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, required=True)
    ap.add_argument("--model", choices=sorted(GRIDS), required=True)
    ap.add_argument("--target", choices=["reg", "cls", "tie"], default="reg", help="tie: M4 with tie-aware targets")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--groups", nargs="+", default=list(ALL))
    ap.add_argument("--h", type=int, default=F.H)
    ap.add_argument("--tag", default="")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--kind", choices=["lin", "mlp"], default="lin")
    a = ap.parse_args()
    if a.cmd in ("importance", "cheapfit"):
        from analysis_learn import cheap
        return (cheap.importance if a.cmd == "importance" else cheap.fit)(a)
    (fold_job if a.cmd == "fold" else ablate_job)(a)


if __name__ == "__main__":
    main()
