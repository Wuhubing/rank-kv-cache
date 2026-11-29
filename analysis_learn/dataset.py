"""L1 dataset: replay tuning-trace documents and record every candidate of sampled eviction moments.

  python -m analysis_learn.dataset DATA_DIR --B 96 --out CACHE/dev/B96/r0 [--sample 0.1] [--procs 8]

Behaviour policy of round 0 is the score EMA (alpha 0.5, = kvpolicy ScoreEMA); later rounds (DAgger) are produced
by analysis_learn.run with the student as the behaviour policy. Each moment of the replay is kept with probability
`sample` (independently per moment, seeded by document and layer); every candidate of a kept moment is stored.
Labels (features.labels) come from the future of the same trace and are used only for training and evaluation.
One file per document: <out>/<doc index>.npz with X (float16, features.COLS), logd, in16, bel, mid, page, mom
(layer, t, n evicted, n candidates) and the replay counts of the layers replayed.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from analysis_learn import features as F


def doc_paths(data_dir):
    """The 14 tuning documents of one model, sorted by file name (the index is the document id used everywhere)."""
    return sorted(str(p) for p in Path(data_dir).glob("*.npz"))


def collect_doc(path, B, scorer=None, layers=None, sample=0.1, seed=0, doc=None):
    doc = doc or F.Doc(path)
    mom = []
    counts = F.replay(doc, B, scorer=scorer, layers=layers, collect=mom, sample=sample, seed=seed)
    d = F.pack(doc, mom)
    d["counts"] = np.array([[l, c["accesses"], c["misses"], c["compulsory"]] for l, c in counts.items()], np.int64)
    return d, doc


def save(path, d):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **d)
    os.replace(tmp, path)


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def concat(ds):
    """Concatenate datasets, renumbering moment ids so they stay unique."""
    out = {k: [] for k in ("X", "logd", "in16", "bel", "mid", "page", "mom", "keep")}
    base = 0
    for d in ds:
        for k in ("X", "logd", "in16", "bel", "page", "mom", "keep"):
            out[k].append(d[k])
        out["mid"].append(d["mid"] + base)
        base += len(d["mom"])
    return {k: np.concatenate(v) if k != "X" and k != "mom" else np.vstack(v) for k, v in out.items()}


def _job(a):
    path, B, out, sample, seed = a
    t0 = time.time()
    d, doc = collect_doc(path, B, sample=sample, seed=seed)
    save(out, d)
    return dict(doc=doc.rid, rows=int(len(d["logd"])), moments=int(len(d["mom"])), misses=int(d["counts"][:, 2].sum()),
                seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--B", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sample", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--docs", type=int, nargs="*")
    a = ap.parse_args()
    paths = doc_paths(a.data)
    idx = a.docs if a.docs else range(len(paths))
    jobs = [(paths[i], a.B, a.out / f"{i:02d}.npz", a.sample, a.seed + i) for i in idx]
    if a.procs == 1:                      # no pool: one process
        for j in jobs:
            print(json.dumps(_job(j)), flush=True)
        return
    with Pool(a.procs) as pool:
        for r in pool.imap_unordered(_job, jobs):
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
