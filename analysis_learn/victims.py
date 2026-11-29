"""Victim quality of each model on its own held-out replay (pred_r2.csv.gz: 2 % of held-out eviction moments).

  python -m analysis_learn.victims --res results_learn --out results_learn/summary/victims.csv

Per moment, n = number of the offline optimum's victims (belady column); the model's victims are the n lowest keep.
Reported per (corpus, model, B), pooled over folds: agreement with the optimum's victims, share of the model's victims
selected again within 16 steps ("premature"), the same share for the optimum's victims, and the mean label
log1p(min(next-use distance, 1024)) of both victim sets.
"""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np


def moments(path):
    rows = defaultdict(list)
    with gzip.open(path, "rt") as f:
        for r in csv.DictReader(f):
            rows[r["doc_idx"], r["layer"], r["t"]].append((float(r["keep"]), float(r["logd"]), int(r["in16"]),
                                                           int(r["belady"])))
    return rows.values()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", default="results_learn")
    ap.add_argument("--out", default="results_learn/summary/victims.csv")
    a = ap.parse_args()
    out = []
    for corpus in ("dev", "8b_dev"):
        base = Path(a.res) / corpus
        if not base.exists():
            continue
        for mdir in sorted(p for p in base.iterdir() if p.is_dir() and p.name not in ("ablation", "summary")):
            for bdir in sorted(mdir.glob("B*")):
                files = sorted(bdir.glob("fold*/pred_r2.csv.gz"))
                if len(files) != 7:
                    continue
                agree = prem = prem_opt = ld = ld_opt = nv = nm = 0
                for f in files:
                    for m in moments(f):
                        a_ = np.array(m)
                        n = int(a_[:, 3].sum())
                        if n == 0:
                            continue
                        ch = np.argsort(a_[:, 0], kind="stable")[:n]
                        opt = a_[:, 3] == 1
                        agree += int(opt[ch].sum())
                        prem += int(a_[ch, 2].sum())
                        prem_opt += int(a_[opt, 2].sum())
                        ld += float(a_[ch, 1].sum())
                        ld_opt += float(a_[opt, 1].sum())
                        nv += n
                        nm += 1
                out.append(dict(corpus=corpus, model=mdir.name, B=int(bdir.name[1:]), moments=nm, victims=nv,
                                agreement=round(agree / nv, 4), premature=round(prem / nv, 4),
                                premature_opt=round(prem_opt / nv, 4), logd=round(ld / nv, 3),
                                logd_opt=round(ld_opt / nv, 3)))
                print(out[-1], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
