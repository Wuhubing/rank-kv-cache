"""Compare two collections of the same documents (our RTX 6000 Ada re-collection
vs the archived L4 package): generated tokens, ordered top-64 rows, scores.

Per document reports the first generated-token divergence, the first ordered
top-64 row that differs (step, layer, position), the share of identical rows
(overall and before the first token divergence), the mean set overlap of the
selected pages, and the max |score difference| over the steps both runs share
before the first token divergence.  The two collections are only compared,
never pooled.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def compare_doc(a_path, b_path):
    with np.load(a_path) as a, np.load(b_path) as b:
        if str(a["rid"]) != str(b["rid"]):
            raise ValueError("different documents")
        ga, gb = a["generated"], b["generated"]
        ra, rb = a["ranked"].astype(np.int64), b["ranked"].astype(np.int64)
        sa, sb = a["scores"], b["scores"]
        rid = str(a["rid"])
    n = min(len(ga), len(gb))
    tok_div = next((i for i in range(n) if ga[i] != gb[i]), None)
    if tok_div is None and len(ga) != len(gb):
        tok_div = n
    T = min(len(ra), len(rb))
    eq = np.all(ra[:T] == rb[:T], axis=2)  # (T, 28)
    first_row = ""
    bad = np.argwhere(~eq)
    if len(bad):
        t, l = map(int, bad[0])
        j = int(np.flatnonzero(ra[t, l] != rb[t, l])[0])
        first_row = f"step {t} layer {l} pos {j}"
    # decode step t consumes generated[t]; rows up to step tok_div-1 share all inputs
    shared = T if tok_div is None else min(T, tok_div)
    overlap = np.mean([len(np.intersect1d(ra[t, l], rb[t, l])) / ra.shape[2]
                       for t in range(T) for l in range(ra.shape[1])])
    if shared:
        P = min(sa.shape[2], sb.shape[2])
        d = np.abs(sa[:shared, :, :P].astype(np.float64) - sb[:shared, :, :P].astype(np.float64))
        maxdiff = float(np.nanmax(d))
    else:
        maxdiff = float("nan")
    return dict(doc=rid, steps_a=len(ra), steps_b=len(rb), tokens_a=len(ga), tokens_b=len(gb),
                first_token_divergence=("" if tok_div is None else tok_div),
                rows=int(T * ra.shape[1]), rows_equal=int(eq.sum()),
                rows_equal_frac=float(eq.mean()),
                rows_before_token_div=int(shared * ra.shape[1]),
                rows_equal_before_token_div=int(eq[:shared].sum()),
                first_row_difference=first_row, mean_set_overlap=float(overlap),
                max_abs_score_diff_shared=maxdiff)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ours", type=Path, help="dir with scores/NN.npz")
    ap.add_argument("theirs", type=Path, help="dir with scores/NN.npz")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = []
    for p in sorted((args.ours / "scores").glob("*.npz")):
        q = args.theirs / "scores" / p.name
        if q.exists():
            rows.append(dict(index=p.stem, **compare_doc(p, q)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tot = dict(documents=len(rows), rows=sum(r["rows"] for r in rows),
               rows_equal=sum(r["rows_equal"] for r in rows),
               identical_generation=sum(r["first_token_divergence"] == "" for r in rows),
               mean_set_overlap=float(np.mean([r["mean_set_overlap"] for r in rows])))
    tot["rows_equal_frac"] = tot["rows_equal"] / tot["rows"]
    args.out.with_suffix(".json").write_text(json.dumps(dict(total=tot, documents=rows), indent=2))
    print(json.dumps(tot, indent=2))
    for r in rows:
        print(r["index"], r["doc"][:40], "tokdiv", r["first_token_divergence"], "first_row", r["first_row_difference"],
              f"eq {r['rows_equal']}/{r['rows']}", f"overlap {r['mean_set_overlap']:.4f}",
              f"maxdiff {r['max_abs_score_diff_shared']:.3g}")


if __name__ == "__main__":
    main()
