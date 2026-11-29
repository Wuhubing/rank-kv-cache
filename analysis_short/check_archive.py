"""S2 + S3: rebuild ordered top-64 from archived FP32 scores, then replay the
four policies with the independent simulator (analysis_short.refsim).

Inputs:  an L4 result directory (scores/NN.npz + original_manifest.json
         [+ by_layer.csv to compare against]) and optionally the historical
         short-trace zip (NN.jsonl, used as the second comparison column).
Outputs (under --out):
  topk_rows.csv     per document: rows checked, rows equal to stored ranking,
                    rows equal to historical trace, first mismatch
  by_layer.csv      doc, layer, policy, accesses, misses, compulsory, repeat_misses
  by_document.csv   repeat misses per document and policy (+ task, band)
  compare.csv       key-by-key comparison with the reference by_layer.csv
  check.json        totals, row counts and verdicts

Works on both the archived L4 packages and our re-collected packages
(same npz layout).  No code from the PR #10 branch is imported.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis_short.refsim import simulate, topk_from_scores  # noqa: E402

LABELS = {"lru": "LRU", "rank_ema": "rank EMA", "score": "current score",
          "score_ema": "score EMA", "belady": "Belady"}
PAGE, K, LAYERS = 16, 64, 28


def load_trace(zip_path, rid):
    """Historical ranked pages for one request: array (T, 28, 64) or None."""
    with ZipFile(zip_path) as z:
        for name in sorted(n for n in z.namelist() if n.endswith(".jsonl")):
            with z.open(name) as f:
                first = json.loads(f.readline())
            if first["request_id"] != rid:
                continue
            rows = [json.loads(line) for line in z.read(name).splitlines() if line.strip()]
            T = max(r["decode_step"] for r in rows) + 1
            a = np.full((T, LAYERS, K), -1, dtype=np.int64)
            for r in rows:
                if r["request_id"] != rid:
                    raise ValueError(f"mixed request ids in {name}")
                a[r["decode_step"], r["layer_id"]] = r["ranked_page_ids"]
            if (a < 0).any():
                raise ValueError(f"incomplete historical trace for {rid}")
            return a
    return None


def process(job):
    index, doc, npz_path, trace_zip, budgets, policies = job
    rid = doc["request_id"]
    with np.load(npz_path, allow_pickle=False) as z:
        if str(z["rid"]) != rid or int(z["prompt_tokens"]) != doc["prompt_tokens"]:
            raise ValueError(f"identity mismatch in {npz_path}")
        ranked = z["ranked"].astype(np.int64)
        scores = z["scores"]
        generated = z["generated"]
    if scores.dtype != np.float32:
        raise ValueError("scores not float32")
    T = ranked.shape[0]
    if ranked.shape != (T, LAYERS, K) or len(generated) != T + 1:
        raise ValueError(f"bad shapes in {npz_path}: {ranked.shape} gen {len(generated)}")
    hist = load_trace(trace_zip, rid) if trace_zip else None
    eq_store = eq_hist = 0
    first_store = first_hist = ""
    pos_store = pos_hist = 0
    overlap_hist = []
    for t in range(T):
        valid = (doc["prompt_tokens"] + t) // PAGE
        if not np.isnan(scores[t, :, valid:]).all():
            raise ValueError(f"scores beyond valid range at step {t}")
        for layer in range(LAYERS):
            rebuilt = topk_from_scores(scores[t, layer], valid, K)
            ok = np.array_equal(rebuilt, ranked[t, layer])
            eq_store += ok
            if not ok:
                pos_store += int((rebuilt != ranked[t, layer]).sum())
                if not first_store:
                    j = int(np.flatnonzero(rebuilt != ranked[t, layer])[0])
                    first_store = f"step {t} layer {layer} pos {j}"
            if hist is not None:
                if t < len(hist):
                    okh = np.array_equal(rebuilt, hist[t, layer])
                    overlap_hist.append(len(np.intersect1d(rebuilt, hist[t, layer])) / K)
                    if not okh:
                        pos_hist += int((rebuilt != hist[t, layer]).sum())
                else:
                    okh = False
                eq_hist += okh
                if not okh and not first_hist:
                    if t < len(hist):
                        j = int(np.flatnonzero(rebuilt != hist[t, layer])[0])
                        first_hist = f"step {t} layer {layer} pos {j}"
                    else:
                        first_hist = f"step {t} beyond historical trace ({len(hist)} steps)"
    rows_info = dict(doc=rid, steps=T, rows=T * LAYERS, equal_stored=eq_store,
                     first_mismatch_stored=first_store, positions_differ_stored=pos_store,
                     hist_steps=(len(hist) if hist is not None else ""),
                     equal_hist=(eq_hist if hist is not None else ""),
                     first_mismatch_hist=first_hist, positions_differ_hist=pos_hist,
                     set_overlap_hist=(round(float(np.mean(overlap_hist)), 6) if overlap_hist else ""))
    layer_rows = []
    for budget in budgets:
        for layer in range(LAYERS):
            for pol in policies:
                c = simulate(ranked[:, layer], scores[:, layer], budget, pol)
                if c["compulsory"] != len(np.unique(ranked[:, layer])):
                    raise AssertionError("compulsory mismatch")
                layer_rows.append(dict(doc=rid, budget=budget, layer=layer, policy=LABELS[pol],
                                       accesses=c["accesses"], misses=c["misses"],
                                       compulsory=c["compulsory"],
                                       repeat_misses=c["misses"] - c["compulsory"]))
    return index, rows_info, layer_rows


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def compare_by_layer(ours, ref_path, budget):
    ref = {}
    dups = 0
    with open(ref_path) as f:
        for r in csv.DictReader(f):
            key = (r["doc"], int(r["layer"]), r["policy"])
            dups += key in ref
            ref[key] = r
    mine = {(r["doc"], r["layer"], r["policy"]): r for r in ours
            if r["budget"] == budget and r["policy"] in {v for k, v in LABELS.items() if k != "belady"}}
    out, first = [], None
    for key in sorted(set(ref) | set(mine)):
        a, b = mine.get(key), ref.get(key)
        row = dict(doc=key[0], layer=key[1], policy=key[2], status="")
        if a is None or b is None:
            row["status"] = "missing_ours" if a is None else "missing_ref"
        else:
            diffs = [f for f in ("accesses", "misses", "compulsory", "repeat_misses")
                     if int(b[f]) != int(a[f])]
            row["status"] = "match" if not diffs else "differ:" + "|".join(diffs)
            for f in ("accesses", "misses", "compulsory", "repeat_misses"):
                row["ours_" + f] = a[f]
                row["ref_" + f] = b[f]
        if row["status"] != "match" and first is None:
            first = row
        out.append(row)
    return out, dict(ref_rows=len(ref), ours_rows=len(mine), ref_duplicates=dups,
                     matched=sum(r["status"] == "match" for r in out),
                     mismatched=sum(r["status"] != "match" for r in out), first_difference=first)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result_dir", type=Path)
    ap.add_argument("--split", choices=["development", "heldout"], required=True)
    ap.add_argument("--trace-zip", type=Path)
    ap.add_argument("--reference-by-layer", type=Path)
    ap.add_argument("--budgets", default="128")
    ap.add_argument("--policies", default="lru,rank_ema,score,score_ema")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.workers > 8:
        raise SystemExit("at most 8 workers on wulab2")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.result_dir / "original_manifest.json").read_text())
    docs = manifest[args.split]
    ids = [d["request_id"] for d in docs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate document ids")
    if args.split == "heldout" and set(ids) & set(manifest["reserved_development_ids"]):
        raise ValueError("held-out overlaps development")
    budgets = [int(b) for b in args.budgets.split(",")]
    policies = args.policies.split(",")
    jobs = [(i, d, args.result_dir / "scores" / f"{i:02d}.npz", args.trace_zip, budgets, policies)
            for i, d in enumerate(docs, 1)]
    results = []
    with ProcessPoolExecutor(args.workers) as ex:
        for res in ex.map(process, jobs):
            results.append(res)
            print(f"{res[0]}/{len(docs)} {res[1]['doc']} rows={res[1]['rows']} "
                  f"eq_stored={res[1]['equal_stored']} eq_hist={res[1]['equal_hist']}", flush=True)
    results.sort(key=lambda r: r[0])
    topk = [r[1] for r in results]
    layers = [row for r in results for row in r[2]]
    write_csv(args.out / "topk_rows.csv", topk)
    write_csv(args.out / "by_layer.csv", layers)
    per_doc = []
    for d in docs:
        for budget in budgets:
            rec = dict(doc=d["request_id"], task=d["request_id"].split("/")[0],
                       band=d["length_band_start"], budget=budget)
            for pol in policies:
                rec[LABELS[pol]] = sum(r["repeat_misses"] for r in layers
                                       if r["doc"] == d["request_id"] and r["budget"] == budget
                                       and r["policy"] == LABELS[pol])
            per_doc.append(rec)
    write_csv(args.out / "by_document.csv", per_doc)
    totals = {f"B{b}": {LABELS[p]: sum(r["repeat_misses"] for r in layers
                                       if r["budget"] == b and r["policy"] == LABELS[p])
                        for p in policies} for b in budgets}
    summary = dict(result_dir=str(args.result_dir), split=args.split, documents=len(docs),
                   rows=sum(t["rows"] for t in topk),
                   rows_equal_stored=sum(t["equal_stored"] for t in topk),
                   rows_equal_hist=(sum(int(t["equal_hist"]) for t in topk) if args.trace_zip else None),
                   mean_set_overlap_hist=(float(np.mean([t["set_overlap_hist"] for t in topk]))
                                          if args.trace_zip else None),
                   repeat_misses=totals, by_layer_rows=len(layers))
    if args.reference_by_layer:
        cmp_rows, cmp = compare_by_layer(layers, args.reference_by_layer, 128)
        write_csv(args.out / "compare.csv", cmp_rows)
        summary["compare_by_layer"] = cmp
    (args.out / "check.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
