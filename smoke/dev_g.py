"""ARIS smoke test: recompute dev G of score-EMA at B=96 with the existing simulator.

Uses efficient_dev.run_doc (the same per-doc x layer simulation behind misses.csv) restricted to
lru, belady and the EMA family {0.3,0.5,0.7,0.9} at one budget, then the same LODO choice and the
same pooled G / document-clustered bootstrap as efficient_dev.main step 6.
CPU only. Run from the repo root:
  python smoke/dev_g.py DEV_TRACES --out OUT --procs 8 --B 96
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import efficient_dev as ed  # noqa: E402
import kvpolicy as kp  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("traces", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--B", type=int, default=ed.PRIMARY, choices=[ed.PRIMARY])  # reference is B=96 only
    ap.add_argument("--split", type=Path, default=Path(__file__).resolve().parents[1] / "splits/longctx_v1.json")
    args = ap.parse_args()
    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.traces.glob("*.npz"))
    dev = sorted(p["rid"] for p in json.loads(args.split.read_text())["prompts"] if p["split"] == "dev")
    shapes = {}
    for p in paths:  # preflight: embedded rids must be exactly the 14 dev rids; ranked must be [T, 28, 64] full
        R, S, rid = kp.load(p)
        if R.shape[1:] != (28, 64) or (R < 0).any():
            sys.exit(f"{p}: ranked shape {R.shape} or padding is not [T, 28, 64] with 64 valid selections")
        shapes[rid] = int(R.shape[0])
    if sorted(shapes) != dev or len(paths) != len(dev):
        sys.exit(f"trace rids do not equal the {len(dev)} dev rids of {args.split}")
    ema = list(ed.FAMILIES["ema"])
    configs = ["lru", "belady"] + ema
    jobs = [(str(p), [c], [args.B]) for p in paths for c in configs]
    with Pool(args.procs) as pool:
        rows = [r for part in pool.imap_unordered(ed.run_doc, jobs) for r in part]
    rows.sort()
    ed.write(args.out / "misses.csv", ["doc", "layer", "config", "B", "accesses", "misses", "compulsory"], rows)

    M = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))  # M[config][doc] = [acc, miss, comp]
    for doc, _l, cfg, _B, a, m, c in rows:
        x = M[cfg][doc]
        x[0] += a; x[1] += m; x[2] += c
    docs = sorted(M["lru"])
    miss = lambda c, d: M[c][d][1]  # noqa: E731

    lodo, chosen = {}, {}
    for held in docs:
        train = [d for d in docs if d != held]
        best = min(ema, key=lambda c: (sum(miss(c, d) for d in train), c))  # same tie rule as efficient_dev
        chosen[held], lodo[held] = best, miss(best, held)

    lru = [miss("lru", d) for d in docs]
    opt = [miss("belady", d) for d in docs]
    A = sum(M["lru"][d][0] for d in docs)

    def summarize(pol):
        g = (sum(lru) - sum(pol)) / (sum(lru) - sum(opt)) if sum(lru) != sum(opt) else float("nan")
        lo, hi = kp.bootstrap(lru, pol, opt)
        return dict(G=g, G_lo=float(lo), G_hi=float(hi), misses=sum(pol), miss_rate=sum(pol) / A,
                    docs_better_than_lru=sum(p < l for p, l in zip(pol, lru)))

    res = dict(
        B=args.B, K=64, n_docs=len(docs), docs=docs, steps=shapes, accesses=A,
        lru=dict(misses=sum(lru), miss_rate=sum(lru) / A),
        belady=dict(misses=sum(opt), miss_rate=sum(opt) / A),
        ema_lodo=summarize([lodo[d] for d in docs]),
        lodo_chosen=chosen,
        ema_fixed={c: summarize([miss(c, d) for d in docs]) for c in ema},
        reference=dict(G=0.279, source="README §6/§8, docs/STATUS_REPORT.md §9.4, docs/results/longctx_dev/summary.csv"),
        wall_seconds=time.time() - t0,
    )
    # Primary comparison: fixed alpha=0.5 (the plan's question); LODO is secondary.
    res["primary"] = dict(config="ema:0.5", **res["ema_fixed"]["ema:0.5"])
    res["diff_vs_reference"] = res["primary"]["G"] - 0.279
    res["within_tolerance_0.01"] = abs(res["diff_vs_reference"]) <= 0.01
    res["lodo_diff_vs_reference"] = res["ema_lodo"]["G"] - 0.279
    (args.out / "dev_g.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("B", "n_docs", "lru", "belady", "primary", "diff_vs_reference",
                                          "within_tolerance_0.01", "ema_lodo", "lodo_chosen", "wall_seconds")}, indent=1))


if __name__ == "__main__":
    main()
