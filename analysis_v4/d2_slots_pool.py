"""D2 step 1 for the pool (CPU, dev documents only): the fewest slots per sequence with which the single-request pool (frozen
P4 rule) matches uniform LRU's total misses at the target budget, read from the G1 precompute file. Adds B_pi["pool"] to a
slots file written by analysis_v4.d2_slots.

  python -m analysis_v4.d2_slots_pool results_v4/g1_cross_request_pool/06b/precompute.pkl \
      --slots results_4090/d2_slots_06b/slots_B128.json --target-b 128 [--dry-run]

This is how the 8B value in results_v4/d2_memory_batch/slots/slots_B128.json (116 per layer, 4176 per sequence) was obtained;
tests/test_run4090.py re-derives it when the 8B precompute file is available. Rule:
- target = sum over the precompute documents (14 dev documents, full length) of uniform LRU's misses at --target-b per layer;
- candidates b = analysis_v4.g1_pool.GRID_U (64..128, step 4), pool total = layers x b, the frozen P4 parameters of the
  target budget (splits/heldout_frozen_v3.json): for target 128 the "pool1_128" entries (b <= 96) and "pool1" (b > 96, which
  already use the 128 parameters); for target 96 the "pool1" entries with b <= 96;
- B_pi = the smallest such b whose total misses are <= target (nothing is chosen on test documents).
"""
import argparse
import json
import pickle
from pathlib import Path

GRID_U = list(range(64, 129, 4))     # = analysis_v4.g1_pool.GRID_U (kept here so this file needs no numpy at import)


def pool_bpi(pre, target_b):
    docs = pre["docs"]
    L = docs[0][0]["L"]
    target = int(sum(int(c["lru", target_b][-1]) for _, c in docs))
    rows = []
    for b in GRID_U:
        if target_b == 128:
            key = ("pool1_128", b) if b <= 96 else ("pool1", b)
        else:
            if b > 96:
                continue
            key = ("pool1", b)
        if key not in docs[0][1]:
            continue
        m = int(sum(int(c[key][-1]) for _, c in docs))
        rows.append(dict(nominal_B=b, slots_per_seq=L * b, misses=m, meets=m <= target))
    ok = [r for r in rows if r["meets"]]
    best = min(ok, key=lambda r: r["slots_per_seq"]) if ok else None
    return dict(layers=L, target=target, docs=len(docs), rows=rows, best=best)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("precompute", type=Path)
    ap.add_argument("--slots", type=Path, required=True, help="slots json from analysis_v4.d2_slots (updated in place)")
    ap.add_argument("--target-b", type=int, default=128, choices=[96, 128])
    ap.add_argument("--dry-run", action="store_true", help="print, do not write")
    a = ap.parse_args(argv)
    pre = pickle.load(open(a.precompute, "rb"))
    r = pool_bpi(pre, a.target_b)
    sl = json.loads(a.slots.read_text())
    assert sl["target_lru_B"] == a.target_b, "slots file is for another target budget"
    assert sl["layers"] == r["layers"], "layer count differs between slots file and precompute"
    if r["target"] != sl["lru_misses"]:
        print(f"note: LRU target from precompute {r['target']} != slots file {sl['lru_misses']} (truncation / doc set?)")
    print(json.dumps(dict(target=r["target"], best=r["best"]), indent=1))
    if r["best"] is None:
        print("no grid point meets the target; pool not added")
        return 1
    if not a.dry_run:
        sl["B_pi"]["pool"] = dict(nominal_B=r["best"]["nominal_B"], slots_per_seq=r["best"]["slots_per_seq"],
                                  misses=r["best"]["misses"], alloc=None,
                                  source=f"{a.precompute} (single-request pool, frozen P4 rule for B={a.target_b}; "
                                         f"{r['docs']} dev documents, full length; grid step 4; analysis_v4.d2_slots_pool)")
        a.slots.write_text(json.dumps(sl, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
