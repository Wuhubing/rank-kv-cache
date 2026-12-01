"""Section 8.9.1 #3: an item counts as done only if its outputs are complete. Exit 0 if complete, 1 otherwise (prints why).

  python -m analysis_v4.check_outputs B5|D4|D2|C2|C1b|C3|D3 [--root /data/weibing/projects/rkv-v4] [--rounds 5]

Complete = every expected output file exists, no cell is missing, no correctness check failed, and every cell (configuration
x policy x implementation x batch) has >= --rounds valid (clean) timed runs.
"""
import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

B5 = {"timing_06b": [16, 32], "timing_8b16": [16], "timing_8b32": [32], "tput_06b": [16, 32], "tput_8b16": [16],
      "tput_8b32": [32]}
C2 = {"c2_06b_b1": [1], "c2_06b_b8": [8], "c2_06b_b16": [16], "c2_8b_b4": [4], "c2_8b_b8": [8]}
C3 = {"c3_06b_24576": [14], "c3_06b_32768": [14]}
D2 = ["lru_curve_b96", "lru_curve_b128", "b96_m24", "b96_m28", "b96_m32", "b96_m36", "b128_m24", "b128_m28", "b128_m32"]


def _json(p):
    return json.load(gzip.open(p, "rt")) if str(p).endswith(".gz") else json.loads(Path(p).read_text())


def check_ebench(d, batches, rounds):
    problems = []
    meta = _json(d / "meta.json") if (d / "meta.json").exists() else None
    if meta is None:
        return [f"{d}: meta.json missing"]
    combos = [tuple(c) for c in meta.get("combos", [])]
    for R in batches:
        f = d / f"batch{R}.json"
        if not f.exists():
            problems.append(f"{f}: missing")
            continue
        b = _json(f)
        if b.get("missing"):
            problems.append(f"{f}: {len(b['missing']) if isinstance(b['missing'], list) else b['missing']} missing cells")
        if b.get("check_failures"):
            problems.append(f"{f}: {len(b['check_failures'])} correctness failures")
        if b.get("lru_misses_equal_simulator") is False:
            problems.append(f"{f}: prep LRU != simulator")
        cnt = Counter((r["policy"], r.get("impl", "v2")) for r in b.get("runs", []) if r.get("clean", True))
        for c in combos or {(r["policy"], r.get("impl", "v2")) for r in b.get("runs", [])}:
            if cnt[tuple(c)] < rounds:
                problems.append(f"{f}: {c} has {cnt[tuple(c)]} valid runs (< {rounds})")
    return problems


def check(item, root, rounds):
    o = root / "out/v4"
    if item == "B5":
        return [p for k, v in B5.items() for p in check_ebench(o / "b5" / k, v, rounds)]
    if item == "C2":
        return [p for k, v in C2.items() for p in check_ebench(o / "c2" / k, v, rounds)]
    if item == "C3":
        return [p for k, v in C3.items() for p in check_ebench(o / "c3" / k, v, rounds)]
    if item == "C1b":
        return [] if (o / "c1b/c1b_pcie.json").exists() else ["c1b_pcie.json missing"]
    if item == "D3":
        n = len(list((root / "data/dev_trueattn_sel").glob("*.npz")))
        return [] if n == 14 else [f"D3: {n} traces (expected 14)"]
    if item == "D4":
        f = o / "d4/runs.json"
        if not f.exists():
            return ["d4/runs.json missing"]
        d = _json(f)
        probs = [f"d4: {len(d['missing'])} missing cells"] if d.get("missing") else []
        cnt = Counter((r["level"], r["policy"]) for r in d["runs"] if r.get("clean", True) and r.get("interferer_alive", True))
        for lev in ("control", "25", "50", "75"):
            for p in ("lru", "ema", "alloc_ema", "belady"):
                if cnt[lev, p] < rounds:
                    probs.append(f"d4: {lev}/{p} has {cnt[lev, p]} valid runs")
        return probs
    if item == "D2":
        probs = []
        for k in D2:
            f = o / "d2" / k / "runs.json"
            if not f.exists():
                probs.append(f"d2/{k}: runs.json missing")
                continue
            d = _json(f)
            meta = _json(o / "d2" / k / "meta.json")
            if d.get("missing"):
                probs.append(f"d2/{k}: {len(d['missing'])} missing cells")
            if any(not c["gpu_equals_simulator"] for c in d.get("checks", {}).values()):
                probs.append(f"d2/{k}: GPU != simulator for some configuration")
            cnt = Counter(r["config"] for r in d["runs"] if r.get("clean", True))
            for c in meta["configs"]:
                if cnt[c] < rounds:
                    probs.append(f"d2/{k}: {c} has {cnt[c]} valid runs")
        return probs
    return [f"unknown item {item}"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("item")
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--rounds", type=int, default=5)
    a = ap.parse_args(argv)
    probs = check(a.item, a.root, a.rounds)
    for p in probs:
        print(f"check_outputs {a.item}: {p}")
    print(f"check_outputs {a.item}: {'complete' if not probs else 'INCOMPLETE'}")
    return 0 if not probs else 1


if __name__ == "__main__":
    sys.exit(main())
