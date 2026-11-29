"""G4: PCIe bytes per generated token, read from the host and written back, per (configuration, batch, policy).

  python -m analysis_v4.g4_bytes --out results_v4/g4_bytes_per_token [--extra DIR ...] [--g1 results_v4/g1_cross_request_pool]

Measured runs: results_v3/e/*/raw (and any --extra raw dirs written by analysis_v3.e_bench, e.g. B5 / D4 / D2), clean runs
only (no other process on the card before or after), timed steps only (first 8 dropped).
  read  per token = (misses in the timed steps) x page bytes / (batch x timed steps)
  write per token = (page-completion steps among the timed steps) x batch x layers x page bytes / (batch x timed steps)
(a completed 16-token page of every layer of every request is written back once; write-back does not depend on the policy).
Ratios vs LRU in the same configuration and batch. With --g1, a replay column: misses per token of the G1 policies (uniform
LRU / EMA / allocation + EMA / pools) x 64 KiB, labelled "replay".
"""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis_v4.common import write_csv

ROOT = Path(__file__).resolve().parent.parent
WARM = 8


def layers_of(cfg):
    return 36 if "8b" in cfg else 28


def raw_runs(d):
    for f in sorted(Path(d).glob("batch*.json*")):
        b = json.load(gzip.open(f, "rt")) if f.name.endswith(".gz") else json.loads(f.read_text())
        for r in b["runs"]:
            yield b, r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--g1", type=Path)
    a = ap.parse_args()
    dirs = [p / "raw" for p in sorted((ROOT / "results_v3/e").iterdir()) if (p / "raw").is_dir()] + [Path(x) for x in a.extra]
    agg = defaultdict(lambda: defaultdict(list))
    for d in dirs:
        cfg = d.parent.name if d.name == "raw" else d.name
        for b, r in raw_runs(d):
            if r["before"]["other_pids"] or r["after"]["other_pids"]:
                continue
            R, pb = b["R"], b["page_bytes"]
            sm = np.array(r["step_misses"][WARM:])
            ps = np.array(r["page_step"][WARM:], bool)
            n = len(sm)
            key = (cfg, R, r.get("delay_ns_per_byte", 0.0), r["policy"])
            agg[key]["read"].append(sm.sum() * pb / (R * n))
            agg[key]["write"].append(ps.sum() * R * layers_of(cfg) * pb / (R * n))
    rows = []
    for (cfg, R, delay, pol), v in sorted(agg.items()):
        lru = agg.get((cfg, R, delay, "lru"))
        rd, wr = float(np.mean(v["read"])), float(np.mean(v["write"]))
        rows.append(dict(source="measured", config=cfg, batch=R, delay_ns_per_byte=delay, policy=pol, runs=len(v["read"]),
                         read_KiB_per_token=rd / 1024, write_KiB_per_token=wr / 1024,
                         read_vs_lru=rd / np.mean(lru["read"]) if lru else "",
                         total_vs_lru=(rd + wr) / (np.mean(lru["read"]) + np.mean(lru["write"])) if lru else ""))
    if a.g1 and (a.g1 / "per_combination.csv").exists():
        acc = defaultdict(lambda: defaultdict(list))
        for r in csv.DictReader(open(a.g1 / "per_combination.csv")):
            for B in (72, 96, 128):
                lru = float(r[f"lru_misses_B{B}"])
                toks = int(r["R"]) * int(r["Tmin"])
                L = 36 if r["model"] == "8b" else 28
                acc[r["model"], r["R"], B]["lru"].append(lru / toks)
                for p in ("ema", "alloc_ema", "pool_single", "pool_cross"):
                    acc[r["model"], r["R"], B][p].append(lru * (1 - float(r[f"{p}_reduction_B{B}"])) / toks)
                acc[r["model"], r["R"], B]["_L"] = [L]
        for (model, Rn, B), v in sorted(acc.items()):
            lr = np.mean(v["lru"])
            for p in ("lru", "ema", "alloc_ema", "pool_single", "pool_cross"):
                x = np.mean(v[p])
                rows.append(dict(source="replay (G1)", config=f"{model} dev, B={B}", batch=int(Rn), delay_ns_per_byte=0.0,
                                 policy=p, runs=len(v[p]), read_KiB_per_token=x * 64, write_KiB_per_token="",
                                 read_vs_lru=x / lr, total_vs_lru=""))
    write_csv(a.out / "bytes_per_token.csv", rows)
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
