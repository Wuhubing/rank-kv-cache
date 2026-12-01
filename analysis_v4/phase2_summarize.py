"""Summaries of the phase-2 GPU runs (evidence-v4).

  python -m analysis_v4.phase2_summarize c2 RAW_DIR [RAW_DIR ...] --out results_v4/c2_full_gpu/summary
  python -m analysis_v4.phase2_summarize d2 RUN_DIR [RUN_DIR ...] --out results_v4/d2_memory_batch/summary
  python -m analysis_v4.phase2_summarize d4 RUN_DIR --out results_v4/d4_contention/summary

Common rules: only runs with no other process on the card before and after ("clean") are used; the first --warmup (8)
steps of every run are dropped; throughput ratios are paired by round, with a bootstrap 95 % CI over rounds (2000, seed 0).
c2: e_bench raw dirs with policies lru / ema / fullgpu: per batch, median step, tokens/s, fullgpu / LRU ratio, and the cost of
    offloading = (LRU median step - full-GPU median step) / LRU median step; ranks / tokens equal to the preparation run.
d2: per memory budget and configuration: batch, throughput (mean over rounds) and ratio vs LRU, TPOT median and p99 over all
    timed steps of the clean rounds, simulator check, GPU memory by phase; service scenario: latency cap = LRU's median TPOT;
    a policy whose median TPOT exceeds the cap is assigned the largest batch b whose TPOT, interpolated linearly between
    (LRU batch, LRU median TPOT) and (its batch, its median TPOT), is within the cap; effective throughput = b / TPOT(b).
d4: per interference level: achieved interferer rate, throughput ratio vs LRU per policy, D2 regression of the level's policy
    steps (step = a + b * misses + c * page step) -> LRU transfer share s = b * m_LRU / step_LRU, prediction
    (a + b m_LRU) / (a + b m_pol) (= 1 / (1 - s r) with r the policy's miss reduction); plot measured vs predicted.
"""
import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis_v4.common import write_csv

WARM = 8


def clean(r):
    return not (r["before"]["other_pids"] or r["after"]["other_pids"])


def boot_ratio(x, y, reps=2000, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rat = x.mean() / y.mean()
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(reps):
        i = rng.integers(0, len(x), len(x))
        bs.append(x[i].mean() / y[i].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(rat), float(lo), float(hi)


def _json(f):
    return json.load(gzip.open(f, "rt")) if str(f).endswith(".gz") else json.loads(Path(f).read_text())


def c2(a):
    rows = []
    for d in a.dirs:
        for f in sorted(Path(d).glob("batch*.json*")):
            b = _json(f)
            R = b["R"]
            by = defaultdict(dict)
            for r in b["runs"]:
                if clean(r):
                    by[r["policy"]][r["round"]] = r
            if "lru" not in by:
                continue
            for p, rr in by.items():
                ks = sorted(set(rr) & set(by["lru"]))
                med = float(np.median([np.median(rr[k]["lat_ms"][WARM:]) for k in ks]))
                lmed = float(np.median([np.median(by["lru"][k]["lat_ms"][WARM:]) for k in ks]))
                rat, lo, hi = boot_ratio([rr[k]["tokens_per_s"] for k in ks], [by["lru"][k]["tokens_per_s"] for k in ks])
                oc = boot_ratio([np.median(rr[k]["lat_ms"][WARM:]) for k in ks],
                                [np.median(by["lru"][k]["lat_ms"][WARM:]) for k in ks]) if p == "fullgpu" else None
                rows.append(dict(config=Path(d).name, batch=R, policy=p, rounds=len(ks), median_step_ms=med,
                                 p99_step_ms=float(np.median([np.percentile(rr[k]["lat_ms"][WARM:], 99) for k in ks])),
                                 bytes_per_step=float(np.mean([rr[k]["bytes"] for k in ks])) / len(rr[ks[0]]["lat_ms"]),
                                 offload_cost_lo=(1 - oc[2]) if oc else "", offload_cost_hi=(1 - oc[1]) if oc else "",
                                 tokens_per_s=float(np.mean([rr[k]["tokens_per_s"] for k in ks])),
                                 ratio_vs_lru=rat, ratio_lo=lo, ratio_hi=hi,
                                 offload_cost_share=(lmed - med) / lmed if p == "fullgpu" else "",
                                 ranks_equal=all(rr[k]["ranks_equal_prep"] is not False for k in ks),
                                 tokens_equal=all(rr[k]["tokens_equal_prep"] is not False for k in ks),
                                 peak_decode_gib=max(rr[k]["peak_decode"] for k in ks) / 2**30,
                                 unclean_dropped=sum(1 for r in b["runs"] if r["policy"] == p and not clean(r))))
    write_csv(a.out / "c2_summary.csv", rows)
    from analysis_v4.d2_summarize import conditions
    cond = []
    for d in a.dirs:
        for f in sorted(Path(d).glob("batch*.json*")):
            b = _json(f)
            c = conditions(Path(d).name, b["runs"], b.get("discarded_runs", []), b.get("missing", []))
            c.update(check_failures=len(b.get("check_failures", [])), lru_misses_equal_simulator=b.get("lru_misses_equal_simulator"))
            cond.append(c)
    write_csv(a.out / "c2_conditions.csv", cond)
    for r in rows:
        print(r)


def d2(a):
    rows = []
    for d in a.dirs:
        meta = json.loads((Path(d) / "meta.json").read_text())
        data = json.loads((Path(d) / "runs.json").read_text())
        by = defaultdict(dict)
        for r in data["runs"]:
            if clean(r):
                by[r["config"]][r["round"]] = r
        lru = by["lru"]
        stats = {}
        for c, rr in by.items():
            ks = sorted(set(rr) & set(lru))
            steps = np.concatenate([np.array(rr[k]["lat_ms"][WARM:]) for k in ks])
            rat, lo, hi = boot_ratio([rr[k]["tokens_per_s"] for k in ks], [lru[k]["tokens_per_s"] for k in ks])
            st = dict(budget=Path(d).name, config=c, batch=meta["configs"][c]["batch"],
                      slots_per_seq=meta["configs"][c]["slots_per_seq"], rounds=len(ks),
                      tokens_per_s=float(np.mean([rr[k]["tokens_per_s"] for k in ks])), ratio_vs_lru=rat, ratio_lo=lo,
                      ratio_hi=hi, tpot_median_ms=float(np.median(steps)), tpot_p99_ms=float(np.percentile(steps, 99)),
                      misses_per_step=float(np.mean([np.mean(rr[k]["step_misses"][WARM:]) for k in ks])),
                      check_outside_tolerance=data["checks"][c]["outside_tolerance"],
                      check_max_abs_diff=data["checks"][c]["max_abs_diff"],
                      tokens_equal=all(rr[k]["tokens_equal_prep"] for k in ks),
                      peak_decode_gib=max(rr[k]["mem_phases"]["decode_steady"] for k in ks) / 2**30,
                      peak_prefill_gib=max(rr[k]["mem_phases"]["prefill_forward"] for k in ks) / 2**30,
                      host_gib=max(rr[k]["host_bytes"] for k in ks) / 2**30,
                      unclean_dropped=sum(1 for r in data["runs"] if r["config"] == c and not clean(r)))
            stats[c] = st
        cap = stats["lru"]["tpot_median_ms"]
        R0, t0 = stats["lru"]["batch"], cap
        for c, st in stats.items():
            R1, t1 = st["batch"], st["tpot_median_ms"]
            if t1 <= cap or R1 == R0:
                b = R1 if t1 <= cap else R0
                tb = t1 if t1 <= cap else t0
            else:
                slope = (t1 - t0) / (R1 - R0)
                b = R0 + int(np.floor((cap - t0) / slope)) if slope > 0 else R1
                b = max(min(b, R1), 1)
                tb = t0 + slope * (b - R0)
            st.update(latency_cap_ms=cap, service_batch=b, service_tokens_per_s=b / tb * 1e3,
                      service_ratio_vs_lru=(b / tb) / (R0 / t0))
            rows.append(st)
    write_csv(a.out / "d2_summary.csv", rows)
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def d2curve(a):
    """LRU batch-throughput curve: per batch, throughput (mean over clean rounds) and median TPOT; linear fit of the median
    step time on the batch, step(R) = s0 + s1 R, and the predicted relative throughput gain of one more sequence,
    (R+1)/step(R+1) / (R/step(R)) - 1."""
    rows = []
    for d in a.dirs:
        data = json.loads((Path(d) / "runs.json").read_text())
        by = defaultdict(list)
        for r in data["runs"]:
            if clean(r):
                by[r["R"]].append(r)
        Rs = sorted(by)
        med = [float(np.median(np.concatenate([np.array(r["lat_ms"][WARM:]) for r in by[R]]))) for R in Rs]
        s1, s0 = np.polyfit(Rs, med, 1)
        for R, m in zip(Rs, med):
            tp = float(np.mean([r["tokens_per_s"] for r in by[R]]))
            pred = lambda x: x / (s0 + s1 * x)  # noqa: E731
            rows.append(dict(batch=R, rounds=len(by[R]), tokens_per_s=tp, tpot_median_ms=m,
                             tpot_p99_ms=float(np.percentile(np.concatenate([np.array(r["lat_ms"][WARM:]) for r in by[R]]), 99)),
                             fit_s0_ms=float(s0), fit_s1_ms_per_seq=float(s1),
                             predicted_gain_one_more_seq=pred(R + 1) / pred(R) - 1,
                             peak_decode_gib=max(r["mem_phases"]["decode_steady"] for r in by[R]) / 2**30,
                             host_gib=max(r["host_bytes"] for r in by[R]) / 2**30))
    write_csv(a.out / "d2_lru_curve.csv", rows)
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def d2_fit(rs):
    X, Y = [], []
    for r in rs:
        lat = np.array(r["lat_ms"][WARM:])
        X.append(np.column_stack([np.ones(len(lat)), r["step_misses"][WARM:], np.array(r["page_step"][WARM:], float)]))
        Y.append(lat)
    return np.linalg.lstsq(np.vstack(X), np.concatenate(Y), rcond=None)[0]


def d4(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = json.loads((Path(a.dirs[0]) / "runs.json").read_text())
    rows = []
    by = defaultdict(lambda: defaultdict(dict))
    for r in data["runs"]:
        if clean(r) and r["interferer_alive"]:
            by[r["level"]][r["policy"]][r["round"]] = r
    for lev, pp in by.items():
        rates = [x["achieved_gbps"] for x in data["levels"] if x["level"] == lev]
        coef = d2_fit([r for rr in pp.values() for r in rr.values()])
        lru = pp["lru"]
        m_l = float(np.mean([np.mean(lru[k]["step_misses"][WARM:]) for k in lru]))
        s_l = float(np.mean([np.mean(lru[k]["lat_ms"][WARM:]) for k in lru]))
        for p, rr in pp.items():
            ks = sorted(set(rr) & set(lru))
            rat, lo, hi = boot_ratio([rr[k]["tokens_per_s"] for k in ks], [lru[k]["tokens_per_s"] for k in ks])
            m_p = float(np.mean([np.mean(rr[k]["step_misses"][WARM:]) for k in ks]))
            pred = (coef[0] + coef[1] * m_l) / (coef[0] + coef[1] * m_p)
            rows.append(dict(level=lev, interferer_gbps=float(np.mean(rates)) if rates else "", policy=p, rounds=len(ks),
                             median_step_ms=float(np.median([np.median(rr[k]["lat_ms"][WARM:]) for k in ks])),
                             ratio_vs_lru=rat, ratio_lo=lo, ratio_hi=hi, d2_a_ms=coef[0], d2_us_per_miss=coef[1] * 1e3,
                             lru_transfer_share=coef[1] * m_l / s_l, miss_reduction_vs_lru=1 - m_p / m_l,
                             predicted_ratio=pred,
                             tokens_equal=all(rr[k]["tokens_equal_prep"] for k in ks)))
    write_csv(a.out / "d4_summary.csv", rows)
    from analysis_v4.d2_summarize import conditions
    write_csv(a.out / "d4_conditions.csv", [conditions("d4", data["runs"], data["discarded_runs"], data["missing"])])
    write_csv(a.out / "d4_checks.csv", [dict(lru_misses_equal_simulator=data["lru_misses_equal_simulator"],
                                             tokens_and_ranks_equal_prep=all(r["tokens_equal_prep"] and r["ranks_equal_prep"]
                                                                             for r in data["runs"]),
                                             interferer_alive_all=all(r["interferer_alive"] for r in data["runs"]),
                                             runs=len(data["runs"]))])
    write_csv(a.out / "d4_interferer.csv", data["levels"])
    fig, ax = plt.subplots(figsize=(6, 4))
    for p, col in (("ema", "C0"), ("alloc_ema", "C1"), ("belady", "C2")):
        pts = sorted([r for r in rows if r["policy"] == p], key=lambda r: r["lru_transfer_share"])
        if not pts:
            continue
        x = [100 * r["lru_transfer_share"] for r in pts]
        ax.errorbar(x, [r["ratio_vs_lru"] for r in pts],
                    yerr=[[r["ratio_vs_lru"] - r["ratio_lo"] for r in pts], [r["ratio_hi"] - r["ratio_vs_lru"] for r in pts]],
                    fmt="o", color=col, label=f"{p} measured")
        ax.plot(x, [r["predicted_ratio"] for r in pts], "--", color=col, label=f"{p} 1/(1 - s r)")
    ax.axhline(1, color="0.6", lw=0.8)
    ax.set_xlabel("LRU transfer share of the step (%), D2 fit per interference level")
    ax.set_ylabel("throughput relative to LRU")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(a.out / "speedup_curve.png", dpi=150)
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def c3(a):
    """C3: 0.6B at 24K / 32K, batch 14: throughput per policy (ratio vs LRU, CI over rounds), per-page cost from all-miss /
    no-fetch, and LRU's transfer share s = LRU misses per timed step x per-page cost / LRU median step."""
    rows, cond = [], []
    from analysis_v4.d2_summarize import conditions
    for d in a.dirs:
        for fpath in sorted(Path(d).glob("batch*.json*")):
            b = _json(fpath)
            tok = json.loads((Path(d) / "meta.json").read_text())["args"]["tokens"]
            by = defaultdict(dict)
            for r in b["runs"]:
                if clean(r):
                    by[r["policy"]][r["round"]] = r
            med = {p: float(np.median([np.median(r["lat_ms"][WARM:]) for r in rr.values()])) for p, rr in by.items()}
            mps = {p: float(np.mean([np.mean(r["step_misses"][WARM:]) for r in rr.values()])) for p, rr in by.items()}
            cost = (med["allmiss"] - med["nofetch"]) / mps["allmiss"] if "allmiss" in by and "nofetch" in by else float("nan")
            share = mps["lru"] * cost / med["lru"]
            for p, rr in by.items():
                ks = sorted(set(rr) & set(by["lru"]))
                rat, lo, hi = boot_ratio([rr[k]["tokens_per_s"] for k in ks], [by["lru"][k]["tokens_per_s"] for k in ks])
                rows.append(dict(tokens=tok, batch=b["R"], policy=p, rounds=len(ks), median_step_ms=med[p],
                                 p99_step_ms=float(np.median([np.percentile(rr[k]["lat_ms"][WARM:], 99) for k in ks])),
                                 tokens_per_s=float(np.mean([rr[k]["tokens_per_s"] for k in ks])), ratio_vs_lru=rat,
                                 ratio_lo=lo, ratio_hi=hi, misses_per_step=mps[p], ms_per_missed_page=cost,
                                 lru_transfer_share=share,
                                 ranks_equal=all(rr[k]["ranks_equal_prep"] is not False for k in ks),
                                 tokens_equal=all(rr[k]["tokens_equal_prep"] is not False for k in ks)))
            c = conditions(f"c3_{tok}", b["runs"], b.get("discarded_runs", []), b.get("missing", []))
            c.update(check_failures=len(b.get("check_failures", [])), lru_misses_equal_simulator=b.get("lru_misses_equal_simulator"))
            cond.append(c)
    write_csv(a.out / "c3_summary.csv", rows)
    write_csv(a.out / "c3_conditions.csv", cond)
    for r in rows:
        print(r)


def c1b(a):
    """C1b: peak pinned-host -> GPU copy bandwidth by block size, and the benchmark's zero-copy gather kernel."""
    d = json.loads((Path(a.dirs[0]) / "c1b_pcie.json").read_text())
    rows = [dict(kind=r["kind"], block_KiB=r.get("block_KiB", ""), requests=r.get("requests", ""),
                 pages_per_call=r.get("pages_per_call", ""), GBps_median=r["GBps"], GBps_min=min(r["reps"]),
                 GBps_max=max(r["reps"]), reps=len(r["reps"]), share_of_pcie4_x16=r["GBps"] / 31.5) for r in d["rows"]]
    write_csv(a.out / "c1b_summary.csv", rows)
    write_csv(a.out / "c1b_conditions.csv", [dict(device=d.get("device"), torch=d.get("torch"),
                                                  **{f"{k}_{x}": d.get(k, {}).get(x) for k in ("before", "after")
                                                     for x in ("time", "loadavg1", "uuid", "other_pids")},
                                                  **{k: (d.get("record") or {}).get(k) for k in
                                                     ("own_paused_all_stopped", "clean", "cpu_contended",
                                                      "second_card_job_present", "monitor_foreign_pids")})])
    for r in rows:
        print(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["c2", "d2", "d2curve", "d4", "c1b", "c3"])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dict(c2=c2, d2=d2, d2curve=d2curve, d4=d4, c1b=c1b, c3=c3)[a.cmd](a)


if __name__ == "__main__":
    main()
