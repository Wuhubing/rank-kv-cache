"""D2 summary and result page (task book D2, "D2 adjustments", sections 8.9.4 / 8.9.5), from out/v4/d2/*/runs.json + meta.json.

  python -m analysis_v4.d2_summarize --root out/v4/d2 --out results_v4/d2_memory_batch/results   (on wulab2: CSVs)
  python -m analysis_v4.d2_page --dir results_v4/d2_memory_batch/results --page docs/v4/D2_results.md   (page, local)

Statistics: per-round values (one value per configuration and round: tokens/s over the 256 timed steps, the round's median
and p99 step time); ratios and differences paired by round; 95 % bootstrap CI over rounds (2000, seed 0); "not resolved" when
the CI contains 1 (ratios) or 0 (differences). Decode steps are never independent samples.
Definitions:
  TPOT = step time (one token for every sequence of the batch); p50 / p99 = median over rounds of the round's median / 99th
      percentile over the timed steps;
  latency cap (8.9.4 #3) = median over rounds of LRU's per-round median TPOT at its largest in-budget batch (the "main" LRU);
  effective throughput of a policy = the largest throughput among its *measured, in-budget* configurations whose p50 TPOT is
      <= the cap (candidate set listed); none qualifying -> "no candidate under the cap" (not zero);
  prediction (D2 adjustments #1, 8.9.4 #5): LRU's batch-throughput curve (separate runs, not a concurrent control),
      interpolated linearly at the policy's batch, divided by the curve at LRU's batch; outside the curve's range linear
      extrapolation from the last two points (marked);
  diagnostic split (O2): gain = policy@R_pi / LRU@R_lru = [LRU@R_pi / LRU@R_lru] (batch effect, LRU@R_pi is out of budget)
      x [policy@R_pi / LRU@R_pi] (policy effect at equal batch), all paired by round.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis_v4.common import write_csv

WARM = 8
PAGE = 64 * 1024
GROUPS = [("b96", 24), ("b96", 28), ("b96", 32), ("b96", 36), ("b128", 24), ("b128", 28), ("b128", 32)]


def boot(vals, reps=2000, seed=0):
    v = np.asarray(vals, float)
    if len(v) < 2:
        return (float(v.mean()) if len(v) else float("nan")), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(reps)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def status(lo, hi, null):
    return "resolved" if (lo > null or hi < null) else "not resolved"


def per_round(runs):
    """{config: {round: dict(tps, p50, p99, misses_timed)}} of clean runs."""
    out = defaultdict(dict)
    for r in runs:
        if not r.get("clean", True):
            continue
        lat = np.asarray(r["lat_ms"][WARM:], float)
        out[r["config"]][r["round"]] = dict(tps=r["tokens_per_s"], p50=float(np.median(lat)), p99=float(np.percentile(lat, 99)),
                                            mem=r["mem_phases"], kv=r["kv_slot_bytes"])
    return out


def curve_fn(pts):
    """Linear interpolation of {R: tps}; linear extrapolation from the two nearest end points. Returns f(R) -> (tps, extrap)."""
    xs = sorted(pts)
    ys = [pts[x] for x in xs]

    def f(R):
        if xs[0] <= R <= xs[-1]:
            return float(np.interp(R, xs, ys)), False
        (x0, y0), (x1, y1) = ((xs[0], ys[0]), (xs[1], ys[1])) if R < xs[0] else ((xs[-2], ys[-2]), (xs[-1], ys[-1]))
        return float(y0 + (y1 - y0) * (R - x0) / (x1 - x0)), True
    return f


def conditions(name, runs, discarded, missing):
    loads = [r["before"]["loadavg1"] for r in runs] + [r["after"]["loadavg1"] for r in runs]
    users = defaultdict(float)
    for r in runs:
        for t in r["before"].get("top_other_cpu", []):
            users[t["user"]] = max(users[t["user"]], t["pcpu"])
    paused = [r.get("own_paused_all_stopped") for r in runs]
    return dict(group=name, runs=len(runs), discarded=len(discarded), missing=len(missing),
                load_min=min(loads), load_max=max(loads),
                top_other_users=" ".join(f"{u}:{p:.0f}%" for u, p in sorted(users.items(), key=lambda x: -x[1])[:3]) or "-",
                cpu_contended_runs=sum(bool(r.get("cpu_contended")) for r in runs),
                own_pause_true=sum(p is True for p in paused), own_pause_false=sum(p is False for p in paused),
                own_pause_no_processes=sum(p == "no own processes" for p in paused),
                monitor_foreign_seen=sum(bool(r.get("monitor_foreign_pids")) for r in runs),
                second_card_job_runs=sum(bool(r.get("second_card_job_present")) for r in runs),
                tokens_ranks_equal_prep=all(r.get("tokens_equal_prep", True) and r.get("ranks_equal_prep", True) for r in runs),
                first_run=min(r["before"]["time"] for r in runs), last_run=max(r["after"]["time"] for r in runs))


def summarize(root):
    T = dict(curve=[], configs=[], effective=[], split=[], equal_miss=[], checks=[], cond=[], budget=[], pred=[])
    curves = {}
    for tb in ("b96", "b128"):
        d = root / f"lru_curve_{tb}"
        if not (d / "runs.json").exists():
            continue
        rj = json.loads((d / "runs.json").read_text())
        pr = per_round(rj["runs"])
        T["cond"].append(conditions(f"lru_curve_{tb}", rj["runs"], rj["discarded_runs"], rj["missing"]))
        pts = {}
        for cfg, rr in sorted(pr.items(), key=lambda x: int(x[0].split("@")[1])):
            R = int(cfg.split("@")[1])
            m, lo, hi = boot([v["tps"] for v in rr.values()])
            pts[R] = m
            T["curve"].append(dict(B=tb, R=R, rounds=len(rr), tokens_per_s=m, lo=lo, hi=hi,
                                   p50_ms=float(np.median([v["p50"] for v in rr.values()])),
                                   tokens_per_s_per_seq=m / R))
        xs = sorted(pts)
        for a, b in zip(xs, xs[1:]):
            T["curve"][[i for i, c in enumerate(T["curve"]) if c["B"] == tb and c["R"] == b][0]]["gain_per_added_seq_vs_prev"] = \
                (pts[b] - pts[a]) / (b - a)
        curves[tb] = (pts, curve_fn(pts))
    for tb, M in GROUPS:
        d = root / f"{tb}_m{M}"
        if not (d / "runs.json").exists():
            continue
        rj, meta = json.loads((d / "runs.json").read_text()), json.loads((d / "meta.json").read_text())
        grp = f"{tb}_m{M}"
        cfgs = meta["configs"]
        pr = per_round(rj["runs"])
        T["cond"].append(conditions(grp, rj["runs"], rj["discarded_runs"], rj["missing"]))
        lru_main = [k for k, v in cfgs.items() if v["policy"] == "lru" and v["role"] == "main"][0]
        R0 = cfgs[lru_main]["R"]
        cap = float(np.median([v["p50"] for v in pr[lru_main].values()]))
        for name, c in cfgs.items():
            rr = pr.get(name, {})
            if not rr:
                continue
            m, lo, hi = boot([v["tps"] for v in rr.values()])
            ks = sorted(set(rr) & set(pr[lru_main]))
            rm, rlo, rhi = boot([rr[k]["tps"] / pr[lru_main][k]["tps"] for k in ks])
            mem = {p: max(v["mem"][p] or 0 for v in rr.values()) / 2**30 for p in rr[next(iter(rr))]["mem"]}
            T["configs"].append(dict(group=grp, B=tb, M_lru_seqs=M, kv_slot_budget_gib=meta["kv_slot_budget_bytes"] / 2**30,
                                     config=name, policy=c["policy"], R=c["R"], role=c["role"], in_budget=c["in_budget"],
                                     kv_slot_bytes_per_seq=meta["policies"][c["policy"]]["slots_per_seq"] * PAGE,
                                     kv_slot_gib=c["kv_slot_bytes"] / 2**30, repeated_requests=c["repeated_requests"],
                                     rounds=len(rr), tokens_per_s=m, lo=lo, hi=hi, ratio_vs_lru_main=rm, ratio_lo=rlo,
                                     ratio_hi=rhi, ratio_status=status(rlo, rhi, 1.0),
                                     p50_tpot_ms=float(np.median([v["p50"] for v in rr.values()])),
                                     p99_tpot_ms=float(np.median([v["p99"] for v in rr.values()])),
                                     under_cap=float(np.median([v["p50"] for v in rr.values()])) <= cap,
                                     **{f"peak_{p}_gib": v for p, v in mem.items()}))
        rows = [x for x in T["configs"] if x["group"] == grp]
        pols = sorted({x["policy"] for x in rows})
        lru_eff = None
        for pol in ["lru"] + [p for p in pols if p != "lru"]:
            cand = [x for x in rows if x["policy"] == pol and x["in_budget"]]
            ok = [x for x in cand if x["under_cap"]]
            best = max(ok, key=lambda x: x["tokens_per_s"]) if ok else None
            if pol == "lru":
                lru_eff = best
            row = dict(group=grp, B=tb, M_lru_seqs=M, policy=pol, latency_cap_ms=cap,
                       candidates=" ".join(f"{x['config']}({x['p50_tpot_ms']:.1f} ms)" for x in sorted(cand, key=lambda x: x["R"])),
                       effective_config=best["config"] if best else "no candidate under the cap",
                       effective_tokens_per_s=best["tokens_per_s"] if best else float("nan"))
            if best and lru_eff:
                ks = sorted(set(pr[best["config"]]) & set(pr[lru_eff["config"]]))
                em, elo, ehi = boot([pr[best["config"]][k]["tps"] / pr[lru_eff["config"]][k]["tps"] for k in ks])
                row.update(ratio_vs_lru_effective=em, lo=elo, hi=ehi, status=status(elo, ehi, 1.0))
            T["effective"].append(row)
        for x in rows:
            if x["role"] != "main" or x["policy"] == "lru":
                continue
            Rp = x["R"]
            diag = f"lru@{Rp}"
            if diag not in pr:
                continue
            ks = sorted(set(pr[x["config"]]) & set(pr[lru_main]) & set(pr[diag]))
            tot = boot([pr[x["config"]][k]["tps"] / pr[lru_main][k]["tps"] for k in ks])
            bat = boot([pr[diag][k]["tps"] / pr[lru_main][k]["tps"] for k in ks])
            pol = boot([pr[x["config"]][k]["tps"] / pr[diag][k]["tps"] for k in ks])
            T["split"].append(dict(group=grp, policy=x["policy"], R_policy=Rp, R_lru=R0, rounds=len(ks),
                                   total=tot[0], total_lo=tot[1], total_hi=tot[2], total_status=status(tot[1], tot[2], 1),
                                   batch_effect=bat[0], batch_lo=bat[1], batch_hi=bat[2], batch_status=status(bat[1], bat[2], 1),
                                   policy_effect=pol[0], policy_lo=pol[1], policy_hi=pol[2],
                                   policy_status=status(pol[1], pol[2], 1)))
            if tb in curves:
                pts, f = curves[tb]
                (yp, ep), (y0, e0) = f(Rp), f(R0)
                T["pred"].append(dict(group=grp, policy=x["policy"], R_policy=Rp, R_lru=R0, predicted_ratio=yp / y0,
                                      extrapolated=ep or e0, measured_ratio=x["ratio_vs_lru_main"], measured_lo=x["ratio_lo"],
                                      measured_hi=x["ratio_hi"],
                                      prediction_inside_ci=x["ratio_lo"] <= yp / y0 <= x["ratio_hi"]))
        for name, e in rj["equal_miss"].items():
            T["equal_miss"].append(dict(group=grp, config=name, **e))
        for name, c in rj["checks"].items():
            T["checks"].append(dict(group=grp, config=name, gpu_equals_simulator=c["gpu_equals_simulator"],
                                    streams_outside_tolerance=c["streams_outside_tolerance"], tolerance=c["tolerance"],
                                    max_abs_diff_per_layer=c["max_abs_diff_per_layer"],
                                    max_abs_request_total_diff=max(abs(v) for v in c["per_request_total_diff"]),
                                    prep_source=rj.get("prep_source", {}).get(name, "this card")))
        for pol in pols:
            mains = [x for x in rows if x["policy"] == pol and x["role"] == "main"]
            if mains:
                x = mains[0]
                T["budget"].append(dict(group=grp, B=tb, M_lru_seqs=M, kv_slot_budget_gib=x["kv_slot_budget_gib"], policy=pol, R=x["R"],
                                        kv_slot_bytes_per_seq=x["kv_slot_bytes_per_seq"], tokens_per_s=x["tokens_per_s"],
                                        lo=x["lo"], hi=x["hi"], ratio_vs_lru=x["ratio_vs_lru_main"], ratio_lo=x["ratio_lo"],
                                        ratio_hi=x["ratio_hi"], ratio_status=x["ratio_status"]))
    return T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("out/v4/d2"))
    ap.add_argument("--out", type=Path, default=Path("results_v4/d2_memory_batch/results"))
    a = ap.parse_args()
    T = summarize(a.root)
    a.out.mkdir(parents=True, exist_ok=True)
    for k, rows in T.items():
        if rows:
            write_csv(a.out / f"{k}.csv", rows)
    print({k: len(v) for k, v in T.items()})


if __name__ == "__main__":
    main()
