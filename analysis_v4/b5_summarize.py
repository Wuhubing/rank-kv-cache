"""B5 summary (sections 8.9.3 / 8.9.5): policy-phase timing, throughput, v2 vs v1, net-gain tables per implementation.

  python -m analysis_v4.b5_summarize --root out/v4/b5 --out results_v4/b5_timing_8b

Inputs: e_bench outputs timing_06b, timing_8b16, timing_8b32 (--timing, CUDA events) and tput_06b, tput_8b16, tput_8b32
(no events), with v1 / v2 paired inside each round and the pool (P4, Torch) once per round. Only clean runs are used (the
drivers already discard unclean attempts). Statistics: per-round values; differences paired by round; 95 % CI by bootstrap
over rounds (2000, seed 0); a CI containing 0 is "not resolved". Never per decode step as independent samples.
Definitions:
  policy-phase time = mean over timed steps of the CUDA-event phase e2 -> e3 summed over layers (policy kernel(s) + slot
      update; may include GPU idle time waiting for host submission) - not "pure kernel time";
  per-page cost = (all-miss median step - no-fetch median step) / all-miss misses per timed step, same implementation;
  saved transfer = (LRU misses per timed step - policy misses per timed step) x per-page cost;
  predicted net gain = saved transfer - (policy-phase time - LRU policy-phase time);
  measured gain = LRU mean step - policy mean step (timed steps), paired by round; residual = measured - predicted.
"""
import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis_v4.common import write_csv

WARM = 8
PHASES = ("append", "selection", "policy_phase", "index", "attention_and_wait", "spin", "gather")
CFG = {"06b": ("Qwen3-0.6B 16K", "timing_06b", "tput_06b"), "8b16": ("Qwen3-8B 16K", "timing_8b16", "tput_8b16"),
       "8b32": ("Qwen3-8B 12K", "timing_8b32", "tput_8b32")}


def load(d):
    out = {}
    for f in sorted(Path(d).glob("batch*.json*")):
        b = json.load(gzip.open(f, "rt")) if f.name.endswith(".gz") else json.loads(f.read_text())
        out[b["R"]] = b
    return out


def boot(vals, reps=2000, seed=0):
    v = np.asarray(vals, float)
    if len(v) < 2:
        return float(v.mean()) if len(v) else float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(reps)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def resolved(lo, hi):
    return "resolved" if (lo > 0 or hi < 0) else "not resolved"


def by_round(b):
    """{(policy, impl): {round: run}} of clean runs."""
    out = defaultdict(dict)
    for r in b["runs"]:
        if r.get("clean", True):
            out[r["policy"], r.get("impl", "v2")][r["round"]] = r
    return out


def timing_rows(name, b):
    rows, phase_rows = [], []
    br = by_round(b)
    for (pol, impl), rr in sorted(br.items()):
        for rnd, r in rr.items():
            bd = np.array(r["breakdown_ms"])[WARM:]
            phase_rows.append(dict(config=name, R=b["R"], policy=pol, impl=impl, round=rnd,
                                   **{p: float(bd[:, i].mean()) for i, p in enumerate(PHASES)},
                                   mem_prefill_forward_gib=(r["mem_phases"]["prefill_forward"] or 0) / 2**30,
                                   mem_migration_gib=(r["mem_phases"]["migration"] or 0) / 2**30,
                                   mem_decode_warmup_gib=(r["mem_phases"]["decode_warmup"] or 0) / 2**30,
                                   mem_decode_steady_gib=(r["mem_phases"]["decode_steady"] or 0) / 2**30))
    pp = defaultdict(dict)
    for x in phase_rows:
        pp[x["policy"], x["impl"]][x["round"]] = x["policy_phase"]
    for (pol, impl), rr in sorted(pp.items()):
        ref_impl = impl if impl in ("v1", "v2") else None
        mean, lo, hi = boot(list(rr.values()))
        row = dict(config=name, R=b["R"], policy=pol, impl=impl, rounds=len(rr), policy_phase_ms=mean, lo=lo, hi=hi)
        for ri in ([ref_impl] if ref_impl else ["v1", "v2"]):
            lru = pp.get(("lru", ri), {})
            ks = sorted(set(rr) & set(lru))
            if ks and pol != "lru":
                m, l, h = boot([rr[k] - lru[k] for k in ks])
                row[f"minus_lru_{ri}_ms"], row[f"minus_lru_{ri}_lo"], row[f"minus_lru_{ri}_hi"] = m, l, h
                row[f"minus_lru_{ri}_status"] = resolved(l, h)
        rows.append(row)
    return rows, phase_rows


def tput_rows(name, b):
    br = by_round(b)
    stat = {}
    for (pol, impl), rr in br.items():
        stat[pol, impl] = {k: dict(tps=r["tokens_per_s"], mean_step=float(np.mean(r["lat_ms"][WARM:])),
                                   med=float(np.median(r["lat_ms"][WARM:])), p99=float(np.percentile(r["lat_ms"][WARM:], 99)),
                                   mps=float(np.mean(r["step_misses"][WARM:]))) for k, r in rr.items()}
    rows = []
    cost = {}
    for impl in ("v1", "v2"):
        am, nf = stat.get(("allmiss", impl), {}), stat.get(("nofetch", impl), {})
        if am and nf:
            cost[impl] = (np.median([v["med"] for v in am.values()]) - np.median([v["med"] for v in nf.values()])) / \
                np.mean([v["mps"] for v in am.values()])
    for (pol, impl), rr in sorted(stat.items()):
        refs = [impl] if impl in ("v1", "v2") else ["v1", "v2"]
        for ri in refs:
            lru = stat.get(("lru", ri), {})
            ks = sorted(set(rr) & set(lru))
            ratio = boot([rr[k]["tps"] / lru[k]["tps"] for k in ks]) if ks else (float("nan"),) * 3
            dstep = boot([lru[k]["mean_step"] - rr[k]["mean_step"] for k in ks]) if ks else (float("nan"),) * 3
            rows.append(dict(config=name, R=b["R"], policy=pol, impl=impl, lru_ref=ri, rounds=len(ks),
                             tokens_per_s=float(np.mean([rr[k]["tps"] for k in ks])) if ks else float("nan"),
                             ratio_vs_lru=ratio[0], ratio_lo=ratio[1], ratio_hi=ratio[2],
                             ratio_status=resolved(ratio[1] - 1, ratio[2] - 1) if ks else "",
                             mean_step_ms=float(np.mean([rr[k]["mean_step"] for k in ks])) if ks else float("nan"),
                             median_step_ms=float(np.median([rr[k]["med"] for k in ks])) if ks else float("nan"),
                             p99_step_ms=float(np.median([rr[k]["p99"] for k in ks])) if ks else float("nan"),
                             step_gain_vs_lru_ms=dstep[0], step_gain_lo=dstep[1], step_gain_hi=dstep[2],
                             misses_per_step=float(np.mean([rr[k]["mps"] for k in ks])) if ks else float("nan"),
                             lru_misses_per_step=float(np.mean([lru[k]["mps"] for k in ks])) if ks else float("nan"),
                             ms_per_missed_page=cost.get(ri, float("nan"))))
    v2v1 = []
    for pol in sorted({p for p, i in stat if i in ("v1", "v2")}):
        a, c = stat.get((pol, "v2"), {}), stat.get((pol, "v1"), {})
        ks = sorted(set(a) & set(c))
        if ks:
            m, l, h = boot([a[k]["tps"] / c[k]["tps"] for k in ks])
            v2v1.append(dict(config=name, R=b["R"], policy=pol, rounds=len(ks), v2_over_v1_throughput=m, lo=l, hi=h,
                             status=resolved(l - 1, h - 1)))
    return rows, v2v1


def conditions(name, b):
    runs = [r for r in b["runs"]]
    loads = [r["before"]["loadavg1"] for r in runs] + [r["after"]["loadavg1"] for r in runs]
    users = defaultdict(float)
    for r in runs:
        for t in r["before"].get("top_other_cpu", []):
            users[t["user"]] = max(users[t["user"]], t["pcpu"])
    paused = [r.get("own_paused_all_stopped") for r in runs]
    lru_tps = defaultdict(list)
    for r in runs:
        if r["policy"] == "lru":
            lru_tps[r.get("impl", "v2")].append(r["tokens_per_s"])
    return dict(config=name, R=b["R"], runs=len(runs), discarded=len(b.get("discarded_runs", [])),
                missing=len(b.get("missing", [])), load_min=min(loads), load_max=max(loads),
                top_other_users=" ".join(f"{u}:{p:.0f}%" for u, p in sorted(users.items(), key=lambda x: -x[1])[:3]),
                cpu_contended_runs=sum(bool(r.get("cpu_contended")) for r in runs),
                own_pause_true=sum(p is True for p in paused), own_pause_false=sum(p is False for p in paused),
                own_pause_no_processes=sum(p == "no own processes" for p in paused),
                monitor_foreign_seen=sum(bool(r.get("monitor_foreign_pids")) for r in runs),
                lru_tps_cv_v1=float(np.std(lru_tps["v1"]) / np.mean(lru_tps["v1"])) if lru_tps["v1"] else float("nan"),
                lru_tps_cv_v2=float(np.std(lru_tps["v2"]) / np.mean(lru_tps["v2"])) if lru_tps["v2"] else float("nan"),
                checks_failed=len(b.get("check_failures", [])),
                second_card_job_runs=(sum(bool(r.get("second_card_job_present")) for r in runs)
                                      if any("second_card_job_present" in r for r in runs) else "not recorded"),
                first_run=min(r["before"]["time"] for r in runs), last_run=max(r["after"]["time"] for r in runs))


def netgain(trows, prows):
    """Per (config, R, impl, policy): predicted vs measured (throughput runs) with the policy-phase difference (timing runs)."""
    tp = {(r["config"], r["R"], r["policy"], r["impl"], r["lru_ref"]): r for r in trows}
    out = []
    for r in prows:
        if r["policy"] == "lru":
            continue
        for ri in (["v1", "v2"] if r["impl"] == "torch" else [r["impl"]]):
            t = tp.get((r["config"], r["R"], r["policy"], r["impl"], ri))
            ov = r.get(f"minus_lru_{ri}_ms")
            if t is None or ov is None:
                continue
            saved = (t["lru_misses_per_step"] - t["misses_per_step"]) * t["ms_per_missed_page"]
            pred = saved - ov
            meas, mlo, mhi = t["step_gain_vs_lru_ms"], t["step_gain_lo"], t["step_gain_hi"]
            out.append(dict(config=r["config"], R=r["R"], policy=r["policy"], impl=r["impl"], lru_ref=ri,
                            saved_transfer_ms=saved, policy_phase_minus_lru_ms=ov,
                            policy_phase_ci=f"[{r[f'minus_lru_{ri}_lo']:.3f}, {r[f'minus_lru_{ri}_hi']:.3f}]",
                            predicted_net_ms=pred, measured_step_gain_ms=meas, measured_lo=mlo, measured_hi=mhi,
                            residual_ms=meas - pred, residual_lo=mlo - pred, residual_hi=mhi - pred,
                            residual_status=resolved(mlo - pred, mhi - pred)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("out/v4/b5"))
    ap.add_argument("--out", type=Path, default=Path("results_v4/b5_timing_8b"))
    a = ap.parse_args()
    T, PH, TP, V21, CO = [], [], [], [], []
    for key, (name, td, pd) in CFG.items():
        for d, kind in ((td, "timing"), (pd, "tput")):
            if not (a.root / d).exists():
                continue
            for R, b in load(a.root / d).items():
                CO.append(dict(kind=kind, **conditions(name, b)))
                if kind == "timing":
                    t, ph = timing_rows(name, b)
                    T += t
                    PH += ph
                else:
                    tr, v = tput_rows(name, b)
                    TP += tr
                    V21 += v
    MEM = []
    keys = [k for k in (PH[0] if PH else {}) if k.startswith("mem_")]
    grp = defaultdict(list)
    for x in PH:
        grp[x["config"], x["R"], x["policy"], x["impl"]].append(x)
    for (c, R, pol, impl), xs in sorted(grp.items()):
        MEM.append(dict(config=c, R=R, policy=pol, impl=impl, rounds=len(xs), **{k: float(np.max([x[k] for x in xs])) for k in keys}))
    a.out.mkdir(parents=True, exist_ok=True)
    for f, rows in (("policy_phase.csv", T), ("phases_per_round.csv", PH), ("throughput.csv", TP), ("v2_vs_v1.csv", V21),
                    ("conditions.csv", CO), ("netgain.csv", netgain(TP, T)),
                    ("memory_by_phase.csv", MEM)):
        if rows:      # union of keys in first-seen order (rows differ: v1 rows have minus_lru_v1_*, v2 rows minus_lru_v2_*)
            write_csv(a.out / f, rows, header=list(dict.fromkeys(k for r in rows for k in r)))
    for r in T:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    for r in CO:
        print(r)


if __name__ == "__main__":
    main()
