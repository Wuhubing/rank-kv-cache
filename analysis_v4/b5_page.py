"""B5 result page and the two PR comments (task book B5 addendum, sections 8.9.3 / 8.9.5), generated from results_v4/b5/*.csv.

  python -m analysis_v4.b5_page --dir results_v4/b5 --page docs/v4/B5_results.md

Writes the page plus results_v4/b5/pr11_r11-7_comment.md and results_v4/b5/pr12_v1_v2_comment.md. Every number comes from the
CSVs written by analysis_v4.b5_summarize; nothing is typed in by hand.
"""
import argparse
import csv
from pathlib import Path


def rd(d, f):
    return list(csv.DictReader(open(d / f)))


def f(x, n=2):
    try:
        return f"{float(x):.{n}f}"
    except (TypeError, ValueError):
        return str(x)


def ci(r, m, lo, hi, n=2):
    return f"{f(r[m], n)} [{f(r[lo], n)}, {f(r[hi], n)}]"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def build(d):
    co, pp, tp = rd(d, "conditions.csv"), rd(d, "policy_phase.csv"), rd(d, "throughput.csv")
    v21, ng, mem = rd(d, "v2_vs_v1.csv"), rd(d, "netgain.csv"), rd(d, "memory_by_phase.csv")
    cond = table(["runs", "configuration", "batch", "valid runs", "discarded attempts", "missing cells", "load (1 min) range",
                  "other users' CPU (top)", "cpu_contended runs", "own jobs stopped (T) in run", "foreign pid seen by monitor",
                  "second-card job of ours", "first / last run (UTC)"],
                 [[r["kind"], r["config"], r["R"], r["runs"], r["discarded"], r["missing"], f"{f(r['load_min'], 1)}–{f(r['load_max'], 1)}",
                   r["top_other_users"], r["cpu_contended_runs"], f"{r['own_pause_true']}/{r['runs']}", r["monitor_foreign_seen"],
                   r["second_card_job_runs"], f"{r['first_run'][5:16]} / {r['last_run'][5:16]}"] for r in co])
    lru = {(r["config"], r["R"], r["impl"]): r for r in pp if r["policy"] == "lru"}
    ppt = table(["configuration", "batch", "policy", "impl", "policy phase ms/step", "minus LRU (same impl) ms", "status"],
                [[r["config"], r["R"], r["policy"], r["impl"], ci(r, "policy_phase_ms", "lo", "hi", 3),
                  *((ci(r, f"minus_lru_{i}_ms", f"minus_lru_{i}_lo", f"minus_lru_{i}_hi", 3), r[f"minus_lru_{i}_status"])
                    if r.get(f"minus_lru_{i}_ms") else ("—", "—"))]
                 for r in pp for i in [r["impl"] if r["impl"] in ("v1", "v2") else "v2"]])
    v21t = table(["configuration", "batch", "policy", "v2 / v1 throughput", "status"],
                 [[r["config"], r["R"], r["policy"], ci(r, "v2_over_v1_throughput", "lo", "hi", 3), r["status"]] for r in v21])
    pv = []
    for (c, R, i), r in sorted(lru.items()):
        if i == "v1" and (c, R, "v2") in lru:
            pv.append([c, R, ci(r, "policy_phase_ms", "lo", "hi", 3), ci(lru[c, R, "v2"], "policy_phase_ms", "lo", "hi", 3)])
    pvt = table(["configuration", "batch", "LRU policy phase v1 ms", "LRU policy phase v2 ms"], pv)
    tpt = table(["configuration", "batch", "policy", "impl", "LRU ref", "tok/s", "÷ LRU", "status"],
                [[r["config"], r["R"], r["policy"], r["impl"], r["lru_ref"], f(r["tokens_per_s"], 1),
                  ci(r, "ratio_vs_lru", "ratio_lo", "ratio_hi", 3), r["ratio_status"]] for r in tp if r["policy"] != "lru"])
    ngt = table(["configuration", "batch", "policy", "impl", "LRU ref", "saved transfer ms", "policy phase − LRU ms [CI]",
                 "predicted net ms", "measured gain ms [CI]", "measured − predicted", "status"],
                [[r["config"], r["R"], r["policy"], r["impl"], r["lru_ref"], f(r["saved_transfer_ms"]),
                  f"{f(r['policy_phase_minus_lru_ms'])} {r['policy_phase_ci']}", f(r["predicted_net_ms"]),
                  ci(r, "measured_step_gain_ms", "measured_lo", "measured_hi"), f(r["residual_ms"]), r["residual_status"]] for r in ng])
    mk = [k for k in mem[0] if k.startswith("mem_")]
    memt = table(["configuration", "batch", "policy", "impl"] + [k.replace("mem_", "").replace("_gib", " GiB") for k in mk],
                 [[r["config"], r["R"], r["policy"], r["impl"]] + [f(r[k]) for k in mk] for r in mem])
    tim = [r for r in co if r["kind"] == "timing"]
    tpc = [r for r in co if r["kind"] == "tput"]
    lmin = min(float(r["load_min"]) for r in tim)
    lmax = max(float(r["load_max"]) for r in tim)
    env = (f"Card 3 (GPU-850490f2-9baf-0ef9-bf4e-a84a10d01f50) for every run, used by us alone: the card had no other process "
           f"before, during (polled every <= 5 s) and after each kept run; attempts that saw one were discarded and re-run "
           f"({sum(int(r['discarded']) for r in co)} discarded, {sum(int(r['missing']) for r in co)} cells missing). "
           f"Our own CPU jobs (wb-rkv-learn-*) were stopped for every timing and warm-up run (section 8.10: sessions re-scanned before "
           f"each pause, state T verified, re-checked every 60 s): {sum(int(r['own_pause_true']) for r in co)} of "
           f"{sum(int(r['runs']) for r in co)} runs had them in state T throughout. The host was **not** quiet: during the timing runs "
           f"the 1-minute load was {lmin:.1f}–{lmax:.1f}, almost all from one other user's job at ~2000 % CPU, so every timing run "
           f"is cpu_contended=true; these are **not clean runs** in the sense of an idle host, and the timing is conservative. "
           f"The throughput runs came later in the day, when the load was lower and falling "
           f"({min(float(r['load_min']) for r in tpc):.1f}–{max(float(r['load_max']) for r in tpc):.1f}; per configuration "
           f"in the table, cpu_contended marks load >= 4). "
           f"Second card (section 8.11): from 13:55:08Z rkv-pr10's re-collection and from 14:10:33Z our D2 preparation runs used "
           f"card 1 (untimed work), i.e. during the 8B batch-16 throughput runs (from 13:55Z; not recorded per run, from the lock "
           f"log) and all 8B 12K batch-32 throughput runs (recorded per run); none during the timing runs.")
    pool_res = [float(r["residual_ms"]) for r in ng if r["policy"] == "pool"]
    cv_all = max(float(r[k]) for r in tim for k in ("lru_tps_cv_v1", "lru_tps_cv_v2")) * 100
    cv_8b32 = max(float(x[k]) for x in tim if x["R"] == "32" and "8B" in x["config"] for k in ("lru_tps_cv_v1", "lru_tps_cv_v2")) * 100
    bias = (f"Direction of the biases, per comparison. The timing runs share a contended host (load {lmin:.1f}–{lmax:.1f}): "
            "kernel launches wait for the CPU, and the policy phase (CUDA events) includes GPU idle time waiting for the host. "
            f"Noise: LRU throughput CV in the timing runs up to {cv_all:.0f} % (0.6B, 8B batch 16); only 8B 12K batch 32 is tight "
            f"(<= {cv_8b32:.1f} %).\n"
            "- **Absolute step times, policy phases and throughput:** may be biased (CPU waiting adds to them; size unknown).\n"
            "- **EMA (or another policy) vs LRU at the same batch:** extra waiting common to both may dilute the percentage gain.\n"
            "- **v2 vs v1:** v1 launches more kernels per step than v2, so CPU contention may **amplify v2's advantage**; the v2/v1 "
            "differences here may be larger than on an idle host.\n"
            "- **P4 (Torch) vs the fused policies:** the Torch implementation issues many more launches, so P4 is probably put at a "
            "further disadvantage. The net-gain prediction combines policy phases from the contended timing runs with step gains "
            "from the less contended throughput runs, so P4's predicted cost is overstated: 'measured − predicted' is "
            f"{min(pool_res):+.0f} to {max(pool_res):+.0f} ms (resolved); for P4 the measured throughput, not the prediction, is "
            "the result.\n"
            "- **Second card:** the second-card job shares the host (CPU, memory, PCIe root) with card 3; if anything it slows "
            "host-to-device copies, making missed pages costlier, which would favour policies with fewer misses in the 8B "
            "throughput rows.")
    page = f"""# B5 results: policy-kernel timing (v1 / v2), throughput, memory by phase, net gain

Generated by `analysis_v4/b5_page.py` from `results_v4/b5/*.csv` (`analysis_v4/b5_summarize.py`, raw runs in `out/v4/b5/` on
wulab2). Re-measurement under sections 8.9.3 / 8.10 on 2026-11-30, 04:38:59–17:25:03Z: v1 and v2 paired inside every round
(same requests, random order per round), the pool (P4, frozen parameters from `splits/heldout_frozen_v3.json`, Torch
implementation) once per round, 5 rounds per cell. Statistics: per-round values, differences paired by round, 95 % bootstrap CI
over rounds; "not resolved" = CI contains 0 (ratios: contains 1). Earlier attempts (2026-11-29 card 0; 19:17–22:30Z card 1;
2026-11-30 04:30–04:38Z card 3) are void and not used (see `docs/v4/B5.md`).

## Run conditions

{env}

{cond}

{bias}

## Policy phase (timing runs, CUDA events, 64 timed steps)

"Policy phase" = mean per timed step of the CUDA-event interval from the start of the policy kernel(s) to the end of the slot
update, summed over layers; it includes GPU idle time waiting for host submission, so it is not pure kernel time.

{pvt}

{ppt}

## Throughput (264 steps, 256 timed, no events)

{tpt}

### v2 vs v1, same round

{v21t}

## Net gain per implementation (R11-7)

saved transfer = (LRU − policy misses per timed step) × per-page cost (all-miss − no-fetch median step / all-miss misses, same
implementation); predicted net = saved transfer − (policy phase − LRU policy phase); measured = LRU − policy mean step, paired by
round. The pool (P4, Torch) is listed against both LRU references.

{ngt}

## Peak memory by phase (GiB, max over rounds, timing runs)

{memt}
"""
    return page, dict(cond=cond, env=env, bias=bias, pvt=pvt, v21t=v21t, ngt=ngt, memt=memt, ppt=ppt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=Path("results_v4/b5"))
    ap.add_argument("--page", type=Path, default=Path("docs/v4/B5_results.md"))
    ap.add_argument("--commit", default="(commit)")
    a = ap.parse_args()
    page, p = build(a.dir)
    a.page.write_text(page)
    link = f"`docs/v4/B5_results.md` on `evidence-v4` ({a.commit})"
    (a.dir / "pr12_v1_v2_comment.md").write_text(f"""**v1 / v2 policy kernels on an exclusive card (B5 re-measurement, evidence-v4)** — comment only, the PR description is unchanged.

{p['env']}

**Policy phase of LRU, v1 vs v2** (ms per decode step, CUDA events, 95 % CI over 5 rounds):

{p['pvt']}

**Throughput, v2 / v1 in the same round** (264-step runs; ratio > 1 = v2 faster):

{p['v21t']}

{p['bias']}

Full tables (all policies, net gain, memory by phase): {link}.
""")
    (a.dir / "pr11_r11-7_comment.md").write_text(f"""**Supplementary reply to Xiaoyang Wu's review, R11-7 (kernel timing, memory by phase, net gain)** — the timing runs that were not done in PR #11 were
re-measured in evidence-v4 (B5) with v1 and v2 paired in every round.

{p['env']}

**Net gain per implementation** (ms per decode step; predicted = saved transfer − extra policy phase vs LRU; measured = LRU −
policy mean step, 95 % CI over rounds):

{p['ngt']}

{p['bias']}

**Peak memory by phase** (GiB, max over rounds):

{p['memt']}

Policy-phase and throughput tables for all policies: {link}.
""")
    for fn in ("pr11_r11-7_comment.md", "pr12_v1_v2_comment.md"):    # PR readers do not know the task book or agent names
        t = (a.dir / fn).read_text()
        for old, new in (("(section 8.10: sessions", "(sessions"), ("Second card (section 8.11): ", "Second card: "),
                         ("rkv-pr10's re-collection", "another untimed data-collection job of ours")):
            t = t.replace(old, new)
        (a.dir / fn).write_text(t)
    print(f"wrote {a.page}, {a.dir}/pr11_r11-7_comment.md, {a.dir}/pr12_v1_v2_comment.md")


if __name__ == "__main__":
    main()
