"""D2: batch size and measured throughput under a fixed KV-slot budget (Qwen3-8B), per sections 8.9.1 / 8.9.4 / 8.9.5.

  CUDA_VISIBLE_DEVICES=<card> python -m analysis_v4.d2_bench --slots results_v4/d2_memory_batch/slots/slots.json \
      --target-b 96 --lru-batch 32 --out out/v4/d2/b96_m32 [--rounds 5 --steps 264 --warmup 8 --tokens 16384] [--wait-clean]
  ... --lru-curve 16 20 24 28 32 36 40      # LRU batch-throughput curve (prediction only, not a concurrent control)

Budget: M = lru_batch x (36 layers x target_b slots x 64 KiB) is a **KV-slot budget** (the Quest page summaries, ~302 MB per
16K request on 8B, and activations are outside it, so equal M is not equal total GPU memory). A policy's batch is
floor(M / its slot bytes per sequence); B_pi from the 8B tuning replay (slots file; not re-chosen, nothing chosen on test
documents). Configurations in every round's random order:
  * main points: each policy at its largest in-budget batch (LRU, EMA, allocation + EMA, and the pool when the slots file has it);
  * smaller candidates: every non-LRU policy also at LRU's batch and at (its batch - 1) when that is above LRU's;
  * diagnostics (8.9.4 #4, adopted O2): LRU at the EMA / allocation (/ pool) batches - out of budget, labelled so.
Checks, reported separately: (a) GPU implementation = simulator (LRU and pool exact per request and layer; EMA +-2 per request
and layer, with the per-request total difference also reported); (b) equal misses vs LRU at the same batch and the same
requests (miss rate over all 264 steps and over the 256 timed steps).
Every run (preparation, warm-up, timed) follows analysis_v4.run_guard (clean card before / during / after; unclean attempts go
to discarded_runs; retries used up -> the cell is missing and the exit code is 4; failed checks (a) -> exit code 5).
Requests: splits/longctx_8b_v1.json prompts with >= --tokens tokens in rid order, cut to --tokens; repeated cyclically when a
batch needs more (recorded). Policy kernel: --policy-impl (default v2); the pool is a Torch implementation.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from analysis_v2.s7_bench import cut, frozen, load_prompts
from analysis_v3.e_bench import gpu_state

PAGE = 64 * 1024


def build_configs(pol, M, curve=None):
    """name -> dict(policy, R, role, in_budget). pol: name -> dict(slots=...)."""
    cfgs = {}
    if curve:
        for R in curve:
            cfgs[f"lru@{R}"] = dict(policy="lru", R=R, role="curve", in_budget=None)
        return cfgs
    maxb = {k: int(M // (v["slots"] * PAGE)) for k, v in pol.items()}
    R0 = maxb["lru"]
    for k in pol:
        cfgs[f"{k}@{maxb[k]}"] = dict(policy=k, R=maxb[k], role="main")
    for k in pol:
        if k == "lru":
            continue
        for R in sorted({R0, maxb[k] - 1}):
            if R0 <= R < maxb[k]:
                cfgs.setdefault(f"{k}@{R}", dict(policy=k, R=R, role="candidate"))
        cfgs.setdefault(f"lru@{maxb[k]}", dict(policy="lru", R=maxb[k], role="diagnostic"))
    for c in cfgs.values():
        c["in_budget"] = c["R"] * pol[c["policy"]]["slots"] * PAGE <= M
        if not c["in_budget"]:
            c["role"] = "diagnostic (out of budget)"
    return cfgs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slots", type=Path, required=True)
    ap.add_argument("--lru-batch", type=int, help="KV-slot budget M = this many LRU sequences at --target-b slots per layer")
    ap.add_argument("--target-b", type=int, default=96)
    ap.add_argument("--lru-curve", type=int, nargs="+", help="instead: LRU only, at these batch sizes (prediction)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="splits/longctx_8b_v1.json")
    ap.add_argument("--frozen", default="splits/heldout_frozen_8b.json")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=264)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--policy-impl", choices=["v1", "v2"], default="v2")
    ap.add_argument("--wait-clean", action="store_true")
    ap.add_argument("--wait-max", type=int, default=1800)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--prep-only", action="store_true",
                    help="section 8.11: run only the (untimed) preparation runs and checks (a), (b); save them in --out for "
                         "--prep-from (meant for the second card)")
    ap.add_argument("--prep-from", type=Path, help="reuse preparation runs saved by --prep-only (same arguments required); "
                    "a config whose saved tokens / ranks differ from the timed runs is re-prepared on this card")
    a = ap.parse_args()
    import torch
    import gpu_bench_batch2 as gb2
    import kvpolicy as kp
    from analysis_v3 import c4_alloc as c4
    from analysis_v4 import run_guard as rg
    sl = json.loads(a.slots.read_text())
    L, TB = sl["layers"], a.target_b
    assert sl["target_lru_B"] == TB, "slots file does not match --target-b"
    alpha_f, _ = frozen(a.frozen)
    alpha = alpha_f[TB]
    assert abs(alpha - sl["alpha"]) < 1e-12
    p4 = json.loads(Path("splits/heldout_frozen_v3.json").read_text())["models"]["8b"]["budgets"][str(TB)]["p4"]["kw"]
    pol = {"lru": dict(pol="lru", budgets=[TB] * L)}
    if not a.lru_curve:
        pol["ema"] = dict(pol="ema", budgets=[sl["B_pi"]["ema"]["nominal_B"]] * L)
        pol["alloc_ema"] = dict(pol="ema", budgets=list(sl["B_pi"]["alloc+ema"]["alloc"]))
        if "pool" in sl["B_pi"]:
            pol["pool"] = dict(pol="pool", budgets=[sl["B_pi"]["pool"]["nominal_B"]] * L)
    for v in pol.values():
        v["slots"] = sum(v["budgets"])
    M = None if a.lru_curve else a.lru_batch * L * TB * PAGE
    cfgs = build_configs(pol, M, a.lru_curve)
    split, tok, model, prompts = load_prompts(a.split, "all", 35)
    reqs = [(rid, cut(p, a.tokens)) for rid, p in prompts if len(p) >= a.tokens]
    a.out.mkdir(parents=True, exist_ok=True)
    meta = dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, kv_slot_budget_bytes=M,
                budget_note="M is a KV-slot budget; Quest page summaries (~302 MB per 16K request on 8B, docs/v4/B3.md) and "
                            "activations are outside it, so equal M is not equal total GPU memory",
                alpha=alpha, p4=p4, policies={k: dict(budget_per_layer=v["budgets"], slots_per_seq=v["slots"]) for k, v in pol.items()},
                configs={k: dict(v, kv_slot_bytes=v["R"] * pol[v["policy"]]["slots"] * PAGE,
                                 repeated_requests=max(0, v["R"] - len(reqs))) for k, v in cfgs.items()},
                requests=[r for r, _ in reqs],
                pool_discrete_saving=(sl["B_pi"]["pool"]["slots_per_seq"] / (L * TB) - 1) if "pool" in sl["B_pi"] else None,
                start=gpu_state())
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps(meta["configs"]), flush=True)

    def prompts_for(R):
        return [reqs[i % len(reqs)][1] for i in range(R)]

    def free():
        """Drop unreachable tensors (reference cycles keep a previous run's buffers alive) before the next run; b128_m32's
        preparation ran out of memory at batch 32 right after batch 35 / 36 had fit (2026-11-30)."""
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    def one(name, steps=a.steps, record=False):
        free()
        print(f"[mem] before {name}: allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB, reserved "
              f"{torch.cuda.memory_reserved() / 2**30:.2f} GiB", flush=True)
        c = cfgs[name]
        p = pol[c["policy"]]
        al = alpha if p["pol"] == "ema" else (p4["alpha"] if p["pol"] == "pool" else 0.0)
        return gb2.run(model, prompts_for(c["R"]), p["pol"], steps, p["budgets"], alpha=al, warmup=a.warmup,
                       record_scores=record, policy_impl=a.policy_impl, pool_beta=p4["beta"])

    wait_cap = a.wait_max if a.wait_clean else 0
    exit_code = 0

    def guarded(fn, pause=True):
        recs = []
        for attempt in range(a.retries + 1):
            try:
                if a.prep_only:     # section 8.11 #6: untimed second-card work runs to the end; other processes only recorded
                    res, rec = rg.guarded(fn, gpu_state, wait_max=0, probe=lambda: [], pause=False)
                    rec["clean"], rec["note"] = True, "untimed preparation run (second card): other processes recorded, not a validity condition"
                else:
                    res, rec = rg.guarded(fn, gpu_state, wait_max=wait_cap, pause=pause)
            except rg.UncleanCard as e:
                res, rec = None, dict(clean=False, error=str(e))
            rec["attempt"] = attempt
            if rec["clean"]:
                return res, rec, recs
            recs.append(rec)
            res = None
            torch.cuda.empty_cache()
        return None, None, recs

    prep, checks, prep_misses, discarded, missing, prep_source = {}, {}, {}, [], [], {}
    FP_KEYS = ("slots", "target_b", "lru_batch", "lru_curve", "split", "frozen", "steps", "warmup", "tokens", "policy_impl")
    fingerprint = {k: meta["args"][k] for k in FP_KEYS}
    if a.prep_from:
        pf = a.prep_from / "prep.json"
        saved = json.loads(pf.read_text()) if pf.exists() else None
        if saved and saved["fingerprint"] == fingerprint:
            for name in cfgs:
                if name in saved["prep_misses"] and (a.prep_from / f"prep_{name}.npz").exists():
                    z = np.load(a.prep_from / f"prep_{name}.npz")
                    prep[name] = dict(ranks=z["ranks"].astype(np.int64), gen=json.loads(str(z["gen"])))
                    checks[name], prep_misses[name] = saved["checks"][name], saved["prep_misses"][name]
                    prep_source[name] = f"second card ({saved['card']}, {saved['time']})"
                    if not checks[name]["gpu_equals_simulator"]:
                        exit_code = max(exit_code, 5)
            print(f"prep from {a.prep_from}: {sorted(prep)}", flush=True)
        else:
            print(f"prep from {a.prep_from}: not usable (missing or different arguments); preparing here", flush=True)

    def do_prep(name):
        nonlocal exit_code, discarded
        c = cfgs[name]
        p = pol[c["policy"]]
        res, rec, bad = guarded(lambda: one(name, record=(p["pol"] in ("ema", "pool"))), pause=False)
        discarded += [dict(phase="prep", config=name, **b) for b in bad]
        if res is None:
            missing.append(dict(phase="prep", config=name))
            exit_code = max(exit_code, 4)
            return False
        R = c["R"]
        diff_layer, diff_req, outside = 0, [], 0
        if p["pol"] == "pool":
            Tn = len(res["scores"])
            for r in range(R):
                pm = max(len(res["scores"][t][l][r]) for t in range(Tn) for l in range(L))
                S = np.full((Tn, L, pm), np.nan, np.float32)
                for t in range(Tn):
                    for l in range(L):
                        row = res["scores"][t][l][r]
                        S[t, l, :len(row)] = row
                ref, _ = c4.pool_run(res["ranks"][:, r], S, p["slots"], "ema", alpha=p4["alpha"], signal="allrank",
                                     beta=p4["beta"])
                d = int(res["misses"][r].sum()) - ref
                diff_req.append(d)
                outside += d != 0
        else:
            for r in range(R):
                tot = 0
                for l in range(L):
                    Rl = res["ranks"][:, r, l]
                    if p["pol"] == "lru":
                        sim = kp.simulate(Rl, None, p["budgets"][l], "lru")["misses"]
                        tol = 0
                    else:
                        Tn = len(res["scores"])
                        Pm = max(len(res["scores"][t][l][r]) for t in range(Tn))
                        S = np.full((Tn, Pm), np.nan, np.float32)
                        for t in range(Tn):
                            row = res["scores"][t][l][r]
                            S[t, :len(row)] = row
                        sim = kp.simulate(Rl, S, p["budgets"][l], "ema", alpha=alpha)["misses"]
                        tol = 2
                    d = int(res["misses"][r, l]) - sim
                    diff_layer = max(diff_layer, abs(d))
                    outside += abs(d) > tol
                    tot += d
                diff_req.append(tot)
        checks[name] = dict(gpu_equals_simulator=outside == 0, streams_outside_tolerance=outside,
                            tolerance="exact" if p["pol"] in ("lru", "pool") else "+-2 per request and layer",
                            max_abs_diff_per_layer=diff_layer, per_request_total_diff=diff_req, prep_record=rec)
        if outside:
            exit_code = max(exit_code, 5)
        sm = np.array(res["step_misses"])
        prep_misses[name] = dict(all_steps=int(sm.sum()), timed_steps=int(sm[a.warmup:].sum()))
        prep[name] = dict(ranks=res["ranks"], gen=res["gen"])
        print(f"prep {name}: R={R} misses {int(res['misses'].sum())} outside={outside}", flush=True)
        del res
        torch.cuda.empty_cache()
        prep_source[name] = "this card"
        return True
    for name in cfgs:
        if name not in prep:
            do_prep(name)
    if a.prep_only:
        import subprocess as _sp
        card = _sp.run(["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0"), "--query-gpu=index,uuid",
                        "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        for name, v in prep.items():
            np.savez_compressed(a.out / f"prep_{name}.npz", ranks=np.asarray(v["ranks"]).astype(np.int32),
                                gen=json.dumps(v["gen"]))
        (a.out / "prep.json").write_text(json.dumps(dict(fingerprint=fingerprint, card=card,
                                                         time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                                         checks=checks, prep_misses=prep_misses, missing=missing,
                                                         discarded_runs=discarded), default=str))
        meta["end"], meta["exit_code"], meta["prep_only"] = gpu_state(), exit_code, True
        (a.out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
        if exit_code:
            raise SystemExit(exit_code)
        return
    equal_miss = {}                            # (b) equal misses vs LRU at the same batch (same request list)
    for name, c in cfgs.items():
        ref = f"lru@{c['R']}"
        if c["policy"] != "lru" and ref in prep_misses and name in prep_misses:
            acc_all = c["R"] * L * 64 * a.steps
            acc_timed = c["R"] * L * 64 * (a.steps - a.warmup)
            equal_miss[name] = dict(lru_reference=ref,
                                    miss_rate_all=prep_misses[name]["all_steps"] / acc_all,
                                    lru_miss_rate_all=prep_misses[ref]["all_steps"] / acc_all,
                                    miss_rate_timed=prep_misses[name]["timed_steps"] / acc_timed,
                                    lru_miss_rate_timed=prep_misses[ref]["timed_steps"] / acc_timed,
                                    policy_not_above_lru_all=prep_misses[name]["all_steps"] <= prep_misses[ref]["all_steps"],
                                    policy_not_above_lru_timed=prep_misses[name]["timed_steps"] <= prep_misses[ref]["timed_steps"])
    runs, warmups = [], []
    names = [n for n in cfgs if n in prep]
    for rnd in range(a.rounds):
        seed = rnd + 1000 * (a.lru_batch or 0) + 100000 * (TB == 128) + (7 if a.lru_curve else 0)
        order = [names[i] for i in np.random.default_rng(seed).permutation(len(names))]
        _, wrec, wbad = guarded(lambda: one(names[0], steps=max(a.warmup + 8, 24)))
        warmups.append(dict(round=rnd, clean=wrec is not None, discarded=wbad))
        for name in order:
            res, rec, bad = guarded(lambda: one(name))
            discarded += [dict(phase="timed", config=name, round=rnd, **b) for b in bad]
            if res is None:
                missing.append(dict(phase="timed", config=name, round=rnd))
                exit_code = max(exit_code, 4)
                continue
            lat = res["lat"]
            R = cfgs[name]["R"]
            n = len(lat) - a.warmup
            tok_ok = res["gen"] == prep[name]["gen"]
            rank_ok = bool(np.array_equal(res["ranks"], prep[name]["ranks"]))
            if not (tok_ok and rank_ok) and prep_source.get(name, "").startswith("second card"):
                old = prep_source[name]                # section 8.11: re-prepare on this card instead of trusting the copy
                del prep[name]
                if do_prep(name):
                    prep_source[name] = f"this card (saved preparation from {old} differed from the timed run)"
                    tok_ok = res["gen"] == prep[name]["gen"]
                    rank_ok = bool(np.array_equal(res["ranks"], prep[name]["ranks"]))
            if not (tok_ok and rank_ok):
                exit_code = max(exit_code, 5)
            runs.append(dict(config=name, policy=cfgs[name]["policy"], R=R, role=cfgs[name]["role"],
                             in_budget=cfgs[name]["in_budget"], round=rnd, seed=seed, position=order.index(name),
                             lat_ms=(lat * 1e3).tolist(), step_misses=res["step_misses"].tolist(),
                             page_step=res["page_step"].tolist(), misses=int(res["misses"].sum()),
                             misses_per_request=res["misses"].sum(1).tolist(),
                             tokens_per_s=R * n / float(lat[a.warmup:].sum()),
                             median_ms=float(np.median(lat[a.warmup:]) * 1e3), ranks_equal_prep=rank_ok,
                             tokens_equal_prep=tok_ok,
                             mem_phases=dict(prefill_forward=res["peak_prefill_forward"], migration=res["peak_migration"],
                                             decode_start=res["mem_start"], decode_warmup=res["peak_decode_warmup"],
                                             decode_steady=res["peak_decode_steady"]),
                             kv_slot_bytes=R * pol[cfgs[name]["policy"]]["slots"] * PAGE, host_bytes=res["host_bytes"],
                             **rec))
            print(f"round {rnd} {name} median {runs[-1]['median_ms']:.1f} ms {runs[-1]['tokens_per_s']:.1f} tok/s "
                  f"monitor {rec['monitor_foreign_pids']} load {rec['before']['loadavg1']:.1f}", flush=True)
            del res
            torch.cuda.empty_cache()
        (a.out / "runs.json").write_text(json.dumps(dict(checks=checks, equal_miss=equal_miss, prep_source=prep_source,
                                                         runs=runs, warmups=warmups,
                                                         discarded_runs=discarded, missing=missing), default=str))
    meta["end"] = gpu_state()
    meta["exit_code"] = exit_code
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
