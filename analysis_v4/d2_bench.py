"""D2: trade GPU memory for batch size (Qwen3-8B). Every policy runs at the largest batch that fits a fixed KV-cache memory
budget M with its own slot count B_pi (results_v4/d2_memory_batch/slots/slots.json, 8B dev only).

  CUDA_VISIBLE_DEVICES=<card> python -m analysis_v4.d2_bench --slots results_v4/d2_memory_batch/slots/slots.json \
      --lru-batch 32 --out out/v4/d2/m32 [--rounds 5 --steps 264 --warmup 8 --tokens 12288] [--wait-clean]

M = lru_batch x (36 layers x 96 slots x 64 KiB). Max batch of a policy = floor(M / (its slots per sequence x 64 KiB)):
LRU 96 per layer; EMA at its uniform B_pi; allocation + EMA at its per-layer budgets (total B_pi slots per sequence).
Requests: splits/longctx_8b_v1.json prompts with >= --tokens tokens in rid order, cut to --tokens (as analysis_v3.e_bench);
if a batch needs more requests than exist, the list is repeated (recorded as "repeated_requests").
Per configuration (policy, budget, batch): a preparation run (not timed) checks per-request misses against the simulator
(LRU exact; the EMA from the scores the run recorded, within +-2 per request and layer, as tests/test_gpu_bench_batch2.py)
and stores ranks / tokens; then --rounds rounds, each a discarded warm-up run and every configuration once in a random
order (seed = round + 1000 * lru_batch). Per run: per-step wall latency (TPOT: one token per request per step), per-step
misses, throughput over the timed steps, GPU memory by phase, card state (other processes) before and after.
overlap=False (as part E).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from analysis_v2.s7_bench import cut, frozen, load_prompts
from analysis_v3.e_bench import gpu_state, wait_clean

PAGE = 64 * 1024


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slots", type=Path, required=True)
    ap.add_argument("--lru-batch", type=int, help="memory budget M = this many LRU sequences at --target-b slots per layer")
    ap.add_argument("--target-b", type=int, default=96, help="LRU slots per layer (96 or 128); B_pi from the matching slots file")
    ap.add_argument("--lru-curve", type=int, nargs="+", help="instead: LRU only, at these batch sizes (batch-throughput curve)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="splits/longctx_8b_v1.json")
    ap.add_argument("--frozen", default="splits/heldout_frozen_8b.json")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=264)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--policy-impl", choices=["v1", "v2"], default="v2", help="gpu_bench_batch2 policy kernel (PR #12)")
    ap.add_argument("--wait-clean", action="store_true")
    ap.add_argument("--wait-max", type=int, default=1800)
    ap.add_argument("--retries", type=int, default=2)
    a = ap.parse_args()
    import torch
    import gpu_bench_batch2 as gb2
    import kvpolicy as kp
    sl = json.loads(a.slots.read_text())
    L = sl["layers"]
    alpha_f, _ = frozen(a.frozen)
    TB = a.target_b
    assert sl["target_lru_B"] == TB, "slots file does not match --target-b"
    alpha = alpha_f[TB]
    assert abs(alpha - sl["alpha"]) < 1e-12
    if a.lru_curve:
        M = None
        cfgs = {f"lru_R{R}": dict(pol="lru", budgets=[TB] * L, slots=L * TB, R=R) for R in a.lru_curve}
    else:
        M = a.lru_batch * L * TB * PAGE
        ema_b = sl["B_pi"]["ema"]["nominal_B"]
        alloc = sl["B_pi"]["alloc+ema"]["alloc"]
        cfgs = {"lru": dict(pol="lru", budgets=[TB] * L, slots=L * TB),
                "ema": dict(pol="ema", budgets=[ema_b] * L, slots=L * ema_b),
                "alloc_ema": dict(pol="ema", budgets=list(alloc), slots=sum(alloc))}
        if "pool" in sl["B_pi"]:     # G1 >= 10 % rule: only in the slots file of B = 128
            pb = sl["B_pi"]["pool"]["nominal_B"]
            cfgs["pool"] = dict(pol="pool", budgets=[pb] * L, slots=L * pb)
        for c in cfgs.values():
            c["R"] = int(M // (c["slots"] * PAGE))
    split, tok, model, prompts = load_prompts(a.split, "all", 35)
    reqs = [(rid, cut(p, a.tokens)) for rid, p in prompts if len(p) >= a.tokens]
    a.out.mkdir(parents=True, exist_ok=True)
    meta = dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, M_bytes=M, alpha=alpha,
                repeated_requests={k: max(0, v["R"] - len(reqs)) for k, v in cfgs.items()},
                configs={k: dict(budget_per_layer=v["budgets"], slots_per_seq=v["slots"], batch=v["R"],
                                 kv_slot_bytes=v["R"] * v["slots"] * PAGE) for k, v in cfgs.items()},
                requests=[r for r, _ in reqs], start=gpu_state())
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta["configs"]), flush=True)

    def batch_prompts(R):
        return [reqs[i % len(reqs)][1] for i in range(R)]

    p4 = json.loads(Path("splits/heldout_frozen_v3.json").read_text())["models"]["8b"]["budgets"][str(TB)]["p4"]["kw"]

    def one(name, steps=a.steps, record=False):
        c = cfgs[name]
        al = alpha if c["pol"] == "ema" else (p4["alpha"] if c["pol"] == "pool" else 0.0)
        return gb2.run(model, batch_prompts(c["R"]), c["pol"], steps, c["budgets"], alpha=al, warmup=a.warmup,
                       record_scores=record, policy_impl=a.policy_impl, pool_beta=p4["beta"])

    prep, checks = {}, {}
    for name, c in cfgs.items():
        res = one(name, record=(c["pol"] in ("ema", "pool")))
        bad, maxdiff = 0, 0
        if c["pol"] == "pool":
            from analysis_v3 import c4_alloc as c4
            Tn = len(res["scores"])
            for r in range(c["R"]):
                pm = max(len(res["scores"][t][l][r]) for t in range(Tn) for l in range(L))
                S = np.full((Tn, L, pm), np.nan, np.float32)
                for t in range(Tn):
                    for l in range(L):
                        row = res["scores"][t][l][r]
                        S[t, l, :len(row)] = row
                ref, _ = c4.pool_run(res["ranks"][:, r], S, c["slots"], "ema", alpha=p4["alpha"], signal="allrank",
                                     beta=p4["beta"])
                d = abs(int(res["misses"][r].sum()) - ref)
                maxdiff = max(maxdiff, d)
                bad += d > 0
        for r in range(c["R"] if c["pol"] != "pool" else 0):
            for l in range(L):
                R_ = res["ranks"][:, r, l]
                if c["pol"] == "lru":
                    sim = kp.simulate(R_, None, c["budgets"][l], "lru")["misses"]
                else:
                    P = max(len(res["scores"][t][l][r]) for t in range(len(res["scores"])))
                    S = np.full((len(res["scores"]), P), np.nan, np.float32)
                    for t in range(len(res["scores"])):
                        row = res["scores"][t][l][r]
                        S[t, :len(row)] = row
                    sim = kp.simulate(R_, S, c["budgets"][l], "ema", alpha=alpha)["misses"]
                d = abs(int(res["misses"][r, l]) - sim)
                maxdiff = max(maxdiff, d)
                bad += d > (0 if c["pol"] == "lru" else 2)
        checks[name] = dict(streams=c["R"] * L, outside_tolerance=bad, max_abs_diff=maxdiff,
                            misses_per_request=res["misses"].sum(1).tolist())
        prep[name] = dict(ranks=res["ranks"], gen=res["gen"])
        print(f"prep {name}: R={c['R']} misses {int(res['misses'].sum())} check bad={bad} maxdiff={maxdiff}", flush=True)
        del res
        torch.cuda.empty_cache()
    runs, discarded = [], []
    names = list(cfgs)
    for rnd in range(a.rounds):
        seed = rnd + 1000 * (a.lru_batch or 0) + 100000 * (TB == 128) + (7 if a.lru_curve else 0)
        order = [names[i] for i in np.random.default_rng(seed).permutation(len(names))]
        one(names[0], steps=max(a.warmup + 8, 24))
        for name in order:
            for attempt in range(a.retries + 1 if a.wait_clean else 1):
                waited = wait_clean(a.wait_max) if a.wait_clean else 0
                before = gpu_state()
                res = one(name)
                after = gpu_state()
                lat = res["lat"]
                R = cfgs[name]["R"]
                n = len(lat) - a.warmup
                runs.append(dict(config=name, R=R, round=rnd, seed=seed, position=order.index(name),
                                 lat_ms=(lat * 1e3).tolist(), step_misses=res["step_misses"].tolist(),
                                 page_step=res["page_step"].tolist(), misses=int(res["misses"].sum()),
                                 misses_per_request=res["misses"].sum(1).tolist(),
                                 tokens_per_s=R * n / float(lat[a.warmup:].sum()),
                                 median_ms=float(np.median(lat[a.warmup:]) * 1e3),
                                 ranks_equal_prep=bool(np.array_equal(res["ranks"], prep[name]["ranks"])),
                                 tokens_equal_prep=res["gen"] == prep[name]["gen"],
                                 mem_phases=dict(prefill_forward=res["peak_prefill_forward"],
                                                 migration=res["peak_migration"], decode_start=res["mem_start"],
                                                 decode_warmup=res["peak_decode_warmup"],
                                                 decode_steady=res["peak_decode_steady"]),
                                 host_bytes=res["host_bytes"], waited_s=waited, attempt=attempt,
                                 before=before, after=after,
                                 cpu_contended=bool(before["cpu_contended"] or after["cpu_contended"])))
                print(f"round {rnd} {name} R={R} median {runs[-1]['median_ms']:.1f} ms {runs[-1]['tokens_per_s']:.1f} tok/s "
                      f"others {before['other_pids']} {after['other_pids']}", flush=True)
                del res
                torch.cuda.empty_cache()
                if not a.wait_clean or not (before["other_pids"] or after["other_pids"]):
                    break
                if attempt < a.retries:
                    discarded.append(runs.pop())
        (a.out / "runs.json").write_text(json.dumps(dict(checks=checks, runs=runs, discarded_runs=discarded)))
    meta["end"] = gpu_state()
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
