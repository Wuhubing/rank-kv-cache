"""D4: real PCIe contention from a second process on the same card (0.6B, batch 32, E2 settings).

  CUDA_VISIBLE_DEVICES=<card> python -m analysis_v4.d4_bench --peak-gbps P --out out/v4/d4 [--rounds 5] [--wait-clean]

Levels: control (interferer runs, no copies) and copies at 25 / 50 / 75 % of the C1b peak P (analysis_v4.d4_interferer).
Per round: the levels in a random order; per level the interferer is started, given 5 s, then a discarded warm-up run and
LRU, EMA, allocation + EMA and Bélády once each in a random order; the interferer is stopped and its achieved rate read.
Requests, budgets, alpha, allocation, steps, warm-up and the Bélády next-use table as analysis_v3.e_bench for batch 32
(splits/longctx_v1.json, heldout_frozen_v1.json, 16K tokens, B = 96, 264 steps, 8 warm-up). overlap=False.
"Other processes" on the card exclude this run's own interferer (recorded separately).
Summary (analysis_v4.d4_summarize): per level, throughput ratio vs LRU paired by round, transfer share from the D2
regression (step = a + b * misses + c * page step over the level's policy steps), and the prediction 1 / (1 - s * r).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from analysis_v2.s7_bench import cut, frozen, load_prompts
from analysis_v3.e_bench import gpu_state, wait_clean

LEVELS = [("control", None), ("25", 0.25), ("50", 0.50), ("75", 0.75)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--peak-gbps", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=264)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--policy-impl", choices=["v1", "v2"], default="v2", help="gpu_bench_batch2 policy kernel (PR #12)")
    ap.add_argument("--wait-clean", action="store_true")
    ap.add_argument("--wait-max", type=int, default=1800)
    a = ap.parse_args()
    import torch
    import gpu_bench_batch as gbb
    import gpu_bench_batch2 as gb2
    import kvpolicy as kp
    split, tok, model, prompts = load_prompts("splits/longctx_v1.json", "all", 35)
    alpha_f, alloc_f = frozen("splits/heldout_frozen_v1.json")
    alpha, alloc = alpha_f[96], alloc_f[96]
    reqs = [(rid, cut(p, a.tokens)) for rid, p in prompts if len(p) >= a.tokens][:a.batch]
    P = [p for _, p in reqs]
    a.out.mkdir(parents=True, exist_ok=True)
    meta = dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, alpha=alpha, alloc=alloc,
                requests=[r for r, _ in reqs], start=gpu_state())
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))

    def one(pol, steps=a.steps, nxt=None):
        kw = dict(K=64, warmup=a.warmup, policy_impl=a.policy_impl)
        if pol == "belady":
            return gb2.run(model, P, "belady", steps, 96, nxt=nxt, **kw)
        if pol == "ema":
            return gb2.run(model, P, "ema", steps, 96, alpha=alpha, **kw)
        if pol == "alloc_ema":
            return gb2.run(model, P, "ema", steps, list(alloc), alpha=alpha, **kw)
        return gb2.run(model, P, "lru", steps, 96, **kw)

    from analysis_v4 import run_guard as rg
    prep = prep_rec = None
    for attempt in range(3):                   # section 8.9.1: the preparation run needs a clean card too
        try:
            prep, prep_rec = rg.guarded(lambda: one("lru"), gpu_state, wait_max=1800)
        except rg.UncleanCard as e:
            prep, prep_rec = None, dict(clean=False, error=str(e))
        if prep_rec["clean"]:
            break
        prep = None
    if prep is None:
        raise SystemExit(3)
    nxt = gbb.next_use_batch(prep["ranks"])
    L = model.config.num_hidden_layers
    ok = all(int(prep["misses"][r, l]) == kp.simulate(prep["ranks"][:, r, l], None, 96, "lru")["misses"]
             for r in range(a.batch) for l in range(L))
    pols = ["lru", "ema", "alloc_ema", "belady"]
    runs, levels, discarded, missing, warmups = [], [], [], [], []
    env = dict(os.environ)
    for rnd in range(a.rounds):
        rng = np.random.default_rng(rnd + 7000)
        for li in rng.permutation(len(LEVELS)):
            name, frac = LEVELS[li]
            if a.wait_clean:
                wait_clean(a.wait_max)
            rep = a.out / f"interferer_r{rnd}_{name}.json"
            cmd = [sys.executable, "-m", "analysis_v4.d4_interferer", "--report", str(rep)]
            cmd += ["--control"] if frac is None else ["--gbps", str(frac * a.peak_gbps)]
            proc = subprocess.Popen(cmd, env=env)
            time.sleep(5)

            def state(ip=proc.pid):            # the interferer is ours: not a foreign process
                g = gpu_state()
                g["other_pids"] = [p for p in g["other_pids"] if p != ip]
                return g

            def probe(ip=proc.pid):
                return [p for p in rg.card_pids() if p != ip]

            try:                               # discarded warm-up run, also under the validity rules
                _, wrec = rg.guarded(lambda: one("lru", steps=max(a.warmup + 8, 24)), state, wait_max=1800, probe=probe,
                                     pause=True)
            except rg.UncleanCard as e:
                wrec = dict(clean=False, error=str(e))
            warmups.append(dict(level=name, round=rnd, clean=wrec["clean"]))
            order = [pols[i] for i in rng.permutation(len(pols))]

            for pol in order:
                res, rec = None, None
                for attempt in range(3):
                    try:
                        res, rec = rg.guarded(lambda: one(pol, nxt=nxt), state, wait_max=1800, probe=probe, pause=True)
                    except rg.UncleanCard as e:
                        res, rec = None, dict(clean=False, error=str(e))
                    if rec["clean"]:
                        break
                    discarded.append(dict(level=name, round=rnd, policy=pol, attempt=attempt,
                                          **{k: v for k, v in rec.items() if k != "res"}))
                    res = None
                if res is None:
                    missing.append(dict(level=name, round=rnd, policy=pol))
                    continue
                before, after = rec["before"], rec["after"]
                lat = res["lat"]
                n = len(lat) - a.warmup
                runs.append(dict(level=name, frac=frac, round=rnd, policy=pol, position=order.index(pol),
                                 lat_ms=(lat * 1e3).tolist(), step_misses=res["step_misses"].tolist(),
                                 page_step=res["page_step"].tolist(), misses=int(res["misses"].sum()),
                                 tokens_per_s=a.batch * n / float(lat[a.warmup:].sum()),
                                 median_ms=float(np.median(lat[a.warmup:]) * 1e3),
                                 ranks_equal_prep=bool(np.array_equal(res["ranks"], prep["ranks"])),
                                 tokens_equal_prep=res["gen"] == prep["gen"], interferer_pid=proc.pid,
                                 interferer_alive=proc.poll() is None, **rec))
                print(f"round {rnd} level {name} {pol} median {runs[-1]['median_ms']:.1f} ms "
                      f"{runs[-1]['tokens_per_s']:.1f} tok/s others {before['other_pids']} {after['other_pids']}",
                      flush=True)
                del res
                torch.cuda.empty_cache()
            proc.terminate()
            proc.wait(timeout=60)
            info = json.loads(rep.read_text())
            levels.append(dict(round=rnd, level=name, frac=frac, **info))
            print(f"  interferer {name}: {info['achieved_gbps']:.2f} GB/s", flush=True)
        (a.out / "runs.json").write_text(json.dumps(dict(lru_misses_equal_simulator=ok, runs=runs, levels=levels,
                                                         discarded_runs=discarded, missing=missing, warmups=warmups,
                                                         prep_record=prep_rec), default=str))
    meta["end"] = gpu_state()
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    bad_tokens = any(r["tokens_equal_prep"] is False or r["ranks_equal_prep"] is False for r in runs)
    if missing or not ok or bad_tokens:
        raise SystemExit(4 if missing else 5)


if __name__ == "__main__":
    main()
