# Policy kernel v2: the same decisions at a quarter of the cost

**Summary.** In part E the score EMA saved transfer but gave back almost all of it as policy-kernel time. At 0.6B,
batch 16 (`results_v3/e/netgain`) it saved 0.47 ms of transfer per step and spent 0.45 ms more than LRU in the
policy kernel. Most of that kernel time was implementation overhead, not the cost of the policy.
`_policy_v2` in `gpu_bench_batch2.py` makes **exactly the same decisions** as the part E kernel. It has the same
slot table, per-slot state, fetch lists and miss counts after every step (tests below). Per layer and step it is
3.4× faster for LRU, ≥ 3.3× for the EMA and 2.2× for Bélády at B = 96, and 10–15× faster at B = 192. The EMA's
overhead over LRU falls from ~14 µs to ~4.4 µs per layer, which is ~0.12 ms per step at 28 layers instead of
~0.4 ms.

## Why v1 was slow
`_policy_b` (v1) runs one program per request. It ranks all B slots by the victim key (prim, last, hit, −page,
slot) with a B × B pairwise comparison. With B = 96 the block is 128 × 128, i.e. 16 384 comparisons.
- The keys were float64 (prim, so the ±1e300 sentinels fit) and int64 (the packed secondary key). On an RTX 6000 Ada,
  float64 arithmetic runs at 1/64 of the float32 rate, and int64 is emulated with 32-bit instructions, so this
  comparison dominated the kernel.
- The slot-table update was a second launch (`_slotup_b`).
- The EMA additionally did two dependent scalar loads, `sc[ranked[0]]` and `sc[ranked[K-1]]`, and a separate
  gather of the selected pages' scores.
- At B = 192 the 256 × 256 comparison with 8 warps and 64-bit keys spills registers: 170–215 µs per call.

## What v2 changes (all exact)
| Change | Why it is exact |
|---|---|
| prim compared in float32, sentinels ±inf | prim is the float32 EMA (v1 casts it to float64, and that cast is exact), −next_use for Bélády (an integer < 2²⁴, exact in float32) or 0 for LRU. Comparing the float32 values gives the same order as comparing their float64 casts, including −0.0 = 0.0. |
| secondary key in int32: (last+1)·4·pmax + hit·2·pmax + (pmax−1−page) | v1's key plus the constant 4·pmax, so the order is unchanged. It fits in int32 while (step+1)·4·pmax + 3·pmax < 2³¹; `policy_step` raises `OverflowError` otherwise (with 16K-token prompts: about 80 000 decode steps). |
| slot indices, pages and next uses in int32 | all are < 2³¹; they are stored back as int64 where the tensors are int64. |
| slot-table update fused into the same program | request r only touches row r of the slot table. Evicted pages are never selected pages, so the two stores never hit the same address. The stores depend on reductions over every load of the row, so all loads have been consumed before any store. |
| EMA: selected scores loaded once, first; top = max, kth = min of them | `ranked` is sorted by descending score, so `sc[ranked[0]]` and `sc[ranked[K-1]]` are the max and min of `sc[ranked]`: the same float32 values. |
| Bélády next-use row read through a stride | removes a `.contiguous()` copy kernel per layer. |
| warps: 4 for B ≤ 128, 8 above | 4 warps is fastest for LRU and the EMA at B = 96 (Bélády: 10.0 µs with 8 warps vs 12.4 µs with 4). At B = 192, 4 warps spilled (~120 µs) while 8 warps took 12 µs. |

The EMA arithmetic itself, `z = (sc − kth)/(top − kth + 1e-6)` and `ema = α·ema + (1−α)·z` in float32, is written
exactly as in v1.

## Tests (`tests/test_gpu_bench_batch2.py`)
- `test_policy_v2_equals_v1_every_step`: synthetic AR(1) score sequences, 3 requests, 80 steps. Covers LRU, EMA,
  Bélády and all-miss × (B, K) ∈ {(64, 64), (80, 64), (96, 64), (130, 64), (192, 128)}. Every state tensor is
  compared after every step.
- `test_policy_v2_ema_ties_and_signed_zero`: integer scores with many exact ties and explicit −0.0.
- `test_policy_v2_end_to_end_identical_to_v1`: the tiny Qwen3 model, LRU and EMA. Identical tokens, ranks, misses
  and per-step misses.
- The existing simulator test (`test_misses_match_simulator_and_old_path`) runs with both implementations.
- `test_policy_v2_int32_guard`.

Results on wulab2, card 0:
- `tests/test_gpu_bench_batch2.py`: 31 passed.
- `test_overlap_modes_agree[True]` was deselected. The side-stream mode (`overlap=True`) faults with "illegal
  memory access" under **both** v1 and v2 on a busy card (reproduced 2/2 with v1). It is the known, unresolved race
  for which part E uses `overlap=False`. When it faults, it poisons the CUDA context for the rest of the session.
- `pytest tests validation` with CUDA hidden: 596 passed, 9 skipped, the same as `mechanism-v3`.

## Microbenchmark (`analysis_v3/policy_kernel_bench.py`, `results_v3/policy_kernel/microbench.json`)
The policy step alone, on synthetic correlated scores: 1 024 pages per request, K = 64, 256 steps, cold start,
3 repetitions. Device time per call (one layer, all requests) of the policy kernels, from torch.profiler. Every
row was run with `--check`, so v1 and v2 also produced identical outputs at every step of the benchmark (equal
miss counts in the JSON).

**Caveat: this ran on a shared card.** Card 0 was running another user's training job; no card was free. The v2
times were stable across runs: LRU 6.9–7.1 µs and EMA 10.4–11.5 µs at B = 96 in five runs. The v1 times were not.
In four earlier runs at lighter load, v1 at B = 96 took LRU 23.5–24.8, EMA 37.2–40.2 and Bélády 25.5–26.0 µs. In
the archived run its EMA rows took 94–112 µs. The table therefore uses the lighter-load v1 values at B = 96, which
favour v1. A clean-card end-to-end measurement is still to do (see below).

| B | policy | v1 (µs) | v2 (µs) | speed-up |
|---|---|---|---|---|
| 96 | LRU | 24.2–24.8 | 6.9–7.1 | 3.4× |
| 96 | EMA | 37.2–40.2 | 11.3–11.5 | 3.3× |
| 96 | Bélády | 25.5–27.1 | 11.8–12.3 | 2.2× |
| 192 | LRU | 112–188 | 12.1–12.3 | 9–15× |
| 192 | EMA | 176–214 | 17.0–17.6 | 10–13× |
| 192 | Bélády | 213–215 | 16.9–17.3 | 12–13× |

Time per call does not depend on the batch size (R = 1, 16, 32 alike), because there is one program per request.

## What this means for the part E net-gain account (projection, not measured)
Using the B = 96 values at 28 layers (0.6B), the EMA's policy overhead over LRU falls from (38 − 24) × 28 ≈ 0.39 ms
to (11.4 − 7.0) × 28 ≈ 0.12 ms per step. At 36 layers (8B) it falls from ≈ 0.50 ms to ≈ 0.16 ms.

| config | saved transfer (E) | v1 overhead (E6 measured / projected) | v2 overhead (projected) | net, v2 (projected) |
|---|---|---|---|---|
| 0.6B batch 16 | 0.47 ms | 0.45 ms (measured) | ≈ 0.12 ms | ≈ +0.35 ms (+0.8 % of 42.4 ms) |
| 0.6B batch 32 | 0.92 ms | – | ≈ 0.12 ms | ≈ +0.80 ms (+1.0 % of 77.9 ms) |
| 8B 16K batch 16 | 0.41 ms | – | ≈ 0.16 ms | ≈ +0.25 ms (+0.3 % of 78.5 ms) |

So v2 removes the case where the EMA is slower than LRU, but it does not change part E's conclusion. On a PCIe 4 card
the speed gain stays ≤ ~1 %, because transfer is 5–11 % of the step. The kernel also takes ~0.5 ms per step off
**every** policy (LRU: 24 → 7 µs per layer), which shortens the step slightly for all of them.

The 8B gap in `results_v3/e/netgain` (EMA measured −0.42 ms against 0.41 ms of saved transfer; "implied overhead"
0.83 ms) is larger than the projected v1 kernel overhead (≈ 0.50 ms). Part of it is therefore something other than
the kernel. Only a timing run on a free card can settle this.

## To do on a free card
Re-run E6 timing and the batch-16/32 throughput with both kernels, e.g.:

```
python -m analysis_v3.e_bench --out out/pk/b16_v1 --batches 16 --rounds 5 --steps 72 --timing \
    --policies lru score ema alloc_ema belady --policy-impl v1 --wait-clean
python -m analysis_v3.e_bench --out out/pk/b16_v2 ... --policy-impl v2
```

The 8B equivalents follow `runs/run_r11.sh`. `e_bench` now records `policy_impl` in `meta.json`, and its default is
`v2`. Part E's results were produced with v1.
