# D2: trading saved GPU memory for batch size (Qwen3-8B)

**Results of the throughput runs (2026-11-30 19:35 – 2026-12-01 15:56Z, card 0, complete): [`D2_results.md`](D2_results.md).** This page covers step 1 (slot counts) and the setup.

**Status: step 1 (slot counts, CPU) done; steps 2–4 queued.** The GPU items now wait in `runs/gpu_queue.sh` (tmux `wb-rkv-v4-queue` on wulab2, task section 8.2) until a clean card appears; common deadline 2026-12-10T00:00Z (the earlier 6-hour skip rule was withdrawn on 2026-11-29 and the 01:41–07:41Z wait no longer counts as a skip). Queue order: D3 → B5 → D4 → D2 → C2 → C1b → hand-over to rkv-pr10 → C3 → G5.

## Step 1: fewest slots that match LRU's misses (8B, 14 dev documents, CPU; `analysis_v4/d2_slots.py`)

| LRU slots per layer | Policy | B_π | Slots per sequence (36 layers) | vs LRU | Misses (LRU's) |
|---|---|---|---|---|---|
| 96 | EMA (frozen α 0.6), uniform | 92 per layer | 3 312 | −4.2 % | 1 503 269 (1 511 135) |
| 96 | allocation + EMA (greedy allocation at total 36 × 90) | nominal 90 | 3 240 | −6.25 % | 1 464 854 |
| 128 | EMA (frozen α 0.7), uniform | 121 per layer | 4 356 | −5.5 % | 861 097 (862 612) |
| 128 | allocation + EMA (total 36 × 113) | nominal 113 | 4 064 | −11.8 % | 847 567 |
| 128 | single-request pool (frozen P4, from G1) | 116 per layer (grid step 4) | 4 176 | −9.4 % | 829 751 |

B_π is the smallest integer per-layer budget (uniform EMA) or nominal total (allocation: `kvpolicy.allocate` on the per-layer dev
EMA curves, the frozen procedure; the allocation at 36 × 96 reproduces the frozen one exactly) whose total misses on the 14 dev
documents are ≤ LRU's at 96 / 128. The allocation's per-layer budgets are on the 8-slot grid, so its misses fall below LRU's by more
than needed (granularity). The pool's B_π comes from the G1 replay (full documents; interpolation would give ≈ 113.6).

Run parameters of the committed step-1 files (section 8.7 N10): the B = 96 search (`slots.csv` / `slots.json`) ran with the
first version of `d2_slots.py`, whose uniform grid was 80–96; the current script searches B − 24 … B (72–96 for B = 96, 104–128 for
B = 128). The answer at 96 (92 per layer) lies inside both grids. The `pool` entry of `slots_B128.json` was added afterwards by a
separate one-off computation from the G1 precompute (its source is recorded in the JSON); `d2_slots.py` does not generate it.
Nothing was re-run.

## Measurement as revised by section 8.9.4 (scripts committed in 49674ec)
- M is a **KV-slot budget** ("batch and measured throughput under a fixed KV-slot budget"); each request also carries ~302 MB of
  Quest page summaries (8B 16K, `B3.md`), so equal M is not equal total GPU memory. Per-run slot bytes and memory by phase recorded.
- Every M: each policy at its largest in-budget batch, smaller candidates (LRU's batch and the policy's batch − 1), and
  out-of-budget diagnostics (LRU at the other policies' batches), all in the same random order; effective throughput under the
  TPOT cap picks the best measured in-budget candidate whose median TPOT ≤ LRU's.
- Two checks reported separately: GPU = simulator (LRU / pool exact, EMA ±2 per request and layer, plus per-request totals) and
  equal misses vs LRU at the same batch and requests (264 and 256 steps). If equal misses do not hold, the page says the tuning
  equal-miss capacity did not transfer to this load.
- Pool's discrete saving in D2: 4176 / 4608 = −9.375 % (the G1 interpolated ~11 % was the trigger, reported separately).
- LRU curves: B96 at 16–40 and B128 at 24 / 28 / 32, for the prediction only.

## Planned measurement (adjusted after G1, task "D2 的调整"; superseded where 8.9.4 differs)
- LRU batch–throughput curve first: 8B, 16K prompts, batch 16, 20, 24, 28, 32, 36, 40, 5 rounds each (prediction of "one more
  sequence" before the policy runs).
- Memory budgets M = LRU at 96 slots × {24, 28, 32, 36} sequences and at 128 slots × {24, 28, 32}; each policy at
  floor(M / its KV bytes per sequence). At 96: EMA gets +1 sequence (e.g. 32 → 33), allocation + EMA +2 (32 → 34). At 128: EMA +1–2,
  pool +2–3, allocation + EMA +3–4. Policies: LRU, EMA, allocation + EMA, and (128 only, G1 rule: single-request pool saves ≥ 10 %
  at 128 slots, < 10 % at 96) the pool.
- Only 24 of the 8B prompts have ≥ 16K tokens; larger batches repeat requests (recorded). Host memory caps the largest batch at
  ~40 sequences (≈ 97 GB pinned at 16K; CLAUDE.md rule 7), so the "LRU fits 64" budget of the task was replaced by 36 / 40.
- Upper bound on the gain from the slot counts alone: +3 % (96, EMA), +6 % (96, allocation + EMA), +12 % (128, allocation + EMA) more
  sequences; part E showed the 8B step time grows with the batch (77.9 ms at batch 16, 134.7 ms at 12K batch 32), so throughput
  would grow by less than the extra sequences.

