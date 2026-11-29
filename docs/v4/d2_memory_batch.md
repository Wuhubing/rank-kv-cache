# D2: trading saved GPU memory for batch size (Qwen3-8B)

**Status: step 1 (slot counts, CPU) done; the GPU measurement (steps 2–4) was not done — no card met the GPU rules (a card without
other users' processes and host load < 4) between 2026-11-29 01:41Z and 07:41Z (6 h of waiting, task section 4).** Everything needed
to run it is committed (`analysis_v4/d2_bench.py`, `runs/run_phase2.sh` step d2, the `pool` policy in `gpu_bench_batch2.py` with
tests); one command on a free card runs it: `CARD=<index> STEP=d2 bash runs/run_phase2.sh`.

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

## Planned measurement (adjusted after G1, task "D2 的调整")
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

## Not done, and why
The GPU rules require a card with no other process and a 1-minute host load below 4 before each run. From 01:41Z to 07:41Z every
card except the excluded card 2 had other users' processes (cards 0, 1, 3 at 100 % utilisation), and the host load stayed at 24–50
(other users' CPU jobs plus, partly, the CPU replays of this task, which never exceeded 20 processes). Polled every 30 minutes
(`STATUS.md`).
