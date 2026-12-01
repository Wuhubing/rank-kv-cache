# G1: one slot pool shared by all requests of a batch (CPU replay)

**Conclusion: sharing the pool across requests saves nothing beyond a per-request pool.** To match uniform LRU's total misses at
96 slots per layer, the cross-request pool needs 5.8–6.2 % fewer slots, the single-request pool (C4, frozen P4 rule) 6.0–6.3 %, and the
offline per-layer allocation + EMA 6.4 % (0.6B) / 7.2 % (8B). At 128 slots per layer the savings are 10.2–10.9 % (cross), 10.7–11.3 %
(single) and 11.2–11.4 % / 12.3–12.5 % (allocation + EMA). The EMA alone saves 4.4–4.8 % (96) and 5.5–6.5 % (128). The numbers barely
depend on the batch size R (2 to 14 requests). At equal slots the cross-request pool is up to 1.3 points (96) and 1.9 points (8B, 128)
*worse* than the single-request pool, and at 72 slots per layer both pools are at or below LRU (8B: −5.3 % / −6.1 % misses).
So different requests' needs average out over a batch, and what the pool gains comes from moving slots between layers (which the
per-layer allocation already does), not between requests.
**Consequence for D2 (rule in the task):** the pools save less than 10 % at 96 slots, but at 128 slots the single-request pool saves
11.0–11.3 % (the cross-request pool 10.2–10.9 %), so the `pool` policy is to be added to the GPU path for the 128-slot case. The
per-layer allocation + EMA, which is already in the GPU path, saves more than either pool at every budget (8B 128: 12.5 %).

Method: `python -m analysis_v4.g1_pool precompute / combos / summarize` (`results_v4/g1_cross_request_pool/`). 14 dev documents
per model (no test documents). Batches of R ∈ {2, 4, 8, 14} documents, 20 random combinations per R (seeds 0–19; one for R = 14),
truncated to the shortest document of the combination: 0.6B drops 9 / 20 / 28 / 35 % of the steps for R = 2 / 4 / 8 / 14 (the
documents stop at EOS after 535–1023 steps); 8B drops none (every 8B trace has 1023 steps). Total slots = R × layers × B for every
policy. Pool rule = the frozen P4 rule (`splits/heldout_frozen_v3.json`: percentile-EMA α 0.5, β 0.5 (0.6B, B ≤ 96) or 2.0; B = 72 uses
the B = 96 values), with all requests of a layer served together; it equals `pool_run` for one request and an independent
implementation from the rule text for several (`tests/test_g1_pool.py`). EMA α: frozen per budget. Allocation: `kvpolicy.allocate`
on the per-layer EMA curves of the 14 documents (the frozen procedure, in-sample on dev). Fewest slots: linear interpolation on a
4-slot grid (per-sequence average budget) of each policy's misses, to reach uniform LRU's total misses at B. Misses are **total**
misses (first misses included). CI: bootstrap over the 20 combinations (2000, seed 0).

## Fewest slots per sequence to match uniform LRU (saving vs LRU's slots; mean over combinations [95 % CI])
| Model | R | EMA, B=96 | alloc + EMA | single pool | cross pool | EMA, B=128 | alloc + EMA | single pool | cross pool |
|---|---|---|---|---|---|---|---|---|---|
| 0.6B | 2 | 4.8 % [4.7, 4.9] | 6.4 % [6.3, 6.5] | 6.3 % [6.3, 6.4] | 5.9 % [5.6, 6.1] | 6.2 % [6.0, 6.4] | 11.2 % [11.1, 11.4] | 10.7 % [10.5, 10.9] | 10.5 % [10.2, 10.8] |
| 0.6B | 4 | 4.8 % | 6.4 % | 6.3 % | 5.8 % [5.6, 6.0] | 6.3 % | 11.3 % | 10.9 % | 10.7 % [10.5, 11.0] |
| 0.6B | 8 | 4.8 % | 6.4 % | 6.3 % | 5.9 % [5.8, 6.0] | 6.4 % | 11.3 % | 11.0 % | 10.9 % [10.8, 11.0] |
| 0.6B | 14 | 4.8 % | 6.4 % | 6.3 % | 5.8 % | 6.5 % | 11.4 % | 11.0 % | 10.9 % |
| 8B | 2 | 4.4 % [4.3, 4.4] | 7.2 % [7.1, 7.3] | 6.0 % [5.8, 6.1] | 5.9 % [5.6, 6.1] | 5.5 % [5.5, 5.6] | 12.3 % [12.2, 12.5] | 11.2 % [11.0, 11.5] | 10.5 % [9.9, 11.2] |
| 8B | 4 | 4.4 % | 7.2 % | 6.0 % | 6.1 % [5.9, 6.2] | 5.5 % | 12.4 % | 11.2 % | 10.3 % [10.0, 10.6] |
| 8B | 8 | 4.4 % | 7.2 % | 6.0 % | 6.1 % [6.0, 6.2] | 5.5 % | 12.5 % | 11.3 % | 10.3 % [10.1, 10.6] |
| 8B | 14 | 4.4 % | 7.2 % | 6.1 % | 6.2 % | 5.5 % | 12.5 % | 11.2 % | 10.2 % |

## Miss reduction vs uniform LRU at equal total slots (mean over combinations [95 % CI], R = 8)
| Model | B | EMA | alloc + EMA | single pool | cross pool |
|---|---|---|---|---|---|
| 0.6B | 72 | 5.8 % [5.8, 5.8] | 5.8 % (allocation uniform at 72) | 0.5 % [0.4, 0.6] | −0.1 % [−0.3, 0.1] |
| 0.6B | 96 | 9.8 % [9.8, 9.9] | 14.3 % [14.2, 14.4] | 14.0 % [13.9, 14.0] | 12.9 % [12.8, 13.1] |
| 0.6B | 128 | 10.3 % [10.2, 10.4] | 20.2 % [20.1, 20.4] | 17.7 % [17.6, 17.9] | 17.1 % [16.9, 17.3] |
| 8B | 72 | 5.6 % [5.6, 5.7] | 5.8 % [5.7, 5.8] | −5.4 % [−5.6, −5.2] | −6.2 % [−6.5, −5.9] |
| 8B | 96 | 9.5 % [9.4, 9.5] | 17.9 % [17.7, 18.0] | 16.9 % [16.7, 17.1] | 16.9 % [16.6, 17.3] |
| 8B | 128 | 9.9 % [9.8, 9.9] | 24.4 % [24.3, 24.6] | 18.5 % [18.4, 18.7] | 16.7 % [16.3, 17.1] |

R = 2, 4, 14 are within 0.6 points of these (`summary.csv`; every combination: `per_combination.csv`).

Notes:
- The equal-slot reductions of the allocation + EMA here are in-sample (allocation from the same 14 documents); the frozen
  allocation on the held-out sets gives 16.5–21.4 % repeat-miss reduction at B = 96 (`final_tests.md`), consistent with these.
- β was not tuned for batches (frozen values only); no tuned variant was run.
- Why the cross-request pool can lose: requests in a batch are at different points of their generation; the pool lets one request's
  long-unused pages (low percentile EMA in its own ranking) push out another request's pages that are just below its selection cut,
  and the per-request percentile signal does not compare urgency across requests.
