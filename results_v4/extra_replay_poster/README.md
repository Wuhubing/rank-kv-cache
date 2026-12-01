# Supplementary dev-trace replays for the poster (2026-12-01)

Tuning (dev) traces only; no held-out trace was used. Run on wulab2, CPU only, from a checkout at 941f121
(no diff vs e70636c in analysis_v2/, analysis_v3/, analysis_v4/, kvpolicy*.py). Purpose: fill the cache-size
axis (64–512 slots per layer) for both models in the poster's miss-rate-vs-slots figure.

| file | what | check |
|---|---|---|
| `replay_8b_budgets_misses.csv.gz` | Qwen3-8B: lru, belady, fifo, lfu, lru2, arc, sieve, s3fifo_alg1, infllm_eq1:*, ema_z:* at B = 64, 80, 96, 128, 192, 256, 384, 512 (`python -m analysis_v4.replay data/8b_dev --budgets ...`) | B96/B128: 27216 rows identical to `results_v4/replay_8b/misses.csv.gz`; B80/B256: 14112 rows identical to `results_v3/b1/b1_8b/misses.csv.gz` |
| `b1_budgets_06b_misses.csv.gz` | Qwen3-0.6B: experiment b1 restricted to lru, belady, ema_z:*, pow_norm_kth:* at B = 64, 96, 192, 384, 512 (`b1_subset.py`, same `analysis_v3.run.run_job`) | B96: 6664 rows identical to `results_v3/b1/b1_dev/misses.csv.gz` |
| `b1_budgets_8b_misses.csv.gz` | same for Qwen3-8B | B96: 8568 rows identical to `results_v3/b1/b1_8b/misses.csv.gz` |

Columns: doc, layer, config, B, accesses, misses, compulsory. Commands and timings: `provenance.json`.
`b1_subset.py` was run from the repository root with `PYTHONPATH=.`.
