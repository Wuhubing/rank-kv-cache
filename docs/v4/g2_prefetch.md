# G2: spending saved slots on a prefetch buffer (CPU replay)

**Conclusion: a small prefetch buffer turns a further 6–9 % (B = 96) or 13–18 % (B = 128) of the EMA's misses into prefetch hits,
but it pays with 51–115 % more pages moved, because 73–83 % of the prefetched pages are never used.** With the same total slots per
layer as LRU (cache = EMA with B − P slots, FIFO buffer of P slots, m pages prefetched per step, chosen as the next pages below the
selection cut by current score), the cheapest useful setting (P = 4, m = 2) reduces blocking misses vs LRU by 15.5 % (0.6B) /
17.4 % (8B) at B = 96, against 10.0 % / 9.5 % for the EMA alone. Larger buffers reach 19–20 % (B = 96) and 30–32 % (B = 128), but
move 2–5× more pages than the EMA. A large buffer with few prefetches (P = 16, m = 2) is worse than the EMA (the cache shrinks
and the buffer is not used). Candidates ranked by the current score beat candidates ranked by a shadow EMA in every useful setting; only for the
large-buffer, few-prefetch settings at B = 96 (P = 16, m = 2 or 4), where both variants are at or below the EMA, is the shadow EMA better.
**Judgement:** worth a GPU implementation only together with a working asynchronous copy path. The link has room (transfer is
≤ 12 % of the decode step at batch 32, C1/B4), but in the synchronous path used for every measurement here (`overlap=False`), each
prefetched page would be paid on the critical path, so the 51–115 % extra pages would cost more than the 6–9 % avoided misses save.
This is a replay: it counts waits that could be avoided, not that a GPU can hide the prefetch behind compute.

Method: `python -m analysis_v4.g2_prefetch replay data/{dev,8b_dev} --model {06b,8b}` then `summarize`; per layer, 14 dev documents
per model (no test documents); EMA = `kvpolicy.ScoreEMA` (z, frozen α: 0.6B 0.5 / 0.7, 8B 0.6 / 0.7 at B = 96 / 128). Blocking miss =
a selected page neither in the cache nor in the buffer; prefetch hit = a selected page found in the buffer (moved into the cache like a
miss, so the cache's decisions are those of the EMA with B − P slots — checked: blocking + prefetch hits equals that EMA's misses,
`tests/test_g2_prefetch.py`). Misses here are **total** misses (first misses included); waste = prefetched pages that left the
buffer without being selected. CIs: document bootstrap (2000, seed 0).

| Model, B | Policy (P = buffer, m = prefetched per step) | Blocking misses vs LRU [CI] | vs EMA (all B as cache) | Pages moved vs EMA | Waste | Prefetch hit rate |
|---|---|---|---|---|---|---|
| 0.6B, 96 | EMA, all 96 slots as cache | −10.0 % [9.8, 10.2] | 0 | 0 | – | – |
| | prefetch P 4, m 2 | −15.5 % [15.0, 16.0] | −6.1 % | +51 % | 73 % | 27 % |
| | prefetch P 4, m 4 | −17.7 % | −8.6 % | +107 % | 84 % | 16 % |
| | prefetch P 8, m 8 | −18.7 % | −9.6 % | +221 % | 87 % | 13 % |
| | prefetch P 16, m 2 | +5.3 % (worse) | +17.1 % (worse) | +75 % | 38 % | 61 % |
| 0.6B, 128 | EMA | −10.4 % | 0 | 0 | – | – |
| | prefetch P 8, m 2 | −22.9 % [22.2, 23.6] | −14.0 % | +84 % | 73 % | 26 % |
| | prefetch P 8, m 4 | −27.0 % | −18.5 % | +177 % | 84 % | 15 % |
| | prefetch P 16, m 8 | −30.5 % | −22.4 % | +368 % | 87 % | 12 % |
| 8B, 96 | EMA | −9.5 % [9.3, 9.7] | 0 | 0 | – | – |
| | prefetch P 4, m 2 | −17.4 % [16.7, 18.1] | −8.7 % | +67 % | 75 % | 25 % |
| | prefetch P 4, m 4 | −19.4 % | −10.9 % | +140 % | 86 % | 14 % |
| | prefetch P 8, m 8 | −20.3 % | −11.9 % | +290 % | 89 % | 11 % |
| | prefetch P 16, m 2 | +2.5 % (worse) | +13.3 % (worse) | +89 % | 44 % | 55 % |
| 8B, 128 | EMA | −9.9 % | 0 | 0 | – | – |
| | prefetch P 8, m 2 | −25.9 % [24.8, 27.0] | −17.8 % | +115 % | 77 % | 23 % |
| | prefetch P 8, m 4 | −29.5 % | −21.8 % | +244 % | 87 % | 13 % |
| | prefetch P 16, m 8 | −32.3 % | −24.9 % | +506 % | 90 % | 10 % |

Variant "candidates by a shadow EMA" (one float per page of the context): always below the current-score variant, e.g. P 4, m 2:
−15.5 % (equal) at 0.6B 96, −19.6 % vs −21.8 % at 0.6B 128, −16.3 % vs −17.4 % at 8B 96, −20.4 % vs −24.1 % at 8B 128 (vs LRU).

Curve "blocking misses avoided vs extra pages transferred": `results_v4/g2_prefetch/blocking_vs_transfer.png`; all settings:
`results_v4/g2_prefetch/summary.csv`; per document: `{06b,8b}/per_doc.csv`.

What it would take on the GPU: an asynchronous host→GPU copy of m pages per layer issued after the policy step and consumed one
step later (a second stream or copy engine), plus a buffer of P slots per layer. The existing side-stream path (`overlap=True`) has a
known, unresolved race (`docs/v3/e_systems.md`, E1), so this is not implemented here.
