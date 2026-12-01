# G4: PCIe bytes per generated token

**Conclusion: reads from the host dominate: with LRU every generated token pulls 6.5–10.6 MiB of KV pages over PCIe (0.6B and
8B, 16K / 12K prompts, B = 96; the top of the range is the larger-page / K = 128 configurations), while writing completed pages back
costs 112 KiB (0.6B) / 144 KiB (8B) per token, 1–2 % of the reads, the same for every policy.** The EMA reads 0.87–0.91× LRU's bytes
per token, allocation + EMA 0.80–0.87×, the current score 0.91–0.92×, Bélády 0.55–0.64×; including the write-back the ratios are
0.002–0.006 higher.
Bytes per token barely depend on the batch: the miss rate per request is what sets them.

Method: `python -m analysis_v4.g4_bytes --out results_v4/g4_bytes_per_token` on `results_v3/e/*/raw` (clean runs only, timed steps
only). Read per token = misses in the timed steps × page bytes / (batch × timed steps); write per token = page-completion steps ×
batch × layers × page bytes / (batch × timed steps) (each completed page of every layer of every request is written back once).
Page bytes: 64 KiB (16-token pages; 128 / 256 KiB for 32- / 64-token pages). The no-fetch / all-miss bound runs and the simulated
slow tier are in the CSV but not in the table (no-fetch moves no bytes; its "misses" are bookkeeping).
The D2 / D4 / B5 runs of phase 2 are added with `--extra <raw dirs>` when they exist (see the phase-2 pages).

| Configuration | Batch | Policy | Read KiB / token | Write KiB / token | Read vs LRU | Read + write vs LRU |
|---|---|---|---|---|---|---|
| batch_06b | 1 | alloc_ema | 7143 | 112 | 0.870 | 0.872 |
| batch_06b | 1 | belady | 5262 | 112 | 0.641 | 0.646 |
| batch_06b | 1 | ema | 7424 | 112 | 0.905 | 0.906 |
| batch_06b | 1 | lru | 8206 | 112 | 1.000 | 1.000 |
| batch_06b | 1 | score | 7548 | 112 | 0.920 | 0.921 |
| batch_06b | 4 | alloc_ema | 6688 | 112 | 0.859 | 0.861 |
| batch_06b | 4 | belady | 4965 | 112 | 0.638 | 0.643 |
| batch_06b | 4 | ema | 7009 | 112 | 0.900 | 0.902 |
| batch_06b | 4 | lru | 7787 | 112 | 1.000 | 1.000 |
| batch_06b | 4 | score | 7094 | 112 | 0.911 | 0.912 |
| batch_06b | 8 | alloc_ema | 6621 | 112 | 0.855 | 0.857 |
| batch_06b | 8 | belady | 4951 | 112 | 0.639 | 0.645 |
| batch_06b | 8 | ema | 6967 | 112 | 0.900 | 0.901 |
| batch_06b | 8 | lru | 7743 | 112 | 1.000 | 1.000 |
| batch_06b | 8 | score | 7068 | 112 | 0.913 | 0.914 |
| batch_06b | 16 | alloc_ema | 6261 | 112 | 0.850 | 0.853 |
| batch_06b | 16 | belady | 4670 | 112 | 0.634 | 0.640 |
| batch_06b | 16 | ema | 6605 | 112 | 0.897 | 0.899 |
| batch_06b | 16 | lru | 7362 | 112 | 1.000 | 1.000 |
| batch_06b | 16 | score | 6700 | 112 | 0.910 | 0.911 |
| batch_06b | 32 | alloc_ema | 6072 | 112 | 0.847 | 0.850 |
| batch_06b | 32 | belady | 4540 | 112 | 0.634 | 0.639 |
| batch_06b | 32 | ema | 6430 | 112 | 0.897 | 0.899 |
| batch_06b | 32 | lru | 7166 | 112 | 1.000 | 1.000 |
| batch_06b | 32 | score | 6523 | 112 | 0.910 | 0.912 |
| batch_8b | 8 | alloc_ema | 5496 | 144 | 0.806 | 0.810 |
| batch_8b | 8 | belady | 4382 | 144 | 0.643 | 0.650 |
| batch_8b | 8 | ema | 6135 | 144 | 0.900 | 0.902 |
| batch_8b | 8 | lru | 6817 | 144 | 1.000 | 1.000 |
| batch_8b | 8 | score | 6283 | 144 | 0.922 | 0.923 |
| batch_8b | 16 | alloc_ema | 5439 | 144 | 0.804 | 0.808 |
| batch_8b | 16 | belady | 4345 | 144 | 0.642 | 0.650 |
| batch_8b | 16 | ema | 6102 | 144 | 0.902 | 0.904 |
| batch_8b | 16 | lru | 6764 | 144 | 1.000 | 1.000 |
| batch_8b | 16 | score | 6252 | 144 | 0.924 | 0.926 |
| batch_8b_12k | 32 | alloc_ema | 5389 | 144 | 0.815 | 0.818 |
| batch_8b_12k | 32 | belady | 4259 | 144 | 0.644 | 0.651 |
| batch_8b_12k | 32 | ema | 5969 | 144 | 0.902 | 0.904 |
| batch_8b_12k | 32 | lru | 6617 | 144 | 1.000 | 1.000 |
| batch_8b_12k | 32 | score | 6104 | 144 | 0.922 | 0.924 |
| batch_8b_rerun | 1 | alloc_ema | 5524 | 144 | 0.812 | 0.815 |
| batch_8b_rerun | 1 | belady | 4335 | 144 | 0.637 | 0.644 |
| batch_8b_rerun | 1 | ema | 6132 | 144 | 0.901 | 0.903 |
| batch_8b_rerun | 1 | lru | 6806 | 144 | 1.000 | 1.000 |
| batch_8b_rerun | 1 | score | 6280 | 144 | 0.923 | 0.924 |
| batch_8b_rerun | 4 | alloc_ema | 5346 | 144 | 0.801 | 0.805 |
| batch_8b_rerun | 4 | belady | 4242 | 144 | 0.636 | 0.643 |
| batch_8b_rerun | 4 | ema | 5997 | 144 | 0.899 | 0.901 |
| batch_8b_rerun | 4 | lru | 6674 | 144 | 1.000 | 1.000 |
| batch_8b_rerun | 4 | score | 6120 | 144 | 0.917 | 0.919 |
| k128_06b | 1 | belady | 6080 | 112 | 0.593 | 0.597 |
| k128_06b | 1 | ema | 9064 | 112 | 0.884 | 0.885 |
| k128_06b | 1 | lru | 10252 | 112 | 1.000 | 1.000 |
| k128_06b | 8 | belady | 6534 | 112 | 0.607 | 0.611 |
| k128_06b | 8 | ema | 9489 | 112 | 0.881 | 0.882 |
| k128_06b | 8 | lru | 10772 | 112 | 1.000 | 1.000 |
| k128_06b | 32 | belady | 6306 | 112 | 0.603 | 0.607 |
| k128_06b | 32 | ema | 9211 | 112 | 0.880 | 0.882 |
| k128_06b | 32 | lru | 10463 | 112 | 1.000 | 1.000 |
| ps32_06b | 1 | belady | 6197 | 112 | 0.590 | 0.594 |
| ps32_06b | 1 | ema | 9229 | 112 | 0.878 | 0.879 |
| ps32_06b | 1 | lru | 10509 | 112 | 1.000 | 1.000 |
| ps32_06b | 8 | belady | 6418 | 112 | 0.610 | 0.615 |
| ps32_06b | 8 | ema | 9301 | 112 | 0.885 | 0.886 |
| ps32_06b | 8 | lru | 10513 | 112 | 1.000 | 1.000 |
| ps32_06b | 32 | belady | 6093 | 112 | 0.611 | 0.616 |
| ps32_06b | 32 | ema | 8822 | 112 | 0.885 | 0.886 |
| ps32_06b | 32 | lru | 9967 | 112 | 1.000 | 1.000 |
| ps64_06b | 1 | belady | 5120 | 112 | 0.545 | 0.550 |
| ps64_06b | 1 | ema | 8178 | 112 | 0.870 | 0.872 |
| ps64_06b | 1 | lru | 9395 | 112 | 1.000 | 1.000 |
| ps64_06b | 8 | belady | 6295 | 112 | 0.579 | 0.583 |
| ps64_06b | 8 | ema | 9484 | 112 | 0.872 | 0.874 |
| ps64_06b | 8 | lru | 10872 | 112 | 1.000 | 1.000 |
| ps64_06b | 32 | belady | 5902 | 112 | 0.582 | 0.587 |
| ps64_06b | 32 | ema | 8831 | 112 | 0.871 | 0.873 |
| ps64_06b | 32 | lru | 10137 | 112 | 1.000 | 1.000 |

(`batch_8b` batch 1 / 4 runs were all unclean and are absent; `batch_8b_rerun` replaces them.)

## Replay column (G1, labelled "replay")
Misses per generated token × 64 KiB from the G1 replay (14 dev documents, batches of 8, mean over 20 combinations; read only).
Not a measurement: replayed traces, total misses (first misses included), no write-back column. Every R gives the same ratios
within 0.01 (`bytes_per_token.csv`, rows `replay (G1)`).

| Setting | Batch | Policy | Read KiB / token (replay) | vs LRU |
|---|---|---|---|---|
| 06b dev, B=72 | 8 | lru | 14135 | 1.000 |
| 06b dev, B=72 | 8 | ema | 13317 | 0.942 |
| 06b dev, B=72 | 8 | alloc_ema | 13317 | 0.942 |
| 06b dev, B=72 | 8 | pool_single | 14069 | 0.995 |
| 06b dev, B=72 | 8 | pool_cross | 14149 | 1.001 |
| 06b dev, B=96 | 8 | lru | 7429 | 1.000 |
| 06b dev, B=96 | 8 | ema | 6699 | 0.902 |
| 06b dev, B=96 | 8 | alloc_ema | 6369 | 0.857 |
| 06b dev, B=96 | 8 | pool_single | 6392 | 0.860 |
| 06b dev, B=96 | 8 | pool_cross | 6467 | 0.871 |
| 06b dev, B=128 | 8 | lru | 4474 | 1.000 |
| 06b dev, B=128 | 8 | ema | 4014 | 0.897 |
| 06b dev, B=128 | 8 | alloc_ema | 3569 | 0.798 |
| 06b dev, B=128 | 8 | pool_single | 3680 | 0.823 |
| 06b dev, B=128 | 8 | pool_cross | 3709 | 0.829 |
| 8b dev, B=72 | 8 | lru | 13760 | 1.000 |
| 8b dev, B=72 | 8 | ema | 12983 | 0.944 |
| 8b dev, B=72 | 8 | alloc_ema | 12969 | 0.942 |
| 8b dev, B=72 | 8 | pool_single | 14505 | 1.054 |
| 8b dev, B=72 | 8 | pool_cross | 14613 | 1.062 |
| 8b dev, B=96 | 8 | lru | 6806 | 1.000 |
| 8b dev, B=96 | 8 | ema | 6162 | 0.905 |
| 8b dev, B=96 | 8 | alloc_ema | 5591 | 0.821 |
| 8b dev, B=96 | 8 | pool_single | 5657 | 0.831 |
| 8b dev, B=96 | 8 | pool_cross | 5654 | 0.831 |
| 8b dev, B=128 | 8 | lru | 3889 | 1.000 |
| 8b dev, B=128 | 8 | ema | 3505 | 0.901 |
| 8b dev, B=128 | 8 | alloc_ema | 2938 | 0.756 |
| 8b dev, B=128 | 8 | pool_single | 3167 | 0.814 |
| 8b dev, B=128 | 8 | pool_cross | 3239 | 0.833 |

At 96 slots per layer the replay ratios match the measured ones (EMA 0.90 replay vs 0.90 measured; allocation + EMA 0.86 / 0.82
replay vs 0.85 / 0.80–0.81 measured). The pools read 0.83–0.87× LRU's bytes at 96–128 slots, never less than the allocation + EMA.
