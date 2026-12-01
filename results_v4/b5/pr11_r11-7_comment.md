**Supplementary reply to Xiaoyang Wu's review, R11-7 (kernel timing, memory by phase, net gain)** — the timing runs that were not done in PR #11 were
re-measured in evidence-v4 (B5) with v1 and v2 paired in every round.

Card 3 (GPU-850490f2-9baf-0ef9-bf4e-a84a10d01f50) for every run, used by us alone: the card had no other process before, during (polled every <= 5 s) and after each kept run; attempts that saw one were discarded and re-run (13 discarded, 0 cells missing). Our own CPU jobs (wb-rkv-learn-*) were stopped for every timing and warm-up run (sessions re-scanned before each pause, state T verified, re-checked every 60 s): 440 of 440 runs had them in state T throughout. The host was **not** quiet: during the timing runs the 1-minute load was 34.0–47.7, almost all from one other user's job at ~2000 % CPU, so every timing run is cpu_contended=true; these are **not clean runs** in the sense of an idle host, and the timing is conservative. The throughput runs came later in the day, when the load was lower and falling (2.2–37.8; per configuration in the table, cpu_contended marks load >= 4). Second card: from 13:55:08Z another untimed data-collection job of ours and from 14:10:33Z our D2 preparation runs used card 1 (untimed work), i.e. during the 8B batch-16 throughput runs (from 13:55Z; not recorded per run, from the lock log) and all 8B 12K batch-32 throughput runs (recorded per run); none during the timing runs.

**Net gain per implementation** (ms per decode step; predicted = saved transfer − extra policy phase vs LRU; measured = LRU −
policy mean step, 95 % CI over rounds):

| configuration | batch | policy | impl | LRU ref | saved transfer ms | policy phase − LRU ms [CI] | predicted net ms | measured gain ms [CI] | measured − predicted | status |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B 16K | 16 | alloc_ema | v1 | v1 | 0.62 | 1.97 [0.389, 3.648] | -1.35 | 0.98 [-2.33, 5.13] | 2.33 | not resolved |
| Qwen3-0.6B 16K | 16 | alloc_ema | v2 | v2 | 0.61 | 0.70 [-0.265, 1.990] | -0.09 | 0.68 [-0.53, 1.80] | 0.77 | not resolved |
| Qwen3-0.6B 16K | 16 | ema | v1 | v1 | 0.43 | 1.62 [0.835, 2.605] | -1.19 | -1.41 [-5.88, 2.19] | -0.22 | not resolved |
| Qwen3-0.6B 16K | 16 | ema | v2 | v2 | 0.42 | 0.57 [-0.883, 2.170] | -0.16 | -0.77 [-6.41, 3.21] | -0.61 | not resolved |
| Qwen3-0.6B 16K | 16 | pool | torch | v1 | 0.59 | 74.13 [69.133, 80.530] | -73.54 | -42.81 [-46.56, -39.06] | 30.73 | resolved |
| Qwen3-0.6B 16K | 16 | pool | torch | v2 | 0.58 | 75.34 [70.334, 81.343] | -74.76 | -44.69 [-48.32, -39.75] | 30.07 | resolved |
| Qwen3-0.6B 16K | 32 | alloc_ema | v1 | v1 | 1.36 | -1.37 [-5.257, 4.019] | 2.73 | -0.41 [-5.58, 4.96] | -3.14 | not resolved |
| Qwen3-0.6B 16K | 32 | alloc_ema | v2 | v2 | 1.34 | -2.54 [-8.018, 0.901] | 3.88 | -1.50 [-9.61, 5.08] | -5.38 | not resolved |
| Qwen3-0.6B 16K | 32 | ema | v1 | v1 | 0.92 | 1.93 [-4.068, 9.508] | -1.02 | 5.63 [-1.15, 10.87] | 6.65 | not resolved |
| Qwen3-0.6B 16K | 32 | ema | v2 | v2 | 0.90 | 1.28 [-1.634, 6.336] | -0.38 | 4.37 [1.48, 6.41] | 4.75 | resolved |
| Qwen3-0.6B 16K | 32 | pool | torch | v1 | 1.29 | 52.13 [35.000, 69.254] | -50.83 | -26.71 [-39.76, -19.02] | 24.12 | resolved |
| Qwen3-0.6B 16K | 32 | pool | torch | v2 | 1.27 | 53.69 [32.735, 72.302] | -52.41 | -31.10 [-46.83, -22.24] | 21.31 | resolved |
| Qwen3-8B 16K | 16 | alloc_ema | v1 | v1 | 0.82 | 0.09 [-1.345, 1.366] | 0.72 | 0.77 [-0.16, 1.72] | 0.05 | not resolved |
| Qwen3-8B 16K | 16 | alloc_ema | v2 | v2 | 0.81 | -0.94 [-5.877, 2.553] | 1.75 | 1.66 [-0.88, 6.14] | -0.09 | not resolved |
| Qwen3-8B 16K | 16 | ema | v1 | v1 | 0.41 | -2.20 [-7.208, 0.886] | 2.60 | -0.94 [-1.66, -0.00] | -3.55 | resolved |
| Qwen3-8B 16K | 16 | ema | v2 | v2 | 0.41 | -1.10 [-5.114, 1.602] | 1.51 | 2.71 [0.24, 5.59] | 1.20 | not resolved |
| Qwen3-8B 16K | 16 | pool | torch | v1 | 0.82 | 94.14 [71.331, 111.187] | -93.32 | -34.28 [-34.67, -33.84] | 59.05 | resolved |
| Qwen3-8B 16K | 16 | pool | torch | v2 | 0.82 | 97.79 [75.452, 113.804] | -96.98 | -32.01 [-35.11, -27.79] | 64.96 | resolved |
| Qwen3-8B 12K | 32 | alloc_ema | v1 | v1 | 1.53 | 0.78 [0.660, 0.904] | 0.74 | 0.47 [0.27, 0.73] | -0.27 | resolved |
| Qwen3-8B 12K | 32 | alloc_ema | v2 | v2 | 1.53 | 0.36 [0.310, 0.424] | 1.17 | 1.06 [0.90, 1.27] | -0.11 | not resolved |
| Qwen3-8B 12K | 32 | ema | v1 | v1 | 0.81 | 0.73 [0.621, 0.832] | 0.08 | -0.67 [-1.13, -0.11] | -0.75 | resolved |
| Qwen3-8B 12K | 32 | ema | v2 | v2 | 0.81 | 0.32 [0.247, 0.385] | 0.49 | 0.49 [0.15, 0.88] | 0.00 | not resolved |
| Qwen3-8B 12K | 32 | pool | torch | v1 | 1.53 | 63.52 [56.368, 76.482] | -61.99 | -35.18 [-35.76, -34.59] | 26.81 | resolved |
| Qwen3-8B 12K | 32 | pool | torch | v2 | 1.53 | 64.67 [57.496, 77.633] | -63.13 | -36.09 [-36.87, -35.22] | 27.05 | resolved |

Direction of the biases, per comparison. The timing runs share a contended host (load 34.0–47.7): kernel launches wait for the CPU, and the policy phase (CUDA events) includes GPU idle time waiting for the host. Noise: LRU throughput CV in the timing runs up to 28 % (0.6B, 8B batch 16); only 8B 12K batch 32 is tight (<= 1.2 %).
- **Absolute step times, policy phases and throughput:** may be biased (CPU waiting adds to them; size unknown).
- **EMA (or another policy) vs LRU at the same batch:** extra waiting common to both may dilute the percentage gain.
- **v2 vs v1:** v1 launches more kernels per step than v2, so CPU contention may **amplify v2's advantage**; the v2/v1 differences here may be larger than on an idle host.
- **P4 (Torch) vs the fused policies:** the Torch implementation issues many more launches, so P4 is probably put at a further disadvantage. The net-gain prediction combines policy phases from the contended timing runs with step gains from the less contended throughput runs, so P4's predicted cost is overstated: 'measured − predicted' is +21 to +65 ms (resolved); for P4 the measured throughput, not the prediction, is the result.
- **Second card:** the second-card job shares the host (CPU, memory, PCIe root) with card 3; if anything it slows host-to-device copies, making missed pages costlier, which would favour policies with fewer misses in the 8B throughput rows.

**Peak memory by phase** (GiB, max over rounds):

| configuration | batch | policy | impl | prefill_forward GiB | migration GiB | decode_warmup GiB | decode_steady GiB |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B 16K | 16 | alloc_ema | v1 | 12.19 | 11.77 | 7.57 | 7.61 |
| Qwen3-0.6B 16K | 16 | alloc_ema | v2 | 9.57 | 9.16 | 7.57 | 7.61 |
| Qwen3-0.6B 16K | 16 | belady | v1 | 12.19 | 11.77 | 7.58 | 7.63 |
| Qwen3-0.6B 16K | 16 | belady | v2 | 12.19 | 11.77 | 7.58 | 7.63 |
| Qwen3-0.6B 16K | 16 | ema | v1 | 12.19 | 11.77 | 7.57 | 7.61 |
| Qwen3-0.6B 16K | 16 | ema | v2 | 9.57 | 9.16 | 7.57 | 7.61 |
| Qwen3-0.6B 16K | 16 | lru | v1 | 9.57 | 9.16 | 7.57 | 7.61 |
| Qwen3-0.6B 16K | 16 | lru | v2 | 9.57 | 9.16 | 7.57 | 7.61 |
| Qwen3-0.6B 16K | 16 | pool | torch | 9.57 | 9.16 | 7.57 | 7.61 |
| Qwen3-0.6B 16K | 16 | score | v1 | 9.56 | 9.14 | 7.57 | 7.61 |
| Qwen3-0.6B 16K | 16 | score | v2 | 12.19 | 11.77 | 7.57 | 7.61 |
| Qwen3-0.6B 16K | 32 | alloc_ema | v1 | 20.96 | 20.55 | 13.96 | 14.06 |
| Qwen3-0.6B 16K | 32 | alloc_ema | v2 | 20.97 | 20.55 | 13.96 | 14.06 |
| Qwen3-0.6B 16K | 32 | belady | v1 | 15.74 | 15.32 | 13.99 | 14.09 |
| Qwen3-0.6B 16K | 32 | belady | v2 | 15.74 | 15.32 | 13.99 | 14.09 |
| Qwen3-0.6B 16K | 32 | ema | v1 | 15.70 | 15.29 | 13.96 | 14.06 |
| Qwen3-0.6B 16K | 32 | ema | v2 | 15.74 | 15.32 | 13.96 | 14.06 |
| Qwen3-0.6B 16K | 32 | lru | v1 | 20.97 | 20.55 | 13.96 | 14.06 |
| Qwen3-0.6B 16K | 32 | lru | v2 | 15.74 | 15.32 | 13.96 | 14.06 |
| Qwen3-0.6B 16K | 32 | pool | torch | 20.97 | 20.55 | 13.96 | 14.06 |
| Qwen3-0.6B 16K | 32 | score | v1 | 20.97 | 20.55 | 13.96 | 14.06 |
| Qwen3-0.6B 16K | 32 | score | v2 | 15.70 | 15.29 | 13.96 | 14.06 |
| Qwen3-8B 12K | 32 | alloc_ema | v1 | 38.55 | 37.37 | 29.61 | 29.74 |
| Qwen3-8B 12K | 32 | alloc_ema | v2 | 38.55 | 37.37 | 29.61 | 29.74 |
| Qwen3-8B 12K | 32 | belady | v1 | 31.83 | 30.65 | 29.65 | 29.78 |
| Qwen3-8B 12K | 32 | belady | v2 | 31.83 | 30.65 | 29.65 | 29.78 |
| Qwen3-8B 12K | 32 | ema | v1 | 31.79 | 30.61 | 29.61 | 29.74 |
| Qwen3-8B 12K | 32 | ema | v2 | 31.83 | 30.65 | 29.61 | 29.74 |
| Qwen3-8B 12K | 32 | lru | v1 | 38.55 | 37.37 | 29.61 | 29.74 |
| Qwen3-8B 12K | 32 | lru | v2 | 31.83 | 30.65 | 29.61 | 29.74 |
| Qwen3-8B 12K | 32 | pool | torch | 31.79 | 30.61 | 29.61 | 29.74 |
| Qwen3-8B 12K | 32 | score | v1 | 38.55 | 37.37 | 29.61 | 29.74 |
| Qwen3-8B 12K | 32 | score | v2 | 31.79 | 30.61 | 29.61 | 29.74 |
| Qwen3-8B 16K | 16 | alloc_ema | v1 | 30.50 | 28.93 | 23.60 | 23.66 |
| Qwen3-8B 16K | 16 | alloc_ema | v2 | 27.14 | 25.57 | 23.60 | 23.66 |
| Qwen3-8B 16K | 16 | belady | v1 | 30.50 | 28.93 | 23.62 | 23.68 |
| Qwen3-8B 16K | 16 | belady | v2 | 30.50 | 28.93 | 23.62 | 23.68 |
| Qwen3-8B 16K | 16 | ema | v1 | 30.50 | 28.93 | 23.60 | 23.66 |
| Qwen3-8B 16K | 16 | ema | v2 | 27.14 | 25.57 | 23.60 | 23.66 |
| Qwen3-8B 16K | 16 | lru | v1 | 27.14 | 25.57 | 23.60 | 23.66 |
| Qwen3-8B 16K | 16 | lru | v2 | 27.14 | 25.57 | 23.60 | 23.66 |
| Qwen3-8B 16K | 16 | pool | torch | 27.14 | 25.57 | 23.61 | 23.66 |
| Qwen3-8B 16K | 16 | score | v1 | 27.12 | 25.55 | 23.60 | 23.66 |
| Qwen3-8B 16K | 16 | score | v2 | 30.50 | 28.93 | 23.60 | 23.66 |

Policy-phase and throughput tables for all policies: `docs/v4/B5_results.md` on `evidence-v4` (f06ccb6).

_Edited 2026-12-01T09:33Z: the bias paragraph now states the direction per comparison (v2 vs v1, P4 vs fused policies, same-batch policy vs LRU); data and tables unchanged._
