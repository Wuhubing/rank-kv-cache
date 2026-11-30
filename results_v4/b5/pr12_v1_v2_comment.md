**v1 / v2 policy kernels on an exclusive card (B5 re-measurement, evidence-v4)** — comment only, the PR description is unchanged.

Card 3 (GPU-850490f2-9baf-0ef9-bf4e-a84a10d01f50) for every run, used by us alone: the card had no other process before, during (polled every <= 5 s) and after each kept run; attempts that saw one were discarded and re-run (13 discarded, 0 cells missing). Our own CPU jobs (wb-rkv-learn-*) were stopped for every timing and warm-up run (section 8.10: sessions re-scanned before each pause, state T verified, re-checked every 60 s): 440 of 440 runs had them in state T throughout. The host was **not** quiet: during the timing runs the 1-minute load was 34.0–47.7, almost all from one other user's job at ~2000 % CPU, so every timing run is cpu_contended=true; these are **not clean runs** in the sense of an idle host, and the timing is conservative. The throughput runs came later in the day, when the load was lower and falling (2.2–37.8; per configuration in the table, cpu_contended marks load >= 4). Second card (section 8.11): from 13:55:08Z rkv-pr10's re-collection and from 14:10:33Z our D2 preparation runs used card 1 (untimed work), i.e. during the 8B batch-16 throughput runs (from 13:55Z; not recorded per run, from the lock log) and all 8B 12K batch-32 throughput runs (recorded per run); none during the timing runs.

**Policy phase of LRU, v1 vs v2** (ms per decode step, CUDA events, 95 % CI over 5 rounds):

| configuration | batch | LRU policy phase v1 ms | LRU policy phase v2 ms |
|---|---|---|---|
| Qwen3-0.6B 16K | 16 | 6.512 [4.559, 8.200] | 5.302 [3.769, 6.566] |
| Qwen3-0.6B 16K | 32 | 5.831 [3.352, 7.375] | 4.271 [1.405, 9.458] |
| Qwen3-8B 12K | 32 | 1.913 [1.873, 1.946] | 0.767 [0.731, 0.803] |
| Qwen3-8B 16K | 16 | 12.434 [11.309, 13.793] | 8.781 [7.191, 10.346] |

**Throughput, v2 / v1 in the same round** (264-step runs; ratio > 1 = v2 faster):

| configuration | batch | policy | v2 / v1 throughput | status |
|---|---|---|---|---|
| Qwen3-0.6B 16K | 16 | allmiss | 1.006 [1.002, 1.010] | resolved |
| Qwen3-0.6B 16K | 16 | alloc_ema | 1.037 [0.982, 1.092] | not resolved |
| Qwen3-0.6B 16K | 16 | ema | 1.070 [0.954, 1.166] | not resolved |
| Qwen3-0.6B 16K | 16 | lru | 1.043 [0.981, 1.104] | not resolved |
| Qwen3-0.6B 16K | 16 | nofetch | 0.999 [0.949, 1.044] | not resolved |
| Qwen3-0.6B 16K | 32 | allmiss | 1.002 [0.999, 1.003] | not resolved |
| Qwen3-0.6B 16K | 32 | alloc_ema | 1.052 [0.921, 1.153] | not resolved |
| Qwen3-0.6B 16K | 32 | ema | 1.039 [1.014, 1.067] | resolved |
| Qwen3-0.6B 16K | 32 | lru | 1.052 [1.022, 1.084] | resolved |
| Qwen3-0.6B 16K | 32 | nofetch | 0.955 [0.871, 1.033] | not resolved |
| Qwen3-8B 16K | 16 | allmiss | 1.004 [1.003, 1.005] | resolved |
| Qwen3-8B 16K | 16 | alloc_ema | 0.984 [0.955, 1.006] | not resolved |
| Qwen3-8B 16K | 16 | ema | 1.018 [1.001, 1.035] | resolved |
| Qwen3-8B 16K | 16 | lru | 0.975 [0.925, 1.013] | not resolved |
| Qwen3-8B 16K | 16 | nofetch | 1.010 [1.001, 1.018] | resolved |
| Qwen3-8B 12K | 32 | allmiss | 1.003 [1.003, 1.003] | resolved |
| Qwen3-8B 12K | 32 | alloc_ema | 1.011 [1.010, 1.013] | resolved |
| Qwen3-8B 12K | 32 | ema | 1.015 [1.012, 1.018] | resolved |
| Qwen3-8B 12K | 32 | lru | 1.007 [1.004, 1.009] | resolved |
| Qwen3-8B 12K | 32 | nofetch | 1.007 [1.004, 1.010] | resolved |

Direction of the biases. (1) CPU contention delays kernel launches; the policy phase is CUDA-event time from the start of the policy kernels to the slot update and includes GPU idle time waiting for the host, so absolute policy phases are overstated, more for code that issues more launches (the Torch pool most), and the configurations with short steps (0.6B, 8B batch 16) are the noisiest (LRU throughput CV in the timing runs up to 28 %). Only 8B 12K batch 32 has tight intervals (LRU CV <= 1.2 %). (2) The net-gain prediction combines policy phases from the contended timing runs with per-page costs and step gains from the throughput runs (less contended): the predicted cost of a launch-heavy policy is therefore biased upward, i.e. 'measured − predicted' biased positive; this is what the pool rows show (resolved, +21 to +65 ms); for the pool the measured throughput, not the prediction, is the result. (3) The second-card job shares the host (CPU, memory, PCIe root) with card 3; if anything it slows host-to-device copies on card 3, making missed pages costlier, which favours policies with fewer misses in the 8B throughput rows.

Full tables (all policies, net gain, memory by phase): `docs/v4/B5_results.md` on `evidence-v4` ((commit)).
