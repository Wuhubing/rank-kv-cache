<!-- Proposed title and description for PR #13 (task section 5 #5). Not applied: section 8 leaves PR #13's title and
description to the user. Apply with:
  gh pr edit 13 --repo Wuhubing/rank-kv-cache --title "<title below>" --body-file docs/v4/pr13_description_proposed.md
(remove this comment block first). -->

Proposed title: **evidence-v4: main result table, cost evidence, saved-slot uses, and the phase-2 GPU measurements**

# evidence-v4: main result table, cost evidence, saved-slot uses, and the phase-2 GPU measurements

Branch `evidence-v4` (from `mechanism-v3` @ 090c793, PR #11; PR #12 `perf/policy-kernel` merged in for B5). Task book
`~/work/rkv-v4/TASK.md`. All computation on wulab2. Results `results_v4/`, pages `docs/v4/`, scripts `analysis_v4/`.
Do not merge without review.

## Phase 1 (CPU)

**A. Main table** (`docs/v4/main_table.md`; repeat-miss reduction vs LRU, 14 dev documents, all layers, B = 96, LODO-tuned):

| Method | Qwen3-0.6B | Qwen3-8B |
|---|---|---|
| FIFO | −41.3 % | −45.5 % |
| LFU | −35.5 % | −40.9 % |
| Random (5 seeds) | −26.3 % | −29.0 % |
| S3-FIFO (Alg. 1, fixed) | −4.0 % | −5.3 % |
| LRU-2 | −2.2 % | −2.8 % |
| SIEVE | −0.8 % | −1.5 % |
| ARC | −0.5 % | −0.8 % |
| **LRU** | 0 | 0 |
| InfLLM (paper Eq. 1) | +1.1 % | +1.0 % |
| Rank policy | +1.2 % | +1.2 % |
| ArkVale (2 + 2 pins) | +8.9 % | +7.8 % |
| **Score EMA (ours)** | +11.6 % | +10.9 % |
| Linear imitation (13 features) | +13.0 % | +12.4 % |
| **Normalised power law (ours)** | +13.3 % | +12.8 % |
| Bélády | +41.5 % | +40.2 % |

All 14 0.6B reference values reproduced within 0.05 points; the 8B check (LRU 1,511,135 / Bélády 982,501 misses, 32,997,888
accesses) passed; 8B gaps (A1 classic policies, A2 rank grid, A3 InfLLM decay grids) filled by `analysis_v4.replay`. B = 128 table
and CSV appendix with miss rates, G and CIs in the same page.

- **A4** 13-feature linear: 13.0 % / 12.4 % (between the EMA and the power law).
- **A5** final tests, same evaluation in the new metric (`final_tests.md`): EMA 10.9–11.6 % on all three held-out sets (21/21 each),
  power law 13.3 / 12.8 %, allocation + EMA 16.5–21.4 %, global pool 16.3 / 20.5 %.
- **A6** ablation (`ablation.md`): current score −1.6 / −2.0 pt vs EMA; selected-only update −68 / −86 % (worse than LRU); raw score /
  percentile −0.3…−0.7 pt; Holt +0.1 pt (PRR form), −0.4…−0.5 pt (textbook).
- **B1** selected pages and tokens identical across policies in 547 / 547 runs. **B2** EMA 0.0006–0.0017 %, power law
  0.007–0.020 % of Quest + attention operations. **B3** EMA state 0.006 % of GPU KV slots (power law 0.098 %). **B4** same tails for
  every policy; the ≥ p99 steps are page-completion steps (100 % at batch 32).
- **C1** fetch path at 26–27 GB/s, 82–87 % of PCIe 4.0 ×16.
- **D1** under ArkVale's own selector the picture is the same: EMA 10.6 %, power law 12.2 %, ArkVale's rule 7.8 % (EMA − ArkVale
  +2.8 pt, 14/14).
- **E1** InfLLM attribution corrected everywhere it appeared; **E2** "40 %" for allocation now states its baseline and gives the
  same-allocation numbers (35 % 0.6B, 43 % 8B); **E3** speed numbers labelled [end-to-end] / [sum of parts] / [simulated slow tier];
  **E4** `metrics.md`.
- **F2** 225 documents, 52 duplicate pairs, **0 test documents in any tuning or exploratory set**. **F4** `CLAIMS.md`.

## How the saved slots can be used (section 3b)
- **G1 cross-request pool** (`g1_cross_request_pool.md`): sharing one slot pool across the requests of a batch saves nothing beyond a
  per-request pool. Slots needed to match LRU's misses: at 96 per layer, cross pool −5.8…−6.2 %, single pool −6.0…−6.3 %, allocation
  + EMA −6.4 % (0.6B) / −7.2 % (8B), EMA alone −4.4…−4.8 %; at 128: −10.2…−10.9 %, −10.7…−11.3 %, −11.3 / −12.5 %, −5.5…−6.5 %.
- **G2 prefetch into the saved slots** (`g2_prefetch.md`): a 4-slot buffer prefetching 2 pages per step turns a further 6.1 % / 8.7 %
  of the EMA's misses (B = 96) into prefetch hits but moves 51 % / 67 % more pages (73–75 % of prefetches wasted); worth a GPU
  implementation only with a working asynchronous copy path.
- **G4 bytes per token** (`g4_bytes_per_token.md`): LRU reads 6.5–10.6 MiB per token, write-back 112 / 144 KiB; EMA 0.87–0.91×,
  allocation + EMA 0.80–0.87×.
- **D2 strategies:** LRU, EMA and allocation + EMA at every KV-slot budget (96 slots: M = LRU × {24, 28, 32, 36}; 128 slots:
  × {24, 28, 32}), plus the single-request pool at 128 slots only (G1's pool clears 10 % only there). Results below.

## What D2 did with the saved slots
G1 showed that sharing a slot pool across the requests of a batch saves nothing beyond a per-request pool, and that the
per-layer allocation + EMA saves at least as much as either pool; only at 128 slots per layer did a pool clear the 10 % trigger
(so the Torch `pool` policy ran only there; its discrete saving in D2 is 4176 / 4608 = −9.375 %). G2's prefetch hides more misses
but moves 51–67 % more pages, so it was not used. D2 therefore spent the saved slots on whole extra sequences: EMA and
allocation + EMA (and the pool at 128) at their largest batch under the same KV-slot budget. The extra 1–4 sequences bought at most
+2.5 % throughput (S11) because 8B decoding at batch 24–40 is near compute-bound (LRU gains 0.63 % per added sequence); the pool
lost throughput because its Torch policy step is slow (S10).

## Phase 2 (GPU): measured 2026-11-29 – 2026-12-01 on wulab2

Every result page states that the card was exclusive (checked before / after, monitored ≤ 5 s during), the host load range
(another user's jobs kept the host busy most of the time, so runs are flagged cpu_contended and are not "clean runs"), whether our
own CPU jobs were paused, second-card jobs, and the direction of each bias per comparison. Numbers are the generated rows of
`docs/v4/CLAIMS.md`.

| Item | Conclusion | Key numbers | Page |
|---|---|---|---|
| D3 | With a true-attention selector, true attention is a good eviction signal and the Quest score a bad one (the reverse of the Quest case) | B = 96: current true-attention mass +9.9 % [9.7, 10.1] repeat-miss reduction (G 0.309, 14/14); reverse control (evict by Quest score) −11.6 % (G −0.36, 0/14); B = 128: +12.0 % / −16.8 %. Memory does not help here (LODO α = 0 at 96) | D3.md |
| B5 (v1 / v2) | The v2 policy kernel (PR #12) shortens the policy phase; end to end it adds 0.3–1.5 % throughput at 8B batch 32 | LRU policy phase, 8B 12K batch 32: v1 1.913 [1.873, 1.946] vs v2 0.767 [0.731, 0.803] ms / step; v2 / v1 throughput 1.003–1.015 (all resolved there; 0.6B and 8B batch 16 mostly not resolved). CPU contention may amplify v2's advantage (load 34–48 in the timing runs) | B5_results.md |
| B5 (P4) | The pool (P4) in its Torch implementation is much slower than LRU end to end | throughput ÷ LRU 0.49–0.79 (B5, 4 configurations); its policy phase is tens of ms per step | B5_results.md |
| B5 net gain / memory (R11-7) | predicted net gain vs measured per implementation; peak memory by phase | tables in the page; PR #11 reply posted | B5_results.md |
| D2 | Under a fixed KV-slot budget the policies' smaller footprint buys 1–4 more sequences and at most +2.5 % throughput (8B, 16K), as LRU's flat batch curve predicts | EMA / allocation + EMA at their largest in-budget batch: 0.998–1.025 × LRU over 7 budgets (best alloc_ema, 128 slots, +2.5 % [+2.2, +2.8]); LRU 205.1 → 241.8 tok/s from batch 16 to 40; GPU = simulator 64/64; equal misses vs LRU at the same batch 37/41 (exceptions: EMA at 128 slots) | D2_results.md |
| D4 | Real PCIe contention from a second process does not enlarge the gains: the transfer share stays at most 12 % | interferer up to 19.6 GB/s (75 % of peak): µs per missed page 2.50–2.72, LRU transfer share 11.4–12.1 %; gains flat across levels; 1 / (1 − s·r) within -0.32 to -0.14 points | d4_contention.md |
| C2 | Offloading costs 7–22 % of the step at the batches where the whole KV fits on the GPU; this bounds what any replacement policy can recover there | (LRU − full-GPU) / LRU median step 7.3–21.9 % (0.6B batch 1–16, 8B batch 4–8; larger batches do not fit) | C2.md |
| C1b | Measured peak host → GPU bandwidth is 26.29 GB/s (83.5 % of PCIe 4.0 ×16); the benchmark's gather kernel reaches 98–100 % of it | copy peak at 1048576 KiB blocks; gather 25.67–26.26 GB/s | C1b.md |
| C3 (optional) | At 24K and 32K prompts (0.6B, batch 14) the transfer share does not grow and the EMA stays within noise of LRU | LRU transfer share 12.1 % (24576) / 12.1 % (32768); EMA ÷ LRU 1.008 [0.980, 1.037] / 1.001 [0.987, 1.013] | C3.md |
| G5 (optional) | not done: in this benchmark a new page is not in a GPU slot, so write-back-on-eviction would change the misses the acceptance test requires to stay identical | | G5.md |

PR comments: PR #12 v1/v2 comparison (description untouched), PR #11 supplementary reply to R11-7 — links in `REPORT.md`.

## GPU use (wulab2; card 2 never used; one timing card at a time; every GPU process with CUDA_VISIBLE_DEVICES)
| Item | Card (UUID) | Time (UTC) | Duration | Result |
|---|---|---|---|---|
| D3 (collection, untimed) | 0 (GPU-a74391df-5c27-152f-d0c0-6b86f8ea07d3) | 2026-11-29 12:02–12:17 | 15 min | complete |
| B5 attempt 1 (void, S1 queue bug) | 0 (GPU-a74391df-…) | 2026-11-29 18:28–19:02 | 34 min | void, not used |
| B5 attempt 2 (stopped for 8.10; data lost) | 1 (GPU-7ee1d08f-1ddf-05b7-9480-8047c2574e74) | 2026-11-29 19:17–22:30 | 3 h 13 min | void, not used |
| B5 attempt 3 (pause not effective) | 3 (GPU-850490f2-9baf-0ef9-bf4e-a84a10d01f50) | 2026-11-30 04:30–04:38 | 8 min | void, not used |
| B5 (valid) | 3 (GPU-850490f2-9baf-0ef9-bf4e-a84a10d01f50) | 2026-11-30 04:38:59–17:25:03 | 12 h 46 min | complete |
| D4 (incl. C1b 17:25:05–17:25:48) | 0 (GPU-a74391df-5c27-152f-d0c0-6b86f8ea07d3) | 2026-11-30 17:25–19:35 | 2 h 10 min | complete |
| D2 | 0 (GPU-a74391df-…) | 2026-11-30 19:35 – 2026-12-01 15:56 | 20 h 21 min | complete |
| C2 | 0 (GPU-a74391df-…) | 2026-12-01 15:56–16:47 | 51 min | complete |
| C3 | 0 (GPU-a74391df-…) | 2026-12-01 16:47–17:48 | 1 h 1 min | complete |
| Second card (8.11): D2 preparation + GPU tests, untimed | 1 (GPU-7ee1d08f-1ddf-05b7-9480-8047c2574e74) | 2026-11-30 14:10–18:25, 19:40–20:31, 20:31–21:31 | ≈ 6 h 6 min | complete |
| G5 | — | — | — | not done (optional; `docs/v4/G5.md`) |
The queue (tmux `wb-rkv-v4-queue`) was stopped at 2026-12-01 17:49Z after C3 (it would have retried the skipped G5 every 10 min);
no `wb-rkv-*` session of ours remains, no GPU process of ours, none of our processes stopped. Own CPU jobs
(`wb-rkv-learn-fix-queue`) were paused only during timing runs (section 8.10); every kept run records it.

Tests: `pytest tests validation` on wulab2 with CUDA hidden passes (count in `docs/v4/STATUS.md`); the CUDA tests ran on the cards
before every GPU item.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
