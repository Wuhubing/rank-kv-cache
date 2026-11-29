# evidence-v4: main result table, "zero cost" evidence, and what to do with the saved slots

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
- **D2 strategies** (planned; the GPU measurement could not run): LRU, EMA and allocation + EMA at every memory budget (96 slots:
  M = LRU × {24, 28, 32, 36}; 128 slots: × {24, 28, 32}), plus the single-request **pool** at 128 slots only, because G1's pool saves
  ≥ 10 % only there (11.0–11.3 %; 6.0–6.3 % at 96). The cross-request pool was not used: it saves no more than the single-request
  one. Slot counts (8B dev): EMA 92/layer at 96 (−4.2 %), allocation + EMA −6.25 %; at 128 EMA 121 (−5.5 %), allocation + EMA −11.8 %,
  pool 116 (−9.4 %). At 96 slots this is +1 / +2 sequences on a 32-sequence budget, so D2 could only show a few percent.

## Phase 2 (GPU): not run
No card met the GPU rules (a card other than card 2 with no other process and a host load below 4) from 01:41Z to 07:41Z on
2026-11-29: cards 0, 1, 3 carried other users' jobs at 100 % throughout and the host load stayed at 24–50. After 6 hours of waiting
every GPU item is skipped as the task prescribes (not BLOCKED). What exists for each, ready to run on a free card:
- **B5** (+ addendum): PR #12 (policy kernel v2) merged in (b2c58c8), conflicts with the C2 mode resolved keeping both;
  `runs/run_b5.sh` (timing v1/v2 for 8B b16 / 12K b32 and 0.6B b32; throughput v1/v2 for 0.6B b16/32 and 8B b16). **No comments
  were posted on PR #11 / #12** because there are no new measurements.
- **C2**: `fullgpu` mode + `tests/test_c2_fullgpu.py`; the task's 0.6B b32 / 8B b16–32 cannot hold the full KV on 48 GB, so the run
  script uses the largest batches that fit.
- **C1b**: `analysis_v4/c1b_pcie.py`. **D2**: step 1 done (above); `pool` policy in `gpu_bench_batch2` (exact vs `pool_run` on CPU,
  `tests/test_pool_step_cpu.py`; GPU test `tests/test_pool_gpu.py`), `analysis_v4/d2_bench.py` with the LRU curve mode.
- **D3**: `collect.long --selector true-attn` + CPU tests; replay `analysis_v4/d3_true_attn.py`. **D4**: interferer + bench.
- **C3**, **G5** (optional): not done.
One command per item: `CARD=<i> bash runs/run_b5.sh`, then `CARD=<i> STEP={c2,c1b,d2,d3,d4} bash runs/run_phase2.sh`.

Tests: `pytest tests validation` on wulab2 with CUDA hidden: **679 passed, 11 skipped** (`results_v4/logs/pytest_final.txt`); the CUDA
tests (gpu_bench_batch2 incl. PR #12's v1/v2 tests, C2, pool) were skipped there and have not been run on a card.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
