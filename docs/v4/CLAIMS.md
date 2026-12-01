# Claims register (F4)

One row per claim. **Evidence strength**: *preregistered test* = a held-out evaluation whose criteria, code and parameters were
committed before the data existed, run once; *tuning-stage analysis* = dev documents only (exploratory; for system rows,
"tuning-stage analysis / system measurement": real-hardware runs, not preregistered); *post hoc* = added after the corresponding
test, on data already seen. *External, checked* = done by Xiaoyang Wu (PR #9 / #10), not re-run by us, key numbers recomputed from
his committed files. Numbers at B = 96 pages per layer unless stated; "repeat drop" = reduction of repeat misses vs LRU
(`metrics.md`); CIs are 95 % document bootstraps (2000, seed 0) unless stated.

Commits: `090c793` = head of `mechanism-v3` (PR #11), where every v2 / v3 file cited here is unchanged; `6cb05d3` = evidence-v4
commit with the v4 tables. Paths are relative to the repository root.

## Main table (dev, 14 documents per model)

| ID | Claim | Strength | Numbers [CI] | Evidence (path@commit) | Recompute |
|---|---|---|---|---|---|
<!-- gen:claims_main -->
| M1 | The score EMA (z of the selector's score, every resident page, every step; LODO α) removes about 11 % of LRU's repeat misses on both models | tuning-stage analysis | 0.6B +11.6 % [+11.3, +11.8] (G 0.279), 8B +10.9 % [+10.7, +11.2] (G 0.272); 14/14 documents each | `docs/v4/main_table.md`, `results_v4/main_table/main_table_B96.csv` | `python -m analysis_v4.main_table` |
| M2 | The normalised power-law kernel of the same signal (γ = 1 chosen in every fold) removes about 13 % | tuning-stage analysis | 0.6B +13.3 % [+13.0, +13.7], 8B +12.8 % [+12.5, +13.1]; B = 128: +16.8 / +15.9 % | same | same |
| M3 | Every classic cache policy is at or below LRU, on both models and both budgets | tuning-stage analysis | B = 96, 0.6B / 8B: FIFO −41.3 / −45.5 %, LFU −35.5 / −40.9 %, Random −26.3 / −28.9 %, S3-FIFO −4.0 / −5.4 %, LRU-2 −2.2 / −2.8 %, SIEVE −0.8 / −1.4 %, ARC −0.5 / −0.8 % | same; 8B rows `results_v4/replay_8b/misses.csv.gz`, `docs/v4/A1.md` | `python -m analysis_v4.replay data/8b_dev --out results_v4/replay_8b --set a_8b` |
| M4 | Published score-based rules are weaker than the score EMA: InfLLM's rules are at LRU; ArkVale's pins cost gain | tuning-stage analysis | InfLLM Eq. 1 +1.1 / +1.0 %, ArkVale 2+2 +8.9 / +7.8 %, current score +10.0 / +8.9 % (0.6B / 8B). Appendix only: the earlier rank policy +1.2 / +1.2 % | same; `docs/v4/A2.md`, `A3.md` | same |
| M5 | A 13-feature linear imitation policy (DAgger, LODO) lies between the EMA and the power law | tuning-stage analysis | 0.6B +13.0 % [+12.7, +13.4], 8B +12.4 % [+12.1, +12.6] | `results_v3/learn/linear_{dev,8b}/learned.csv`@090c793, `docs/v4/A4.md` | `python -m analysis_v3.learn` |
| M6 | The offline optimum leaves a large headroom: ~72 % of the gap remains for the EMA | tuning-stage analysis | Bélády +41.5 % (0.6B) / +40.2 % (8B) | `docs/v4/main_table.md` | `python -m analysis_v4.main_table` |
<!-- /gen:claims_main -->

## Preregistered tests (three held-out sets, each evaluated once)

Scope (section 8.3 #8): the EMA was tested on all three held-out sets (v1 on 0.6B, the 8B set on 8B, the third set on both
models); the v1 result was reproduced on three hardware types (L4 original; RTX 6000 Ada re-collection, post hoc; Apple M1 Max,
collected by Xiaoyang Wu); the normalised power law was tested on the third set only (both models). 63 documents, 84
document × model evaluations, every one better than LRU.

| ID | Claim | Strength | Numbers [CI] | Evidence | Recompute |
|---|---|---|---|---|---|
| T1 | The EMA closes ~28 % of the LRU–Bélády gap on unseen documents (v1, 0.6B) | preregistered test | G 0.281 [0.277, 0.285], 21/21 (criteria: lower bound > 0.15, ≥ 18/21); repeat drop 11.6 % [11.4, 11.8] (same evaluation, different metric) | `docs/heldout_results.md`, `docs/results/longctx_heldout/misses.csv`@090c793; `docs/v4/final_tests.md`@6cb05d3 | `python recompute_heldout.py`; `python -m analysis_v4.final_tests` |
| T2 | Same on Qwen3-8B (second model, new documents) | preregistered test | G 0.272 [0.269, 0.276], 21/21; repeat drop 10.9 % [10.7, 11.1] | `docs/preregistration_8b.md`, `results_v2/ext/8b_heldout/eval/misses.csv`@090c793 | as T1 |
| T3 | Same on a third set from another source, both models (H1) | preregistered test | G 0.281 [0.279, 0.283] (0.6B), 0.277 [0.274, 0.280] (8B), 21/21 each; repeat drop 11.4 % / 11.1 % | `docs/v3/f3_heldout.md`, `results_v3/f3/{06b,8b}/criteria.json`@090c793 | `python -m analysis_v3.f_eval` (preregistered commands in `docs/preregistration_v3.md`) |
| T4 | The normalised power law beats the EMA on unseen documents (H2) | preregistered test | ΔG +0.048 [0.044, 0.051] (0.6B), +0.043 [0.040, 0.046] (8B), 21/21; repeat drop 13.3 % / 12.8 % | same as T3 | same as T3 |
| T5 | Per-layer allocation (offline curves, frozen) + EMA beats the EMA with uniform budgets at equal total slots | preregistered test | v1: ΔG +0.120 [0.113, 0.128], 21/21; repeat drop 16.6 % (v1), 21.0 % (8B), 16.5 / 21.4 % (third). G 0.40 is against uniform-budget Bélády; against Bélády at the same allocation 35 % (0.6B) / 43 % (8B) (post hoc oracle) | `docs/heldout_results.md`; `results_v2/heldout/alloc_oracle/`, `results_v2/ext/8b_heldout/alloc_oracle/`@090c793 | `python validation/alloc_oracle.py heldout ...` (see `docs/rerun/s4/03_alloc_oracle.md`) |
| T6 | A global percentile pool (no offline statistic) beats uniform budgets + EMA (H3) | preregistered test | ΔG +0.119 [0.114, 0.125] (0.6B), +0.233 [0.217, 0.249] (8B), 21/21; repeat drop 16.3 % / 20.5 %; reaches 96 % / 91 % of the offline allocation's gain at B = 96 (reported, no threshold), 76 % / 63 % at B = 128 | same as T3 | same as T3 |
| T7 | No test document appears in any tuning or exploratory dev set | post hoc | 225 documents, 52 duplicate pairs, 0 test–tuning, 0 test–exploratory; max test–dev 8-gram containment 0.040 | `docs/v4/f2_overlap.md`, `results_v4/f2_overlap/`@6cb05d3 | `HF_HUB_OFFLINE=1 python -m analysis_v4.f2_overlap` |
| T8 | The v1 test result reproduces on re-collected traces on other hardware | post hoc (replication) | RTX 6000 Ada: G 0.279 [0.275, 0.282], 21/21, ΔG +0.119 | `docs/rerun/s5_replication.md`, `results_v2/heldout/criteria.txt`@090c793 | `python recompute_heldout.py` |

## Mechanism (why it works; dev)

| ID | Claim | Strength | Numbers | Evidence | Recompute |
|---|---|---|---|---|---|
| K1 | What carries the gain is refreshing **every** resident page with the selector's current score; updating only the selected pages is far worse than LRU | tuning-stage analysis | selected-only EMA −67.6 % (0.6B) / −85.6 % (8B) repeat drop; refreshing selected + the 16 lowest-scoring residents recovers 91 % of the EMA's G | `docs/v4/ablation.md`@6cb05d3; `docs/v3/b7_global_ordering.md`, `results_v3/b7/`@090c793 | `python -m analysis_v4.ablation`; `python -m analysis_v3.run replay b7 ...` |
| K2 | The eviction signal must be the selector's own score: with Quest selecting, evicting by the true attention mass is far worse than LRU and, at B = 96, worse than random | tuning-stage analysis (0.6B only) | B = 96: G −0.86 (current true attention mass), −0.84 (EMA of true attention), against Random −0.63 and the Quest-score EMA +0.28; 0/14 documents better than LRU. At B = 128 the current true attention (−0.784) is slightly *better* than random (−0.820), so "worse than random" holds at B = 96 only (the conclusion paragraph of `docs/v3/b4_true_attention.md` says "at every budget", which its own table does not support; section 8.7 N8). Re-selection AUC 0.946 (Quest score) vs 0.815 (true attention) | `docs/v3/b4_true_attention.md`, `results_v3/b4/b4_dev/summary.csv`@090c793 | `python -m analysis_v3.run replay b4 ...` |
| K3 | The same holds under another selector (ArkVale's digest selects and evicts) | tuning-stage analysis (one row post hoc) | EMA 10.6 %, normalised power law 12.2 % (added in v4), ArkVale's own rule 7.8 %, current digest 9.4 %; EMA − ArkVale +2.8 points [2.6, 3.0], 14/14 | `docs/v4/d1_other_selector.md`, `results_v4/d1_other_selector/`@6cb05d3; `results_v2/dev/arkvale/e2e/`@090c793 | `python -m analysis_v4.d1_other_selector replay/summarize` |
| K4 | The remaining gap is about the next ~16 steps | tuning-stage analysis | lookahead H = 16 closes 96 % of the gap (0.6B), 94 % (8B); 71 % of the EMA's wrong evictions return within 16 steps | `docs/v3/b3_remaining_gap.md`, `results_v3/b3/`@090c793 | `python -m analysis_v3.run replay b3 ...` |
| K5 | The power law's advantage comes from its shape and normalisation, not from a residency penalty | tuning-stage analysis | normalised power − EMA +0.042 [0.036, 0.048] (0.6B), +0.047 (8B); explicit residency terms all reduce G (−0.009 to −0.247) | `docs/v3/b1_powerlaw.md`, `results_v3/b1/`@090c793 | `python -m analysis_v3.run replay b1 ...` |
| K6 | Noise hurts only as a mismatch between the policy's and the selector's scores | tuning-stage analysis (0.6B) | a rank correlation of 0.95 between them erases the gain; when the same noisy scores also drive the selection (three counterfactual noise models, B = 96) the EMA (α 0.5) keeps G 0.211–0.303; over all policies in that table the range is 0.155 (current score) – 0.340 (power law) | `docs/v3/d3_noise.md`, `results_v3/d3/summary.csv`@090c793 | `python -m analysis_v3.noise` |
| K7 | Classic policies fail because their defaults (demote new pages, protect frequent ones) are wrong when 84 % of the selection persists | tuning-stage analysis | frequency does not saturate (AUC 0.65 alone; candidates never all tie); score adds +0.027 AUC beyond recency + frequency | `docs/v3/d4_classic_policies.md`, `results_v3/inst/`@090c793 | `python -m analysis_v3.instrument` |
| K8 | Policy + allocation are a free capacity gain | tuning-stage analysis; held-out replay post hoc | **Fewest slots with which the policy matches LRU's misses** (the measure used everywhere in the text): EMA alone 4–5 % fewer slots (8B 96: 4.2 %; G1 batches: 4.4–4.8 %), with per-layer allocation 6–7 % fewer at 96 slots (8B 6.25 %; G1 6.4–7.2 %) and about 12 % at 128 (8B 11.8 %; G1 11.2–12.5 %). The other measure, kept separate: LRU needs 5–6 % more slots to match the EMA, 8–10 % to match allocation + EMA at 96 and 15.5 % (0.6B) / 17.5 % (8B) at 128. In that second measure the EMA row's α is the pooled best on the dev documents (`d1_iso.py` option `ema_z:LODO` = pooled best, not leave-one-out), only the allocation rows are LODO (section 8.7 N9). Held-out replays within 0.01–0.02 | `results_v4/d2_memory_batch/slots/`, `results_v4/g1_cross_request_pool/summary.csv`@8367567; `docs/v3/d1_capacity.md`, `results_v3/d1/`@090c793 | `python -m analysis_v4.d2_slots`; `python -m analysis_v4.g1_pool summarize`; `python -m analysis_v3.d1_iso` |
| K9 | The decayed-average form is not new; InfLLM's original rule (selected blocks only) is about LRU here | tuning-stage analysis | InfLLM Eq. 1 G 0.026 / 0.024, code `lru-s` 0.010 / 0.004 (0.6B / 8B) | `docs/v4/A3.md`, `results_v4/replay_8b/`@6cb05d3; `docs/rerun/s4/04_new_baselines.md`@090c793 | `python -m analysis_v4.main_table` |

| K10 | With a true-attention selector, true attention is a good eviction signal and the Quest score a bad one (the reverse of the Quest case) | tuning-stage analysis (0.6B, 14 dev documents; new collection) | B = 96: current true-attention mass +9.9 % [9.7, 10.1] repeat-miss reduction (G 0.309, 14/14); reverse control (evict by Quest score) −11.6 % (G −0.36, 0/14); B = 128: +12.0 % / −16.8 %. Memory does not help here (LODO α = 0 at 96) | `docs/v4/D3.md`, `results_v4/d3_true_attn/` | `python -m analysis_v4.d3_true_attn replay / summarize` |

## Ablation (dev)

| ID | Claim | Strength | Numbers (0.6B / 8B, B = 96) | Evidence | Recompute |
|---|---|---|---|---|---|
| X1 | Memory over the current score adds 1.6–2.0 points | tuning-stage analysis | current score 10.0 / 8.9 % vs EMA 11.6 / 10.9 % (Δ −1.6 [−1.7, −1.5] / −2.0 [−2.2, −1.9]) | `docs/v4/ablation.md`, `results_v4/ablation/ablation.csv`@6cb05d3 | `python -m analysis_v4.ablation` |
| X2 | The signal normalisation is second order | tuning-stage analysis | raw score −0.4 / −0.7 points, percentile only −0.3 / −0.4 points vs z | same | same |
| X3 | A trend term adds almost nothing | tuning-stage analysis | Holt (PRR form) +0.1 / +0.1 points; textbook Holt −0.4 / −0.5 points | same | same |

## System (real hardware unless stated)

Cost, in one sentence (section 8.3 #7): the policy adds no scoring computation, its memory is negligible and the output is
identical; its kernel time is of the same order as the transfer it saves (v1 kernel, 0.6B batch 16: 0.45 vs 0.47 ms per step);
the v2 kernel of PR #12 shortens the policy phase (S9, B5 re-measurement on an exclusive card, contended host).

| ID | Claim | Strength | Numbers | Evidence | Recompute |
|---|---|---|---|---|---|
| S1 | The policy changes only residency: selected pages and generated tokens are identical across policies | tuning-stage analysis / system measurement | 607 / 607 policy runs (9 configurations, 0.6B and 8B, batch 1–32; corrected from 547, section 8.5 N1) | `docs/v4/B1.md`, `results_v4/b_systems/b1_correctness.csv`@6cb05d3; `results_v3/e/*/raw/`@090c793 | `python -m analysis_v4.b_systems` |
| S2 | The policy's arithmetic is negligible | analytic | EMA 0.0006–0.0017 %, power law 0.007–0.020 % of Quest scoring + sparse attention per step and layer (both models, 16K / 32K) | `docs/v4/B2.md`@6cb05d3 | same |
| S3 | The policy's memory is negligible | analytic | EMA state 0.006 % of the GPU KV slots (0.012 % double-buffered), power law 0.098 % | `docs/v4/B3.md`@6cb05d3 | same |
| S4 | No policy adds a latency tail; the slowest steps are page-completion steps | tuning-stage analysis / system measurement | 0.6B batch 32 p50 / p99 / p99.9: LRU 77.0 / 94.5 / 95.4 ms, EMA 76.9 / 94.2 / 95.5 ms; 100 % of ≥ p99 steps are page-completion steps at batch 32 | `docs/v4/B4.md`, `results_v4/b_systems/b4_tails.csv`@6cb05d3 | same |
| S5 | On a PCIe 4 GPU the saved transfer is a small share of the step, so throughput gains are small [end-to-end] | tuning-stage analysis / system measurement | Transfer is 5.2–11.4 % of LRU's step at batch ≥ 16 and ≈ 0 at batch ≤ 8 (launch-bound). 0.6B batch 32: EMA +0.1 % [0.1, 0.1], allocation + EMA +0.6 % [0.6, 0.7], Bélády +4.2 % [4.2, 4.3]; the largest EMA gain, +0.8 % (K 128, batch 32), counts only configurations whose CI excludes 0; 8B batch 16 EMA −0.5 %, 12K batch 32 −0.2 %. Appendix only, noise: 8B batch 1 EMA +2.1 % [−0.2, +5.8] | `docs/v3/e_systems.md`, `results_v3/e/*/summary/throughput.csv`@090c793 | `python -m analysis_v3.e_summarize ...` |
| S6 | The fetch path runs near the link rate | tuning-stage analysis / system measurement | E3 measure (all-miss − no-fetch step per fetched page), batch ≥ 16: 2.48–2.50 µs per 64 KiB page = 26.2–26.5 GB/s, 83–84 % of PCIe 4.0 ×16 (31.5 GB/s); this is the number to quote. The regression-slope (D2) estimate is 25.8–27.4 GB/s at batch ≥ 16 without 0.6B batch 16, whose 40.2 GB/s is an extrapolation above the link rate and unusable | `docs/v4/C1.md`, `results_v4/b_systems/c1_bandwidth.csv` | `python -m analysis_v4.b_systems` |
| S7 | With a slower link the gains grow with the transfer share; 1 / (1 − s·r) is an upper bound from which the policy's own cost must be subtracted [simulated slow tier] | tuning-stage analysis (simulation) + measurement | simulated shares 21–69 %: EMA +1.3 → +7.2 %, allocation + EMA +2.3 → +11.3 %, Bélády +8.1 → +33.6 %, score policies 0.4–1.0 points below the bound. On real PCIe (s 11.4 %, r ≈ 10 %) the bound is ≈ +1.1 % for the EMA, measured +0.1 %: the difference is about the policy kernel's cost (S8). Plot with the PCIe point: `results_v4/speedup_curve/speedup_curve.png` | `docs/v3/e_systems.md` (E5), `results_v3/e/slow_06b/summary/speedup_curve.csv`@090c793 | `python -m analysis_v4.speedup_plot` |
| S8 | The fused EMA kernel costs about what it saves at 0.6B batch 16 [sum of parts] | tuning-stage analysis / system measurement | policy kernel +0.45 ms / step vs saved transfer 0.47 ms; measured step difference 0.07 ms [−0.07, 0.29] | `docs/v3/e_systems.md` (E6, net gain), `results_v3/e/netgain/summary/netgain.csv`@090c793 | `python -m analysis_v3.r11_netgain` |

## External, checked (Xiaoyang Wu; not re-run by us)

| ID | Claim | Strength | Numbers | Evidence | Recompute |
|---|---|---|---|---|---|
| X-a | The v1 held-out test replicates on Apple M1 Max (MPS) | external, checked | EMA G 0.280 [0.276, 0.283], 21/21; allocation + EMA ΔG +0.120 | PR #9 (`docs/results/mps_heldout/misses.csv` on `pr/9`), `docs/v3/external_xiaoyang.md`, `results_v3/external_xiaoyang/check.json`@090c793 | `python -m analysis_v3.xy_check` |
| X-b | On an L4 each saved miss saves ~5.3 µs and LRU's transfer share saturates at ~14 % [sum of parts] | external, checked | ceilings +5.4 % (Bélády), +2.1 % (allocation + EMA), +1.5 % (EMA) | same | same |
| X-c | Adding the rank term changes few eviction decisions | external, checked | 2.93 % of decisions changed, 0.072 % of repeat misses saved (his 20 dev documents) | PR #10, `docs/v3/external_xiaoyang.md`@090c793 | same |

## Saved slots (section 3b; dev, CPU replay)

| ID | Claim | Strength | Numbers | Evidence | Recompute |
|---|---|---|---|---|---|
| G1 | Sharing one slot pool across the requests of a batch saves nothing beyond a per-request pool; the per-layer allocation + EMA saves at least as much as either pool | tuning-stage analysis | slots to match LRU, 96 / 128 per layer: cross pool −5.8…−6.2 % / −10.2…−10.9 %, single pool −6.0…−6.3 % / −10.7…−11.3 %, allocation + EMA −6.4…−7.2 % / −11.2…−12.5 %, EMA −4.4…−4.8 % / −5.5…−6.5 % (R = 2–14, 20 combinations) | `docs/v4/g1_cross_request_pool.md`, `results_v4/g1_cross_request_pool/`@8367567 | `python -m analysis_v4.g1_pool precompute / combos / summarize` |
| G2 | A prefetch buffer in the saved slots hides a further 6–9 % (B = 96) of the EMA's misses at the cost of 51–67 % more pages moved | tuning-stage analysis (replay) | P 4, m 2: blocking misses −15.5 % (0.6B) / −17.4 % (8B) vs LRU, EMA alone −10.0 / −9.5 %; waste 73–75 % | `docs/v4/g2_prefetch.md`, `results_v4/g2_prefetch/`@8367567 | `python -m analysis_v4.g2_prefetch replay / summarize` |
| G4 | Host reads dominate PCIe traffic per token; the EMA cuts them by ~10 % | measurement (existing runs) | LRU 6.5–10.6 MiB read vs 112 / 144 KiB written per token; EMA 0.87–0.91×, allocation + EMA 0.80–0.87× | `docs/v4/g4_bytes_per_token.md`, `results_v4/g4_bytes_per_token/`@8367567 | `python -m analysis_v4.g4_bytes` |
| D2-1 | Slots needed by the 8B policies to match LRU's misses | tuning-stage analysis | 96: EMA 92/layer (−4.2 %), allocation + EMA −6.25 %; 128: EMA 121 (−5.5 %), allocation + EMA −11.8 %, pool 116 (−9.4 %) | `docs/v4/d2_memory_batch.md`, `results_v4/d2_memory_batch/slots/`@8367567 | `python -m analysis_v4.d2_slots data/8b_dev --target-b {96,128}` |

| C4f | The online ghost-list reallocator (dev only) had a capacity error; fixed, it reaches 78 % of the offline allocation's gain at B = 96 on both models (was 79 %) and 59 % / 57 % at B = 128 (was 59 % / 56 %); no held-out result used it | tuning-stage analysis (post hoc fix) | overflow in 676 / 421 of 1 008 runs, ≤ 8 pages; ΔG ≤ 0.002 | `docs/v4/c4_online_fix.md`, `results_v4/c4_online_fix/` | `python -m analysis_v4.c4_alloc_fixed replay ...`; `python -m analysis_v3.c4_alloc summarize` |

### Phase 2 (GPU, evidence-v4, 2026-11-30 – 2026-12-01; host load recorded per run, see each page)

| ID | Claim | Strength | Numbers | Evidence | Recompute |
|---|---|---|---|---|---|
<!-- gen:claims_phase2 -->
| S9 | The v2 policy kernel (PR #12) shortens the policy phase; end to end it adds 0.3–1.5 % throughput at 8B batch 32 | system measurement (contended host; v1 / v2 paired per round) | LRU policy phase, 8B 12K batch 32: v1 1.913 [1.873, 1.946] vs v2 0.767 [0.731, 0.803] ms / step; v2 / v1 throughput 1.003–1.015 (all resolved there; 0.6B and 8B batch 16 mostly not resolved). CPU contention may amplify v2's advantage (load 34–48 in the timing runs) | `docs/v4/B5_results.md`, `results_v4/b5/` | `python -m analysis_v4.b5_summarize` (wulab2), `python -m analysis_v4.b5_page` |
| S10 | The pool (P4) in its Torch implementation is much slower than LRU end to end | system measurement | throughput ÷ LRU 0.49–0.79 (B5, 4 configurations); its policy phase is tens of ms per step | same | same |
| S11 | Under a fixed KV-slot budget the policies' smaller footprint buys 1–4 more sequences and at most +2.5 % throughput (8B, 16K), as LRU's flat batch curve predicts | system measurement (fixed KV-slot budget, not total memory) | EMA / allocation + EMA at their largest in-budget batch: 0.998–1.025 × LRU over 7 budgets (best alloc_ema, 128 slots, +2.5 % [+2.2, +2.8]); LRU 205.1 → 241.8 tok/s from batch 16 to 40; GPU = simulator 64/64; equal misses vs LRU at the same batch 37/41 (exceptions: EMA at 128 slots) | `docs/v4/D2_results.md`, `results_v4/d2_memory_batch/results/` | `python -m analysis_v4.d2_summarize` (wulab2), `python -m analysis_v4.phase2_pages d2` |
| S12 | Real PCIe contention from a second process does not enlarge the gains: the transfer share stays at most 12 % | system measurement | interferer up to 19.6 GB/s (75 % of peak): µs per missed page 2.50–2.72, LRU transfer share 11.4–12.1 %; gains flat across levels; 1 / (1 − s·r) within -0.32 to -0.14 points | `docs/v4/d4_contention.md`, `results_v4/d4_contention/summary/` | `python -m analysis_v4.phase2_summarize d4` (wulab2) |
| S13 | Offloading costs 7–22 % of the step at the batches where the whole KV fits on the GPU; this bounds what any replacement policy can recover there | system measurement | (LRU − full-GPU) / LRU median step 7.3–21.9 % (0.6B batch 1–16, 8B batch 4–8; larger batches do not fit) | `docs/v4/C2.md`, `results_v4/c2_full_gpu/summary/` | `python -m analysis_v4.phase2_summarize c2` (wulab2) |
| S14 | Measured peak host → GPU bandwidth is 26.29 GB/s (83.5 % of PCIe 4.0 ×16); the benchmark's gather kernel reaches 98–100 % of it | system measurement | copy peak at 1048576 KiB blocks; gather 25.67–26.26 GB/s | `docs/v4/C1b.md`, `results_v4/c1b_pcie/summary/` | `python -m analysis_v4.phase2_summarize c1b` (wulab2) |
| S15 | At 24K and 32K prompts (0.6B, batch 14) the transfer share does not grow and the EMA stays within noise of LRU | system measurement (optional item; 14 exploratory 64K-set prompts cut) | LRU transfer share 12.1 % (24576) / 12.1 % (32768); EMA ÷ LRU 1.008 [0.980, 1.037] / 1.001 [0.987, 1.013] | `docs/v4/C3.md`, `results_v4/c3_long_context/summary/` | `python -m analysis_v4.phase2_summarize c3` (wulab2) |
<!-- /gen:claims_phase2 -->

G5 (lazy write-back) was not done (optional; reason in `docs/v4/G5.md`).

## Not claimed
- That the score EMA or the power law speeds up decoding on a PCIe GPU by more than ~1 % end to end (S5); larger gains are shown
  only in simulation (S7) or as bounds.
- That the pool matches the offline allocation at B = 128 (T6: 63–77 %).
- That a better importance estimate (true attention) helps eviction (K2: it hurts).
- Anything about generation quality: the policy never changes the output (S1); the selector's quality is outside this study.
