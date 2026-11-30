# PR #10 short-document check — test report

Subject: `wxy20050403/rank-kv-cache`, branch `xiaoyang/solo-project`, head `6118eee` (checked out read-only;
`git rev-parse HEAD` = `6118eee…`). Procedure: that branch's `FULL_REPRODUCTION.md`, with the deviations set by
our task sheet (`~/work/rkv-pr10/TASK.md`): no Colab, no Google Drive; the re-collection runs on an RTX 6000 Ada
in wulab2 instead of an L4; sections 5 and 6 are not run (reasons below).
Branch: `short-check` (from `mechanism-v3` 090c793). Code: `analysis_short/`. Results: `results_short/`.

| Check | Status | Observed (with 95 % CI) | Difference / first failure | Evidence |
|---|---|---|---|---|
| Original proposal: H1, eviction opportunity, H2, 10 % target (S1) | 已取消（用户 2026-11-29 决定不比较排名策略），此结果仅供参考 | H1 adjusted gap 8.41 pp [8.06, 8.74]; top-16 share of eligible candidates 1.16 % (26,326 / 2,262,610); victim set changed 1,053 / 35,975 (2.93 %); H2 LRU / R+F / full 162,369 / 161,850 / 161,712; full − LRU 657 [265, 1058] = 0.405 %; R+F → full 138 [65, 215]; B=256 12 [−1, 27]; B=64 all 1,498,591; Bélády B=128 58,764. 10 % target not reached by the rank policy | none: all 9 output tables byte-identical to his `docs/results/solo_rank_dev/` and `solo_short_heldout/` (so no missing, duplicate or extra rows) | `results_short/s1/`, `results_short/archive/s1.log` |
| Archived short dev / held-out: ordered top-64, per-layer four policies (S2, S3) | 通过 (rank EMA column: 仅供参考, rank policy dropped 2026-11-29) | Rebuilt from FP32 scores: dev 71,120 / 71,120 rows, held-out 142,240 / 142,240 rows equal to the stored ranking, every position. Held-out also 142,240 / 142,240 equal to the historical input trace. Independent simulator, repeat misses LRU / rank EMA / current / score EMA: dev 80,897 / 80,195 / 68,165 / 65,894; held-out 162,369 / 161,379 / 137,275 / 132,928. `by_layer.csv` dev 2,240 / 2,240 and held-out 4,480 / 4,480 rows equal on accesses, misses, compulsory | Dev vs its *historical* (A100) trace: only 2 / 71,120 rows identical; first difference at step 0, layer 0 in every document (positions 1–41); mean set overlap 84.1 %. His guide states the dev sources may differ; the four policies all consume the L4 capture | `results_short/archive/s23-{dev,held}/` (`check.json`, `topk_rows.csv`, `compare.csv`) |
| New collection: 20 / 40 documents and independent CPU replay (part 2, RTX 6000 Ada instead of L4) | 通过 (claims hold; traces differ from L4 as expected) | Card 1 of wulab2 (`GPU-7ee1d08f-1ddf-05b7-9480-8047c2574e74`), 2026-11-30 13:56:11–14:00:45Z, 60/60 documents, every step's FP32 scores re-derive the stored ordered top-64 (71,120 + 142,240 rows). Held-out B=128 repeat misses LRU / current / score EMA / Bélády = 159,869 / 135,130 / 131,146 / 57,779: current 15.47 % [13.37, 17.19], EMA 17.97 % [16.30, 19.33] (both point and lower bound > 10 %); EMA vs current 3,984 = 2.95 % [2.41, 3.58], **40/0/0**. Dev: 16.08 % [11.86, 18.72], 18.61 % [15.52, 20.55], EMA vs current 3.01 % [2.08, 4.22], 20/0/0 | Not bit-identical to L4 (expected across hardware): first ordered-row difference at step 0, layer 0 in every document; 2 / 71,120 dev and 5 / 142,240 held-out rows identical; mean set overlap 86.8 % / 84.8 %; generation identical end-to-end in 5 / 20 dev and 9 / 40 held-out documents, otherwise first token divergence at token 2–117. Step-0 scores correlate ≥ 0.999 with L4 (layer-0 relative diff ≈ 3e−4, BF16 rounding) | `results_short/recollect/` (`analysis/{dev,heldout}/`, `{dev,heldout}/manifest.json`, `gpu_log.txt`, `scores_sha256.txt`) |
| Short held-out: 10 % lower bound, EMA increment, per-document consistency (S4) | 通过 | (archived L4 capture) Current vs LRU 15.45 % [13.76, 16.88]; score EMA vs LRU 18.13 % [16.76, 19.32]; both point estimates and lower bounds > 10 %. EMA vs current saves 4,347 (denominator 137,275) = 3.17 % [2.77, 3.63], 40/0/0; = 2.68 pp of LRU. Dev: EMA saves 2,271 more than current (3.33 % [2.41, 4.55], 20/0/0) | none: equal to his `summary.csv` and `ema_increment.csv` to < 1e−12 (same seed, strata order, percentile rule) | `results_short/archive/s4-{dev,held}/paired.{csv,json}` |
| Long dev / held-out: frozen config, per-layer match, three criteria (section 5) | 未做 | — | Needs the L4 long traces on Google Drive; Drive is excluded by our task sheet. Covered by our own re-collection of the same 21 held-out documents on RTX 6000 Ada: EMA G 0.279 [0.275, 0.282], 21/21, ΔG 0.119 [0.112, 0.127]; all three preregistered criteria pass | `docs/rerun/s5_replication.md`, `results_v2/heldout/criteria.txt` |
| Two hardware archives: smoke, counts, wall, components (section 6) | 未做 | — | Needs an L4 (single-layer cache-path timing). Our external speed claim rests on end-to-end throughput (`results_v3/e/`), not on single-layer timing | — |
| New L4 session: rank and score benchmarks (section 6) | 未做 | — | as above | — |
| Paper main figure, denominators, timing scope, sentences to revise | 有差异 (minor) | Every short-trace number in `docs/final_report_v1/results.tex` that sections 2–4 cover is reproduced | see "Notes on the report text" | — |

## Answers to the three questions

1. **Did the original rank policy reach the proposal target?** No. On the 40 held-out short documents at B=128,
   the full rank policy saves 657 repeat misses over LRU (0.405 %, CI [265, 1058] misses). This is far below the 10 % target.
   H1 holds: rank predicts reuse, +8.41 pp [8.06, 8.74]. H2 holds only in the narrow sense: adding rank to fixed-weight R+F
   saves 138 [65, 215].
2. **How much do current score and EMA each contribute?** Archived L4 held-out capture: current score 15.45 % [13.76, 16.88]
   vs LRU, score EMA (α = 0.5) 18.13 % [16.76, 19.32]; EMA vs current 4,347 = 3.17 % [2.77, 3.63] (2.68 pp of LRU), 40/40.
   Our independent RTX 6000 Ada re-collection of the same 40 documents: current 15.47 % [13.37, 17.19], EMA 17.97 %
   [16.30, 19.33], EMA vs current 3,984 = 2.95 % [2.41, 3.58], 40/40. In both captures both point estimates and both lower
   bounds exceed 10 %, and EMA beats current score on every document at B=128.
3. **Does EMA keep a resolvable net gain over current score in our own L4 session?** Timing not tested (section 6 needs an
   L4 and is out of scope). In miss counts the EMA gain over current score is resolvable on the new hardware: CI [2.41 %,
   3.58 %], 40/0/0.

## Part 1: archived traces (no GPU)

### Inputs and hashes
LFS archives fetched on wulab2 (mini has no git-lfs); all 5 match `reproduction/archives/SHA256SUMS`.
The three short-trace zips were restored from `KV_Cache_Agent_Handoff.zip` exactly as `prepare_inputs.py` does,
without writing into his checkout. All hashes: `results_short/archive/inputs_sha256.txt`.
Notebook cross-check: the `capture.py`, `sim.py`, `validation.py`, `compare.py` cells of both Short_*_Quest
notebooks are identical to the copies in the archived packages, and the manifest bytes embedded in each
notebook hash to the `manifest_sha256` in that package's `status.json` and equal `original_manifest.json`.

### S1 (his section 2) — 已取消（用户 2026-11-29 决定不比较排名策略），此结果仅供参考
Run his `validation/rank_decisions.py` and `validation/short_policy_eval.py` unchanged on the restored zips
(`nice -n 10`, 6 workers, ~2 min). Dev 20 and held-out 40 documents, internal ids disjoint (checked by his script
and again by ours). The dev grid reselects R+F (0, 2), R+rank (2, 0), full (4, 2).

### S2 (his section 3, ranking)
`analysis_short/check_archive.py` rebuilds, for every document × layer × step, the ordered top-64 over the valid
history pages `(prompt_tokens + t) // 16` with a stable descending sort of the archived FP32 scores (ties → smaller
id), and checks that scores past the valid range are NaN. Two columns per document in `topk_rows.csv`: equal to
the stored ranking, equal to the historical input trace.

### S3 (his section 3, independent reference)
`analysis_short/refsim.py` is written from the text of section 3 only (no import of his `sim`/`simulate`/`evict`,
nor of our `kvpolicy*`). Tests (`tests/test_short_refsim.py`, 14 cases): the hand example K=2, B=2,
[0,1],[1,2],[0,2] → misses 2, 1, 1 (3 first, 1 repeat) with the expected victims; LRU tie order (miss first, then
larger id); score ties fall back to LRU order; zero first-to-K spread stays finite; unselected residents keep
updating; reload re-initialises; B > K; decisions up to step t do not change when steps > t change; Bélády is a
lower bound. EMA arithmetic is float32 (the archived score precision): `e ← α·x + (1−α)·e`, α = 0.5. It matched
all 6,720 per-layer rows on the first run.

### S4 (his section 4)
`analysis_short/paired.py`: per document, sum repeat misses over 28 layers; strata = task × length band in
manifest order (4 × 10 held-out, 4 × 5 dev); `numpy.random.default_rng(20261119)`, per stratum
`rng.choice(idx, (10000, n))`, both policies share every resample; ratio of sums; linear 2.5 / 97.5 percentiles.
Layers and steps are never treated as independent samples.

## Part 2: re-collection on RTX 6000 Ada

Evidence strength: **fixed configuration (α = 0.5 from long-document tuning), re-collected on documents already used.**
This is not a preregistered test. The two captures are reported side by side and are never pooled.

### Run
- Card: wulab2 card 1, `GPU-7ee1d08f-1ddf-05b7-9480-8047c2574e74` (NVIDIA RTX 6000 Ada Generation, driver 550.90.12).
  The card was taken under task sheet §10 (second card, lock `GPU2_LOCK`, 2026-11-30 13:55:08Z–14:02:19Z). It is not
  card 2 and not the card rkv-v4's queue was using (card 3). Before every stage it had no process; card snapshots before
  and after each stage are in `results_short/recollect/gpu_log.txt`. Samples every 20 s during the full run never showed
  more than one process on card 1 (ours), so no document had to be re-collected.
- Times: pilot 13:55:08–13:55:28Z (2 documents); full 13:56:11–14:00:45Z (20 dev + 40 held-out, about 4 s per document);
  peak allocated memory 3.04 GiB.
- Software: torch 2.6.0+cu124 (CUDA 12.4), Python 3.11.18, numpy 2.4.6, with the notebook pins transformers 4.53.3,
  huggingface-hub 0.36.2, tokenizers 0.21.4 and safetensors 0.8.0. BF16 compute, TF32 off, FP32 scores. Model `c1899de…`,
  dataset `5e628be…`. His L4 run used torch 2.14.1+cu130 and Python 3.13.
- Every document passes the notebook's own check that the stable FP32 sort reproduces the observed ordered top-64.
  Prompt token counts and source hashes equal the manifest. Each document has 127 sparse steps (EOS never fired).
  Per-document prompt and generation sha256 are in `{dev,heldout}/capture_checks.csv`; npz sha256 are in
  `scores_sha256.txt` (raw npz, 407 MB, kept on wulab2 under `/data/weibing/projects/rkv-short/recollect/`).

### Consistency with the archived L4 capture
| | dev (20) | held-out (40) |
|---|---:|---:|
| ordered top-64 rows identical to L4 | 2 / 71,120 | 5 / 142,240 |
| first ordered-row difference | step 0, layer 0 in every document | step 0, layer 0 in every document |
| mean set overlap of selected pages | 86.8 % | 84.8 % |
| documents with identical generated tokens | 5 / 20 | 9 / 40 |
| first token divergence in the others | token 2–116 | token 2–117 |

Pilot (held-out #1 and #21) at step 0: scores correlate at ≥ 0.999 with L4. Layer-0 relative differences are about 3e−4
(BF16 rounding) and top-64 sets agree on 63–64 of 64 pages. Only the order inside the set swaps at near-ties. Once
generation diverges, later steps see different contexts. This is the same picture as the archived A100 dev trace versus
the L4 dev capture (2 / 71,120 rows identical, 84.1 % overlap). Evidence: `analysis/*/compare_vs_l4.{csv,json}`,
`pilot/compare_vs_l4.*`.

### Policies: RTX 6000 Ada vs archived L4 (independent simulator, B = 128 primary)
Repeat misses summed over documents and 28 layers. Reductions are relative to the same capture's LRU, with paired
stratified whole-document bootstrap (10,000, seed 20261119). W/T/L is per document.

| Held-out 40, B=128 | L4 (archived) | RTX 6000 Ada (new) |
|---|---:|---:|
| LRU | 162,369 | 159,869 |
| current score | 137,275: **15.45 % [13.76, 16.88]**, 34/0/6 | 135,130: **15.47 % [13.37, 17.19]**, 35/0/5 |
| score EMA | 132,928: **18.13 % [16.76, 19.32]**, 34/0/6 | 131,146: **17.97 % [16.30, 19.33]**, 36/0/4 |
| Bélády (offline optimum) | 58,764: 63.81 % [62.44, 65.22] | 57,779: 63.86 % [62.57, 65.18] |
| EMA vs current score | 4,347 = 3.17 % [2.77, 3.63], **40/0/0** | 3,984 = 2.95 % [2.41, 3.58], **40/0/0** |

| Dev 20, B=128 | L4 (archived) | RTX 6000 Ada (new) |
|---|---:|---:|
| LRU | 80,897 | 83,862 |
| current score | 15.74 % [11.61, 18.29], 19/0/1 | 16.08 % [11.86, 18.72], 19/0/1 |
| score EMA | 18.55 % [15.53, 20.45], 19/0/1 | 18.61 % [15.52, 20.55], 19/0/1 |
| Bélády | 65.39 % [63.60, 67.40] | 64.99 % [63.47, 66.74] |
| EMA vs current score | 2,271 = 3.33 % [2.41, 4.55], 20/0/0 | 2,117 = 3.01 % [2.08, 4.22], 20/0/0 |

Secondary budget B = 256 (few repeat misses, many tied documents):

| Held-out 40, B=256 | L4 (archived) | RTX 6000 Ada (new) |
|---|---:|---:|
| LRU repeat misses | 6,204 | 5,685 |
| current score | 36.81 % [31.74, 42.59], 20/14/6 | 32.00 % [26.58, 37.31], 19/18/3 |
| score EMA | 39.26 % [34.44, 44.85], 22/15/3 | 35.02 % [29.45, 40.47], 20/18/2 |
| Bélády | 98.24 % [97.16, 99.56] | 97.91 % [96.49, 99.43] |
| EMA vs current score | 152 = 3.88 % [2.37, 5.59], 20/17/3 | 172 = 4.45 % [2.90, 6.09], 16/21/3 |

(Archived-L4 B=256 and Bélády numbers come from our simulator, `results_short/archive/l4-ext-*`. His package reports
only B=128. Our L4 Bélády at B=128, 58,764, equals the value in his section 2.)

### The two questions (task sheet §3.5)
1. **Current score and score EMA: are the point estimate and the CI lower bound both above 10 %?** Yes, on the new capture
   too: 15.47 % (lower bound 13.37 %) and 17.97 % (lower bound 16.30 %) on held-out at B=128. The same holds on dev.
2. **Is EMA better than current score on every document?** Yes at B=128: 40/0/0 held-out and 20/0/0 dev on the new
   capture, as on L4. At B=256 it is not every document (held-out 16/21/3, dev 8/8/4), while the pooled increment
   stays positive.

Files: `results_short/recollect/analysis/{dev,heldout}/` (`by_layer.csv`, document × budget × layer × policy;
`by_document.csv`; `paired_B128.csv`, `paired_B256.csv` with JSON; `topk_rows.csv`; `check.json`).

## Sections not run
- **Section 5 (long context).** Needs the L4 long traces from Google Drive. Not run. The conclusion it checks
  is covered by our own re-collection of the same 21 long held-out documents on RTX 6000 Ada (EMA gap-closing
  G = 0.279, all three preregistered criteria pass; `docs/rerun/s5_replication.md`).
- **Section 6 (single-layer L4 cache-path timing).** Needs an L4. Not run. We have end-to-end throughput
  measurements (`results_v3/e/`), and no external speed claim of ours relies on single-layer timing.

## Notes on the report text
- Every short-trace number in `docs/final_report_v1/results.tex` that sections 2–4 cover reproduces exactly: 8.41 pp,
  1.16 %, 1,053 / 35,975, 162,369 → 161,850, 138 [65, 215], 657 / 0.405 %, 142,240 rows, 0.61 %, 137,275 / 15.45 %,
  132,928 / 18.13 % [16.76, 19.32], 4,347 / 3.17 % [2.77, 3.63], 40/40, and the dev 18.55 %.
- Suggested clarification: the H1/H2 development analysis uses the original A100 dev trace, while the score experiment
  "development" figure (18.55 %) uses the separate L4 dev capture. These two dev traces differ from the first decode
  step (only 2 of 71,120 ordered rows are identical; 84.1 % mean set overlap). The text should say which dev trace each
  number comes from. The held-out L4 capture is identical to the original held-out trace (142,240 / 142,240 rows).
- The current-score result is quoted in the text without its CI. Its CI is [13.76 %, 16.88 %], and the lower bound is
  above 10 %, so "Current scores alone thus cleared 10 %" holds for the CI as well.
- Section 6 timing sentences (0.202 μs, 3.781 μs, 0.308 μs, 7.59 %, 27/40, 2.247 / 0.510 μs) were not checked.

## How to re-run
On wulab2 (`R=/data/weibing/projects/rkv-short`; CPU with `nice -n 10`, `CUDA_VISIBLE_DEVICES=` and 1 thread per process):

```bash
# inputs: his branch read-only at $R/xy-ro (6118eee); git lfs pull --include="reproduction/archives/*.zip"
(cd $R/xy-ro/reproduction/archives && sha256sum -c SHA256SUMS)
# unzip each archive into $R/arch/<name>/ ; copy the three short-trace zips from KV_Cache_Agent_Handoff to $R/inputs/short/
# S1 (his scripts, unchanged)
python validation/rank_decisions.py $DEV --out $R/out/rank-dev                      # cwd = $R/xy-ro
python validation/short_policy_eval.py $DEV $HELD --out $R/out/short --workers 6
# S2 + S3 (ours; cwd = short-check checkout)
python analysis_short/check_archive.py $R/arch/KV_L4_Short_Dev_Quest_results --split development \
    --trace-zip $DEV --reference-by-layer $R/arch/KV_L4_Short_Dev_Quest_results/by_layer.csv --out OUT/s23-dev
python analysis_short/check_archive.py $R/arch/KV_L4_Short_Heldout_Quest_results --split heldout \
    --trace-zip $HELD --reference-by-layer $R/arch/KV_L4_Short_Heldout_Quest_results/by_layer.csv --out OUT/s23-held
# S4
python analysis_short/paired.py OUT/s23-held/by_document.csv \
    --ref-summary $R/arch/KV_L4_Short_Heldout_Quest_results/summary.csv \
    --ref-increment $R/arch/KV_L4_Short_Heldout_Quest_results/ema_increment.csv --out OUT/s4-held/paired.csv
# tests
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -m pytest -q tests validation      # 610 passed, 9 skipped (CUDA only)
# part 2 (when a card meets the rule), inside tmux wb-rkv-short-collect:
GPU=<idx> bash analysis_short/run_part2.sh pilot; GPU=<idx> bash analysis_short/run_part2.sh full; bash analysis_short/run_part2.sh analyse
```
`DEV=$R/inputs/short/h2-development-20261120T045605Z.zip`, `HELD=$R/inputs/short/heldout-20261120T043814Z.zip`.
