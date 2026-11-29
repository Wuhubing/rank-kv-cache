# PR #10 short-document check — test report

Subject: `wxy20050403/rank-kv-cache`, branch `xiaoyang/solo-project`, head `6118eee` (checked out read-only;
`git rev-parse HEAD` = `6118eee…`). Procedure: that branch's `FULL_REPRODUCTION.md`, with the deviations set by
our task sheet (`~/work/rkv-pr10/TASK.md`): no Colab, no Google Drive; the re-collection runs on an RTX 6000 Ada
in wulab2 instead of an L4; sections 5 and 6 are not run (reasons below).
Branch: `short-check` (from `mechanism-v3` 090c793). Code: `analysis_short/`. Results: `results_short/`.

| Check | Status | Observed (with 95 % CI) | Difference / first failure | Evidence |
|---|---|---|---|---|
| Original proposal: H1, eviction opportunity, H2, 10 % target (S1) | 已取消（用户 2026-11-29 决定不比较排名策略），此结果仅供参考 | H1 adjusted gap 8.41 pp [8.06, 8.74]; top-16 share of eligible candidates 1.16 % (26,326 / 2,262,610); victim set changed 1,053 / 35,975 (2.93 %); H2 LRU / R+F / full 162,369 / 161,850 / 161,712; full − LRU 657 [265, 1058] = 0.405 %; R+F → full 138 [65, 215]; B=256 12 [−1, 27]; B=64 all 1,498,591; Bélády B=128 58,764. 10 % target not reached by the rank policy | none: all 9 output tables byte-identical to his `docs/results/solo_rank_dev/` and `solo_short_heldout/` (so no missing, duplicate or extra rows) | `results_short/s1/`, `results_short/archive/s1.log` |
| Archived short dev / held-out: ordered top-64, per-layer four policies (S2, S3) | 通过 | Rebuilt from FP32 scores: dev 71,120 / 71,120 rows, held-out 142,240 / 142,240 rows equal to the stored ranking, every position. Held-out also 142,240 / 142,240 equal to the historical input trace. Independent simulator, repeat misses LRU / rank EMA / current / score EMA: dev 80,897 / 80,195 / 68,165 / 65,894; held-out 162,369 / 161,379 / 137,275 / 132,928. `by_layer.csv` dev 2,240 / 2,240 and held-out 4,480 / 4,480 rows equal on accesses, misses, compulsory | Dev vs its *historical* (A100) trace: only 2 / 71,120 rows identical; first difference at step 0, layer 0 in every document (positions 1–41); mean set overlap 84.1 %. His guide states the dev sources may differ; the four policies all consume the L4 capture | `results_short/archive/s23-{dev,held}/` (`check.json`, `topk_rows.csv`, `compare.csv`) |
| New collection: 20 / 40 documents and independent CPU replay (part 2, RTX 6000 Ada instead of L4) | 待验证（任务已重启：改为等 GPU_TURN 交接，截止 2026-12-10T00:00Z；下列跳过说明已作废） | — | Skipped after the 6-hour GPU wait set by our task sheet (2026-11-29 07:44Z–13:46Z). The start rule requires a card other than card 2 with no processes **and** a 1-minute machine load < 4. Load stayed at 35–55 for the whole window, so the rule never held. Cards 0 and 3 were sometimes idle; card 2 is excluded. Collection port, CPU pre-checks and driver are ready (see Part 2) | `~/work/rkv-pr10/STATUS.md` (poll log), `analysis_short/collect_short.py`, `analysis_short/run_part2.sh` |
| Short held-out: 10 % lower bound, EMA increment, per-document consistency (S4) | 通过 | Current vs LRU 15.45 % [13.76, 16.88]; score EMA vs LRU 18.13 % [16.76, 19.32]; both point estimates and lower bounds > 10 %. EMA vs current saves 4,347 (denominator 137,275) = 3.17 % [2.77, 3.63], 40/0/0; = 2.68 pp of LRU. Dev: EMA saves 2,271 more than current (3.33 % [2.41, 4.55], 20/0/0) | none: equal to his `summary.csv` and `ema_increment.csv` to < 1e−12 (same seed, strata order, percentile rule) | `results_short/archive/s4-{dev,held}/paired.{csv,json}` |
| Long dev / held-out: frozen config, per-layer match, three criteria (section 5) | 未做 | — | Needs the L4 long traces on Google Drive; Drive is excluded by our task sheet. Covered by our own re-collection of the same 21 held-out documents on RTX 6000 Ada: EMA G 0.279 [0.275, 0.282], 21/21, ΔG 0.119 [0.112, 0.127]; all three preregistered criteria pass | `docs/rerun/s5_replication.md`, `results_v2/heldout/criteria.txt` |
| Two hardware archives: smoke, counts, wall, components (section 6) | 未做 | — | Needs an L4 (single-layer cache-path timing). Our external speed claim rests on end-to-end throughput (`results_v3/e/`), not on single-layer timing | — |
| New L4 session: rank and score benchmarks (section 6) | 未做 | — | as above | — |
| Paper main figure, denominators, timing scope, sentences to revise | 有差异 (minor) | Every short-trace number in `docs/final_report_v1/results.tex` that sections 2–4 cover is reproduced | see "Notes on the report text" | — |

## Answers to the three questions

1. **Did the original rank policy reach the proposal target?** No. On the 40 held-out short documents at B=128,
   the full rank policy saves 657 repeat misses over LRU (0.405 %, CI [265, 1058] misses). This is far below the 10 % target.
   H1 holds: rank predicts reuse, +8.41 pp [8.06, 8.74]. H2 holds only in the narrow sense: adding rank to fixed-weight R+F
   saves 138 [65, 215].
2. **How much do current score and EMA each contribute?** On the archived L4 held-out capture, current score alone gives
   15.45 % [13.76, 16.88] versus LRU. Score EMA (α = 0.5) gives 18.13 % [16.76, 19.32]. The EMA increment over current score
   is 4,347 misses: 3.17 % [2.77, 3.63] of the current-score count, or 2.68 pp of the LRU count. EMA wins on 40/40 documents.
   Both point estimates and both lower bounds exceed 10 %. We reproduced all of this with our own simulator and bootstrap.
3. **Does EMA keep a resolvable net gain over current score in our own L4 session?** Not tested. Section 6 (L4 timing)
   is out of scope for this check, and our RTX 6000 Ada re-collection was skipped because no GPU met the start rule within
   6 hours. The miss-count result above therefore rests on a single capture (the archived L4 one). The independent
   cross-hardware re-collection is still open.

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

> 2026-11-29 update: the earlier 6-hour skip below is withdrawn. Part 2 now waits for the GPU handoff (`GPU_TURN`) from rkv-v4, with a deadline of 2026-12-10T00:00Z. rank EMA is dropped from S3/S4/part 2; the S3/S4 rank-EMA numbers above are kept for reference only.

**Status: not run (skipped after the 6-hour GPU wait). No GPU process was started.**

Wait log: `~/work/rkv-pr10/STATUS.md`. rkv-v4 reported DONE at 07:44Z, and from then on we checked about every 2 minutes
until 13:46Z. Start rule (task sheet §4): one card, not card 2, no processes on it, 1-minute machine load < 4.
Observed load: 35–55 throughout. `free-gpus` intermittently listed cards 0 and 3, and card 2 (excluded) was always free.

What is ready, so the run can be started as soon as the rule can be met (or relaxed by the user):
- `analysis_short/collect_short.py`: a port of both Short_*_Quest notebooks. QuestPages selector, capture loop, prompts,
  BF16 compute with TF32 off, FP32 score recording, 128 tokens (127 sparse steps) and the EOS stop rule are copied from the
  notebook `capture.py` cell, which we verified is identical to the archived copy. The document list is read from the
  archived `original_manifest.json` and must hash-match the manifest bytes embedded in the notebook. It writes the same
  npz layout plus `manifest.json` (GPU UUID, nvidia-smi line, torch/CUDA/cuDNN/numpy/package versions, model and dataset
  revisions, dataset zip sha256, per-document prompt and generated-token sha256, output file sha256).
- CPU pre-check (no GPU): for all 60 documents the source sha256 and the prompt token counts reproduce the manifest exactly
  with the pinned tokenizer (transformers 4.53.3, hub 0.36.2, tokenizers 0.21.4, safetensors 0.8.0; env
  `/data/weibing/projects/rank-kv-cache/.venv`, torch 2.6.0+cu124). Model revision `c1899de…` and dataset revision
  `5e628be…` are already in the wulab2 HF cache.
- `analysis_short/run_part2.sh`: `pilot` (held-out #1 and #21 compared with the archived L4 via
  `compare_collections.py`: first token divergence, first differing row/position, row share, set overlap, max score diff),
  `full` (20 + 40 documents), and `analyse` (independent replay at B=128 and 256 including Bélády, paired bootstrap,
  side-by-side comparison with L4; the two captures are never pooled).
- Evidence label to use when it runs: "fixed configuration (α from long-document tuning), re-collected on documents
  already used". This is not a preregistered test.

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
