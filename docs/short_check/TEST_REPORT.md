# PR #10 short-document check — test report

Subject: `wxy20050403/rank-kv-cache`, branch `xiaoyang/solo-project`, head `6118eee` (checked out read-only;
`git rev-parse HEAD` = `6118eee…`). Procedure: that branch's `FULL_REPRODUCTION.md`, with the deviations set by
our task sheet (`~/work/rkv-pr10/TASK.md`): no Colab, no Google Drive; the re-collection runs on an RTX 6000 Ada
in wulab2 instead of an L4; sections 5 and 6 are not run (reasons below).
Branch: `short-check` (from `mechanism-v3` 090c793). Code: `analysis_short/`. Results: `results_short/`.

<!-- TABLE -->
| Check | Status | Observed (with 95 % CI) | Difference / first failure | Evidence |
|---|---|---|---|---|
| Original proposal: H1, eviction opportunity, H2, 10 % target (S1) | 通过 | H1 adjusted gap 8.41 pp [8.06, 8.74]; top-16 share of eligible candidates 1.16 % (26,326 / 2,262,610); victim set changed 1,053 / 35,975 (2.93 %); H2 LRU / R+F / full 162,369 / 161,850 / 161,712; full − LRU 657 [265, 1058] = 0.405 %; R+F → full 138 [65, 215]; B=256 12 [−1, 27]; B=64 all 1,498,591; Bélády B=128 58,764. 10 % target not reached by the rank policy | none: all 9 output tables byte-identical to his `docs/results/solo_rank_dev/` and `solo_short_heldout/` (so no missing, duplicate or extra rows) | `results_short/s1/`, `results_short/archive/s1.log` |
| Archived short dev / held-out: ordered top-64, per-layer four policies (S2, S3) | 通过 | Rebuilt from FP32 scores: dev 71,120 / 71,120 rows, held-out 142,240 / 142,240 rows equal to the stored ranking, every position. Held-out also 142,240 / 142,240 equal to the historical input trace. Independent simulator, repeat misses LRU / rank EMA / current / score EMA: dev 80,897 / 80,195 / 68,165 / 65,894; held-out 162,369 / 161,379 / 137,275 / 132,928. `by_layer.csv` dev 2,240 / 2,240 and held-out 4,480 / 4,480 rows equal on accesses, misses, compulsory | Dev vs its *historical* (A100) trace: only 2 / 71,120 rows identical; first difference at step 0, layer 0 in every document (positions 1–41); mean set overlap 84.1 %. His guide states the dev sources may differ; the four policies all consume the L4 capture | `results_short/archive/s23-{dev,held}/` (`check.json`, `topk_rows.csv`, `compare.csv`) |
| New collection: 20 / 40 documents and independent CPU replay (part 2, RTX 6000 Ada instead of L4) | 待验证 | — | — | `results_short/recollect/` |
| Short held-out: 10 % lower bound, EMA increment, per-document consistency (S4) | 通过 | Current vs LRU 15.45 % [13.76, 16.88]; score EMA vs LRU 18.13 % [16.76, 19.32]; both point estimates and lower bounds > 10 %. EMA vs current saves 4,347 (denominator 137,275) = 3.17 % [2.77, 3.63], 40/0/0; = 2.68 pp of LRU. Dev: EMA saves 2,271 more than current (3.33 % [2.41, 4.55], 20/0/0) | none: equal to his `summary.csv` and `ema_increment.csv` to < 1e−12 (same seed, strata order, percentile rule) | `results_short/archive/s4-{dev,held}/paired.{csv,json}` |
| Long dev / held-out: frozen config, per-layer match, three criteria (section 5) | 未做 | — | Needs the L4 long traces on Google Drive; Drive is excluded by our task sheet. Covered by our own re-collection of the same 21 held-out documents on RTX 6000 Ada: EMA G 0.279 [0.275, 0.282], 21/21, ΔG 0.119 [0.112, 0.127]; all three preregistered criteria pass | `docs/rerun/s5_replication.md`, `results_v2/heldout/criteria.txt` |
| Two hardware archives: smoke, counts, wall, components (section 6) | 未做 | — | Needs an L4 (single-layer cache-path timing). Our external speed claim rests on end-to-end throughput (`results_v3/e/`), not on single-layer timing | — |
| New L4 session: rank and score benchmarks (section 6) | 未做 | — | as above | — |
| Paper main figure, denominators, timing scope, sentences to revise | 有差异 (minor) | Every short-trace number in `docs/final_report_v1/results.tex` that sections 2–4 cover is reproduced | see "Notes on the report text" | — |

## Answers to the three questions

<!-- ANSWERS -->

## Part 1: archived traces (no GPU)

### Inputs and hashes
LFS archives fetched on wulab2 (mini has no git-lfs); all 5 match `reproduction/archives/SHA256SUMS`.
The three short-trace zips were restored from `KV_Cache_Agent_Handoff.zip` exactly as `prepare_inputs.py` does,
without writing into his checkout. All hashes: `results_short/archive/inputs_sha256.txt`.
Notebook cross-check: the `capture.py`, `sim.py`, `validation.py`, `compare.py` cells of both Short_*_Quest
notebooks are identical to the copies in the archived packages, and the manifest bytes embedded in each
notebook hash to the `manifest_sha256` in that package's `status.json` and equal `original_manifest.json`.

### S1 (his section 2)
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

<!-- PART2 -->

## Sections not run
- **Section 5 (long context).** Needs the L4 long traces from Google Drive. Not run. The conclusion it checks
  is covered by our own re-collection of the same 21 long held-out documents on RTX 6000 Ada (EMA gap-closing
  G = 0.279, all three preregistered criteria pass; `docs/rerun/s5_replication.md`).
- **Section 6 (single-layer L4 cache-path timing).** Needs an L4. Not run. We have end-to-end throughput
  measurements (`results_v3/e/`), and no external speed claim of ours relies on single-layer timing.

## Notes on the report text
<!-- NOTES -->

## How to re-run
<!-- COMMANDS -->
