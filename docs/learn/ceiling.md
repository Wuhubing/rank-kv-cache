# Learned-policy ceiling (rkv-learn)

**Conclusion.** With every input the traces contain, a model with no cost limit does **not** beat the normalised power law
at 96 slots per layer: the best large models fill 0.313–0.320 of the LRU→optimum gap on Qwen3-0.6B and 0.310–0.318 on
Qwen3-8B, against 0.320 / 0.319 for the power law (paired ΔG −0.009 to 0.000, every CI covering or below 0). At **128
slots** there is learnable structure by the pre-set criterion: an MLP trained to predict "selected again within 16 steps"
fills 0.367 (0.6B) and 0.370 (8B) against 0.333 / 0.319 — ΔG **+0.035 [+0.025, +0.044]** and **+0.051 [+0.041, +0.059]**,
fewer misses on 14/14 documents on both models; the GRU with the same target gives +0.031 / +0.040. The gain comes from
the **training target**, not model size: the same MLP regressing log next-use distance gets only +0.014 (0.6B, B = 128),
boosted trees on all 196 columns +0.008. The ablation shows no single source: at B = 128 removing the page's 64-step score history costs 0.020, the global per-step state 0.019, the neighbours 0.010 and the cross-layer inputs 0.004, and no single group added to the base features gets more than +0.001 over the power law. **The gain does not survive compression**: logistic models and ≤ 577-parameter MLPs on the 8 or 16 most important inputs reach only +0.002 to +0.005 at B = 128 (−0.030 to −0.035 against the large model). The large MLP itself costs 0.6–9.5× the Quest scoring plus sparse attention it would sit next to, so it is not worth a GPU implementation.
This is a tuning-stage analysis on the 14 tuning documents per model; the three held-out sets (v1, 8B, v3) are spent,
so turning any learned policy into a final claim needs a newly drawn, pre-registered document set — the user's decision.

## Question

Score EMA fills ~28 % of the gap between LRU and the offline optimum on the tuning documents, the normalised power-law
kernel ~32 %; linear imitation (0.300), the 13-feature linear model (0.313) and boosted trees (0.315–0.321) did not beat
the power law. Knowing the next 16 selections would fill 96 % of what remains. **How much of the remaining gap can a
model with no cost limit learn from the information already in the traces?** This is a tuning-stage analysis, not a
registered test.

## Data

- Only the 14 tuning documents per model: Qwen3-0.6B `data/dev` (28 layers), Qwen3-8B `data/8b_dev` (36 layers);
  0.6B 10 gov_report + 4 qmsum, 8B 13 gov_report + 1 qmsum; K = 64. No held-out set (v1, 8B, v3) was read; no new traces were collected.
- At every eviction (a step whose misses exceed the free slots), each candidate — a resident page not selected at
  this step — gets one feature row (`analysis_learn/features.py`), labels from the future of the same trace:
  log1p(min(next-use distance, 1024)) (never again: T − t + 512, as `analysis_v3/learn.py`), "selected within 16
  steps", and whether the offline optimum (kvpolicy Belady, from the same state) evicts it.
- Feature groups (196 columns; each group can be switched off):

  | group | columns |
  |---|---|
  | g0 base (7) | current z, score EMA (α 0.5, reset on admission), normalised power-law value (γ 1), log steps since last selected, log residency, log selections while resident, LRU order among the candidates |
  | g1 history (128) | z and selected flag of the page at steps t−63..t (H = 64; H = 16 = last 16 of each) |
  | g2 cross-layer (12) | z, selected, available at (t, l−1), (t, l−2), (t−1, l+1), (t−1, l+2) — only quantities computed before this eviction |
  | g3 neighbours (40) | pages p±1..4: selected at t, z at t, mean z and selection rate over t−7..t, in range |
  | g4 global (9) | log t, layer, raw top-1 / K-th / median score, log #pages, this layer's miss rate over 16 steps, share of the current selection that misses, answer phase (after `</think>`, from the token ids in the trace metadata) |
  | g5 query trend | **not done**: the traces hold no query vectors and no new traces are collected |

- Tests (`tests/test_learn_ceiling.py`): changing every selection after step t0 (and step t0 of later layers) leaves
  every feature row up to t0 unchanged; the labels' victim set replays to exactly kvpolicy Belady's misses, the
  distance labels match a brute-force scan; the behaviour policy reproduces kvpolicy `ema` (α 0.5), and the policy's
  power-law and LRU state reproduce kvpolicy `powerlaw` (normalised, γ 1) and `lru` miss for miss. On the real trace
  `gov_report/2ffa8e…` the round-0 replay gives 55 604 misses at B = 96, the same as `ema_z:0.5` in `results_v3/b1`.
- Sampling: each eviction moment of a training replay is kept with probability 0.1 (all of its candidates);
  ≈ 60 k rows per 0.6B document at B = 96. **Evaluation never samples**: every layer and eviction of the held-out
  documents is replayed with the model deciding, through the unchanged `kvpolicy.simulate`.
- Distribution shift (DAgger): round 0 trains on score-EMA replays; rounds 1 and 2 replay the training documents with
  the previous round's model and add those moments. The round-2 model is the result (fixed in advance); rounds 0
  and 1 are reported for information.

## Models (`analysis_learn/models.py`)

Each gives every candidate a keep score; the policy evicts the lowest (ties: LRU, as all score policies).

| model | input | target | grid (fixed, chosen per fold) | training cap |
|---|---|---|---|---|
| M1 boosted trees (sklearn HistGradientBoosting, 300 rounds, lr 0.1, min leaf 100) | all groups flat | log next-use distance (MSE) | leaves ∈ {31, 127} | 1.5 M rows |
| M2 MLP (ReLU, Adam + one-cycle, 3 epochs) | all groups flat, clipped 0.1/99.9 %, standardised | regression as M1; or BCE on "selected within 16 steps" | (width, depth) ∈ {(256, 2), (512, 3)} | 1.5 M rows |
| M3 GRU over (z, selected) of g1 + MLP(256) on the other groups (2 epochs) | as M2 | regression; or classification | GRU width ∈ {32, 64} | 0.4 M rows |
| M4 candidate-set Transformer (2 layers, 4 heads, no positions, 8 epochs) | one token per candidate, features as M2 | listwise softmax over the moment's candidates, the offline optimum's victims as targets (PARROT-style) | width ∈ {64, 128} | 30 k moments |

## Evaluation

- **7 folds** (not 14 leave-one-out, for CPU time; see resources): documents sorted by file name, fold k holds out
  documents k and k+7. The held-out documents enter nothing but the final replay.
- Hyperparameters: inside the 12 training documents, the documents of fold k+1 are an inner validation split; each
  grid point is fitted on the other 10 (one third of the cap) and scored by agreement with the offline optimum's
  victims on the inner split; the chosen point is refitted on all 12. Never tuned on held-out documents.
- Metrics as the main table: repeat-miss reduction vs LRU, (LRU − policy) / (LRU − compulsory); gap filled
  G = (LRU − policy) / (LRU − offline optimum), both summed over documents; 95 % CI from 2000 document resamples
  (seed 0); paired ΔG against the normalised power law on the same resamples and the number of documents with fewer
  misses. Reference rows (LRU, EMA, power law, optimum) are the `results_v3/b1` replays of the same documents; the
  13-feature linear and v3 trees rows are `results_v3/learn` (leave-one-document-out, DAgger).

## Main table (L3)

Each cell of the first table is the repeat-miss reduction relative to LRU, (LRU − policy) / (LRU − compulsory), summed
over the 14 documents (the main-table measure). 8B was run for the two best 0.6B models only (M2 and M3 with the
classification target; best = largest mean ΔG over the two budgets at 0.6B). Round 2 of DAgger for every learned row
of this task. Appendix CSV: `results_learn/summary/all.csv` (every row, round, budget: G, CI, repeat-miss reduction and
CI, ΔG and CI, documents better).

### 96 slots per layer

| method (B = 96) | Qwen3-0.6B | Qwen3-8B |
|---|---|---|
| LRU | 0.0 % | 0.0 % |
| score EMA (α 0.5) | 11.6 % | 10.9 % |
| normalised power law (γ 1) | 13.3 % | 12.8 % |
| 13-feature linear (v3, DAgger) | 13.0 % | 12.4 % |
| boosted trees (v3, 15 features) | 13.1 % | 12.9 % |
| M1 boosted trees (all groups) | 13.0 % | — |
| M2 MLP (regression) | 13.3 % | — |
| M2 MLP (16-step classification) | 13.1 % | 12.8 % |
| M3 GRU (regression) | 13.1 % | — |
| M3 GRU (classification) | 13.0 % | 12.5 % |
| M4 candidate-set Transformer (rank) | 10.5 % | — |
| M4 candidate-set Transformer (rank, tie-aware) | 11.3 % | — |
| offline optimum | 41.5 % | 40.2 % |

Gap filled G [95 % CI] and paired ΔG against the normalised power law [95 % CI] (documents with fewer misses than the power law), B = 96:

| method | 0.6B G | 0.6B ΔG vs power law | 8B G | 8B ΔG vs power law |
|---|---|---|---|---|
| LRU | 0.000 [0.000, 0.000] | -0.320 [-0.326, -0.315] (0/14) | 0.000 [0.000, 0.000] | -0.319 [-0.324, -0.314] (0/14) |
| score EMA (α 0.5) | 0.279 [0.274, 0.283] | -0.042 [-0.048, -0.036] (0/14) | 0.271 [0.267, 0.275] | -0.048 [-0.052, -0.043] (0/14) |
| normalised power law (γ 1) | 0.320 [0.315, 0.326] | +0.000 [+0.000, +0.000] (0/14) | 0.319 [0.314, 0.324] | +0.000 [+0.000, +0.000] (0/14) |
| 13-feature linear (v3, DAgger) | 0.313 [0.308, 0.318] | -0.007 [-0.010, -0.004] (2/14) | 0.308 [0.303, 0.312] | -0.011 [-0.014, -0.008] (1/14) |
| boosted trees (v3, 15 features) | 0.315 [0.310, 0.322] | -0.005 [-0.007, -0.003] (2/14) | 0.321 [0.314, 0.327] | +0.002 [-0.001, +0.005] (8/14) |
| M1 boosted trees (all groups) | 0.313 [0.302, 0.325] | -0.007 [-0.016, +0.002] (6/14) | — | — |
| M2 MLP (regression) | 0.320 [0.311, 0.330] | -0.000 [-0.008, +0.008] (7/14) | — | — |
| M2 MLP (16-step classification) | 0.314 [0.304, 0.326] | -0.006 [-0.015, +0.004] (7/14) | 0.318 [0.305, 0.330] | -0.001 [-0.010, +0.007] (6/14) |
| M3 GRU (regression) | 0.316 [0.308, 0.325] | -0.004 [-0.010, +0.002] (5/14) | — | — |
| M3 GRU (classification) | 0.313 [0.304, 0.323] | -0.007 [-0.014, +0.001] (5/14) | 0.310 [0.298, 0.321] | -0.009 [-0.016, -0.001] (5/14) |
| M4 candidate-set Transformer (rank) | 0.254 [0.247, 0.261] | -0.067 [-0.074, -0.060] (0/14) | — | — |
| M4 candidate-set Transformer (rank, tie-aware) | 0.272 [0.264, 0.280] | -0.048 [-0.055, -0.042] (0/14) | — | — |
| offline optimum | 1.000 [1.000, 1.000] | +0.680 [+0.674, +0.685] (14/14) | 1.000 [1.000, 1.000] | +0.681 [+0.676, +0.686] (14/14) |

### 128 slots per layer

| method (B = 128) | Qwen3-0.6B | Qwen3-8B |
|---|---|---|
| LRU | 0.0 % | 0.0 % |
| score EMA (α 0.5) | 13.2 % | 11.8 % |
| normalised power law (γ 1) | 16.8 % | 15.9 % |
| 13-feature linear (v3, DAgger) | 16.4 % | 15.6 % |
| boosted trees (v3, 15 features) | 17.0 % | 16.6 % |
| M1 boosted trees (all groups) | 17.2 % | — |
| M2 MLP (regression) | 17.5 % | — |
| M2 MLP (16-step classification) | 18.5 % | 18.4 % |
| M3 GRU (regression) | 17.2 % | — |
| M3 GRU (classification) | 18.3 % | 17.9 % |
| M4 candidate-set Transformer (rank) | 7.9 % | — |
| M4 candidate-set Transformer (rank, tie-aware) | 12.1 % | — |
| offline optimum | 50.4 % | 49.7 % |

Gap filled G [95 % CI] and paired ΔG against the normalised power law [95 % CI] (documents with fewer misses than the power law), B = 128:

| method | 0.6B G | 0.6B ΔG vs power law | 8B G | 8B ΔG vs power law |
|---|---|---|---|---|
| LRU | 0.000 [0.000, 0.000] | -0.333 [-0.340, -0.325] (0/14) | 0.000 [0.000, 0.000] | -0.319 [-0.326, -0.312] (0/14) |
| score EMA (α 0.5) | 0.261 [0.250, 0.271] | -0.071 [-0.077, -0.065] (0/14) | 0.238 [0.232, 0.244] | -0.081 [-0.088, -0.074] (0/14) |
| normalised power law (γ 1) | 0.333 [0.325, 0.340] | +0.000 [+0.000, +0.000] (0/14) | 0.319 [0.312, 0.326] | +0.000 [+0.000, +0.000] (0/14) |
| 13-feature linear (v3, DAgger) | 0.326 [0.320, 0.332] | -0.007 [-0.011, -0.002] (4/14) | 0.314 [0.309, 0.319] | -0.005 [-0.010, +0.000] (5/14) |
| boosted trees (v3, 15 features) | 0.337 [0.330, 0.344] | +0.005 [-0.002, +0.012] (8/14) | 0.335 [0.318, 0.347] | +0.015 [+0.005, +0.024] (12/14) |
| M1 boosted trees (all groups) | 0.341 [0.328, 0.354] | +0.008 [-0.005, +0.022] (9/14) | — | — |
| M2 MLP (regression) | 0.347 [0.334, 0.360] | +0.014 [+0.002, +0.025] (11/14) | — | — |
| M2 MLP (16-step classification) | 0.367 [0.357, 0.379] | +0.035 [+0.025, +0.044] (14/14) | 0.370 [0.355, 0.381] | +0.051 [+0.041, +0.059] (14/14) |
| M3 GRU (regression) | 0.342 [0.330, 0.354] | +0.009 [-0.001, +0.020] (10/14) | — | — |
| M3 GRU (classification) | 0.363 [0.354, 0.373] | +0.031 [+0.023, +0.040] (14/14) | 0.359 [0.345, 0.372] | +0.040 [+0.030, +0.049] (14/14) |
| M4 candidate-set Transformer (rank) | 0.157 [0.136, 0.179] | -0.176 [-0.195, -0.155] (0/14) | — | — |
| M4 candidate-set Transformer (rank, tie-aware) | 0.240 [0.223, 0.257] | -0.093 [-0.108, -0.077] (0/14) | — | — |
| offline optimum | 1.000 [1.000, 1.000] | +0.667 [+0.660, +0.675] (14/14) | 1.000 [1.000, 1.000] | +0.681 [+0.674, +0.688] (14/14) |

### DAgger rounds (G)

| model | corpus | B | round 0 (behaviour cloning on EMA) | round 1 | round 2 (result) |
|---|---|---|---|---|---|
| M1 boosted trees (all groups) | Qwen3-0.6B | 96 | 0.307 | 0.313 | 0.313 |
| M2 MLP (regression) | Qwen3-0.6B | 96 | 0.316 | 0.321 | 0.320 |
| M2 MLP (16-step classification) | Qwen3-0.6B | 96 | 0.312 | 0.318 | 0.314 |
| M3 GRU (regression) | Qwen3-0.6B | 96 | 0.322 | 0.315 | 0.316 |
| M3 GRU (classification) | Qwen3-0.6B | 96 | 0.320 | 0.315 | 0.313 |
| M4 candidate-set Transformer (rank) | Qwen3-0.6B | 96 | 0.235 | 0.257 | 0.254 |
| M4 candidate-set Transformer (rank, tie-aware) | Qwen3-0.6B | 96 | 0.264 | 0.276 | 0.272 |
| M1 boosted trees (all groups) | Qwen3-0.6B | 128 | 0.342 | 0.340 | 0.341 |
| M2 MLP (regression) | Qwen3-0.6B | 128 | 0.343 | 0.349 | 0.347 |
| M2 MLP (16-step classification) | Qwen3-0.6B | 128 | 0.363 | 0.368 | 0.367 |
| M3 GRU (regression) | Qwen3-0.6B | 128 | 0.341 | 0.343 | 0.342 |
| M3 GRU (classification) | Qwen3-0.6B | 128 | 0.360 | 0.361 | 0.363 |
| M4 candidate-set Transformer (rank) | Qwen3-0.6B | 128 | 0.118 | 0.158 | 0.157 |
| M4 candidate-set Transformer (rank, tie-aware) | Qwen3-0.6B | 128 | 0.219 | 0.241 | 0.240 |
| M2 MLP (16-step classification) | Qwen3-8B | 96 | 0.322 | 0.320 | 0.318 |
| M3 GRU (classification) | Qwen3-8B | 96 | 0.309 | 0.310 | 0.310 |
| M2 MLP (16-step classification) | Qwen3-8B | 128 | 0.368 | 0.371 | 0.370 |
| M3 GRU (classification) | Qwen3-8B | 128 | 0.357 | 0.357 | 0.359 |

- DAgger changes little (±0.01): round 0 (trained on the score-EMA replays) is already within 0.01 of round 2 for every
  M1–M3 row; for M3 at B = 96 round 0 is the best round. Round 2 was fixed as the result before any replay, so the table
  does not pick rounds after the fact.
- Hyperparameters chosen per fold (`results_learn/<corpus>/<model>/B*/fold*/hp.json`) vary between folds for M1–M3, so
  the grid was not degenerate; M4 chose width 64 in 26 of 28 folds.

### Why M4 (candidate-set Transformer) fails

M4 as specified (listwise softmax, the offline optimum's victims as targets) fills only 0.254 / 0.157 (0.6B, B = 96 /
128) — below the score EMA. With tie-aware targets (every candidate whose next use is at least as far as the n-th victim's
is a correct eviction — the optimum's page-id tie-break otherwise marks equally good pages as wrong; a deviation added
after the first M4 results, reported next to the specified version) it improves to 0.272 / 0.240, still below the EMA.
On its own held-out replay M4 agrees with the optimum's victims as often as the others (B = 128: 0.268 vs 0.236–0.252),
but **when it is wrong it is badly wrong**: 37.5 % of its victims are selected again within 16 steps (others 31–34 %), and
the mean log next-use distance of its victims is the lowest (3.72 vs 3.84–3.93; optimum 5.6). The listwise loss only
learns which candidate is the victim, not how costly the other candidates would be, so its mistakes are not graded.
`results_learn/summary/victims.csv` (from `pred_r2.csv.gz`, 2 % of held-out moments, `analysis_learn/victims.py`).

## Which information helps (L4)

**M2 MLP (16-step classification), Qwen3-0.6B, B = 128** (7 folds, same training data and hyperparameters per fold)

| variant | G [95 % CI] | Δ vs all groups [CI] | Δ vs power law [CI] |
|---|---|---|---|
| all groups (g0–g4, H = 64) | 0.367 [0.357, 0.379] | — | +0.035 [+0.025, +0.044] |
| all groups, H = 16 | 0.356 [0.348, 0.365] | -0.011 [-0.017, -0.006] | +0.023 [+0.016, +0.031] |
| − g1 history | 0.347 [0.338, 0.356] | -0.020 [-0.027, -0.013] | +0.014 [+0.007, +0.022] |
| − g2 cross-layer | 0.363 [0.353, 0.375] | -0.004 [-0.006, -0.002] | +0.031 [+0.021, +0.041] |
| − g3 neighbours | 0.357 [0.347, 0.369] | -0.010 [-0.011, -0.009] | +0.025 [+0.015, +0.035] |
| − g4 global | 0.349 [0.337, 0.361] | -0.019 [-0.023, -0.015] | +0.016 [+0.006, +0.027] |
| g0 only | 0.297 [0.285, 0.310] | -0.070 [-0.080, -0.061] | -0.036 [-0.048, -0.023] |
| g0 + g1 | 0.334 [0.322, 0.346] | -0.033 [-0.039, -0.029] | +0.001 [-0.008, +0.013] |
| g0 + g2 | 0.310 [0.298, 0.322] | -0.058 [-0.066, -0.050] | -0.023 [-0.034, -0.011] |
| g0 + g3 | 0.317 [0.308, 0.327] | -0.050 [-0.056, -0.044] | -0.015 [-0.024, -0.005] |
| g0 + g4 | 0.327 [0.315, 0.339] | -0.040 [-0.048, -0.032] | -0.005 [-0.017, +0.006] |

**M2 MLP (16-step classification), Qwen3-0.6B, B = 96** (7 folds, same training data and hyperparameters per fold)

| variant | G [95 % CI] | Δ vs all groups [CI] | Δ vs power law [CI] |
|---|---|---|---|
| all groups (g0–g4, H = 64) | 0.314 [0.304, 0.326] | — | -0.006 [-0.015, +0.004] |
| all groups, H = 16 | 0.301 [0.291, 0.310] | -0.013 [-0.018, -0.009] | -0.019 [-0.027, -0.012] |
| − g1 history | 0.288 [0.277, 0.298] | -0.026 [-0.032, -0.020] | -0.032 [-0.041, -0.025] |
| − g2 cross-layer | 0.310 [0.300, 0.321] | -0.004 [-0.006, -0.002] | -0.010 [-0.019, -0.001] |
| − g3 neighbours | 0.301 [0.290, 0.311] | -0.014 [-0.016, -0.011] | -0.020 [-0.029, -0.010] |
| − g4 global | 0.296 [0.287, 0.306] | -0.018 [-0.022, -0.014] | -0.024 [-0.032, -0.016] |
| g0 only | 0.256 [0.246, 0.267] | -0.058 [-0.065, -0.052] | -0.064 [-0.071, -0.057] |
| g0 + g1 | 0.271 [0.260, 0.282] | -0.044 [-0.049, -0.039] | -0.050 [-0.058, -0.041] |
| g0 + g2 | 0.262 [0.253, 0.271] | -0.053 [-0.060, -0.046] | -0.059 [-0.065, -0.053] |
| g0 + g3 | 0.272 [0.263, 0.281] | -0.042 [-0.049, -0.036] | -0.048 [-0.054, -0.043] |
| g0 + g4 | 0.279 [0.269, 0.289] | -0.035 [-0.040, -0.031] | -0.041 [-0.050, -0.033] |

Reading (B = 128, where there is a gain to explain; B = 96 shows the same ordering):
- **History (g1) and global state (g4) carry most of it.** Removing either costs ≈ 0.02 of the +0.035 margin.
  Neighbours (g3) cost 0.010, cross-layer (g2) 0.004, the CI excluding 0 for each. Shortening the history from 64 to
  16 steps costs 0.011, so the useful part of the history is longer than 16 steps.
- **The groups act together, not one at a time.** g0 alone with the classification target is 0.297, below the power
  law. Adding one group gives at most 0.334 (g0 + g1), the power law's level. The full +0.035 needs g1, g3 and g4
  together, which points to interactions — for example, the raw per-step scale, `top` / `kth`, is the most important
  input in every fold (L5 below) though it is constant across the candidates of a moment.
- So the extra gain comes from the **shape of the score history combined with the per-step score scale and the
  neighbourhood**, not from cross-layer information and not from any single summary statistic.
- At B = 96 the same model is below the power law (−0.006) even with every group, and every ablated variant is lower
  still. What the large model learns at B = 96 is no better than the power-law kernel.

## Judgement and follow-up (L5)

**Criterion** (TASK.md L5): the best large models beat the power law by more than 0.03 on both models, and the paired CI
lower bound is above 0 (`results_learn/summary/judgement.json`, round 2):

| budget | M2 MLP, 16-step classification: 0.6B / 8B ΔG [CI] | M3 GRU, classification: 0.6B / 8B ΔG [CI] | met? |
|---|---|---|---|
| B = 96 | −0.006 [−0.015, +0.004] / −0.001 [−0.010, +0.007] | −0.007 [−0.014, +0.001] / −0.009 [−0.016, −0.001] | **no** |
| B = 128 | +0.035 [+0.025, +0.044] / +0.051 [+0.041, +0.059] | +0.031 [+0.023, +0.040] / +0.040 [+0.030, +0.049] | **yes** (14/14 documents each) |

**At B = 96 (not met):** with the information in the traces, the learning ceiling is ≈ 0.32 of the gap, the same as
the normalised power law. The best model is M2 with regression at 0.320 (ΔG −0.000 [−0.008, +0.008]). Four model
classes (trees, MLP, GRU, set Transformer), two targets and DAgger all land within 0.01 of the kernel. The ablation
above is the evidence that no input group lifts it: every variant at B = 96 is at or below the power law. At this budget
the policy's ceiling is set by the information, not by the model.

**At B = 128 (met):** there is learnable structure worth +0.03–0.05 of the gap. Following L5 we built a cheap version
and costed it.

*Cheap version* (`analysis_learn/cheap.py`). In each fold, the round-2 M2 classification model's inputs are ranked by
permutation importance (BCE on 200 k rows of the fold's own training documents; held-out documents unused). The k = 8 or
16 most important columns feed a logistic regression or an MLP with 32 hidden units (≤ 577 parameters). Each is trained
on the same round-0..2 data with the same target and replayed in full on the held-out documents. The ops column counts
operations per resident page and step for the chosen columns plus the model (conventions of rkv-v4 B2: z 3, EMA 3,
power-law state 35, one ring-buffer or neighbour read 1, per-step globals shared by all pages 0; 1 multiply-add = 2
operations).

**B = 128**

| cheap model | parameters | G [95 % CI] | Δ vs power law [CI] (docs better) | Δ vs full M2-cls [CI] | ops / page / step |
|---|---|---|---|---|---|
| logistic, top 8 columns | 9 | 0.332 [0.324, 0.339] | -0.001 [-0.002, +0.001] (5/14) | -0.035 [-0.046, -0.026] | 74 |
| logistic, top 16 columns | 17 | 0.335 [0.327, 0.342] | +0.002 [-0.001, +0.006] (9/14) | -0.032 [-0.041, -0.025] | 115 |
| MLP 32 hidden, top 8 columns | 321 | 0.337 [0.330, 0.344] | +0.005 [+0.002, +0.007] (11/14) | -0.030 [-0.039, -0.021] | 698 |
| MLP 32 hidden, top 16 columns | 577 | 0.337 [0.329, 0.345] | +0.004 [-0.004, +0.013] (8/14) | -0.031 [-0.038, -0.024] | 1235 |

Columns chosen at B = 128 (top 16, number of folds of 7): `top` 7, `kth` 7, `pw` 7, `zh63` 7, `layer` 7, `nzm_-2` 7, `nz_-1` 7, `z` 7, `age` 7, `med` 7, `phase` 7, `nz_-2` 7, `ema` 7, `logt` 7, `cnt` 7, `nzm_-1` 7

**B = 96**

| cheap model | parameters | G [95 % CI] | Δ vs power law [CI] (docs better) | Δ vs full M2-cls [CI] | ops / page / step |
|---|---|---|---|---|---|
| logistic, top 8 columns | 9 | 0.325 [0.320, 0.330] | +0.004 [+0.003, +0.005] (13/14) | +0.010 [+0.000, +0.020] | 71 |
| logistic, top 16 columns | 17 | 0.324 [0.318, 0.329] | +0.003 [+0.003, +0.005] (14/14) | +0.009 [-0.001, +0.019] | 112 |
| MLP 32 hidden, top 8 columns | 321 | 0.323 [0.317, 0.329] | +0.003 [+0.001, +0.004] (13/14) | +0.009 [-0.001, +0.017] | 695 |
| MLP 32 hidden, top 16 columns | 577 | 0.320 [0.312, 0.327] | -0.001 [-0.006, +0.004] (10/14) | +0.005 [-0.005, +0.015] | 1232 |

Columns chosen at B = 96 (top 16, number of folds of 7): `kth` 7, `top` 7, `nzm_-2` 7, `nz_-2` 7, `layer` 7, `zh63` 7, `pw` 7, `med` 7, `z` 7, `nz_-1` 7, `nzm_-1` 7, `phase` 7, `logt` 7, `xv_0-2` 7, `nz_+1` 7, `xv_-1+1` 2, `ema` 2, `missrate` 1, `nzm_-3` 1, `age` 1

Share of Quest scoring + sparse attention per layer and step (rkv-v4 B2 formula, every resident page scored;
`results_learn/dev/cheap/cost.csv`). B = 128: logistic top 8 = 0.056 % (0.6B, 16K) / 0.019 % (8B, 32K); MLP top 16 =
0.94 % / 0.31 %. For comparison, the power law alone is 35 operations per page (0.020 % at B = 96, 0.6B 16K, rkv-v4
B2).

*The large model itself* (196 inputs, MLP 256×2 or 512×3, ≈ 0.23 M or 1.25 M operations per candidate) would cost
177–953 % of Quest + attention per layer and step for 0.6B at 16K, and 59–476 % for 8B — more than the attention it
saves work for.

*Judgement — not worth building:*
- The structure the large model finds at B = 128 does not survive compression to ≤ 1000 parameters and 8–16 inputs.
  The cheap models keep +0.002 to +0.005 of the +0.035 (0.6B), and their CIs touch 0 for two of the four.
- The large model is too expensive to run per page per step.
- The 16 inputs the importance ranking picks are the same in all 7 folds at B = 128 (raw top-1 / K-th / median score,
  power-law value, current z, layer, step, answer phase, neighbour z, age, count, EMA). So the gap to the large model is
  in the interactions, not in which inputs are chosen.
- A side result: at B = 96 the 9-parameter logistic model on 8 inputs is +0.004 [+0.003, +0.005] over the power law
  (13/14 documents). That is small, and too small to act on without a new document set.
- No GPU implementation was attempted (as instructed).

**Held-out data.** The three held-out document sets (v1, 8B, v3) are spent. To make any learned policy (the B = 128
classification models, or the cheap ones) a final claim, a new document set must be drawn, the policy and analysis
pre-registered, and only then measured. Whether to do that is the user's decision.

## Deviations and limits

- **7 folds**, not leave-one-out (CPU only; GPUs were busy or reserved for the timing tasks the whole time); each fold
  holds out two documents, hyperparameters chosen on an inner split of the training documents only.
- **Ablation without new DAgger rounds**: each variant is trained on the full model's round-0..2 data of its fold with
  the fold's chosen hyperparameters (same seed), so the variants differ only in their input columns; the "all groups"
  row of that protocol reproduces the main result exactly (0.367 at B = 128).
- **M4 tie-aware variant** added after seeing the first M4 results (label fix, both versions reported).
- **Training caps** (CPU): rows sub-sampled to 1.5 M (M1, M2), 0.4 M (M3), 30 k moments (M4) per fit; GRU 2 epochs.
  A larger budget could change the M3/M4 rows a little; it would not change the B = 96 picture, where four different
  model classes land within 0.01 of the power law.
- **g5 (query trend)** not done: no query vectors in the traces, no new traces.
- The feature set and models were designed after the earlier v3 analyses of these same documents; this is exploratory.
- Model files `results_learn/<corpus>/<model>/B*/fold*/model_r2.pkl` (all < 50 MB, committed). Training data caches
  (≈ 91 GB on wulab2, `/data/weibing/projects/rkv-learn/cache`: round 0 ≈ 1.9 GB, DAgger rollouts ≈ 9–13 GB per model and corpus) are not committed; they are regenerated by
  `python -m analysis_learn.dataset` and the fold jobs.

## Reproduce

```
python -m analysis_learn.dataset data/dev --B 96 --out cache/dev/B96/r0 --procs 8        # round 0, per budget/corpus
python -m analysis_learn.run fold --data data/dev --cache cache/dev --out results_learn/dev --B 96 \
    --model mlp --target cls --fold 0                                                  # one fold (models: gbdt mlp gru set)
python -m analysis_learn.run ablate ... --groups g0 g2 --tag g0_g2                      # L4
python -m analysis_learn.run importance|cheapfit ...                                    # L5 (analysis_learn/cheap.py)
python -m analysis_learn.summary; python -m analysis_learn.report; python -m analysis_learn.victims
```
Job lists used: `logs/jobs_dev.txt`, `logs/jobs2.txt` on wulab2 (run by `python -m analysis_learn.queue`).
