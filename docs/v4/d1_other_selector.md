# D1: another selector — ArkVale's digest selects the pages and drives eviction (existing data + one added row)

**Conclusion: with ArkVale's own digest as the selector, reusing that same score for eviction gives the same picture as under Quest.
At B = 96 the score EMA removes 10.6 % of LRU's repeat misses and the normalised power-law kernel 12.2 %, against 9.4 % for the
current digest score and 7.8 % for ArkVale's own rule; the EMA beats ArkVale's rule by 2.8 points (G +0.068 in scope a, as in
replication-v2), on 14/14 documents.** "Evict with the selector's own score, remembered over time" is therefore not specific to Quest.
Exploratory (0.6B dev, 14 documents, one collection).

Setting: traces `data/dev_arkvale_sel` from replication-v2 (`collect.long --selector arkvale-mean`: every step attends 1 sink page,
1 recent page and the 62 pages with the highest ArkVale cuboid-mean digest; the trace's `scores` are that digest), stream "page" of
`analysis_v2.arkvale_full` (sink and recent page forced into every step's access set for every policy). Every score-based policy
reads the digest, i.e. the selector's own score. ArkVale's rule = evict the lowest digest, with ArkVale's window rule (a page that
slides out of the recent window while the cache is full is dropped).

Repeat-miss reduction vs LRU [95 % document-bootstrap CI], all 28 layers pooled (main-table scope); G in the last column:

| Policy (eviction score = ArkVale digest) | B = 96 | Δ vs EMA (points) | B = 128 | G @96 / @128 |
|---|---|---|---|---|
| LRU | 0 (miss rate 7.07 %) | −10.6 | 0 | 0 / 0 |
| ArkVale's own rule (window rule on) | +7.8 % [+7.6, +8.0] | −2.8 [−3.0, −2.6] | +7.3 % [+6.6, +7.9] | 0.195 / 0.149 |
| Current digest score (= ArkVale's rule without the window rule) | +9.4 % [+9.1, +9.6] | −1.2 | +9.9 % [+9.4, +10.5] | 0.234 / 0.205 |
| **Score EMA of the digest (LODO α = 0.5 / 0.6)** | **+10.6 % [+10.4, +10.8]** | – | **+12.1 % [+11.6, +12.5]** | 0.266 / 0.249 |
| Power law, unnormalised (replication-v2, LODO γ = 1) | +11.9 % [+11.6, +12.2] | +1.3 | +13.2 % [+12.8, +13.7] | 0.297 / 0.273 |
| **Normalised power-law kernel (added here, LODO γ = 1)** | **+12.2 % [+11.9, +12.6]** | +1.6 | **+14.7 % [+14.1, +15.2]** | 0.307 / 0.302 |
| Bélády | +39.9 % | +29.3 | +48.5 % | 1 / 1 |

In scope a of `docs/rerun/s4/09_arkvale_full.md` (layers 2+, the layers ArkVale budgets) the numbers are within 0.2 points of these:
EMA +10.5 %, ArkVale +7.8 % (G 0.265 vs 0.197, ΔG −0.068 as reported there), normalised power law +12.2 %; all rows in
`results_v4/d1_other_selector/summary.csv`.

Same as under Quest (main table, B = 96): current score +10.0 %, EMA +11.6 %, normalised power law +13.3 %. Under the ArkVale selector
LRU misses more (7.07 % vs 6.04 % of accesses; its selection changes more from step to step) and every policy's reduction is about one
point smaller, but the order and the gaps are the same.

Provenance and checks: LRU, Bélády, current score and the 12 EMA settings were re-run with `analysis_v4.d1_other_selector` and equal
the replication-v2 table (`results_v2/dev/arkvale/e2e/misses.csv.gz`) in all 60 (config, budget, scope) totals
(`check_vs_replication_v2.csv`); ArkVale's rule and the unnormalised power law are read from that table. Only the normalised
power-law kernel (`kvpolicy_v3.Kernel`, power, γ ∈ {0.5, 1, 2}, normalised, zero at the K-th score) is new. wulab2 CPU, 8 processes,
2026-11-29 01:33–01:36Z.

Recompute:
`python -m analysis_v4.d1_other_selector replay data/dev_arkvale_sel --out results_v4/d1_other_selector --procs 8` then
`python -m analysis_v4.d1_other_selector summarize --out results_v4/d1_other_selector`.
