# CLAIM_MAP (r12: Method text restructure): poster_demo sentences → PAPER_CLAIMS → evidence file / row

The evidence repo is `~/work/rkv-replication/repo`.
- **Main evidence:** evidence-v4@e70636c, read with `git show e70636c:…`, or from the clean worktree `.claude/worktrees/v4`, whose HEAD is asserted to be e70636c.
- **Supplementary dev-trace replays:** branch `extra-replay-poster`, commit **c720730**, `results_v4/extra_replay_poster/`, read with `git show c720730:…` into `build/extra_c720730/`. They are checked byte-for-byte (decompressed) against the copies first delivered in `data/extra_replay/`.

Every number in the HTML is filled in from `data/numbers.json` by `scripts/build_html.py` (values in `data/filled_values.json`). The scripts assert each value against the number PAPER_CLAIMS states. All v5 rows passed R5 round 3.

**Labels used below:**
- **"New presentation, data exists":** a number or point that PAPER_CLAIMS does not state, although the data is in the cited file.
- **"New presentation: tuning-document replay, commit c720730":** the point comes from the supplementary replays. These are 46 rows of `data/curves.csv`, tagged `extra-replay-poster@c720730` in its `source` column.

Archived maps: `archive/r1/`–`archive/r8/` (each has CLAIM_MAP.md).

## Header
| Poster text | Claim | Source |
|---|---|---|
| Title, subtitle, course | Conclusion 4 header (name confirmed by the user) | — |
| "Jiayu Li, Mingxi Wang, Weibing Wang, Xiaoyang Wu, Xihang Yu" / "Advised by Ruidong Wu" | user-supplied (manager message 2026-12-01) | — |

## Column 1: Motivation
| Poster text | Claim | Source |
|---|---|---|
| Card title "Every cache miss costs a PCIe fetch"; steps 1–4 (Quest attends to 64 pages; KV in CPU memory; miss = PCIe fetch; eviction decides how many fetches) | 记号 (Notation section) | — |
| Step 4 support: "Fetching every selected page each step ran at 0.41–0.42× LRU throughput (Qwen3 0.6B, 24K/32K prompts, 96 slots/layer, batch 14, CPU-contended host)" | **New presentation, data exists.** The file is the C3.10 evidence; the scope follows review S10 | `results_v4/c3_long_context/summary/c3_summary.csv`, `policy = allmiss`, `ratio_vs_lru` 0.420449 / 0.412601; host condition from C3.10 (50/50 runs cpu_contended) |
| Card title "LRU, the baseline, leaves a large gap to the optimum"; figure `motivation.svg`: repeat misses per 1k accesses at 96 slots/layer for FIFO, LFU, LRU-2, SIEVE, ARC, LRU, Bélády; brackets "≈40%" | C1.9, C1.10. The per-1k values are new presentation, data exists | `main_table_B96.csv` `miss_rate` minus the first-load share; the script asserts 1 − Bélády / LRU = `repeat_drop`, and that "≈40" (rounded to 5) is within ±2.5 of both models' 41.5 / 40.2 |
| "Gap: the offline optimum avoids about 40% of LRU's repeat misses." | C1.10 (Bélády +41.5 / +40.2%) | same |

## Column 2: Method (r5: three cards)
| Poster text | Claim | Source |
|---|---|---|
| **Card 1** title "One decode step: swap only the eviction policy". **r7 (Codex R3-S1 / R3-S2):** steps are now 3 in cache? → 4 reserve slots: evict if needed ("calls" the slot) → 5 fetch missing pages (PCIe) → 6 sparse attention, matching `gpu_bench_batch2.py` 524–540 / `kvpolicy.simulate` 507–517. The STEER box reads "STEER: refresh all cached pages; evict the lowest EMA among unselected pages". The flowchart (steps 1–6) is unchanged from r3. In the slot, LRU is struck out and STEER reads "STEER: evict lowest Quest-score EMA (all cached pages)", with the label "reuses Quest scores (no new scoring)". | 记号 (Notation section); Conclusion 4 method 1; C2.2 (no new selection scoring; the poster does not claim zero extra compute) | schematic, no data |
| **Verified bar:** "same pages and tokens as LRU in 607/607 GPU runs · synchronous fused kernel (overlap off) bit-identical in tests · one state number per page (two double-buffered)" | C2.1, C4.4 (S6), C2.3 | `results_v4/b_systems/b1_correctness.csv` sums (asserted); kernel and state are text from C4.4 / C2.3 |
| **Scope line:** "replay compares all policies on fixed Quest traces; GPU timing only for fused LRU, STEER, Bélády and static allocation; pool in Torch" | Conclusion 4 method 3; C4.5 (S5 core) | — |
| **Card 2** title "Idea 1 · EMA score tracks each page's distance to the selection cutoff" (r7: the intuition line was removed; the formula, figure, conclusion line and fine print remain) | Conclusion 4 method 1. "Distance to the selection cutoff" describes z = (s − s_K)/(s_1 − s_K + 10⁻⁶): position relative to the K-th selected page, in units of top-1 minus cutoff. C1.4 (the current score is the main source; memory adds 1.6 / 2.0 points at 96 slots/layer). No "predicts future access" wording | — |
| Formula line e_p := α·e_p + (1 − α)·z_p; fine print with the full z definition including + 10⁻⁶ and K = 64 | Conclusion 4 method 1 (S3, kept in fine print) | `kvpolicy.py` `ScoreEMA` |
| Idea 1 grid (r9, HTML/CSS, no image): "What LRU sees" vs "What STEER sees". Two pages × 5 step cells, with ✓ at the same positions in both panels (A: cell 3, B: cell 1). LRU: unselected cells are blank with a dashed outline; decisions "A keep / B evict ×"; "B picked: LRU miss × (PCIe fetch)". STEER: unselected cells shaded cold → warm, with badges "EMA low / EMA high"; decisions "A evict / B keep ✓"; "B picked: STEER hit ✓". Legend; "Schematic (not measured data)" | **schematic, no data** (Conclusion 4 method 1 decision rule only; no numbers, axes or step indices) | — |
| "LRU sees only when a page was last selected; STEER sees how close it is to the cutoff." + fine print "Schematic of the idea; measured gains are in Evaluation." | Conclusion 4 method 1; description, not a performance claim | — |
| **Card 3** title "Idea 2 · one shared slot pool across layers". Line: "Instead of a fixed budget per layer, all layers share one pool of slots; pages compete by their score rank within their own layer, nudged toward layers that miss more." | Conclusion 4 method 2(b), C4.2 | — |
| `pool.svg`: fixed per-layer budgets (equal columns) → one shared pool (unequal columns; orange = layers missing more) | Schematic, illustrative values, no data | — |
| Fine print: "Eviction value v = EMA(q) + β·m: q = score percentile within the page's layer, m = that layer's moving miss rate, β frozen after tuning; no offline per-layer curves. No matching design found in the work we searched." | Conclusion 4 method 2(b), NOVELTY §2.6 (S2 mechanism and search-scoped wording kept) | `analysis_v3/c4_alloc.py` `pool_run` |

## Column 3: Evaluation
### Block A: "STEER closes 23–28% of the gap at 80–384 slots per layer" (R2-S1)
| Poster text | Claim | Source |
|---|---|---|
| Top panels: miss rate (log) vs slots/layer 64–512, both models; LRU, STEER, Bélády and grey "LFU, ARC, SIEVE, InfLLM (re-implemented)" | Tuning-stage analysis. B96 values = C1.9 / C1.10. **Committed budgets other than 96/128: new presentation, data exists. Points from c720730** (8B 64/192/384/512 for all plotted policies; 8B LFU, ARC, SIEVE, InfLLM, STEER at 80/256): **new presentation: tuning-document replay, commit c720730** | committed: `analysis_v4.main_table.load_06b/load_8b`; supplementary: `results_v4/extra_replay_poster/*` @c720730 → `data/curves.csv`. Assertions: B96/B128 = main_table CSVs; 8B STEER at 80/96/128/256 = `results_v3/b7/b7_8b/summary.csv` `ema_z(lodo)`; add_table raises on any LRU/Bélády mismatch with committed rows |
| A caption "8B at 512 slots: 42%, small absolute gap" (r10: moved from the strip into the caption; value from `data/gap_closed.csv`) | new presentation, commit c720730 | `data/gap_closed.csv` |
| Bottom strips "gap closed (%)" = (LRU − policy) / (LRU − Bélády) misses, B80–512; STEER 27/28/27/24/24/25/25 (0.6B) and 27/27/26/23/23/27/42 (8B); grey ARC / SIEVE / InfLLM; LFU and B64 not drawn | **New presentation** (computed by `extract_curves.py` → `data/gap_closed.csv`). The 8B points at 192/384/512: **commit c720730**. Related claims: C1.0 (27–28% on test sets at B96), C1.10 | `data/gap_closed.csv` |
| Title "23–28% … at 80–384 slots per layer"; strip note "8B, 512 slots: 42%; small absolute gap"; subtitle "Miss rate ↓; gap closed ↑"; caption "At 64 slots all policies tie; gap closed is undefined." | Range = min/max of STEER gap closed for B = 80–384 over both models (22.88–27.85 → 23–28), computed and asserted in `build_html.py`. The 512 value is printed from the data. New presentation | `data/gap_closed.csv` |
| Caption: markers are replayed budgets, lines are visual guides; 64 slots tie; gap-closed definition | data property (B64 LRU = Bélády misses, asserted in the script) | — |

### Block B: "On documents never used for tuning, every variant beats LRU on every document"
| Poster text | Claim | Source |
|---|---|---|
| Ladder, Test set 3 (the v3 set, 21 documents, both models), 96 slots/layer: STEER 11.4 / 11.1; + normalised power law 13.3 / 12.8; + global pool 16.3 / 20.5; + static per-layer allocation 16.5 / 21.4; Bélády as one short reference segment per model at its own value, labelled "Bélády: 40.6% (0.6B), 40.1% (8B)" (R2-S3); model mapping only as text "Each pair: Qwen3 0.6B above, Qwen3 8B below." (R2-S2); 95% intervals | C1.0 (EMA), C1.1 (power law, only on this set), C4.2 (pool), C4.1 (allocation), C4.3 (variants, not additive) | `results_v4/final_tests/final_tests.csv`, v3 sets, `B = 96`, `config ∈ {ema, p2, p4, alloc_ema, belady}`, `repeat_drop`, `_lo`, `_hi` → `data/heldout.csv` (asserted) |
| "every variant beats LRU on every document" | `docs_better = 21` for every plotted row (asserted) | same |
| "Other registered sets agree: STEER 11.6 / 10.9%, allocation + STEER 16.6 / 21.0%; 21/21" | C1.0, C4.1 (the v1 and 8B sets) | final_tests.csv, `ema` / `alloc_ema` rows |
| "registered before evaluation" | C1.0 timeline wording | — |

### Block C: "What the fewer misses buy on a real GPU"
| Poster text | Claim | Source |
|---|---|---|
| Bridge: "GPU per-layer misses match the simulator in 64/64 configurations" | C2.9 (a) | `results_v4/d2_memory_batch/results/checks.csv` |
| "4–12% fewer KV-slot bytes … STEER 4.2–5.5%, allocation + STEER 6.25–11.8% … not whole-GPU memory; held on the GPU in 37/41 configurations" | C2.7 (algorithm 2), C2.8, C2.9 (b); wording per review O4 | `results_v4/d2_memory_batch/slots/{slots,slots_B128}.json`; `equal_miss.csv` |
| "Near LRU throughput on PCIe — STEER (original fused kernel): −0.5% to +0.8% vs LRU, clean PCIe 4.0 runs, RTX 6000 Ada, batch ≥ 16. Fetches are 5.2–11.4% of an LRU step (regression estimate)." | C3.2, C3.1 (review S8) | `results_v3/e/{batch_06b,rest,batch_8b_rerun}/summary/throughput.csv` (7 clean EMA rows); `results_v4/b_systems/c1_bandwidth.csv` `lru_transfer_share` (batch ≥ 16) |
| "Simulated slow link: +1.3–7.2%" heading + "Qwen3 0.6B, batch 32; estimated fetch share 21–69%. Allocation + STEER gains +2.3–11.3%. Delay injected per missed byte on GPU." (O5 dedup) | C3.4 (review S9) | `results_v3/e/slow_06b/summary/speedup_curve.csv`, `R = 32` → `data/slowlink.csv` |
| Small chart `slowlink.svg` (R2-S4): y "Throughput gain vs LRU (%)" = 100 × (ratio − 1); scope label "Qwen3 0.6B · batch 32 · original fused kernel"; filled = "No injected delay" (11.4%: STEER +0.1, alloc. + STEER +0.6), open = "Simulated slow link"; no formula curve | C3.3 (PCIe points, same configuration), C3.4 | `results_v3/e/batch_06b/summary/speedup_curve.csv` `R = 32` → `data/pcie_point.csv`; `data/slowlink.csv` |
| Footnote: "STEER adds ≈ 4.4 µs/layer of policy-kernel time over LRU at 96 slots (synchronous fused kernel, shared-GPU microbenchmark)." (Torch-only stays in the Method caption and Limits) | C4.4 (review S6), C4.5 | text quote |

## Column 4
| Poster text | Claim | Source |
|---|---|---|
| Takeaway 1: "Refreshing current selector scores for unselected cached pages delivers most of STEER's miss reduction." (O5: tested-setting scope is visible in Method/Evaluation) | Conclusion 1 / C1.3. It states a benefit in the tested setting, not that full refresh is necessary (review S1) | — |
| Takeaway 2: capacity across layers is the second large source | Conclusion 4, C4.3 | — |
| Takeaway 3: throughput depends on the fetch share of each step | Conclusion 3 | — |
| Open source / Demo video | unchanged from r1 (QR decodes; public + README checked with `gh api` on 2026-12-01) | — |
| Limits: "The Torch pool reached 0.49–0.79× LRU throughput in four tested configurations (CPU contention may slow it further); no fused pool kernel yet." | C4.5 (review S11) | `results_v4/b5/throughput.csv`, `policy = pool`, 8 rows |
| Limits: "Static per-layer allocation is prior work, shown for comparison." | Conclusion 4 method 2(a) | — |
| Footer references | copied from v3 | — |

## r5 additions outside column 2
| Poster text | Claim | Source |
|---|---|---|
| A caption: "InfLLM re-implemented: Quest-score softmax on selected pages; residents decay." | C1.10, review S4 (moved here from the deleted baselines table). ArkVale is not plotted in block A, so it is not named there | — |
| Column 1 steps reworded ("selects 64", "fixed budget per layer", "setting the fetch count"); all-miss scope unchanged (S10) | 记号; C3.10 file | as before |
| Takeaways: "Refreshing current scores of unselected cached pages drives most of STEER's miss reduction."; "Cross-layer capacity is the second largest source of fewer misses."; "Throughput gain depends on the share of each step spent fetching." | Conclusions 1, 4 and 3 (S1: a benefit, not "necessary") | — |
| Limits: "Torch pool: 0.49–0.79× LRU throughput in four tested configurations (CPU contention may slow it further); no fused kernel yet." / "Static per-layer allocation is prior work, shown as a baseline." | C4.5 (S11); Conclusion 4 method 2(a) | `results_v4/b5/throughput.csv` |
| Block C row 2: "(clean PCIe 4.0 runs, RTX 6000 Ada, batch ≥ 16); fetches take 5.2–11.4% of an LRU step (regression estimate)" | C3.2, C3.1 (S8 core kept) | as before |

## r12 changes (Method)
| Poster text | Claim | Source |
|---|---|---|
| Removed: Card 1 scope line (S5) and the grid's "Schematic (not measured data)" tag | user decision 2026-12-01 | — |
| Idea 1 box: z_p = (s_p − s_K)/(s_1 − s_K + 10⁻⁶); e_p := α·e_p + (1−α)·z_p; "z_p = 0 at the cutoff"; bullets "LRU knows only when a page was last selected." / "STEER knows how close the page is to the cutoff." | Conclusion 4 method 1 (S3 formula kept in full) | `kvpolicy.py` ScoreEMA |
| Idea 2 box: v_p = EMA(q_p) + β·m_layer; evict the lowest v across all layers; q_p, m_layer, β frozen | Conclusion 4 method 2(b), C4.2 (S2) | `analysis_v3/c4_alloc.py` pool_run |

## r13 changes (Evaluation A and B)
| Poster text | Claim | Source |
|---|---|---|
| A title "STEER recovers 23–28% of the optimum–LRU gap across 80–384 slots/layer"; gap-recovery columns 80–512 (STEER filled, ARC / SIEVE / InfLLM markers); "42*" with caption "*8B at 512 slots: small absolute gap" | Tuning-stage analysis; new presentation (8B 192/384/512 from commit c720730). Range asserted in `build_html.py` | `data/gap_closed.csv` |
| B title "On unseen documents, STEER + global pool cuts repeat misses by 16.3% / 20.5%"; bars p4 vs alloc_ema with 95% intervals | C4.2 (pool), C4.1 (allocation; prior-work allocation labelled) | `data/heldout.csv` (Test set 3, B96; 21/21 asserted) |
| Bullet 1: "Registered before evaluation (96 slots/layer): across three unseen sets (63 distinct documents), STEER and static allocation + STEER beat LRU on 21/21 documents per set; our global pool does so on Test set 3." | C1.0, C2.5, C4.1, C4.2 | `final_tests.csv` docs_better |
| Bullet 2: "… captures 96% (0.6B) and 91% (8B) of static allocation's extra gain over STEER alone." | C4.2 | `results_v3/f3/{06b,8b}/criteria.json` `budgets.96.p4_share_of_offline_gain` (0.955 / 0.907), asserted in `extract_data.py` |
| Bullet 3: per-model 16.3% (16.5%) / 20.5% (21.4%) | C4.1, C4.2 | `heldout.csv` |

## r14 (supersedes the r13 A/B rows)
| Poster text | Claim | Source |
|---|---|---|
| A: r12 curves + gap-closed strip; title "STEER closes 23–28% of the gap at 80–384 slots per layer"; one caption line | as in the r12 rows above | `data/curves.csv`, `data/gap_closed.csv` |
| B: r12 variant ladder (Test set 3; STEER, + power law, + global pool, + static allocation; Bélády per-model segments), row labels "0.6B / 8B" | C1.0, C1.1, C4.1–C4.3 | `data/heldout.csv` |
| B bullets: registered sets 21/21; pool 96% / 91% of static allocation's extra gain; per-model 16.3% (16.5%) / 20.5% (21.4%) | C1.0, C4.1, C4.2 | `final_tests.csv`; `results_v3/f3/{06b,8b}/criteria.json` |

## r15 (supersedes the r14 B-bullet rows)
| Poster text | Claim | Source |
|---|---|---|
| "21/21 documents, every test set: on three test sets never used for tuning (63 documents), every variant beats LRU on every document." | C1.0, C2.5, C4.1 (STEER and allocation + STEER on all three sets); C1.1, C4.2 (power law and pool: third set only, 21/21). **Scope caveat:** this wording is broader than the evidence for the power-law and pool variants | `final_tests.csv` `docs_better` |
| "Miss reduction vs LRU: Qwen3 0.6B −16.5%, Qwen3 8B −21.4% (best: static per-layer allocation + STEER)." | C4.1 | `data/heldout.csv`, v3 rows `alloc_ema`: 16.5 / 21.4 (`repeat_drop`, 96 slots/layer) |
| B x label "repeat misses removed vs LRU (%) · 96 slots/layer · 95% intervals · 0.6B / 8B" | as above | — |

## r16 (supersedes the r15 bullet-1 row)
| Poster text | Claim | Source |
|---|---|---|
| "21/21 documents: every variant beats LRU on every unseen document it was tested on; STEER and static allocation + STEER on all three test sets (63 documents)." | C1.0 (STEER, three sets, 21/21 each); C4.1 (static allocation + STEER, three sets, 21/21 each); C1.1 (power law: third set only, 21/21); C4.2 (global pool: third set only, 21/21) | `results_v4/final_tests/final_tests.csv` `docs_better` = 21 for every plotted row (asserted in `extract_data.py`) |

## r19 (Column 4; supersedes the earlier Takeaways / Open source / Limits rows)
| Poster text | Claim | Source |
|---|---|---|
| Header "4 Conclusion" | — | — |
| "Rank cached pages by the selector's current scores, not recency: ~11% fewer repeat misses than LRU on unseen documents." | C1, C1.0 (EMA 11.6 / 10.9 / 11.4 / 11.1% on the three registered sets) | `data/heldout.csv` rows `ema` (mean 11.25 → "~11", each asserted within ±1 in `build_html.py`) |
| "Cross-layer capacity is the second-largest source: up to 21% fewer repeat misses." | C4, C4.1 (static allocation + EMA 16.5–21.4%), C4.3 | `data/heldout.csv` rows `alloc_ema` (max 21.4 → "21") |
| "Same misses with 4–12% fewer KV-slot bytes; throughput within ±1% of LRU on PCIe 4.0, +1.3–7.2% on a simulated slow link." | C2.7 / C2.8 (4–12%, replay slots → bytes); C3.2 (clean batch ≥ 16 EMA −0.5…+0.8%; "±1%" is approved wording, see NOTES r19); C3.4 (simulated slow link) | `slots/{slots,slots_B128}.json`; `results_v3/e/*/throughput.csv`; `results_v3/e/slow_06b/summary/speedup_curve.csv` |
| "Code & demo": QR + github.com/Wuhubing/rank-kv-cache + "demo video: coming soon" | — (checklist and "one-click script: in progress" removed) | QR decodes to the URL |
| Limits: "Two Qwen3 models (0.6B, 8B), one selector (Quest); misses from replay on fixed traces." | 记号 (Notation section) | — |
| Limits: "Global pool is a Torch prototype (0.49–0.79× LRU throughput); a fused kernel is future work." | C4.5 | `results_v4/b5/throughput.csv`, pool rows |
| Limits: "Static per-layer allocation is prior work, shown as a baseline." | Conclusion 4, method 2(a) | — |

## r20
| Poster text | Claim | Source |
|---|---|---|
| Takeaway 3: "Same misses with 4–12% fewer KV-slot bytes; throughput −0.5% to +0.8% vs LRU on PCIe 4.0 (batch ≥ 16), +1.3–7.2% on a simulated slow link." | C2.7 / C2.8; C3.2 (clean batch ≥ 16 EMA point estimates, the same generated `pcie_lo/hi` as Card C); C3.4 | `results_v3/e/{batch_06b,rest,batch_8b_rerun}/summary/throughput.csv` (7 clean rows, asserted in `extract_data.py`) |

## r21
| Poster text | Claim | Source |
|---|---|---|
| Card A title "STEER closes 23–28% of the miss gap between LRU and the offline optimum" + caption "Range over 80–384 slots per layer; …" | Tuning-stage analysis, new presentation (8B 192/384/512 from commit c720730); range = min/max STEER gap closed over B = 80–384, both models (22.88–27.85), asserted in `build_html.py` | `data/gap_closed.csv` |

## r22
| Poster text | Claim | Source |
|---|---|---|
| Motivation figure labels "41.5%" / "40.2%"; punch line "Gap: the offline optimum avoids 41.5% / 40.2% of LRU's repeat misses." | C1.10 (Bélády +41.5 / +40.2% repeat-miss reduction, 96 slots/layer, 14 tuning documents) | `data/curves.csv` B = 96: 1 − (Bélády misses − compulsory) / (LRU misses − compulsory), asserted in `make_figures.py` and `build_html.py`; cross-checked against `main_table_B96.csv` `repeat_drop` |
