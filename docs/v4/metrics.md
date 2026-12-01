# Metrics: why the main table uses the repeat-miss reduction, and where the other metrics fit (E4)

## The three metrics

| Metric | Definition (pooled over documents and layers) | Used for |
|---|---|---|
| **Repeat-miss reduction vs LRU** (main table, final tests, ablation) | (LRU repeat misses − policy repeat misses) / LRU repeat misses, where repeat misses = total misses − first misses | Headline numbers: how many of the misses that a cache can avoid at all are avoided relative to the standard policy |
| **Gap closed, G** | (LRU misses − policy misses) / (LRU misses − Bélády misses) | Preregistered criteria (all three held-out tests), comparison of policies on one fixed scale from LRU (0) to the offline optimum (1) |
| **Fewest slots to match LRU** (the slot measure used in the text) | Smallest per-layer budget (or per-sequence total) with which the policy's total misses are ≤ LRU's at B; reported as % fewer slots than LRU | System reading: memory the policy frees at LRU's miss rate (D2 step 1, G1) |
| **Equal-miss capacity** (second measure, kept separate) | LRU budget (linear interpolation on a fine LRU grid) with the same total misses as the policy at B; reported as "LRU needs x % more slots" | `docs/v3/d1_capacity.md` (P3) |

## Why the repeat-miss reduction for the main table

- **It does not depend on the offline optimum.** G needs Bélády, which changes whenever the budget per layer changes (allocation,
  global pool) or the access stream changes (forced pages, another selector). The repeat-miss reduction only needs LRU at the same
  total slots, so rows with different per-layer budgets can sit in one column.
- **First misses are removed because no policy can avoid them.** They are 0.6–0.85 % of accesses (13–14 % of LRU's misses at
  B = 96 on 0.6B dev); keeping them would shrink every policy's reduction by the same factor and make models with different first-miss
  shares look different for no policy reason.
- **It reads as a size.** "11.6 % fewer avoidable misses" says how much traffic changes; "G 0.279" says where the policy sits between
  two references, but not how far apart those references are.
- **It is linear in the misses**, so it adds over documents and layers like the misses themselves, and it maps directly to bytes
  moved (every miss is one page transfer).

The two metrics carry the same ordering of policies at a fixed budget: repeat-miss reduction = G × (Bélády's repeat-miss reduction),
and Bélády's is 41.5 % (0.6B) / 40.2 % (8B) at B = 96.

## Where G and the equal-miss capacity are used, and their limits

The limits below apply to G and, where stated, to all three metrics.

1. **No absolute size (G).** G 0.28 can mean many or few saved misses depending on how far LRU is from Bélády. At B = 256 the gap is
   small and a large G may be a few misses. Always read G next to LRU's and Bélády's miss rates (given in every table note).
2. **Unstable when the denominator is small (G).** On a document or a budget where LRU is already close to Bélády, (LRU − Bélády)
   is small and G per document jumps; bootstrap CIs over documents widen. Pooled numbers are much more stable than per-document
   ones. The repeat-miss reduction has the same problem in milder form when LRU's repeat misses are few (large budgets).
3. **Negative values have no lower bound (all three).** G is bounded above by 1 (no causal policy beats Bélády) but not below: FIFO
   is −0.995 and a selected-only EMA −1.627 at B = 96. Averages of G over settings that include strongly negative rows are dominated
   by them; report medians or the rows themselves.
4. **Depend on LRU's tie rule (all three).** When several pages were last used on the same step, LRU must break ties; we evict the
   page that was a miss on that step first (replay convention). The hit-first rule makes LRU 1.8 % worse in repeat misses (0.6B,
   B = 96), which would raise every policy's reduction and G by about that much. The tie rule is stated in every table note.
5. **Depend on the allocation baseline (G).** For per-layer allocation or a global pool, "G against uniform anchors" uses Bélády with
   the same budget in every layer, which is not the optimum for the allocation; that G is then a miss reduction on G's scale, not a
   gap fraction. Against Bélády at the allocation's own budgets the held-out values are 35 % (0.6B) and 43 % (8B) instead of 40 % /
   52 % (E2). The repeat-miss reduction avoids this by using only LRU at equal total slots.
6. **Pooling sets the weights (all three).** Pooling sums misses over documents and layers, so long documents and layers with many
   misses weigh more. A mean of per-document values weighs every document equally and gives slightly different numbers. We always
   pool (sum first, then divide) and resample documents for CIs; per-document values are in the CSVs.
7. **Not time (all three).** A miss saved is a page transfer saved, not a proportional time saving: transfer is ≤ 12 % of a decode
   step on a PCIe 4 GPU at batch 32 and ≈ 0 at batch ≤ 8 (`docs/v3/e_systems.md`, B4, C1). Time effects are measured only with the
   end-to-end runs (phase 2: B5, C2, D2, D4).
8. **Two slot measures that must not be mixed** (section 8.3 #6). "The policy needs x % fewer slots than LRU to match LRU's misses"
   (EMA alone 4–5 %; with per-layer allocation 6–7 % at 96 slots and about 12 % at 128; 8B: 4.2 / 6.25 / 11.8 %) is the measure
   used in the text. "LRU needs y % more slots to match the policy" (EMA 5–6 %, allocation + EMA 8–10 % at 96 and 15.5 % (0.6B) /
   17.5 % (8B) at 128) answers a different question and gives larger numbers, because the miss curve flattens with more slots. In
   the second measure (`analysis_v3/d1_iso.py`) the EMA row's α is the **pooled best** on the dev documents (its option
   `ema_z:LODO` picks the α with the fewest pooled misses; it is not leave-one-out); only the allocation rows are LODO (section
   8.7 N9).
9. **Equal-miss capacity is interpolated** on the fine LRU grid (step 8 slots) and is undefined when the policy has fewer misses than
   LRU at the largest grid budget, or more than at the smallest. It is a property of LRU's miss curve as much as of the policy: where
   LRU's curve is flat, a small miss saving is worth many slots.

## Recompute

All three are computed by `analysis_v4/common.py` (`metrics`, `with_ci`) for the evidence-v4 tables; the equal-miss capacity by
`analysis_v2/s4_dev.py: iso_capacity` and `analysis_v3/d1_iso.py`.
