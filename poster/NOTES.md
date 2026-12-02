# NOTES: poster_demo r22 (continued), browser clip audit and fixes (task_1cb498c5dd62, 2026-12-01)

**Archive:** the pre-fix state is archived in `archive/r22_preclip/`.
**New tool:** `scripts/clip_audit.py` (headless Chromium). It checks viewports 1280×800, 1440×900, 1920×1080 and 2560×1440, plus print size (140 × 90 cm). For every text-bearing element it reports:
- scroll overflow;
- the bbox leaving its card or box ancestor;
- clipping by an overflow-hidden ancestor;
- sub/sup/italic/fraction glyph boxes leaving their line box;
- SVG text bboxes outside each figure's viewBox.

**Output:** `build/clip_audit.json` (before and after). Crops of every fixed spot before and after are in `build/clip_audit/` at 1280×800 and print, along with full-page screenshots for every view.

**Hits before the fix:**
- At 1280 / 1440 / 1920, the body-grid and column content overflowed by 2–8 px. Small text reflows differently at screen sizes, and `.poster { overflow: hidden }` clipped the bottom of the columns.
- Glyph boxes taller than their line box (descenders / ascenders), in five places:
  - title (line-height 1.05);
  - "MIT 6.5940" (1.0);
  - Card C headlines ("4–12% fewer KV-slot bytes", "Near LRU throughput on PCIe", "Simulated slow link …", 1.05);
  - Idea 1 grid ✓ cells and the legend's mini ✓ cell (12 / 9.5 mm cells, line-height 1);
  - the `.views` / `.vleg` containers (print).
- The "STEER" title span sat 1 px above the header box.
- `pool.svg`: the "4 layers" and "orange: layers missing more" labels extended below the viewBox.

**Fixes:**
- **Text rendering:** `text-rendering: geometricPrecision` and `text-size-adjust: 100%`.
- **Screen only:** `@media screen { .poster { height: auto; min-height: …; overflow: visible } }`, so a browser reflow grows the poster instead of clipping it. Print stays exactly 140 × 90 cm.
- **Line heights:** title 1.2, "MIT 6.5940" 1.25, Card C headlines 1.18, Conclusion numbers and emphasised numbers 1.15.
- **Idea 1 grid:** cells use `--fs-2`, line-height 1.2, `overflow: visible`, `flex: none`; mini legend cells are 10.5 mm at `--fs-1`. The legend items are inline-flex and may wrap.
- **Formula box:** more padding; equation line-height 1.5; fraction parts padded.
- **Header:** 1.5 mm top padding.
- **pool.svg:** the stack base was raised so its labels sit inside the viewBox.
- **Fitting the extra height:** flowchart 160 → 152 mm, ladder 114 → 98 mm, takeaway spacing 6 → 4 mm, QR 66% → 58% (still decodes).

**After:** 0 hits at all five sizes, and 0 SVG text outside the viewBox. The smallest print text is still 26.08 pt. Gates: preflight / style / measure / polish PASS; asset at the 34% cap PASS. Text and numbers are unchanged.

**Possible remaining cause:** if a viewer has a browser "minimum font size" setting, text at very small window widths is still enlarged by the browser. The grid now wraps rather than clipping in that case, but the layout will look denser. The PDF/PNG is the reference.

---

# NOTES: poster_demo r22, exact Motivation gap values (user, 2026-12-01)

**Archive:** r21 is archived in `archive/r21/`.

**Changes:**
- **Motivation figure:** the two "≈40%" labels now show the exact values, 41.5% (Qwen3 0.6B) and 40.2% (Qwen3 8B). Each is 1 − Bélády / LRU repeat misses at 96 slots/layer, where repeat = misses − compulsory from `data/curves.csv`. `make_figures.py` asserts these values and also still checks them against the main table's `repeat_drop`. The GAP_ABOUT assert (both models within ±2.5 of 40) is kept.
- **Punch line:** "Gap: the offline optimum avoids 41.5% / 40.2% of LRU's repeat misses." The values are generated and asserted in `build_html.py`, and the line still fits in the same three lines.
- Nothing else changed.

**Self-check:**
- **PDF:** 1 page, 140 × 90 cm.
- **Layout:** no overflow; measure PASS.
- **Gates:** preflight / style / polish PASS. The asset gate at the 34% cap PASSES; the default 28% row FAILs only on the old cap.
- **Label overlaps:** 0.
- **Smallest text:** 26.08 pt.

---

# NOTES: poster_demo r21, Evaluation Card A title (user, 2026-12-01)

**Archive:** r20 is archived in `archive/r20/`.

**Change:** the Card A title is now "STEER closes 23–28% of the miss gap between LRU and the offline optimum". The full approved title, with "(80–384 slots per layer)", wrapped to two lines at the title size (measured title height 124 px against a 51 px font). As instructed, the parenthetical moved into the existing caption line, which now starts "Range over 80–384 slots per layer; …". The title fits on one line (62 px). Nothing else changed.

**Self-check:**
- **PDF:** 1 page, 140 × 90 cm.
- **Layout:** no overflow; measure PASS.
- **Gates:** preflight / style / polish PASS. The asset gate at the 34% cap PASSES; the default 28% row FAILs only on the old cap.
- **Label overlaps:** 0.
- **Smallest text:** 26.08 pt.
- **Words:** HTML 699.

---

# NOTES: poster_demo r20, Conclusion takeaway 3 wording (2026-12-01)

**Archive:** r19 is archived in `archive/r19/`.

**Change:** "throughput within ±1% of LRU on PCIe 4.0" → "throughput −0.5% to +0.8% vs LRU on PCIe 4.0 (batch ≥ 16)". The values come from the same generated C3.2 range (clean batch ≥ 16 EMA point estimates) that Card C uses, so the two places are consistent. Card C row 2 already reads "−0.5% to +0.8% vs LRU (clean PCIe 4.0, RTX 6000 Ada, batch ≥ 16)" and is unchanged.

**Layout:** the longer line made column 4 overflow, so the spacing between takeaways went from 10 → 6 mm. Nothing else changed.

**Self-check:**
- **PDF:** 1 page, 140 × 90 cm.
- **Layout:** no overflow; measure PASS.
- **Gates:** preflight / style / polish PASS. The asset gate at the 34% cap PASSES; the default 28% row FAILs only on the old cap.
- **Label overlaps:** 0.
- **Smallest text:** 26.08 pt.

---

# NOTES: poster_demo r19, Conclusion column rewrite + Code & demo card (user-approved, 2026-12-01)

**Archive:** r18 is archived in `archive/r18/`.

| Item | Change |
|---|---|
| Column 4 header | "4 Takeaways" → **"4 Conclusion"** (same style as the other column headers), so the column number is not read as "4 takeaways". |
| Conclusion card | **Takeaways rewritten to the approved 3 items:** only the key phrase is bold, and the numbers are bold #D9542C (`--fs-6`, nowrap). The values come from scripts: "~11%" is the mean of the four EMA held-out values (10.9–11.6), asserted each within ±1 of 11; "up to 21%" is the max static allocation + EMA (21.4); 4–12% and +1.3–7.2% are the existing generated values; "±1%" is the approved text. **Layout:** the card is now the grow card, with wider spacing between items. |
| Code & demo | **Merged** "Open source" and "Demo video" into one card, "Code & demo": a single QR (66% width; still decodes) above the URL and "demo video: coming soon". **Removed:** the checklist ("✓ public repository", "✓ README", "… one-click script: in progress"; "one-click script: in progress" is no longer on the poster) and the dashed "coming soon" box. |
| Limits | Three approved bullets (two models / one selector / replay; Torch pool prototype 0.49–0.79× LRU; static allocation is prior work). |

**Wording note:** "throughput within ±1% of LRU on PCIe 4.0" is the approved text. PAPER_CLAIMS 不说的话 (statements to avoid) rule out "最多约 1%" ("at most about 1%") because small-batch intervals cannot exclude > 1%. The supporting numbers are the clean batch ≥ 16 point estimates, −0.5% to +0.8% (C3.2), which Evaluation C states with that scope.

**Self-check:**
- **PDF:** 1 page, 140 × 90 cm.
- **Layout:** no overflow; measure PASS.
- **Gates:** preflight / style / polish PASS. The asset gate at the 34% cap PASSES; the default 28% row FAILs only on the old cap.
- **Label overlaps:** 0.
- **Smallest text:** 26.08 pt.
- **QR:** decodes.
- **PDF text:** no banned words.
- **Words:** HTML 688.

---

# NOTES: poster_demo r18, wider Method column (user, 2026-12-01)

**Archive:** r17 is archived in `archive/r17/`.

**Column ratio:** `.body-grid` changed from 0.58 / 1.22 / 1.94 / 0.50 fr to **0.58 / 1.42 / 1.74 / 0.50 fr** (Method 388 → 452 mm; Evaluation 617 → 553 mm). This is the starting ratio from the request; no back-off was needed.

**Figure adjustments (no text or number changes):**
- **Evaluation figures:** redrawn at the new width. Main figure: y labels moved left (`left=0.1`). Ladder: 114 mm tall. Slow-link chart: the "No injected delay (filled)" note is now separate text plus a leader line at the top-left; the legend moved to the upper-right; ylim raised to 18.
- **Method figures:** using the extra width, the flowchart is now 160 mm tall (was 146) and the pool sketch 74 mm (was 62).

**Self-check:**
- **PDF:** 1 page, 140 × 90 cm.
- **Layout:** no overflow; measure PASS.
- **Gates:** preflight / style / polish PASS. The asset gate at the 34% cap PASSES (area ~32.4%); the default 28% row FAILs only on the old cap.
- **Label overlaps:** 0.
- **Smallest text:** 26.08 pt.

---

# NOTES: poster_demo r17, emphasis on the Card B result numbers (user, 2026-12-01)

**Archive:** r16 is archived in `archive/r16/`.

**Changes:**
- **Bullet 2:** "−16.5%" and "−21.4%" are now bold sans in #D9542C (sun) at 15.4 mm, which is 1.4 × the 11 mm bullet text, with both numbers styled the same. The line still fits on one line.
- **Ladder figure:** the "16.5 / 21.4" value label (static allocation + STEER row) is bold in the same #D9542C. Nothing else in the figure changed.

**Token note:** the style gate rejects em and calc font sizes, so I added one design token, `--fs-10` = 15.4 mm. The style gate passes, with a soft warning that the scale now has 10 steps instead of ≤ 9.

**Self-check:**
- **PDF:** 1 page, 140 × 90 cm.
- **Layout:** no overflow; measure PASS.
- **Gates:** preflight / style (warning only) / polish PASS. The asset gate at the 34% cap PASSES; the default 28% row FAILs only on the old cap.
- **Label overlaps:** 0.
- **Smallest text:** 26.08 pt.

---

# NOTES: poster_demo r16, Card B bullet 1 scope fix (2026-12-01)

**Archive:** r15 is archived in `archive/r15/`.

**Change:** Card B bullet 1 now reads "21/21 documents: every variant beats LRU on every unseen document it was tested on; STEER and static allocation + STEER on all three test sets (63 documents)." This resolves the r15 scope note: the power law and the pool were tested only on the third set. Nothing else changed.

**Self-check:**
- **PDF:** 1 page, 140 × 90 cm.
- **Layout:** no overflow; measure PASS.
- **Gates:** preflight / style / polish PASS. The asset gate at the 34% cap PASSES; the default 28% row FAILs only on the old cap.
- **Smallest text:** 26.08 pt.
- **Words:** HTML 665.

---

# NOTES: poster_demo r15, Card B bullets + minimum font (user, 2026-12-01)

**Archive:** r14 is archived in `archive/r14/`.

| Item | Change |
|---|---|
| Card B bullets | Now two equal bullets: "21/21 documents, every test set: on three test sets never used for tuning (63 documents), every variant beats LRU on every document." / "Miss reduction vs LRU: Qwen3 0.6B −16.5%, Qwen3 8B −21.4% (best: static per-layer allocation + STEER)." The 96% / 91% pool bullet and "variants, not additive" are removed. |
| Card B axis | x label: "repeat misses removed vs LRU (%) · 96 slots/layer · 95% intervals · 0.6B / 8B". "Test set 3" no longer appears anywhere on the poster (checked in the PDF text). The ladder figure is 124 mm tall (was 98), filling the freed space. |
| Minimum font | `--fs-1` 9 → 9.2 mm, so the smallest text (footer) is now 26.08 pt. |

**Scope note:** bullet 1 is the user's wording. In the evidence, STEER and static allocation + STEER were tested on all three test sets (21/21 each). The normalised power law and the global pool were tested only on the third set, where they are also 21/21 (C1.1, C4.2). So "every variant … on three test sets" is broader than the evidence for those two variants.

**Self-check:**
- **PDF:** 1 page, 140 × 90 cm.
- **Layout:** no overflow; measure PASS.
- **Gates:** preflight / style / polish PASS. The asset gate at the 34% cap PASSES; the default 28% row FAILs only on the old cap.
- **Label overlaps:** 0.
- **Smallest text:** 26.08 pt.
- **Words:** HTML 661.

---

# NOTES: poster_demo r14, Evaluation A/B restored to the r12 figures (user decision, 2026-12-01)

**Archive:** r13 (Gemini chart types) is archived as `archive/r13_rejected/`.
**Decision:** the user preferred the r12 look.

| Card | Change vs r12 |
|---|---|
| A | **Figure:** restored the r12 two-panel miss-rate curves and gap-closed strip. **Text:** the subtitle is removed, and the caption is cut to one scope line (14 tuning documents per model; 64 slots all tie; 8B at 512 = 42%, small absolute gap; InfLLM S4 description). **Legend clip fixed:** "InfLLM (re-impl.)" with tighter spacing, so it fits inside the figure. Panel y labels now on two lines so they don't collide. |
| B | **Figure:** restored the r12 variant ladder. Each row now shows one label "0.6B / 8B" (e.g. "11.4 / 11.1"), because the two separate labels overlapped at the lower figure height. The x label carries "Test set 3 · 95% intervals · each pair and label: 0.6B / 8B". **Text:** the 3-line caption is removed. **Added three equal bullets** (Gemini EVAL_AB wording, adapted): registered sets and 21/21; the pool captures 96% / 91% of static allocation's extra gain (variants, not additive); per-model Test set 3 reduction 16.3% (16.5%) / 20.5% (21.4%). The title is kept from r12. |

**Data / code:** the figure code for A and B is copied from `archive/r12/scripts/make_figures.py`. The 96% / 91% figures are read and asserted by `extract_data.py` from `criteria.json`.

**Self-check:**
- **PDF:** 1 page, 140 × 90 cm.
- **Layout:** no overflow; measure PASS.
- **Gates:** preflight / style / polish PASS. The asset gate at the 34% cap PASSES (area 30.8%); the default 28% row FAILs only on the old cap.
- **Label overlaps:** 0.
- **Smallest text:** 25.5 pt.
- **Words:** HTML 709.

---

# NOTES: poster_demo r13, Evaluation cards A and B redesigned (per `reviews/EVAL_AB_gemini.md`, 2026-12-01)

**Archive:** r12 is archived in `archive/r12/`.
**Plan:** Gemini proposed re-splitting the two cards rather than merging them. A covers Idea 1 across cache sizes; B covers unseen documents and the best cross-layer result. Card C is unchanged.

| Card | Change |
|---|---|
| A | **Title:** "STEER recovers 23–28% of the optimum–LRU gap across 80–384 slots/layer". **Figure:** the log-log miss-rate panel is replaced by a single row of two panels. Each slot budget 80–512 gets a full 0–100% grey "remaining gap" column with STEER's recovered share filled in orange-red and labelled. ARC / SIEVE / InfLLM (re-implemented) appear as small markers next to each column, near 0%. LRU (0%) is a solid line and Bélády (100%) a dashed line. 8B at 512 is drawn hatched and marked "42*". Data: `gap_closed.csv`. **Caption:** one line (asterisk note, 14 tuning documents, fixed traces, 64 slots tie, InfLLM S4 description). **Removed:** the subtitle, the markers/lines note, the gap-closed definition, and the LFU note. |
| B | **Title:** "On unseen documents, STEER + global pool cuts repeat misses by 16.3% / 20.5%". **Figure:** the variant ladder (including STEER alone, power law, and the Bélády segment) is replaced by two models × two bars: "STEER + global pool (ours)" and "Static allocation + STEER (prior-work alloc.)", with 95% intervals; model names sit on the y axis. **Text:** three equal 31 pt bullets (registered sets and 21/21; the pool captures 96% / 91% of static allocation's extra gain; per-model repeat-miss reduction). The old 3-line caption is removed. |

**Data:** the 96% / 91% figures are read from `results_v3/f3/{06b,8b}/criteria.json` (`p4_share_of_offline_gain`, budget 96) in `extract_data.py` and asserted. The B values come from `heldout.csv` (Test set 3 rows p4 / alloc_ema), with 21/21 asserted for every plotted bar.

**Departure from Gemini's plan:** the "*small absolute gap" leader annotation inside the 8B panel collided with the "42*" label, so the note moved to the caption.

**Self-check:**
- **PDF:** 1 page, 140 × 90 cm.
- **Layout:** no overflow; measure PASS.
- **Gates:** preflight / style / polish PASS. The asset gate at the 34% cap PASSES (figure area 30.4%); the default 28% row FAILs only on the old cap.
- **Label overlaps:** 0 in all figures.
- **Smallest text:** 25.5 pt.
- **QR:** decodes.
- **PDF text:** no banned words or internal codes.
- **Words:** HTML 719; PDF 946 tokens, 798 with letters.

---

# NOTES: poster_demo r12, Method text restructure (user request, 2026-12-01)

**Archive:** r11 is archived in `archive/r11/`.

| Item | Change |
|---|---|
| Flowchart | The slot label "reuses Quest scores (no new scoring)" now reads "reuses Quest scores". |
| Card 1 | Scope line removed (the user's decision; it carried Codex S5: replay for all policies, GPU timing only for fused LRU / STEER / Bélády / static allocation, pool in Torch). The Verified bar stays. |
| Idea 1 | **Formula box:** z_p is a stacked fraction (s_p − s_K)/(s_1 − s_K + 10⁻⁶), shown next to e_p := α·e_p + (1−α)·z_p. One symbol line follows: s_p, s_1, s_K with K = 64, and z_p = 0 at the cutoff. **Two bullets in the box:** "LRU knows only when a page was last selected." / "STEER knows how close the page is to the cutoff." The grid figure follows the box. **Legend:** "smoothed (EMA)" and "Schematic (not measured data)" removed; "blank = not visible to LRU" shortened to "blank = unseen by LRU". **Removed:** the old conclusion line and fine print; the z definition now lives in the box. |
| Idea 2 | **Formula on its own boxed line:** v_p = EMA(q_p) + β·m_layer, evict the lowest v across all layers. A symbol line explains q_p, m_layer and frozen β. **Then:** the pool figure, then "No offline per-layer curves needed. No matching design found in the work we searched." |
| Layout | The flowchart is 146 mm tall and the pool figure 62 mm (stacks re-spaced so the titles clear the columns). |

**Note:** with the schematic label and the scope line removed, nothing on the poster now says the Idea 1 grid is illustrative or states the GPU-timing scope. Both had been review items (Codex S5; the earlier schematic labelling).

Gates: preflight / style / measure / polish PASS; asset at the 34% cap PASS. Label-overlap check: 0. 1 page, 140 × 90 cm. HTML 685 words.

---

# NOTES: poster_demo r11, Motivation chart card (user request, 2026-12-01)

**Archive:** r10 is archived in `archive/r10/`.

| Item | Change |
|---|---|
| Title | "LRU, the baseline, leaves a large gap to the optimum" |
| Chart | **(The "STEER (ours)" bar was added, then removed at the user's request; the chart again shows the classical policies, LRU and Bélády.)** Originally: added a "STEER (ours)" bar (orange-red; score EMA, the STEER used throughout the poster) between LRU and Bélády, for both models. Values are from `main_hit.csv` at 96 slots/layer: 46 / 36 repeat misses per 1k accesses, against LRU 52 / 40 and Bélády 31 / 24. The STEER and Bélády values are printed inside their bars. **Gap brackets** now read "≈40%" instead of −41.5% / −40.2%; the value is rounded to the nearest 5, and the script asserts that both models are within ±2.5 of it. |
| Text | **Removed:** the caption ("Replay, 96 slots/layer, …") and "Repeat misses exclude first loads." **Punch line:** "Gap: the offline optimum avoids about 40% of LRU's repeat misses." |
| Layout | The motivation figure is 348 mm tall (was 312). Figure area is 33.84% (cap 34%), so column 1 keeps ~38 mm of empty space at the bottom. |

Gates: preflight / style / measure / polish PASS; asset at the 34% cap PASS. The label-overlap check finds 0 overlaps. 1 page, 140 × 90 cm. HTML 712 words.

---

# NOTES: poster_demo r10, overlap polish + filled column bottoms (2026-12-01, follow-up to task_9c3f3b6759cf)

**Archive:** r9 is archived in `archive/r9/`.
**New check:** `make_figures.py` now runs a label-overlap test on every figure: text-vs-text and text-vs-plotted-line bounding boxes, in display coordinates. Marker-only series are tested at their marker centres; strike-through lines are skipped as intentional. The result is written to `build/label_overlaps.json`. **All 6 figures now report 0 overlaps** (initially 20). Every column was also checked visually in zoomed crops (`build/crop_c1.png` … `crop_c4.png`).

**Overlaps fixed:**

| Where | Problem | Fix |
|---|---|---|
| Method flowchart | Two-line box labels touched each other (line spacing too tight) | Line height 10.4 → 11.6 mm |
| Main figure, block A | The two stacked y-axis labels collided; the "8B, 512 slots: 42%…" note overlapped the strip values 23 / 26 / 27 | Strip label set on two lines ("gap / closed (%)") and both labels pinned with `set_label_coords`. The 512 note moved into the A caption ("8B at 512 slots: 42%, small absolute gap", value generated from `gap_closed.csv`) |
| Block B ladder | Value pairs 11.4 / 11.1 and 13.3 / 12.8 overlapped | Figure height 99 → 128 mm; 0.6B and 8B labels nudged up and down |
| Small chart, block C | "No injected delay (filled)" overlapped an open marker and the legend; the legend overlapped the (52, 8) marker | Annotation moved to the top-left on three lines; legend moved to the empty lower-right area |
| Motivation | "−41.5% / −40.2%" ran over the LRU guide line and the 8B axis spine; "24" overlapped the LRU guide line; the two panels' tick labels "80" and "0" touched | Percent labels sit centred under the bracket; Bélády values are drawn in white inside their dark bars; the LRU guide line spans only the bar rows; wider gap between the panels |
| Open-source URL | The URL broke after "rank-", leaving "kv-cache" alone on its line | Break opportunity after "Wuhubing/" and non-breaking hyphens in "rank‑kv‑cache" (content unchanged) |

**Column bottoms:** filled by enlarging existing figures only (no new text). Motivation figure 252 → 312 mm, flowchart 146 → 163 mm, pool figure 72 → 78 mm, held-out ladder +29 mm. All four columns now end within ~7–11 mm of the bottom (the grow cards absorb the rest). Figure area is 33.25% (approved cap 34%).

**Unchanged:** card padding is one shared CSS value (`--pad`) for every card; I found no orphaned single words in the card titles.

**Self-check:**
- **PDF:** 1 page, 140 × 90 cm.
- **Layout:** no overflow; measure PASS.
- **Gates:** preflight / style / polish PASS. The asset gate at the 34% cap PASSES; the default run_gates asset row FAILs on the old 28% cap only.
- **Smallest text:** 25.5 pt.
- **QR:** decodes.
- **Words:** HTML 743; PDF 978 tokens, 824 with letters.

---

# NOTES: poster_demo r9, Idea 1 "What LRU sees / What STEER sees" grid (task_9c3f3b6759cf, 2026-12-01)

**Archive:** r8 is archived in `archive/r8/`.
**Brief:** implements option 1 of `reviews/EMA_VISUAL_gemini.md`, which the user chose.

| Item | Change |
|---|---|
| Idea 1 visual | **Built in pure HTML/CSS Grid, no image;** the r8 line-chart `ema.svg` is deleted. **Panels:** two side by side. Each has two pages × 5 cells (12 × 12 mm), then a dashed "cache full" divider, then the decision column, then the outcome line. **LRU panel:** only the selected cells are filled (deep mist blue + white ✓; A cell 3, B cell 1); the other cells are blank with a faint dashed outline. Decisions "keep" / "evict ×"; outcome "B picked: LRU miss × (PCIe fetch)". **STEER panel:** ✓ in the same cells; unselected cells are shaded with the cold → warm tokens (A: warm, warm, ✓, cool, cold; B: ✓ then warm ×4). Badges "EMA low" (cold) / "EMA high" (warm); decisions "evict" / "keep ✓"; outcome "STEER hit ✓". **Legend line:** "✓ selected (top-64)" · "blank = not visible to LRU" · "cold → warm = Quest score, smoothed (EMA)" · "Schematic (not measured data)". No numbers, axes or step indices. In both panels the 5th cell (just before cache full) is unselected for both pages. |
| Text | Removed the duplicated "LRU sees / STEER sees" lines. Kept the conclusion line and the fine print (full z with + 10⁻⁶; "Schematic of the idea; measured gains are in Evaluation."). |
| α glyph | α in the formula is now an upright sans α (`.alpha`); Charter italic α looked like "a". |
| Tokens | Added `--heat-warm` #F2A65A, `--heat-cool` #D5D9DB and `--heat-cold` #A9B6BE to the token block. All are palette colours; the style gate passes. |
| Figure area | 29.7% of the body (was 33.3%), because the Idea 1 visual is no longer an image. |

**Self-check:**
- **PDF:** 1 page, 140 × 90 cm.
- **Layout:** no overflow; measure PASS.
- **Gates:** preflight / style / polish PASS. The asset gate at the approved 34% cap PASSES; the default run_gates asset row FAILs on the old 28% cap only.
- **Smallest text:** 25.5 pt (the grid text is fs-2 = 27 pt).
- **QR:** decodes.
- **Words:** HTML 733; PDF 977 tokens, 823 with letters.

**Left:** column 1 still has ~65 mm of empty space at the bottom; column 2 now has ~34 mm. Both could be used to enlarge figures, since figure area is now 29.7%.

---

# NOTES: poster_demo r8, schematic EMA figure (task_bb67df59bcf5, 2026-12-01)

**Archive:** r7 is archived in `archive/r7/`.
**Brief:** the user found the r7 real-trace figure busy. `ema.svg` is now a hand-drawn schematic that makes one case: what EMA captures and LRU cannot.

| Item | Change |
|---|---|
| Figure (replaces the trace) | **Schematic (not measured data):** no tick values; axes read only "decode step →" and "normalized score z"; a dashed "selection cutoff (z = 0)". **Two smooth curves:** Page A (mist blue-grey) rises above the cutoff, then falls far below it; Page B (orange-red) hovers just below the cutoff and later crosses it. **Eviction moment:** one dotted line, "cache full: evict one". **Crossing:** marked "B returns: LRU × miss · STEER ✓ hit". About five labels in total, no numbers. `trace_example.json` is no longer used. |
| Card text | **Below the figure:** "LRU sees: A selected recently, B long ago → evicts B." / "STEER sees: A far below the cutoff, B just below it → evicts A." (from the manager's 2-line contrast, without step counts so they cannot be read as data). Then the kept conclusion line, and fine print with the full z (+ 10⁻⁶) and "Schematic of the idea; measured gains are in Evaluation." |
| Flowchart R3-S1/S2 | Already done in r7 (Reserve slots → Fetch; STEER box "refresh all cached pages; evict the lowest EMA among unselected pages"); kept. |
| Figure area | 33.3% (approved cap 34%); the schematic replaced the trace at a smaller height (90 mm). |

**Self-check:**
- **PDF:** 1 page, 140 × 90 cm.
- **Layout:** no overflow; measure PASS.
- **Gates:** preflight / style / polish PASS. The asset gate at the 34% cap PASSES; the default run_gates asset row FAILs on the old 28% cap only.
- **Smallest text:** 25.5 pt.
- **QR:** decodes.
- **Words:** HTML 699.

---

# NOTES: poster_demo r7, real-trace EMA figure + Codex round-3 flowchart fixes (task_8cc9a38f7938, 2026-12-01)

**Archive:** r6 is archived in `archive/r6/`.

| Item | Change |
|---|---|
| Idea 1 figure | **Replaced** `ema.svg` with a real trace from `poster/data/trace_example.json`, copied to `data/`. It is the same development-document trace the v3 poster used: gov_report/0708…, Qwen3-0.6B, layer 0, page 1071, B = 96, K = 64, α = 0.5. **Plotted:** z (grey) and the STEER EMA (orange) over steps 114–146, the z = 0 "selection cutoff", the step 129–138 span shaded "not in LRU's cache", "LRU evicts (not selected for a while)" at 129, and "selected again: LRU misses ×, STEER kept it → hit" at 138. **Checks:** all step numbers come from the json, and the script asserts each story element: LRU evicts at 129; the page is re-selected at 138 and not during 129–137; STEER keeps it resident through 129–138; no STEER eviction in that span; it is the only selection inside the displayed window. |
| Idea 1 text | Title kept, then one formula line, the figure, and the conclusion line "LRU sees only when a page was last selected; STEER sees how close it is to the cutoff." **Fine print:** the full z definition with + 10⁻⁶ (S3) and the v3 approved caption ("Illustrative: one page, one layer, one development document, selected to show LRU eviction followed by reuse within 16 steps while STEER retains the page."). **Removed:** the r6 bar sketch, the intuition line, and the C1.2 half-sentence (Takeaway 1 covers the point). |
| R3-S1 (Codex round 3) | **Flowchart order fixed:** 3 in GPU cache? → **4 reserve slots: evict if needed** (the "calls" arrow to the policy slot now leaves from step 4) → **5 fetch missing pages (PCIe)** → 6 sparse attention. This matches the implementation: slots are reserved before fetching (`gpu_bench_batch2.py` 524–540; `kvpolicy.simulate` 507–517). |
| R3-S2 (Codex round 3) | **STEER box:** now reads "STEER: refresh all cached pages; evict the lowest EMA among unselected pages" (the update set is all cached pages; the eviction set is unselected cached pages). |
| Codex round-3 optional deletions | O1 (all-miss sentence) was already removed in r6. O2–O5 were not taken: they remove evidence or the Motivation punch line, and they were not needed for space. |
| Layout | **Widths:** column 1 0.68 → 0.58 fr and column 2 1.12 → 1.22 fr (216 → 184 mm and 356 → 388 mm), so the trace figure and flowchart get room. Column 1 still has ~65 mm of empty space at the bottom. **Heights:** main figure 162 → 152 mm and pool figure 72 mm. **Figure area:** 33.3% (approved cap 34%). **Motivation x label:** shortened to "repeat misses / 1k accesses" to fit the narrower column. |

**Word counts:**
- **Whole poster:** HTML 693; PDF text 975 tokens, of which **809** contain letters.
- **Method column:** the HTML text is about the same as r6 (the conclusion line replaces the intuition line). The trace figure has more labels than the r6 sketch.

**Self-check:**
- **PDF:** 1 page, 140 × 90 cm.
- **Layout:** no overflow; measure PASS.
- **Gates:** preflight / style / polish PASS. The asset gate at the approved 34% cap PASSES (warning: area 33.3% against the advisory band). The default run_gates asset row still reads FAIL, but only on the old 28% cap.
- **Smallest text:** 25.5 pt.
- **QR:** decodes.
- **PDF text:** no banned words or internal codes.

---

# NOTES: poster_demo r6, Method "less is more" (task_2079263dc82f, 2026-12-01)

**Archive:** r5 is archived in `archive/r5/`.
**Brief:** the user found the r5 "Illustrative step" table unclear and Idea 2 hard to read. Idea 1 and Idea 2 now each explain only what the EMA is and what the pool is.

| Item | Change |
|---|---|
| Idea 1 | **Title:** "Idea 1 · EMA score tracks each page's distance to the selection cutoff". This is the manager's shorter fallback title; the long one would take three lines. **Below the title:** one line (z relative to the top-K cutoff; the EMA adds short-term memory; every cached page is updated; the lowest is evicted), then one formula line, e_p := α·e_p + (1 − α)·z_p. **Figure:** `ema.svg`, six cached pages as bars, the lowest in orange-red ("STEER evicts"), with the note "LRU drops the oldest pick" and "(illustrative)". **Fine print:** the full z definition with + 10⁻⁶ (S3) and a half-sentence ablation (C1.2). **Removed:** the A/B/C table. |
| Idea 2 | **Title:** "Idea 2 · one shared slot pool across layers"; the user's one-line intuition sits below it. **Figure:** `pool.svg`, fixed per-layer budgets (equal columns) → one shared pool (unequal columns; orange = layers missing more). **Fine print:** v = EMA(q) + β·m with q, m, β frozen, no offline curves (S2), and a shortened search caveat. **Removed:** the Layer ℓ1 / ℓ2 → shared-pool box diagram. |
| Card 1 | Unchanged apart from the height: 146 mm; the S5 scope line stays. |
| Other trims | **Motivation:** the all-miss 0.41–0.42× sentence is removed (the brief allowed at most one small line, and it was the longest scope sentence). **Other cards:** wording tightened in the A / B captions, block C rows 1–2, Takeaway 1 and Limits. |
| Figure area | Two new SVGs were added under the 34% cap (approved 2026-12-01). The main figure is 162 mm tall and the motivation figure 288 mm. Total area is 33.95% (cap 34%). |

**Word counts:**
- **Method column:** **before (r5) 347** (HTML 288 + diagram 59) → **after (r6) 301** (HTML 215 + diagram / EMA / pool labels 86). HTML text in the column fell by 73 words; the two new mini-figures add about 33 label words.
- **Whole poster:** HTML 692 + figure text 267 ≈ **959** tokens. **Excluding purely numeric tokens** (tick labels, bar values): the PDF text has **801** words with letters. That meets the ≤ ~850 target only on the letters-only count.

**Self-check:**
- **PDF:** 1 page, 140 × 90 cm.
- **Layout:** no overflow; measure PASS.
- **Gates:** preflight / style / polish PASS. The asset gate at the approved 34% cap PASSES with warnings (area 33.95% against the advisory 14–22% band). The default `run_gates` asset row still reads FAIL, but only on the old 28% cap.
- **Smallest text:** 25.5 pt.
- **QR:** decodes.
- **PDF text:** no banned words; no "predicts future access" wording.

**Open item:** column 1 now has ~70 mm of empty space at the bottom of the motivation card. The figure cannot grow, because total figure area is at the 34% cap.

---

# NOTES: poster_demo r5, Method restructure (same task, 2026-12-01)

**Archive:** r4 (R2-S1–S4 fixes, Method untouched) is archived in `archive/r4/`.
**Brief:** the Method restructure follows `reviews/METHOD_PLAN_gemini.md` as amended by the manager's message.
**Figure-area cap: the user approved, on 2026-12-01, raising the ARIS asset gate's total figure-area hard cap from 28% to 34%.** `build.sh` therefore also runs `asset_check.py --max-total-area 0.34`, written to `build/asset_check_cap34.json`; that run is the one that counts for the area check. The default `run_gates.py` asset row still shows FAIL, but only on the 28% default cap; every other gate (preflight, style, measure, polish) passes unchanged.

## Changes

| Item | Change |
|---|---|
| Column 2 → three cards | **Card 1:** the flowchart. The STEER box now reads "STEER: evict lowest / Quest-score EMA / (all cached pages)"; the "optional pool" line is gone; the figure is 148 mm tall (was 180). Below it are a Verified bar (607/607 · synchronous fused kernel (overlap off) bit-identical · one state number per page, two double-buffered) and a one-line S5 scope note. **Removed:** the Baselines table card and the "Eviction changes only…" card. |
| Card 2 (Idea 1) | **Equations:** three steps with a real fraction bar (HTML/CSS): Normalise / Update all cached pages / Evict (lowest e among unselected cached pages; a new page starts at z). **Below them:** a symbol note; an HTML/CSS table titled **"Illustrative step (not measured)"** (A selected and kept, B evicted by STEER, C evicted by LRU); a one-line ablation note in the C1.2/C1.3 wording, compressed as in Codex O4. I used ":=" instead of "←" (font coverage, as in v3). |
| Card 3 (Idea 2) | **Formula:** v_{ℓ,p} = EMA(q_{ℓ,p}) + β·m_ℓ; evict the lowest v across layers, with a symbol note (q, m, β frozen, EMA weight 0.5). **Flow:** an HTML/CSS diagram, calm layer and busy layer → shared L·B pool. **Last line:** the online / no-offline-curves statement and the S2 search caveat. |
| Re-implementation note | It is now in the column-3 block-A legend, "LFU, ARC, SIEVE, InfLLM (re-implemented)", with the S4 detail in the A caption. **Departure:** the manager's message said "InfLLM, ArkVale (re-implemented)", but ArkVale is not plotted in block A, so naming it there would misdescribe the figure. I left it out; ArkVale no longer appears on the poster. |
| Gemini items not adopted | (a) a `$ python demo/reproduce.py` command line and a Demo screenshot card: no such script exists, and Open source / Demo content is frozen. (b) Re-adding a "fixed-trace replay" Limits line: removed in r4 under Codex O5; the scope is in the Method note. (c) Dropping "regression estimate" from the PCIe row: S8 requires it. |
| Column 4 whitespace | QR width 78% → 58% (it still decodes from a 60-dpi PDF render). The Demo card now grows to fill the column (size only; text unchanged). The Limits card is no longer the grow card. Column widths are now 216 / 356 / **617** / 159 mm; column 3 widened under the 34% cap, and its main figure is 192 mm tall. |
| Text trims (Gemini §5, scope-safe subset) | Header subtitle; column-1 steps and caption; A caption; block-C rows 1–2; Takeaways; Limits; footer "Draft." removed. |

## Self-check (r5)

| Item | Result |
|---|---|
| PDF | 1 page, 140.000 × 90.000 cm |
| Overflow | none; column bottoms level (measure gate PASS) |
| Gates | preflight / style / measure / polish PASS. Asset gate at the approved 34% cap: PASS with warnings — total figure area 30.6% (advisory band 14–22%) and the main figure 11.2% of the body (advisory per-figure 4–8%, warn > 10%). |
| Smallest text | 25.5 pt (footer); equation subscripts ≥ 25.5 pt (sub/sup at 0.92 em in the symbol notes) |
| Words | **HTML 793 + figure text 234 ≈ 1030.** The cuts removed ~90 words, but the Idea 1 and Idea 2 cards (equations, symbol notes, illustrative table, flow) added about as many. This is still above the ~750 target. |
| QR | decodes |
| PDF text | no banned words or internal codes; ArkVale is not mislabelled |

---

# NOTES: poster_demo r4, Codex round-2 fixes (task_0ccf97047d4b, 2026-12-01)

**Archive:** r3 is archived unchanged in `archive/r3/`.
**Brief:** apply the four substantive items in `reviews/POSTER_DEMO_round2.md` (R2-S1–S4) with their minimal fixes, plus the optional de-duplications O1–O5 that do not touch column 2.
**Column 2 (Method):** not touched, because the user is restructuring it.

| Item | Change |
|---|---|
| R2-S1 | **Block A title:** "STEER closes 23–28% of the gap at 80–384 slots per layer". The range is computed from `gap_closed.csv` and asserted in `build_html.py`. **Subtitle:** "Miss rate ↓; gap closed ↑ · 14 tuning documents per model" ("lower is better" and "hit rate = 1 − miss rate" removed). **Strip note:** "8B, 512 slots: 42%; small absolute gap". **Caption:** "At 64 slots all policies tie; gap closed is undefined." I chose the 23–28% version of the title, as the task asked. |
| R2-S2 | The two grey colour swatches are removed from the block-B figure. The caption now starts "Each pair: Qwen3 0.6B above, Qwen3 8B below." |
| R2-S3 | No mean line. Each model has its own short solid reference segment at 40.6 (0.6B) and 40.1 (8B), next to its bar, labelled "Bélády: 40.6% (0.6B), 40.1% (8B)". |
| R2-S4 | **Axes:** the small chart's y axis reads "Throughput gain vs LRU (%)". **Labels:** a scope label above it reads "Qwen3 0.6B · batch 32 · original fused kernel"; the filled points are labelled "No injected delay (filled)" with a leader line; the band is labelled "Simulated slow link (open)". |
| O3 (column 1) | Punch line: "Bélády removes 41.5% / 40.2% of repeat misses vs LRU.", followed by "Repeat misses exclude first loads." The punch line font went up one step to use the freed space. |
| O5 (columns 3–4) | Removed the first Limits item (fixed-trace / two-model scope, already stated in the Method caption and Evaluation captions), "in our tested setting" in Takeaway 1, and the duplicated +1.3–7.2% in the slow-link body. The Limits pool sentence now says "(CPU contention may slow it further)". |
| O2 (column 3 part only) | Dropped "the pool runs in Torch only" from the Evaluation footnote. The 96-slot / shared-GPU-microbenchmark timing stays in that footnote, because column 2 cannot change this round. |
| O1, O4 | **Not applied:** both concern column 2 (Method caption / table note and the two What's-new items). They wait for the Method restructure. |
| Column 4 whitespace | Takeaway findings are now one step larger (13 mm) with more spacing. Column 4's empty space at the bottom went from ~85 to ~57 mm. Widening column 3 to absorb it broke the 28% figure-area hard cap, so I reverted that. |

**Self-check:**
- **PDF:** 1 page, 140.000 × 90.000 cm.
- **Layout:** no overflow; column bottoms level.
- **ARIS gates:** all 5 PASS. Figure area is 27.9% (I shrank the slow-link chart to 130 mm so the motivation figure could grow to 236 mm).
- **Smallest text:** 25.5 pt (footer).
- **QR:** decodes.
- **PDF text:** no banned words, internal codes, "about a quarter" or "every cache size". The only "first" is "first loads".
- **Words:** HTML 757 + figure text 247 ≈ **1000** (r3 ≈ 1020).

---

# NOTES: poster_demo r3, Method diagram rework (task_1b6c2eb443b8, 2026-12-01)

**Archive:** r2 is archived unchanged in `archive/r2/`. r1 is still in `archive/r1/`.
**Brief:** the user's feedback on the Method architecture diagram:
1. Make it a real flowchart of one decode step.
2. Show that we replaced LRU, as a swappable slot.
3. Cut text where needed, toward ~750 words, while keeping the core of the Codex scope notes and the S5 GPU-timing line.

## Changes

| Request | What changed |
|---|---|
| ① Flowchart of one decode step | `system.svg` redrawn as a snake flowchart: 1 Quest scores every page → 2 select top-64 → 3 in GPU cache? (hit: use it) → 4 miss: fetch from CPU (PCIe) → 5 cache full: evict a page → 6 sparse attention on the 64 pages → "next step" back to 1. All nodes are mist blue-grey; step 5 has a darker outline because it calls the slot. |
| ② "We replaced LRU" | **Slot:** step 5 "calls" a dashed eviction-policy slot. In it, "LRU: evict least recently selected" is in a grey box, struck through line by line (measured text extents). STEER is the only orange-red (sun) box: "STEER: evict the lowest EMA of current Quest scores, refreshed for every cached page". A sun arrow labelled "replaces" points from LRU to STEER. **Same scores:** a sun arrow runs from step 1 down the left margin into STEER, labelled "reuses the same scores (no new scoring)". **Pool:** a small grey note inside the STEER box, "optional: one pool shared across layers", so it does not compete with STEER. Card title: "One decode step: we swap only the eviction policy". |
| ③ Text cuts / scope kept | **Scope caption:** merged into one line under the figure: "The rest of the system is unchanged. Scope: all policies are compared by replay on fixed Quest traces; GPU timing covers fused LRU, STEER, Bélády and static allocation; the pool runs in Torch; the rest are replay only." (S5 core kept.) **Comparison table:** its LRU and STEER rows duplicated the diagram, so the table is now "Baselines: rules re-implemented on our traces" (LFU, InfLLM per S4, ArkVale, "not the original systems"). **Dropped repetitions:** the What's-new #1 sentence repeating the diagram; the "No new scoring / small state" bullet (now carried by the diagram label); the ≈14 → 4.4 µs from the Method kernel bullet (the S6 timing and its conditions stay in the column-3 footnote). **Shortened:** the all-miss scope (still: 0.6B, 24K/32K, 96 slots/layer, batch 14, contended host), What's new #2 (S2 core kept: percentile EMA + β × layer miss rate, β frozen, online, no offline curves, "specific design" search caveat) and the column-3 bridge line. |
| Palette | Mist blue-grey system nodes; sun orange-red only for STEER, the "replaces" arrow, and the reuse arrow/label; LRU grey with strike-through. |

## Self-check (r3)

| Item | Result |
|---|---|
| PDF | 1 page, 140.000 × 90.000 cm |
| Overflow | none; column bottoms level |
| ARIS gates | all 5 **PASS**. The first attempt failed the asset gate's 28% figure-area hard cap (28.6%); I shrank the motivation figure by 23 mm and the diagram to 180 mm tall. Figure area is now 27.9% of the body, above the advisory 14–22% band (a warning, not a failure). |
| Smallest text | HTML 25.5 pt (footer); all figure text 26 pt |
| Figure print scale | 0.9998–1.0001 |
| Words | **HTML 771 + figure text 249 ≈ 1020** (r2 ≈ 1030). HTML text went down by 47 words, but the flowchart adds about 33 words of labels. Reaching ~750 would need cutting review-required scope text or whole cards. |
| QR | decodes |
| PDF text | no banned words or internal codes |

**Unused space:** columns 2 and 4 now have about 40 mm and 85 mm of empty space at the bottom (the grow cards absorb it). It was not reused for figures, because of the area cap.

---

# NOTES: poster_demo r2 (task_abd177496c1c, 2026-12-01)

**Brief:** r2 follows the manager's consolidated list `.aris/workers/poster_demo_r2_instructions.md`. That list merges the Codex round-1 review (S1–S11, O1–O4), the Gemini scorecard review and `reports/poster_eval_plan.md`; where they conflicted, I followed the list. I worked from the list and from the Codex review and eval-plan text it cites. I did not re-read the Gemini review separately.
**Archive:** r1 is archived unchanged in `archive/r1/` (HTML, PDF, PNG, scripts, data, figures, NOTES, CLAIM_MAP, build).
**Not changed:** the Open source and Demo video cards are unchanged, as instructed.
**Not touched:** PAPER_CLAIMS, the evidence repo. Nothing was pushed, no ssh, no GPU.

## r2 change table

| Item | Source | Where it changed |
|---|---|---|
| Data source → commit c720730 | list "数据来源更新" (data-source update) | `extract_curves.py` now reads `results_v4/extra_replay_poster/*` with `git show c720730:` into `build/extra_c720730/` and asserts that the decompressed bytes equal the `data/extra_replay/` copies. The `source` tag is now `extra-replay-poster@c720730`; CLAIM_MAP says "new presentation: tuning-document replay, commit c720730". |
| 1 Conclusion-sentence card titles | list 1, 16 | Every card title is now a plain-English statement (e.g. "Every cache miss costs a PCIe fetch", "LRU leaves a large gap to the offline optimum"). |
| 2 Figure vs punch line consistency | list 2 | **Chose to redraw the figure as repeat misses per 1,000 page accesses** (first loads removed). The bar lengths LRU → Bélády now show the −41.5% / −40.2% directly, and the bracket is labelled with that number. The punch line also says "Excluding unavoidable first loads". **Why:** keeping total miss rate with a repeat-miss caption still left the bar ratio (3.9 / 6.0 ≈ −36%) different from the quoted −41.5%; with the redraw, every number on the card refers to the same quantity. The script asserts that the bar ratio equals the CSV's `repeat_drop`. |
| 3 all-miss sentence with S10 scope | list 3, S10 | Now a small support sentence under step 4, with Qwen3 0.6B, 24K/32K, 96 slots/layer, batch 14 and the CPU-contended host. |
| 4 Architecture diagram + scope line | list 4, S5 | `system.svg` redrawn: CPU full KV → PCIe on miss → GPU {Quest scores/selects 64 → page cache; STEER (only orange box) uses the same scores, evicts lowest; dashed optional global pool}. The caption gives the S5 scope: replay for all policies; GPU timing only for fused LRU / STEER / Bélády / static allocation; pool in Torch; the rest replay only. |
| 5 What's new #1: +10⁻⁶ and the ablation sentence | list 5, S3, C1.2/C1.3 | The formula now has + 10⁻⁶. The refresh-ablation figure is deleted and replaced by one sentence (B96, "~90%", no "must" and no "16 is enough"). |
| 6 What's new #2: pool mechanism | list 6, S2 | Within-layer score-percentile EMA + β × layer moving miss rate; β tuned on development documents and frozen; online; no offline curves; the "specific design" search caveat. |
| 7 Comparison table | list 7, S4 | "(our port)" removed. InfLLM now reads "softmax of Quest scores on selected pages; residents decay", with the small line "re-implemented on our traces, not the original systems" below the table. |
| 8 Technical soundness | list 8, S6 | "v1" removed. Kernel line: synchronous mode (overlap off), bit-identical to the original kernel in tests, ≈14 → ≈4.4 µs/layer. The 96-slot and shared-GPU-microbenchmark conditions are in the column-3 footnote. The 64/64 line moved to the top of Evaluation block C. |
| 9 Block A main figure + gap-closed strip | list 9, plan ③A/⑥1 | Only LRU, STEER, Bélády and one grey entry (LFU, ARC, SIEVE, InfLLM port); the static-allocation and power-law lines were removed. Each model now has a "gap closed (%)" strip, computed from `curves.csv` → `data/gap_closed.csv`: no B64, no LFU, and 8B B512 drawn with "small gap, noisy ratio". The title, subtitle and one caption sentence (with "lines are visual guides", O3) are per the plan. |
| 10 Block B ladder | list 10, plan ③B/⑥2 | `heldout.svg` redrawn as a horizontal ladder on Test set 3 (both models): STEER → + normalised power law → + global pool → + static per-layer allocation. Bélády is a dashed reference line with 40.6 / 40.1, and values sit at the bar ends. The caption gives "registered before evaluation; 96 slots/layer; 95% intervals; variants, not additive" plus the other two sets (11.6 / 10.9; 16.6 / 21.0; 21/21). There are no v1/v3 labels on the poster. |
| 11 Block C | list 11, S6/S8/S9, O1/O4, plan ③C/⑥4 | **Order:** bridge 64/64 at the top. Left column has three tiers: the only large sun-coloured text is "4–12% fewer KV-slot bytes" (O4 wording), then the medium headings "Near LRU throughput on PCIe" (S8) and "Simulated slow link: +1.3–7.2%" (S9; the label is part of the heading). **New small chart** `slowlink.svg`: fetch share vs throughput gain; filled = plain PCIe 0.6B batch 32 (C3.3), open = simulated slow link (C3.4); 15–72% shaded and labelled; no formula curve. **Footnote:** overhead, worded per S6. |
| 12 Refresh card deleted | list 12 | `refresh.svg` removed (its data stays in `data/refresh.csv` for the Method sentence). |
| 13 Takeaway #1 | list 13, S1 | Text replaced with S1's sentence. |
| 14 Limits pool throughput | list 14, S11 | "The Torch pool reached 0.49–0.79× LRU throughput in four tested configurations (CPU contention may add to this); no fused pool kernel yet." The internal run code was dropped. |
| 15 Open source / Demo | list 15 | Unchanged. |
| 16 Global: plain titles, trimmed text, no internal codes, darker headers, colour semantics | list 16 | **Codes:** v1 / v3 / B96 / G / LODO no longer appear in the PDF text (checked with a grep of the PDF). **Header bars:** `--accent-deep` #34444E, white text ≈ 10:1. **Colours:** sun = STEER; warm orange = static alloc. + STEER; hatched warm orange = pool; mist blue = LRU; deep blue-grey dashed = Bélády. **Type scale** (needed to fit the added scope text): body 12 → 11 mm (31 pt), card titles 15 → 13.5 mm, card padding 9 → 7 mm. **Column widths:** 216 / 356 / **579** / 197 mm. |
| 17 S7 | list 17 | Disappears: static allocation is no longer plotted at B256 anywhere. In block B it is the B96 test-set value only. |
| S1–S11 | Codex round 1 | S1 → Takeaway 1; S2 → What's new 2; S3 → formula; S4 → table; S5 → diagram caption; S6 → kernel bullet + footnote; S7 → removed with the allocation line; S8 → block C row 2; S9 → block C row 3; S10 → Motivation step 4; S11 → Limits. |
| O1–O4 | Codex optional | O1: one large headline, two medium rows, label merged into the heading. O2: not adopted; the classical bars stay as evidence that LRU is a strong baseline. O3: "lines are visual guides". O4: "No more misses than LRU on 14 tuning documents … LRU reference 96/128 slots/layer". |
| N1 / N2 | Codex "narrow" items | Pool positive result and power law on the test set now appear in block B (16.3 / 20.5; 13.3 / 12.8). |

## r2 self-check

| Item | Result |
|---|---|
| PDF | 1 page, 140.000 × 90.000 cm |
| Overflow | none; all four columns end level (ARIS measure spread 0.00 px; footer gap 34 px; intercard gap 30 px) |
| ARIS gates (`data/tokens_monet.json`) | preflight / style / asset / measure / polish all **PASS**. Total figure area 26.3% of the body, above the asset gate's advisory 14–22% band (warning only). |
| Smallest text | HTML 25.5 pt (footer); figures 26 pt; body text 31 pt |
| Figure print scale | 0.9998–1.0002 for all 5 figures |
| Words | **HTML 818 + figure text 216 ≈ 1030.** The target of ≈750 is **not met**. r1 was ≈990: I cut about 25% of the r1 wording, but the scope text the review required (S2, S5, S6, S8–S11, all-miss scope, the ablation sentence, the second-set sentence, the bridge, the footnote) added back roughly as much. Further cuts would need to remove review-required qualifiers; the manager can decide which. |
| Caption length | every caption is ≤ 2 lines |
| QR | still decodes to `https://github.com/Wuhubing/rank-kv-cache` from a 60-dpi render of the PDF |
| Banned words / internal codes in PDF text | none (faster, speedup, free, zero, novel, "first "; v1, v3, B96, LODO, " G ") |

## Open items after r2

1. **Word count:** ≈1030, above the 750 target (see above).
2. **Block B uses only Test set 3 in the figure;** the other two sets are one caption sentence (the plan's trade-off).
3. **Block A title:** "about a quarter at every cache size" is a summary of 23–28% from 80 to 384 slots. 8B at 512 is 42% and is flagged on the plot.
4. **Kernel numbers:** ≈14 → ≈4.4 µs/layer are still a text quote from C4.4, not script-generated.

---

The sections below describe r1 (superseded where the table above says so).

# NOTES: poster_demo, a four-column STEER poster draft (task_fb034c6c1c57, 2026-12-01)

**What this is:** a separate static HTML draft, built from the user's new four-column plan to check layout and content.
**What was not touched:** the v3 poster (`../poster/`), `PAPER_CLAIMS.md` and the evidence repo were not modified. No ssh, no GPU, nothing pushed or uploaded.
**Repository check:** the only network use was one read-only `gh api` call, to confirm the repository is public and has a README.
**Data used:** only summarised CSV/JSON files and per-document × per-layer miss-count tables. No held-out traces or raw traces were opened.
**Not done (per the brief):** the interactive simulator and the demo video.

## Files

| Path | What |
|---|---|
| `poster_demo.html` | Single-file draft. Figures are under `figs/*.svg` (vector, text kept as text). In print it is 140 × 90 cm; on screen it scales to the window width. |
| `poster_demo.pdf` / `poster_demo.png` | Headless Chromium print render: 1 page, exactly 140.000 × 90.000 cm (MediaBox cropped). The PNG is 4480 × 2880. |
| `scripts/extract_data.py` | Writes `data/*.csv` and `data/numbers.json` from `git show e70636c:…`. Every value is asserted against the number PAPER_CLAIMS states. |
| `scripts/extract_curves.py` | Writes `data/curves.csv`: miss / hit rate vs slots/layer on tuning documents. It reuses `analysis_v4.main_table.load_06b/load_8b` and `cell()` from the clean e70636c worktree, so the override order and the LODO α rule match the main table. It asserts equality with `main_table_B96/B128.csv`. It also adds the manager's uncommitted replays in `data/extra_replay/` (see §2) after the committed tables, and tags those rows `uncommitted` in the `source` column. |
| `data/extra_replay/` | Manager-run replays on wulab2 (checkout 941f121, analysis code identical to e70636c), not committed: `replay_8b_budgets.csv.gz`, `b1_budgets_06b.csv`, `b1_budgets_8b.csv`, `provenance.json`. |
| `data/tokens_monet.json` | Palette token pack for the ARIS style gate (see §6). |
| `scripts/make_figures.py` | Draws the 5 figures and the QR code. Figures are drawn at the laid-out width (`data/fig_widths.json`), so the print scale is 1.000 ± 0.0003. |
| `scripts/_head.html`, `_body.html`, `build_html.py` | The HTML template. `_head.html` holds the design tokens ("Impression, Sunrise" palette since 2026-12-01; §6). `build_html.py` fills every `{{number}}` from `numbers.json` and fails if a placeholder is left. |
| `scripts/render_check.py` | Print-emulation layout check: overflow, column bottoms, figure scale, minimum font size, word count. It also exports the PDF and PNG. |
| `scripts/make_manifest.py`, `FIGURE_MANIFEST.json` | Figure provenance for the ARIS asset gate. |
| `scripts/build.sh` | Full rebuild, including the ARIS `run_gates.py`. Uses the venv `.venv/` inside this directory (matplotlib, playwright, pymupdf, segno, opencv). |
| `build/` | `selfcheck.json`, `GATE_REPORT.json`, preview PNGs, crops. |

Rebuild: `bash scripts/build.sh`

## 1. What is in each column

1. **Motivation.**
   - A 4-step setup list: Quest picks 64 pages, KV lives on the CPU, a miss means a PCIe fetch, eviction decides how many fetches happen.
   - **One figure**: miss rate at B96 for FIFO / LFU / LRU-2 / SIEVE / ARC / LRU / Bélády, with a warm-glow "gap" bracket between Bélády and LRU.
   - Punch line: Bélády has 41.5% / 40.2% fewer repeat misses than LRU, and that gap is the reason to study eviction.
   - The "fetching costs time" line (all-miss runs at 0.41–0.42× LRU) is one small grey sentence, with no figure, as the user decided.
2. **Method.**
   - System diagram: collect → replay → plug in (one interface) → time on the fused kernel.
   - Signal-comparison table: LRU, LFU, InfLLM port, ArkVale port, STEER.
   - **What's new** box with exactly two items: refreshing unselected pages with the current score EMA, plus the formulas; and the global pool across layers, worded at conclusion-4 strength.
   - A separate "Technical soundness" card (not in the What's-new box): 607/607 token-identical runs (C2.1), the fused exact kernel at ≈ ⅓ of v1 overhead, no new scoring, and GPU = simulator 64/64.
3. **Evaluation (widest column, 550 mm of 1372 mm).**
   - Main figure: miss rate (log axis) vs slots per layer, two equal panels (0.6B, 8B), 8 budgets each (64–512). Static alloc. + STEER only at 80/96/128/256.
   - Secondary panels: the registered test sets (final_tests, B96) and the refresh-rule ablation (C1.2–C1.3).
   - Bold takeaway box "What the fewer misses buy", with three rows in the order the user asked for (see §3).
4. **Takeaways + open source.**
   - 3 findings, from conclusions 1, 4 and 3.
   - QR code (verified), public ✓, README ✓ (verified with `gh api`), "one-click script: in progress".
   - Demo video "coming soon" placeholder.
   - A 3-line Limits card.
   - Header authors (user-supplied, order copied): Jiayu Li, Mingxi Wang, Weibing Wang, Xiaoyang Wu, Xihang Yu; second line "Advised by Ruidong Wu". No affiliations, emails or marks.

## 2. Figures: data and trade-offs

- **Hit rate = 1 − miss rate** (the main figure now plots miss rate; see below). `miss_rate` = all misses / all page accesses, pooled over documents and layers. It includes first loads, which are the same for every policy. PAPER_CLAIMS uses repeat-miss reduction = (LRU repeat misses − policy repeat misses) / LRU repeat misses, with repeat = all − first. Hit-rate differences therefore look much smaller than the repeat-miss reductions. Example at 0.6B B96: LRU 93.96% vs STEER 94.57% hit rate, which is the same data as an 11.6% repeat-miss reduction.
- **Main figure (`main.svg`, one SVG with two panels).** The first draft had only B96/B128, then 0.6B at 8 budgets and 8B at 4. The final version has both models at 8 budgets, after the manager's extra replays (messages of 2026-12-01).
  - **What is drawn (both models):** LRU, LFU, ARC, SIEVE, InfLLM port, STEER, STEER + normalised power law, and Bélády at 64 / 80 / 96 / 128 / 192 / 256 / 384 / 512. Static alloc. + STEER is drawn at 80 / 96 / 128 / 256 only, because that is all the committed c4 summaries contain. Markers are only measured points. The straight segments join measured budgets; nothing is interpolated.
  - **Sources and merging:**
    - Committed tables are read first, through `analysis_v4.main_table.load_06b/load_8b`.
    - The uncommitted files in `data/extra_replay/` are then added with `Misses.add_table`. That call never overwrites an existing (config, B) pair, and it raises an error if the new LRU / Bélády rows differ from the committed ones. So B96 / B128 and every overlapping budget keep the committed values.
    - LODO α selection is the main table's `cell()` / `lodo()`, run on the merged data.
  - **Checks:**
    - B96 / B128 for every plotted policy, including the power law, equal `main_table_B96/B128.csv` (asserted).
    - 8B STEER at 80 and 256 from the merged data equals `results_v3/b7/b7_8b/summary.csv` `ema_z(lodo)` exactly (asserted). The same holds at 96 and 128.
    - The c4 `lru_uniform` misses equal the loader's LRU (asserted).
  - **Uncommitted points:** 46 rows of `curves.csv` come from the uncommitted replays.
    - 8B: every policy except alloc + STEER at 64 / 192 / 384 / 512; LFU, ARC, SIEVE, InfLLM and STEER also at 80 / 256 (STEER at 80 / 256 is cross-checked against committed b7).
    - Power law at 64 / 192 / 384 / 512 for both models.
    - CLAIM_MAP marks them "新呈现：调参文档回放，未提交" (new presentation: tuning-document replay, uncommitted).
  - **Y axis (changed after the manager's review of the first screenshot):** **miss rate (%) on a log axis**, with "hit rate = 1 − miss rate" in the card title.
    - The first version plotted hit rate on a logit axis. Its ticks (80/90/95/98/99) are unevenly spaced and a reader could misjudge the gaps.
    - **Why a log miss rate:** it is a standard proportional scale. Equal vertical distance means an equal *ratio* of misses, which is what the repeat-miss reductions measure. Every tick is a plain miss-rate value (1, 2, 5, 10%), so nothing has to be decoded.
    - A linear hit-rate axis would merge every line above 192 slots, and a linear miss-rate axis would squash the large-budget points.
    - The axis is labelled "miss rate (%, log)" and the card title says "lower is better; hit rate = 1 − miss rate". The caption says "log axis, so equal gaps are equal ratios".
    - Bélády is therefore labelled "offline optimum", not "upper bound": on a miss axis it is the lower envelope.
  - **B64:** every policy is identical, because the 64 selected pages fill the cache. The caption says so.
  - **B256:** the c4 `alloc_offline_lodo+ema` row equals c4's `ema_uniform`, because the allocator returns uniform budgets. That row uses c4's α choice, not the LODO STEER curve, so alloc + STEER sits slightly *above* STEER in miss rate at 256: 0.6B 1.284 vs 1.268%, 8B 0.904 vs 0.886%. I left it as the data says, and the caption mentions the uniform budgets.
  - **Legend:** the grey baselines share one legend entry, "others". The legend says "others (LFU highest)" and the caption names all four.
  - **Evidence strength:** this figure is **tuning-stage analysis** (replay on the 14 dev documents). The preregistered test evidence is the secondary panel.
- **Registered test sets (`heldout.svg`):** B96, from final_tests.csv `repeat_drop` with the file's 95% document-bootstrap intervals. The pool exists only for v3.
- **Refresh ablation (`refresh.svg`):** G (share of the LRU→Bélády gap closed) at B96 on dev documents. The value labels for "sel. + 16 lowest" and "all residents" are in %: 25/25 and 28/27. The negative bars (selected only −163 / −215%) dominate the axis; I accepted that because the point is that they are below random.
- **Motivation (`motivation.svg`):** B96 miss rate; 5 of the 7 tested classical policies are shown. Random and S3-FIFO are left out for space; the text says "seven tested".
- **System diagram:** drawn with matplotlib boxes and arrows (no data).
- **Fonts and readability:**
  - All figure text is at 26–28 pt at print size; the smallest HTML text is 25.5 pt (the footer).
  - Fonts: Helvetica Neue and Charter. Chromium substituted Arial / Times / Georgia / Lucida Grande for a few glyphs (✓, ⅓, −, ≈); this is cosmetic.

## 3. Wording choices and departures from the brief

- **Comparison table (departs from the brief).** The brief said "InfLLM/ArkVale (ported) only use information about selected pages". PAPER_CLAIMS says otherwise:
  - The ArkVale port evicts by the **current** score (C1.10), and conclusion 4 / NOVELTY list ArkVale as prior work that uses the selector's current score.
  - "InfLLM only updates selected pages" is on the 不说的话 list.

  So the table says "attention on the pages it selects (paper Eq. 1)" for InfLLM and "current score; sink + recent pages pinned" for ArkVale. STEER's row says "EMA of the current selector score of **every** cached page". The difference that remains is "every page + memory". **The manager / user may want to re-check this table.**
- **Colour roles** follow the manager's palette guidance; see §6.
- **PCIe row:** "throughput −0.5% to +0.8% vs LRU (clean runs, batch ≥ 16)" (C3.2), headed "On par with LRU". I did not write "±1%": PAPER_CLAIMS forbids "最多约 1%", and small-batch intervals cannot exclude > 1%.
- **Fetch share:** "~5–12% of a decode step" combines C3.1 (5.2–11.4%, batch ≥ 16 regression) and C3.7 (11.4–12.1% under real contention). The brief said "about 12%".
- **Headline "4–12% fewer KV-slot bytes":** it comes from C2.7 algorithm 2 (4.17 / 5.47% STEER, 6.25 / 11.81% alloc + STEER) and is rounded to 4–12. The same row says "replay slot counts converted to bytes, not a whole-GPU memory measurement" and adds the GPU check "37/41". The "64/64 GPU = simulator" check is in the Method column's soundness card, to save words in the box.
- **Slow link** carries a visible tag "simulated slow link", plus "delay injected per missed byte on a real GPU".
- **Novelty wording for the pool:** "We did not find this design in the work we searched" (conclusion 4); no "first" or "novel" claim.
- **Kernel wording:** "≈ ⅓ of v1 (microbenchmark)" is a text quote from conclusion 4 method 3 / C4.4. It is the one number not generated by script, because C4.4 states that the archived JSON alone does not reproduce it.
- **"What's new" item 2:** the β × miss-rate term of the pool's eviction value is left out for space.
- **Banned words:** a check of the PDF text found no faster / speedup / free / zero / no cost. The only match for "first" is "first loads included", which is a definition, not a priority claim.
- **v5 rows:** C2.9 (64/64, 37/41), C3.7 (12.1%), C3.10-file (0.41–0.42×) and C4.5 (pool 0.49–0.79×) were "待审" (pending review) when I started. During the task the manager reported that R5 round 3 PASSED them, so CLAIM_MAP cites them by ID without a pending mark.
- **New presentation, data exists:**
  - the all-miss ratio 0.41–0.42×, which is in the C3.10 CSV but not in the C3.10 text;
  - the miss-rate and hit-rate values, and every budget other than B96.

  These are marked in CLAIM_MAP for the reviewer.

## 4. Self-check (final build)

| Item | Result |
|---|---|
| PDF | 1 page, 140.000 × 90.000 cm, 0.5 MB |
| PNG | 4480 × 2880, 1.3 MB |
| Overflow | none (`render_check.py`: no card, column or poster overflow) |
| Column widths | 243 / 345 / **550** / 205 mm; Evaluation is the largest |
| Header | title on one line, two author lines, no overflow |
| Text contrast | body #1F2A30 13.8:1, secondary #4A5A64 6.7:1, muted #5E6E77 5.0:1 on cards; column-header text 3.0:1 (large bold, ≥ 3:1 rule) |
| Column bottoms | all four end at the same y (ARIS measure spread 0.00 px); the gap to the footer is 34 px |
| Smallest text | HTML 25.5 pt (footer); figures 26 pt |
| Figure print scale | 0.9999–1.0001 for all 5 figures |
| ARIS gates (`run_gates.py`, `data/tokens_monet.json`) | preflight / style / asset / measure / polish all **PASS**; figure area 23.2% of the body |
| Words | HTML 822 + figure text 170 ≈ **990** |
| QR | decodes to `https://github.com/Wuhubing/rank-kv-cache`, both from the PNG and from a 60-dpi render of the PDF |
| Screen view | `build/screen_1600.png`: a 1600-px-wide window shows the whole poster |

**Skill phases not run:** I did not run the skill's Phase 0 venue lookup (the canvas is inherited from v3), the Phase 1 / Phase 6 Codex reviews, or the Phase 5 scored visual review loop. Review is left to the manager.

## 5. Weakest points

1. **The main figure still undersells the effect.** STEER vs LRU is about 10% of the miss rate at B96 (5.43 vs 6.04%), and the curves converge at large budgets. The repeat-miss story (11–12%, 27–28% of the gap) is clearer in the secondary panel. The main figure is also tuning-stage evidence, not preregistered.
2. **The B256 alloc + STEER point** has slightly more misses than STEER, because of the c4 α choice. A reader may ask why.
3. **Some main-figure points come from uncommitted replays** (46 rows; provenance in `data/extra_replay/provenance.json`). They should be committed or reviewed before printing.
4. **The comparison table** departs from the brief's wording (see §3) and needs a decision.
5. **The "4–12%" headline** merges two algorithms and two budgets into one range, as the brief asked; the sub-text splits them.
6. **Column 1 has empty space at the bottom** (~18 mm; the grow card absorbs it). Column 4 has ~34 mm (the Limits card absorbs it).

## 6. Palette: "Impression, Sunrise" (user, 2026-12-01)

The user's five colours: #D5D9DB #A9B6BE #7E93A0 #F2A65A #D9542C. The idea is a misty harbour with one sun: large, quiet, low-saturation mist blue-greys, and the orange-red used sparingly. No painting image or texture is used.

| Colour | Role on the poster |
|---|---|
| #D5D9DB (mist 1) | page background; figure grid lines |
| #A9B6BE (mist 2) | thin card borders, dividers, the grey "other baselines" lines, classical bars in the motivation figure |
| #7E93A0 (mist 3) | column-header bars, top rule, LRU line and bar, Qwen3 0.6B bars in the refresh panel |
| **#D9542C (sun)** | used only for STEER: the title word "STEER", STEER lines and bars (and its power-law variant: thin dash-dot line with open diamonds); the What's-new box's left marker; the takeaway headline "4–12%" |
| #F2A65A (glow) | secondary emphasis: static alloc. + STEER (dotted line, P markers / bars), pool bars (light hatched), the motivation "gap" bracket, the Takeaway numbers 1–3, the simulated-slow-link tag border, the box-3 outline in the system diagram |
| derived, same hues | #34444E deep blue-grey (headings, Bélády dashed line with stars, 8B bars); #1F2A30 body text; #4A5A64 secondary text; #5E6E77 muted text; #EEF0F1 takeaway-box ground; #F7F8F8 cards; #FBE7D6 glow tint (STEER table row, tag background) |

**Notes on the palette:**
- Bélády (the offline optimum) is deep blue-grey and dashed, not orange.
- Categories are separated by line style and marker as well as colour: solid with filled circles, dash-dot with open diamonds, dotted with P, solid with open circles, dashed with stars, and grey triangles / squares. Bars use hatching for the pool.
- The QR code stays dark #1F2A30 on white, so it scans reliably.
- The ARIS style gate runs with `data/tokens_monet.json`: accent hue 203° (mist), highlight hue 14° (sun); the glow at 30° falls in the same warm cluster. Result: PASS, 2 hue clusters.
