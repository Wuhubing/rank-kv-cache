# F2: duplicate check across all document sets

**Conclusion: no test document appears among the documents used to choose parameters.** Over 225 documents (every split in
`splits/`, PR #9's `longctx_v2` and PR #10's 60 documents) there are 52 duplicate pairs, and **none links a held-out (test) document
to a tuning or exploratory dev document**; the largest overlap between a test document and any dev document is 4.0 % of 8-gram
shingles (threshold 5 %), from shared boilerplate of government reports. The duplicates that exist are by design or harmless:
the same 21 documents in the 0.6B and 8B versions of the third held-out set, PR #9 re-using 7 documents of our exploratory 64K set,
synthetic haystack text shared by RULER prompts, two near-identical rank-study dev prompts, and **one document that is in both the v1
held-out set and the rank study's held-out set** (two test sets of different studies; it was never used to choose a parameter).

## Method
`python -m analysis_v4.f2_overlap` (results in `results_v4/f2_overlap/`). Context text of every prompt is re-read from the pinned
dataset revisions with `collect.long.load_rows` (the rows the traces were made from; HF cache on wulab2, offline). Two documents
are a duplicate if their context sha256 is equal, or if more than 5 % of the 8-gram word shingles of the smaller document also
occur in the other (containment; words = lowercase alphanumeric tokens). All 25 200 pairs are compared (inverted shingle index).

Roles: **test** = held-out documents of a preregistered evaluation (v1 held-out 21, 8B held-out 21, third held-out 21 + 21, rank-study
held-out 40); **tuning** = dev documents from which frozen parameters were chosen (v1 dev 14, 8B dev 14, rank-study dev 20);
**exploratory** = dev-only settings never used for a frozen parameter (64K 14, RULER 14, SCBench 14); **external** = PR #9's
`splits/longctx_v2.json` (11, read from the PR ref without modifying it). PR #10's 60 documents are `splits/longbench_v1.json`,
identical on the PR branch, so they are the rank-study rows.

| Set | Role | Documents |
|---|---|---|
| v1 (`longctx_v1`) | tuning / test | 14 / 21 |
| 8B (`longctx_8b_v1`) | tuning / test | 14 / 21 |
| rank study = PR #10's 60 (`longbench_v1`) | tuning / test | 20 / 40 |
| third held-out (`longctx_v3`, `longctx_v3_8b`) | test | 21 + 21 |
| 64K, RULER, SCBench | exploratory | 14 each |
| PR #9 `longctx_v2` | external | 11 |

## Duplicate pairs (52)
| Pair of groups | Pairs | Same context hash | What it is |
|---|---|---|---|
| third held-out 0.6B × third held-out 8B | 21 | yes | the same documents, prompted for each model (by design) |
| RULER × RULER | 21 | no (containment > 5 %) | RULER's synthetic haystacks reuse the same filler essays |
| 64K (exploratory) × PR #9 `longctx_v2` | 7 | yes | PR #9 re-ran 7 of our 64K documents (3 GovReport, 4 NarrativeQA) with head/tail truncation |
| rank-study dev × rank-study dev | 2 | no (containment 1.00 and 0.056) | two MultiFieldQA prompts on the same context; two GovReport excerpts sharing 5.6 % |
| **v1 held-out × rank-study held-out** | 1 | yes | `gov_report/aa553d37…` is in both test sets (rank study 8–16K band) |

Test × tuning: **0** pairs. Test × exploratory: **0** pairs. Of the 1 140 test–dev pairs that share any 8-gram, the largest
containment is 0.040 (rank-study dev `gov_report/4-8k/3e8ad49d…` with rank-study held-out `gov_report/4-8k/63bfe433…`); between v1 /
8B test documents and any dev document the largest is 0.037.

## What this means
- The three preregistered tests of the score EMA (v1, 8B, third set) were evaluated on documents disjoint from every document used to
  tune α, the allocation, the power-law γ or the pool (and from every exploratory set).
- The one shared document between the v1 held-out set and the rank study's held-out set had been evaluated before (rank policy, not
  the EMA) when the v1 test ran; no parameter of the EMA test was chosen on it. Removing it would change nothing that was chosen.
- The 8B set was built to exclude v1's contexts (`longctx_8b_v1.json` rationale) and the third set from a different source
  (ccdv/govreport and QMSum-cleaned, `longctx_v3.json`); the check confirms both, including against text-level near-duplicates.

Files: `documents.csv` (every document, role, hash, length), `duplicate_pairs.csv`, `duplicate_groups.csv`,
`all_overlapping_pairs.csv` (every pair with any shared 8-gram, sorted by containment).
