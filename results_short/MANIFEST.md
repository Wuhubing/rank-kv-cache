# results_short manifest

Generated 2026-11-29 on wulab2 (CPU only, nice 10). Source branch xiaoyang/solo-project 6118eee (read-only). Code: analysis_short/ @ short-check.

- s1/: his validation scripts' outputs (byte-identical to his docs/results/solo_rank_dev, solo_short_heldout)
- archive/s23-{dev,held}/: S2 top-64 rebuild (topk_rows.csv), S3 per doc×layer×policy counts (by_layer.csv), per-document totals, key-by-key compare.csv, check.json
- archive/s4-{dev,held}/: paired bootstrap (paired.csv/json)
- archive/inputs_sha256.txt: all input hashes
- pytest_part1.log
- recollect/: not produced (part 2 skipped after 6 h GPU wait)

```
9b69e653d130624b6bce459d99debb283ad8e2c26d200df272b15b527222a51a  results_short/archive/inputs_sha256.txt
9cdc2f2a28638883f9bb6c2391469cfa7727e65b348d45fe1d00da682f09f604  results_short/archive/s1.log
39b0c493b349e6583c6149d9eb433b7fcf906fb3502c1f68f1d15b917bce08ec  results_short/archive/s23-dev/by_document.csv
368f2e5cd9f920a56589f1af7b0c7b5f3cd5d87270bfa64ac650a92345e8e6ae  results_short/archive/s23-dev/by_layer.csv
565aa257e09cd366e6d1a466ba31e377426702f2609ae05067313a0fa4a45ca0  results_short/archive/s23-dev/check.json
de9af378b5ef762a3a70d6a28c70ea892b3817a13d44d9d38c65d7301bb9b8a2  results_short/archive/s23-dev/compare.csv
660c509066d3d8a229f5ff31846ba34ba304ba678b2295a8847ca884a643751f  results_short/archive/s23-dev/topk_rows.csv
592317ff9ba9d06dfa29b485648c919e5ceb9986a9cc7e125ddd6d6759ee6450  results_short/archive/s23-held/by_document.csv
b14cfcba744555b410aa564b51be4ec6a903934e2db4433205728d6327b4b635  results_short/archive/s23-held/by_layer.csv
00123ddd94d0969a6d4447e520d969fa4be21a6aadf5051e80110e8115ef1a12  results_short/archive/s23-held/check.json
9ac208fc257d0d115f486357d054a208f7c19c3d50e92c6458349be77fe25e25  results_short/archive/s23-held/compare.csv
3e851903948dcb437d369d4bcf5251d63f2f1b3625eb9858cba33b1a7215a138  results_short/archive/s23-held/topk_rows.csv
e7df2174c7355a998a3f530646e4a6461297ae7955683e43ab40c0789fff5c48  results_short/archive/s23b.log
2c3800162d0c2330e7ed0864c9cf793efd8f5abb5b9e42ca957f1a8aaf4f5c2b  results_short/archive/s4-dev/paired.csv
7a592310d39e0de065c7771bc518c9f7d0276a3442ef86d45917b65ec6493484  results_short/archive/s4-dev/paired.json
9ae1f275e5c388ae02a039bccdcaba29ff8887dd2c6379149cb5550121914c8b  results_short/archive/s4-held/paired.csv
3a2d555b1d7cb00ae5a2f2fb3bb06c706952325923732f459a8807b84a5a9092  results_short/archive/s4-held/paired.json
de09dda68fc41d7f0a18076bd5173b9d2e99ab21e0aeac42c6eafc176e8429db  results_short/pytest_part1.log
67b8a40880db98e72029d1241b7eec0765f3d0f9834dfa8efd43cd7a31fd4eac  results_short/s1/rank-dev/decision_summary.csv
252bd9832f32d374153f0cda6823179c9c729295d7415f069c27504647d5cf52  results_short/s1/rank-dev/event_counts.csv
154352320ba68556c3f77c5016375740ea69b467f1d8c88fa8a4f1462e4957a0  results_short/s1/rank-dev/rank_reuse.png
1c383395b28511898dbcc19d51c09d3183f11de10d969c0c712ea5127fa2776c  results_short/s1/rank-dev/rank_strata.csv
74dc108008ee5bea548f73a718f27cdd3e394c7a9c25ce0209b8e0f1f20706b4  results_short/s1/rank-dev/reuse_summary.csv
7b8c85a990492efb37b5da904f091e8db5b2ecf5591dedf861c94062282f4a7e  results_short/s1/short/development-grid.csv
5fe12488055b0c2f42387a0372c2d302bfe7271703f3e5ce742b6e301e791287  results_short/s1/short/paired.csv
bc1c115b8095f1099f2a6c232a21d275c88d13c1b752e7a8e71a0bab9d6d74cb  results_short/s1/short/per-document.csv
fc75bdd51e31fec6792e546f4445a1aff59aa3e8c220139a8de23133ee86a973  results_short/s1/short/policies.csv
b6f66ab1678e2b8b683550e3fd4b1749f77cb573b40f9e0cf20e1c0744da35f9  results_short/s1/short/primary.png
ea2be89016d44f849eb57ea179e30b1903f914f990670d4b12ece157eed6e0fe  results_short/s1/short/replay-lock.json
```
