# d2_slots_06b — Qwen3-0.6B B_pi for D2 (to be filled on the lab machine's CPU)

`runs/run_4090.sh d2` reads `slots.json` (target LRU B = 96) and `slots_B128.json` (B = 128, with the pool) from here.
Both are computed only on the 14 0.6B dev (tuning) documents; commands in `RUN_4090.md` section 6. Until they are committed,
`run_4090.sh d2` stops with exit code 7.
