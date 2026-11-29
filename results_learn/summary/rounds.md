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
