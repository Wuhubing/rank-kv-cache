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
