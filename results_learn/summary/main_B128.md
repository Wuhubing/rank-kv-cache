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
