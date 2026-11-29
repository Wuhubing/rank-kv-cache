**B = 128**

| cheap model | parameters | G [95 % CI] | Δ vs power law [CI] (docs better) | Δ vs full M2-cls [CI] | ops / page / step |
|---|---|---|---|---|---|
| logistic, top 8 columns | 9 | 0.332 [0.324, 0.339] | -0.001 [-0.002, +0.001] (5/14) | -0.035 [-0.046, -0.026] | 74 |
| logistic, top 16 columns | 17 | 0.335 [0.327, 0.342] | +0.002 [-0.001, +0.006] (9/14) | -0.032 [-0.041, -0.025] | 115 |
| MLP 32 hidden, top 8 columns | 321 | 0.337 [0.330, 0.344] | +0.005 [+0.002, +0.007] (11/14) | -0.030 [-0.039, -0.021] | 698 |
| MLP 32 hidden, top 16 columns | 577 | 0.337 [0.329, 0.345] | +0.004 [-0.004, +0.013] (8/14) | -0.031 [-0.038, -0.024] | 1235 |

Columns chosen at B = 128 (top 16, number of folds of 7): `top` 7, `kth` 7, `pw` 7, `zh63` 7, `layer` 7, `nzm_-2` 7, `nz_-1` 7, `z` 7, `age` 7, `med` 7, `phase` 7, `nz_-2` 7, `ema` 7, `logt` 7, `cnt` 7, `nzm_-1` 7

**B = 96**

| cheap model | parameters | G [95 % CI] | Δ vs power law [CI] (docs better) | Δ vs full M2-cls [CI] | ops / page / step |
|---|---|---|---|---|---|
| logistic, top 8 columns | 9 | 0.325 [0.320, 0.330] | +0.004 [+0.003, +0.005] (13/14) | +0.010 [+0.000, +0.020] | 71 |
| logistic, top 16 columns | 17 | 0.324 [0.318, 0.329] | +0.003 [+0.003, +0.005] (14/14) | +0.009 [-0.001, +0.019] | 112 |
| MLP 32 hidden, top 8 columns | 321 | 0.323 [0.317, 0.329] | +0.003 [+0.001, +0.004] (13/14) | +0.009 [-0.001, +0.017] | 695 |
| MLP 32 hidden, top 16 columns | 577 | 0.320 [0.312, 0.327] | -0.001 [-0.006, +0.004] (10/14) | +0.005 [-0.005, +0.015] | 1232 |

Columns chosen at B = 96 (top 16, number of folds of 7): `kth` 7, `top` 7, `nzm_-2` 7, `nz_-2` 7, `layer` 7, `zh63` 7, `pw` 7, `med` 7, `z` 7, `nz_-1` 7, `nzm_-1` 7, `phase` 7, `logt` 7, `xv_0-2` 7, `nz_+1` 7, `xv_-1+1` 2, `ema` 2, `missrate` 1, `nzm_-3` 1, `age` 1
