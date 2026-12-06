# Detailed results

Setting: input length L = 720, horizons S in {96, 192, 336, 720} (VNLoad: {96, 192, 336}), multivariate forecasting on z-scored data. SPEX numbers are the mean (± std) over seeds 2021, 2022, 2023; the per-run values are in [`results/spex_test_metrics.csv`](../results/spex_test_metrics.csv).

## SPEX per horizon

| Dataset | S = 96 | S = 192 | S = 336 | S = 720 | Average |
|---|---|---|---|---|---|
| ETTh1 | 0.354 / 0.385 | 0.392 / 0.407 | 0.423 / 0.421 | 0.466 / 0.466 | **0.409** ± 0.003 / **0.420** ± 0.002 |
| ETTh2 | 0.281 / 0.346 | 0.345 / 0.386 | 0.380 / 0.424 | 0.421 / 0.462 | **0.357** ± 0.001 / **0.404** ± 0.002 |
| ETTm1 | 0.301 / 0.347 | 0.333 / 0.372 | 0.364 / 0.389 | 0.417 / 0.416 | **0.354** ± 0.002 / **0.381** ± 0.001 |
| ETTm2 | 0.162 / 0.253 | 0.218 / 0.293 | 0.270 / 0.329 | 0.355 / 0.383 | **0.251** ± 0.001 / **0.314** ± 0.002 |
| Weather | 0.143 / 0.200 | 0.185 / 0.243 | 0.236 / 0.286 | 0.309 / 0.338 | **0.218** ± 0.000 / **0.267** ± 0.000 |
| Electricity | 0.131 / 0.229 | 0.148 / 0.246 | 0.161 / 0.259 | 0.190 / 0.283 | **0.158** ± 0.000 / **0.254** ± 0.001 |
| Traffic | 0.392 / 0.268 | 0.398 / 0.273 | 0.412 / 0.279 | 0.451 / 0.299 | **0.413** ± 0.001 / **0.280** ± 0.001 |
| Panama | 0.342 / 0.422 | 0.384 / 0.454 | 0.421 / 0.477 | 0.499 / 0.522 | **0.412** ± 0.002 / **0.469** ± 0.001 |
| HanoiLoad | 0.297 / 0.254 | 0.313 / 0.267 | 0.331 / 0.287 | 0.358 / 0.317 | **0.325** ± 0.002 / **0.281** ± 0.002 |
| VNLoad | 0.586 / 0.558 | 0.671 / 0.614 | 0.652 / 0.614 | – | **0.636** ± 0.012 / **0.595** ± 0.006 |

Cells are MSE / MAE.

## Comparison with other models (average MSE over horizons)

Models marked † use the numbers reported in Table 10 of the TimeBase paper (Huang et al., ICML 2025) for the same L = 720 protocol; all other models were trained by us with their official hyperparameters over the same three seeds. Latency is measured by us for every model with its original implementation: one sample, batch 1, one CPU thread, L = S = 720, at the dataset's number of variables C.

### ETTh1 (C = 7)

| Rank | Model | MSE | Latency (ms) |
|---:|---|---:|---:|
| 1 | SparseTSF † | 0.4068 | 0.17 |
| 2 | **SPEX** | **0.4085** | 0.29 |
| 3 | TimeBase | 0.4105 | 0.07 |
| 4 | FITS † | 0.4168 | 0.30 |
| 5 | PatchTST † | 0.4203 | 22.32 |
| 6 | GTR | 0.4331 | 0.97 |
| 7 | CycleNet/Linear | 0.4338 | 0.31 |
| 8 | TQNet | 0.4343 | 1.51 |
| 9 | CycleNet/MLP | 0.4395 | 0.45 |
| 10 | iTransformer † | 0.4535 | 4.73 |
| 11 | TimeMixer † | 0.4537 | 19.76 |
| 12 | TimesNet † | 0.5048 | 13,763 |
| 13 | FEDformer † | 0.5230 | 274 |
| 14 | Autoformer † | 0.7265 | 236 |
| 15 | Informer † | 1.4453 | 166 |

### ETTh2 (C = 7)

| Rank | Model | MSE | Latency (ms) |
|---:|---|---:|---:|
| 1 | FITS † | 0.3340 | 0.30 |
| 2 | SparseTSF † | 0.3443 | 0.17 |
| 3 | PatchTST † | 0.3443 | 22.32 |
| 4 | CycleNet/Linear | 0.3459 | 0.31 |
| 5 | **SPEX** | **0.3568** | 0.29 |
| 6 | GTR | 0.3575 | 0.97 |
| 7 | TQNet | 0.3589 | 1.51 |
| 8 | TimeBase | 0.3627 | 0.07 |
| 9 | CycleNet/MLP | 0.3651 | 0.45 |
| 10 | TimeMixer † | 0.3788 | 19.76 |
| 11 | iTransformer † | 0.3922 | 4.73 |
| 12 | FEDformer † | 0.4288 | 274 |
| 13 | TimesNet † | 0.4330 | 13,763 |
| 14 | Autoformer † | 1.0862 | 236 |
| 15 | Informer † | 5.4855 | 166 |

### ETTm1 (C = 7)

| Rank | Model | MSE | Latency (ms) |
|---:|---|---:|---:|
| 1 | **SPEX** | **0.3536** | 0.34 |
| 2 | PatchTST † | 0.3548 | 22.23 |
| 3 | CycleNet/Linear | 0.3576 | 0.31 |
| 4 | GTR | 0.3578 | 0.98 |
| 5 | TQNet | 0.3589 | 1.57 |
| 6 | FITS † | 0.3590 | 0.30 |
| 7 | SparseTSF † | 0.3622 | 0.14 |
| 8 | CycleNet/MLP | 0.3637 | 0.39 |
| 9 | TimeBase | 0.3674 | 0.08 |
| 10 | iTransformer † | 0.3705 | 4.73 |
| 11 | TimeMixer † | 0.3812 | 19.74 |
| 12 | TimesNet † | 0.4083 | 13,634 |
| 13 | FEDformer † | 0.4385 | 271 |
| 14 | Autoformer † | 0.5643 | 233 |
| 15 | Informer † | 1.1378 | 162 |

### ETTm2 (C = 7)

| Rank | Model | MSE | Latency (ms) |
|---:|---|---:|---:|
| 1 | CycleNet/Linear | 0.2487 | 0.31 |
| 2 | PatchTST † | 0.2510 | 22.22 |
| 3 | **SPEX** | **0.2513** | 0.34 |
| 4 | FITS † | 0.2518 | 0.30 |
| 5 | SparseTSF † | 0.2525 | 0.14 |
| 6 | TimeBase | 0.2539 | 0.08 |
| 7 | CycleNet/MLP | 0.2619 | 0.39 |
| 8 | GTR | 0.2619 | 0.97 |
| 9 | TQNet | 0.2637 | 1.56 |
| 10 | iTransformer † | 0.2785 | 4.72 |
| 11 | TimeMixer † | 0.2830 | 19.67 |
| 12 | TimesNet † | 0.2995 | 13,625 |
| 13 | FEDformer † | 0.4090 | 275 |
| 14 | Autoformer † | 0.4310 | 231 |
| 15 | Informer † | 3.5943 | 161 |

### Weather (C = 21)

| Rank | Model | MSE | Latency (ms) |
|---:|---|---:|---:|
| 1 | **SPEX** | **0.2183** | 0.49 |
| 2 | TimeBase | 0.2195 | 0.13 |
| 3 | PatchTST † | 0.2235 | 61.85 |
| 4 | CycleNet/MLP | 0.2260 | 0.70 |
| 5 | GTR | 0.2277 | 1.50 |
| 6 | iTransformer † | 0.2330 | 5.47 |
| 7 | TQNet | 0.2360 | 2.37 |
| 8 | CycleNet/Linear | 0.2374 | 0.66 |
| 9 | TimeMixer † | 0.2378 | 52.10 |
| 10 | SparseTSF † | 0.2437 | 0.21 |
| 11 | FITS † | 0.2445 | 0.61 |
| 12 | TimesNet † | 0.2540 | 15,196 |
| 13 | FEDformer † | 0.3548 | 276 |
| 14 | Autoformer † | 0.4455 | 233 |
| 15 | Informer † | 0.5670 | 160 |

### Electricity (C = 321)

| Rank | Model | MSE | Latency (ms) |
|---:|---|---:|---:|
| 1 | CycleNet/MLP | 0.1572 | 7.88 |
| 2 | CycleNet/Linear | 0.1574 | 6.64 |
| 3 | **SPEX** | **0.1576** | 2.71 |
| 4 | GTR | 0.1580 | 16.71 |
| 5 | iTransformer † | 0.1658 | 46.48 |
| 6 | SparseTSF † | 0.1683 | 2.39 |
| 7 | TQNet | 0.1683 | 24.71 |
| 8 | TimeBase | 0.1688 | 1.02 |
| 9 | PatchTST † | 0.1692 | 929 |
| 10 | TimeMixer † | 0.1715 | 812 |
| 11 | FITS † | 0.1723 | 7.47 |
| 12 | FEDformer † | 0.2353 | 302 |
| 13 | Autoformer † | 0.2355 | 258 |
| 14 | TimesNet † | 0.2378 | 13,700 |
| 15 | Informer † | 0.4083 | 176 |

### Traffic (C = 862)

| Rank | Model | MSE | Latency (ms) |
|---:|---|---:|---:|
| 1 | PatchTST † | 0.3940 | 3,379 |
| 2 | TQNet | 0.3959 | 76.86 |
| 3 | GTR | 0.4008 | 43.09 |
| 4 | CycleNet/MLP | 0.4008 | 21.05 |
| 5 | iTransformer † | 0.4065 | 162 |
| 6 | CycleNet/Linear | 0.4082 | 17.72 |
| 7 | **SPEX** | **0.4132** | 8.01 |
| 8 | SparseTSF † | 0.4135 | 6.74 |
| 9 | TimeBase | 0.4184 | 2.58 |
| 10 | TimeMixer † | 0.4193 | 2,666 |
| 11 | FITS † | 0.4258 | 20.44 |
| 12 | FEDformer † | 0.6382 | 337 |
| 13 | TimesNet † | 0.6407 | 15,761 |
| 14 | Autoformer † | 0.6835 | 293 |
| 15 | Informer † | 1.0275 | 202 |

### Panama (C = 13)

| Rank | Model | MSE | Latency (ms) |
|---:|---|---:|---:|
| 1 | **SPEX** | **0.4116** | 0.33 |
| 2 | TQNet | 0.4183 | 1.83 |
| 3 | GTR | 0.4235 | 1.11 |
| 4 | FITS | 0.4255 | 0.43 |
| 5 | CycleNet/Linear | 0.4258 | 0.47 |
| 6 | CycleNet/MLP | 0.4287 | 0.52 |
| 7 | iTransformer | 0.4337 | 4.48 |
| 8 | SparseTSF | 0.4354 | 0.18 |
| 9 | TimeBase | 0.4445 | 0.08 |
| 10 | PatchTST | 0.4470 | 67.96 |
| 11 | TimeMixer | 0.4471 | 37.91 |

### HanoiLoad (C = 10)

| Rank | Model | MSE | Latency (ms) |
|---:|---|---:|---:|
| 1 | TQNet | 0.2989 | – |
| 2 | CycleNet/MLP | 0.3144 | – |
| 3 | iTransformer | 0.3217 | – |
| 4 | **SPEX** | **0.3251** | 0.31 |
| 5 | CycleNet/Linear | 0.3356 | – |
| 6 | FITS | 0.3378 | – |
| 7 | SparseTSF | 0.3431 | – |
| 8 | TimeBase | 0.3654 | – |

HanoiLoad: GTR, PatchTST and TimeMixer runs are incomplete and are not listed; latency of the baselines was not measured on this dataset.

### VNLoad (C = 11)

| Rank | Model | MSE | Latency (ms) |
|---:|---|---:|---:|
| 1 | FITS | 0.6330 | 0.39 |
| 2 | SparseTSF | 0.6346 | 0.17 |
| 3 | **SPEX** | **0.6362** | 0.31 |
| 4 | TimeBase | 0.6537 | 0.08 |
| 5 | GTR | 0.6689 | 1.07 |
| 6 | TQNet | 0.6720 | 1.75 |
| 7 | CycleNet/Linear | 0.6910 | 0.39 |
| 8 | iTransformer | 0.6972 | 4.99 |
| 9 | CycleNet/MLP | 0.7138 | 0.48 |
| 10 | PatchTST | 0.7291 | 33.99 |
| 11 | TimeMixer | 0.7664 | 28.57 |
