# H3 Wildfire MVP — Results Tables

Generated from `artifacts/metrics.json`. Test metrics below are on the untouched 2024 test split; meta weights are fitted on the calibration window; label counts cover 2019–2024. Raw JSON is in `artifacts/metrics.json`.

## Test metrics (2024, AQUA_M-T reference-like label)

| Model | PR-AUC | ROC-AUC | Brier | Log loss | Top-10% recall | Top-10% lift |
|---|---:|---:|---:|---:|---:|---:|
| weather specialist | 0.0070 | 0.8449 | 0.00216 | 0.01473 | 0.365 | 3.65 |
| wind specialist | 0.0057 | 0.7418 | 0.00194 | 0.01344 | 0.327 | 3.27 |
| fire_history specialist | 0.2021 | 0.9573 | 0.00168 | 0.00754 | 0.907 | 9.07 |
| road specialist | 0.0138 | 0.8796 | 0.00198 | 0.01250 | 0.588 | 5.88 |
| terrain specialist | 0.0159 | 0.9029 | 0.00203 | 0.01234 | 0.676 | 6.76 |
| settlement specialist | 0.0122 | 0.8860 | 0.00199 | 0.01268 | 0.566 | 5.66 |
| fuel specialist | 0.0213 | 0.9038 | 0.00208 | 0.01238 | 0.699 | 6.99 |
| Meta combiner (non-negative logistic) | 0.2218 | 0.9649 | 0.00215 | 0.00908 | 0.927 | 9.27 |
| Equal probability average | 0.0777 | 0.9390 | 0.00187 | 0.01057 | 0.843 | 8.43 |
| Single all-feature LightGBM | 0.2265 | 0.9666 | 0.00168 | 0.00754 | 0.927 | 9.27 |
| Weather + wind LightGBM | 0.0101 | 0.8806 | 0.00229 | 0.01429 | 0.554 | 5.54 |
| Persistence logistic (1d/3d) | 0.1562 | 0.8840 | 0.00206 | 0.01233 | 0.790 | 7.90 |
| Cell x month climatology | 0.0154 | 0.7130 | 0.00193 | 0.01246 | 0.578 | 5.78 |

## Meta weights (fit on 2023 only)

| Specialist | Weight | Normalized |
|---|---:|---:|
| weather | 0.4214 | 0.268 |
| wind | 0.0311 | 0.020 |
| fire_history | 0.8371 | 0.531 |
| road | 0.0000 | 0.000 |
| terrain | 0.2589 | 0.164 |
| settlement | 0.0000 | 0.000 |
| fuel | 0.0268 | 0.017 |

Intercept: 4.1041. Weights are not causal or independent domain attributions.

## Subgroup checks (meta combiner)

| Subset | Rows | Positives | Base rate | PR-AUC | ROC-AUC | Top-10% lift |
|---|---:|---:|---:|---:|---:|---:|
| fire_season_jul_nov | 194,769 | 862 | 0.00443 | 0.2319 | 0.9650 | 9.20 |
| outside_fire_season | 271,149 | 41 | 0.00015 | 0.0054 | 0.7442 | 2.68 |
| new_or_unburned_3d | 457,884 | 201 | 0.00044 | 0.0114 | 0.8677 | 6.92 |
| continuation_3d | 8,034 | 702 | 0.08738 | 0.2752 | 0.7894 | 3.42 |

## Per-day ranking among cells on days with at least one positive

| Model | Days | Precision@5 | Recall@5 | Precision@10 | Recall@10 | Precision@20 | Recall@20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Meta combiner | 100 | 0.2860 | 0.172 | 0.2460 | 0.264 | 0.2050 | 0.419 |
| Single all-feature LightGBM | 100 | 0.2840 | 0.163 | 0.2360 | 0.261 | 0.1875 | 0.390 |
| Persistence logistic | 100 | 0.2620 | 0.123 | 0.2330 | 0.212 | 0.1865 | 0.329 |
| Climatology | 100 | 0.0320 | 0.012 | 0.0260 | 0.018 | 0.0290 | 0.057 |

## Spatial block holdout (contiguous eastern strip)

Holdout: 207 H3 cells, 7 res-4 parents, 7754 km² (16.3% of cells). Base specialists and meta were trained without these cells. 2024 holdout: 75,762 rows, 63 positives. 2023 holdout: 55 positives. The 0.25° weather grid is only partially held out (10 of 22 holdout points shared; rest adjacent); prior fire history is not masked. This is one coarse blocked-label holdout, not full spatial CV.

| Model | Holdout 2024 PR-AUC | Holdout 2024 ROC-AUC | Holdout 2024 top-10% recall | Holdout lift | Seen 2024 PR-AUC |
|---|---:|---:|---:|---:|---:|
| Meta combiner | 0.1079 | 0.8485 | 0.698 | 6.98 | 0.2282 |
| Single all-feature LightGBM | 0.1561 | 0.8737 | 0.683 | 6.83 | 0.2425 |
| Persistence logistic | 0.0890 | 0.7505 | 0.524 | 5.24 | 0.1632 |
| Climatology | 0.0008 | 0.5000 | 0.048 | 0.48 | 0.0166 |

## Top mean-absolute SHAP features per specialist (test sample)

### weather

| Feature | Mean |SHAP| | Mean signed SHAP |
|---|---:|---:|
| wx_rain_60d_sum | 0.4957 | +0.1779 |
| wx_temp_max | 0.3855 | -0.0075 |
| wx_rain_90d_sum | 0.2986 | +0.1307 |
| wx_rh_min | 0.2107 | +0.0010 |
| wx_dry_spell_days | 0.1662 | +0.1182 |

### wind

| Feature | Mean |SHAP| | Mean signed SHAP |
|---|---:|---:|
| wx_wind_gust_max | 0.3908 | -0.0103 |
| wx_wind_v_mean | 0.3809 | -0.0027 |
| wx_wind_speed_mean | 0.2589 | -0.0115 |
| elev_std_m | 0.2393 | -0.0162 |
| elev_min_m | 0.2256 | -0.0133 |

### fire_history

| Feature | Mean |SHAP| | Mean signed SHAP |
|---|---:|---:|
| fh_dist_nearest_fire_30d_km | 0.3557 | -0.0717 |
| fh_dist_nearest_episode_start_30d_km | 0.2493 | -0.0488 |
| fh_neighbor_episodes_365d | 0.0642 | -0.0101 |
| fh_neighbor_fire_365d | 0.0612 | -0.0053 |
| fh_cell_episodes_365d | 0.0566 | -0.0098 |

### road

| Feature | Mean |SHAP| | Mean signed SHAP |
|---|---:|---:|
| wx_rain_30d_sum | 0.9041 | +0.2695 |
| wx_season_sin | 0.4202 | -0.0275 |
| wx_season_cos | 0.1839 | +0.0246 |
| wx_wind_v_mean | 0.1110 | +0.0067 |
| wx_wind_u_mean | 0.0904 | +0.0009 |

### terrain

| Feature | Mean |SHAP| | Mean signed SHAP |
|---|---:|---:|
| wx_rain_30d_sum | 0.6795 | +0.2004 |
| wx_rh_mean | 0.3812 | +0.0098 |
| wx_temp_mean | 0.2689 | +0.0782 |
| wx_season_sin | 0.2285 | -0.0213 |
| elev_mean_m | 0.1706 | -0.0192 |

### settlement

| Feature | Mean |SHAP| | Mean signed SHAP |
|---|---:|---:|
| wx_rain_30d_sum | 0.7430 | +0.2201 |
| wx_temp_mean | 0.3963 | +0.0844 |
| wx_rh_mean | 0.3663 | +0.0256 |
| wx_season_sin | 0.2918 | -0.0426 |
| wx_season_cos | 0.1461 | -0.0094 |

### fuel

| Feature | Mean |SHAP| | Mean signed SHAP |
|---|---:|---:|
| wx_rain_30d_sum | 0.7152 | +0.2027 |
| wx_rh_mean | 0.3765 | +0.0131 |
| wx_temp_mean | 0.3253 | +0.0689 |
| wx_season_sin | 0.2059 | -0.0154 |
| lc_wetland_frac | 0.1833 | -0.0038 |

## Top mean-absolute SHAP features — single all-feature LightGBM

| Feature | Mean |SHAP| | Mean signed SHAP |
|---|---:|---:|
| wx_temp_max | 0.2123 | +0.0238 |
| fh_dist_nearest_fire_30d_km | 0.1958 | -0.0441 |
| fh_dist_nearest_episode_start_30d_km | 0.1914 | -0.0358 |
| wx_rh_mean | 0.1144 | +0.0081 |
| wx_rh_min | 0.1115 | -0.0115 |
| wx_rain_60d_sum | 0.1012 | +0.0493 |
| wx_rain_90d_sum | 0.0947 | +0.0546 |
| lc_wetland_frac | 0.0771 | +0.0031 |
| wx_temp_min | 0.0759 | +0.0017 |
| wx_wind_u_mean | 0.0739 | +0.0151 |

## Primary label counts

Reference-like satellite `AQUA_M-T`: 16,798 detections, 5,969 positive cell-days, 933 cells.

| Year | Positive cell-days |
|---|---:|
| 2019 | 849 |
| 2020 | 3,013 |
| 2021 | 355 |
| 2022 | 119 |
| 2023 | 730 |
| 2024 | 903 |

_Reference-like labels: AQUA_M-T rows from focos_br_todos-sats. INPE Brasil_sat_ref cell-day overlap: 2019 849/850, 2020 3013/3043, 2021 355/361, 2022 119/120, 2023 730/735, 2024 903/906 in the pilot AOI._

## Caveats

- Label is AQUA_M-T active-fire **detection**, not ignition or burned area.
- Target-day ERA5 weather is a perfect-forecast upper bound; archived forecast issue times are not used.
- 2020 is an extreme fire year in training; 2023 is mild; 2024 prevalence differs.
- Temporal metrics are optimistic: a single contiguous spatial block holdout (207 cells, 7,754 km²; 63 holdout positives in 2024) shows meta PR-AUC 0.108 vs 0.228 on seen cells (single model 0.156 holdout, 0.243 seen). Weather grid is only partially held out (10/22 points shared; rest adjacent) and prior fire history was not masked; this is not full spatial CV.
- Static specialists receive shared weather context; elevation is shared by wind and terrain.
- Brier/log loss are dominated by the rare-event base rate; PR-AUC, top-10% lift and per-day ranking are more informative.
