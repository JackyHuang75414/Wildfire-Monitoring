# Independent leakage audit — H3 fire history, feature store and modeling

**Task:** shared task-3 (independent leakage audit).
**Auditor:** fire-ingest (read-only audit; the only file written is this memo).
**Audit window:** 2026-12-17 ~11:35–11:50 Europe/Paris (interim, code + smoke);
post-interim fixes verified ~11:50; **final data/artifacts verified 12:05–12:12**.
Anchored to the repository state in §1.
**Scope:** code review plus independent recomputation/reproduction on the smoke
artifacts (`data/smoke_*`, `artifacts_smoke/`) and on the **final** weather, feature
store, reference labels and `artifacts/`. The final weather download (2023–2024),
feature store and artifacts were not available at interim; they are now verified in
§10.

**Bottom line (final):** **no target-day or future-label leakage was found** in
`features.py`, `modeling.py`, the reference-label construction, the final feature store
or the final artifacts. **All seven focus areas PASS.** The one **non-leakage feature
bug** (weather rolling windows resetting every 1 January) was fixed and independently
verified fixed in the final weather table and feature store (trailing windows from 2019
match exactly; 2020-01-01 30d = 128.2 mm, was 12.5). The M1/M2/M3/P1 fixes are present
and verified in the final artifacts (M1 dynamic split labels, M2 `subsample_freq=1`,
M3 docstring, P1 `--config`); R1/R2 are documented in
`docs/reference_label_validation.md`. Remaining open items are informational: the
all-satellite sensitivity run (S1) is deferred, the external `Brasil_sat_ref` comparison
is not reproducible from the repo alone (R1), and there are minor reporting notes
(§9 V1–V2). Final meta weights/intercept were independently recomputed from 2023 and
match exactly; final test predictions were reproduced exactly (465,918 rows, 903
positives).

**Final state verified:** 54 raw weather files → 177,552 grid-days → 2,325,771
cell-days (0 missing); feature store 2,325,771 × 87 with splits 1,395,208 / 464,645 /
465,918 and positives 3,487 / 730 / 903, 0 NaN; `artifacts/` contains `metrics.json`,
`meta.json`, `test_predictions.parquet`, `results_tables.md`, `models/`, `map/`; README
updated 12:10. **`artifacts_smoke` remain pre-fix development evidence only** and were
not used for the final numbers.

**Post-audit addendum (§13):** a contiguous eastern-strip spatial block holdout
(`src/h3wildfire/spatial_check.py`, `scripts/08_spatial_check.py`,
`artifacts/spatial_validation.json`) was added after the main audit and reviewed
read-only. Holdout exclusion from training/meta and baseline refits **PASS** (artifact
reproduced exactly); no leakage found. Caveats: history features not masked, weather
grid not held out, one non-random low-prevalence block; two README numeric errata.

---

## 0. PASS/FAIL summary

| # | Focus (task-3) | Verdict | Key evidence |
|---|---|---|---|
| 1 | Target-day fire excluded from all fire-history features, incl. neighbour, episode and distance features | **PASS** | Independent recomputation of all 18 `fh_*` features from `fire_cell_day_ref` (strictly pre-target) matches smoke and final files exactly; min `fh_days_since_fire` = 1; new-fire rows have `fh_cell_fire_1d` = 0; leaky target-day-inclusive version would differ on 3,487 (smoke) / 5,120 (final) positive cell-days (§2) |
| 2 | Train 2020–2022 / calibration 2023 / test 2024 alignment; no future info in climatology/persistence baselines | **PASS** (final verified) | Final splits: train 2020-01-01…2022-12-31 (1,395,208 rows; 3,487 positives), calibration 2023 (464,645; 730), test 2024 (465,918; 903), balanced, disjoint, 0 `unused`; smoke same structure for 2020/2021/2022; baselines train-only, target-label flip unchanged; retrain reproduces final predictions exactly (§3) |
| 3 | AQUA_M-T reference-like labels vs `fire_cell_day_ref`; all-sats secondary | **PASS with caveats** | `fire_cell_day_ref` ≡ AQUA_M-T subset of `fire_points` (16,798 points → 5,969 cell-days); store labels exactly = ref positives; fire history uses ref, not all-sats; all-sats table untouched but unused (no sensitivity run); external `Brasil_sat_ref` overlap claim cannot be re-verified from the workspace (§4, §9 R1/R2/S1) |
| 4 | Static merge excludes identifiers/non-numeric fields; no target leakage | **PASS** | 46 numeric static columns merged; `lc_dominant` (string) and `lc_dominant_code` dropped; only `h3_cell` is a static identifier; `lc_valid_frac`/`terrain_valid_frac` excluded from all model inputs; no INPE-derived or target columns; static values match file and are time-invariant (§5) |
| 5 | Dtypes/NaNs in feature store | **PASS** (final verified) | Final store 2,325,771 × 87; 0 NaN cells; non-numeric only `h3_cell`/`local_date`/`split`; 76 numeric model features; balanced panel; label int8; same 87-column schema as smoke (§6) |
| 6 | Meta weights fitted only on 2023; no per-specialist calibration double-dipping | **PASS** (final 2023; smoke 2021) | Recomputed meta from calibration split matches `meta.json` weights/intercept to 1e-8; `p_final` = `expit(intercept + X_test @ w)` exactly; test-fit weights differ; specialist artifacts are raw LightGBM models (no calibrator); no final recalibration on test (§7) |
| 7 | Any bug in `features.py`/`modeling.py` | **No leakage bug; all actionable fixes verified in final; S1 + reporting notes open** | W1 weather year-boundary rolling: fixed, verified fixed in final weather/store — §9 W1; M1 hard-coded split labels: fixed and final artifacts carry derived date strings; M2 `subsample` no-op: fixed (`subsample_freq=1`, active in final models); M3 spatial docstring fixed; P1 `--config` fixed; R1/R2 documented; S1 all-sats sensitivity still open; V1–V2 reporting notes. See §10 |

**Leakage verdict:** **PASS (final data + artifacts)**. **Feature-correctness verdict:**
**PASS (final)** — the weather fix is rebuilt into the final weather table and feature
store, and all reconciliation/reproduction checks pass on the final files.

---

## 1. Material audited (snapshot)

Code/config (hashes are SHA-256 prefixes; mtimes local Europe/Paris):

| File | Size | sha256 | mtime | Note |
|---|---:|---|---|---|
| `src/h3wildfire/features.py` | 14,212 B | `7736ab51baa6cd5d…` | 11:45:03 | current (M3 docstring fix); audit evidence on smoke used `b5f8ad53…` (14,246 B, 11:30:27), differing only in the `_spatial_holdout` docstring |
| `src/h3wildfire/modeling.py` | 18,819 B | `d0524490f6354199…` | 11:45:00 | current: M1 config-derived labels, M2 `subsample_freq=1`, SHAP; audit evidence on smoke used `117d617b…` (18,312 B, 11:43:15, pre-M1/M2) |
| `src/h3wildfire/weather.py` | 11,214 B | `37b355d88bb67cae…` | 11:39:01 | patched rolling/dry-spell fix (verified in memory, §9 W1) |
| `src/h3wildfire/fire_reference.py` | 3,377 B | `a145098caa32a20f…` | 11:31:54 | AQUA_M-T label derivation |
| `src/h3wildfire/fire_data.py` | 74,033 B | — | 11:28 | fire ingestion (my task-1) |
| `configs/pantanal_res6.yaml` | 3,790 B | `40a5699ede1ec8a9…` | 11:29:16 | final config |
| `configs/pantanal_res6_smoke.yaml` | 2,542 B | `9ad859471319c467…` | 11:32:23 | smoke config: train 2020, cal 2021, test 2022 |
| `docs/architecture.md` | 21,376 B | `1da0709741a97f1a…` | 11:31:32 | claims match current design |
| `README.md` | 13,416 B | `100d442737d392bd…` | 12:10:25 | final README: results, both maps, limits, final numbers (465,918 test rows / 903 positives) |
| `docs/reference_label_validation.md` | 2,951 B | `8035e52121a3b7df…` | 11:45:12 | added after interim; R1/R2 evidence |
| `scripts/04_build_feature_store.py`, `05_train_specialists.py`, `07_make_report.py` | — | — | 11:45:06 | `--config` added (P1 fixed); `06_predict_and_map.py` already has it |
| `src/h3wildfire/mapping.py`, `reporting.py`; `docs/map_notes.md` | 59,361 / 7,004 / 17,147 B | `9fb18082…`, `11fb71fd…`, `b352da8c…` | 11:44–12:11 | post-hoc map/report; **selection metrics are label-free** (mean p_final/p_sum/p_max; see §9 V1/V2) |

Data/artifacts:

| File | Rows × cols | Size | sha256 | Role |
|---|---:|---:|---|---|
| `data/smoke_processed/feature_store.parquet` | 1,395,208 × 87 | 21,298,157 B | `8b68d5e14e9a1cdd…` | audited feature store |
| `data/smoke_processed/weather_cell_day.parquet` | 1,395,208 × 24 | 16,872,191 B | `fa48983e7a4b69b9…` | pre-fix weather (buggy rolling) |
| `data/smoke_interim/weather_grid_daily.parquet` | 118,341 × 21 | 4,777,754 B | `a21fe6c628f236a0…` | pre-fix grid-daily |
| `data/smoke_interim/fire_history_cell_day.parquet` | 1,395,208 × 20 | 10,068,442 B | `2ede44a591abb3e1…` | 2020–2022 fire history |
| `data/smoke_processed/fire_cell_day_ref.parquet` | 5,969 × 11 | 129,438 B | `8203cb41843bfae8…` | AQUA_M-T labels |
| `data/smoke_processed/fire_cell_day.parquet` | 30,784 × 11 | 645,565 B | `fee3db3d28a9d0e7…` | all-sats (secondary) |
| `data/smoke_processed/static_features.parquet` | 1,273 × 49 | 381,776 B | `c2c0707c9365c48d…` | static source table |
| `data/interim/fire_history_cell_day.parquet` | 2,325,771 × 20 | 16,641,387 B | `275b5eac3c1640dd…` | final 2020–2024 history (verified) |
| `data/processed/fire_cell_day_ref.parquet` | 5,969 × 11 | 129,438 B | `8203cb41843bfae8…` | identical to smoke copy |
| `data/processed/fire_cell_day.parquet` | 30,784 × 11 | 645,565 B | `fee3db3d28a9d0e7…` | identical to smoke copy |
| `data/processed/static_features.parquet` | 1,273 × 49 | 381,776 B | `c2c0707c9365c48d…` | identical to smoke copy |
| `data/interim/weather_grid_daily.parquet` | 177,552 × 21 | 6,972,507 B | `648796bdd49fd6bd…` | **final** 2019–2024 grid-daily, fixed sequence features |
| `data/processed/weather_cell_day.parquet` | 2,325,771 × 24 | 47,985,015 B | `e390c55045b38248…` | **final** weather cell-days, 0 missing |
| `data/processed/feature_store.parquet` | 2,325,771 × 87 | 55,017,291 B | `078fbfa03563301d…` | **final** audited feature store |
| `artifacts_smoke/metrics.json` | — | 32,018 B | `5bdc3e7f649bbf76…` | smoke metrics (pre-SHAP, pre-fix weather; development only) |
| `artifacts_smoke/meta.json` | — | 683 B | `4848b9fa7d785230…` | smoke meta (hard-coded split labels; development only) |
| `artifacts_smoke/test_predictions.parquet` | 464,645 × 16 | 30,830,414 B | `494990d0d05ad872…` | smoke test predictions (development only) |
| `artifacts_smoke/feature_groups.json` | — | 2,703 B | `877486570faf1528…` | 7 groups, 76 unique features |
| `artifacts/metrics.json` | — | 47,429 B | `6457e19b228eef95…` | **final** metrics |
| `artifacts/meta.json` | — | 1,031 B | `60a126511326c7a2…` | **final** meta (config-derived dates + normalized weights) |
| `artifacts/feature_groups.json` | — | 2,703 B | `877486570faf1528…` | final groups (same 76 features) |
| `artifacts/test_predictions.parquet` | 465,918 × 16 | 32,512,364 B | `9c618b1d7096e7ce…` | **final** 2024 predictions |
| `artifacts/results_tables.md` | — | 6,464 B | `2b351688229e8bb6…` | final report tables |
| `artifacts/map/risk_map_2024-09-12.png` (853,681 B), `risk_map_2024-09-13.png` (829,204 B), `map_manifest.json` (12,052 B), `risk_map_time_slider.html` (1,701,545 B) | — | — | `4497a451…`, `044042d7…`, `07fe7e1d…`, `107052dc…` | final maps; manifest/HTML = 09-12 run, both PNGs documented in README (§9 V2) |
| `artifacts/models/*.joblib` (7 specialists + 2 baselines) | — | 202,437 B (fire_history) … 213,404 B | `8906520a…` (fire_history) | final trained models, `subsample_freq=1` |

Version drift: `artifacts_smoke` (11:34) and `data/smoke_*` predate the weather fix
(11:39) and the M1/M2 changes (11:45); they are **development evidence only** and are not
used for the final numbers. The final weather/store/artifacts were built 12:06–12:09
from the fixed weather code and current modeling code; the final fire/reference/static
tables are unchanged (the rebuilt final `fire_history` hash `275b5eac…` equals the
pre-build copy). The final raw weather has 54 files (2019–2024 × 9 chunks, 81 grid
points); the final README was updated at 12:10.

Audit approach: read the code; independently recompute all 18 fire-history features from
`fire_cell_day_ref` with a separate implementation (smoke and final); rebuild
weather grid-daily from raw and independently recompute all trailing rain/dry-spell
windows; re-fit/re-predict every model and baseline from the feature store and compare
with artifacts; exact structural checks on labels/splits/static/dtypes; targeted
counterfactuals (flip target labels; retrain from train only; fit meta on calibration vs
test); verify final map/report metadata. The audit was read-only except for this memo.

---

## 2. Target-day fire exclusion — PASS

### Code evidence

* `_window_sum` (`features.py:79-87`) computes `cum[target] - cum[target - window]` where
  `cum[k]` is the sum of rows `0..k-1`, i.e. explicitly `[t-window, t)` — **row `t`
  (target day) is excluded**.
* `build_fire_history` (`features.py:101-197`):
  * `fh_cell_fire_{1,3,7,30,365}d`, `fh_neighbor_fire_*`, `fh_cell_frp_*`,
    `fh_cell_episodes_365d`, `fh_neighbor_episodes_365d` are all `_window_sum` results
    (`features.py:163-177`), so none contains the target day.
  * `fh_days_since_fire` uses `previous_last_fire = vstack([-1], last_fire[:-1])`
    (`features.py:123-127`): row `t` receives the last fire index strictly before `t`.
  * Episode starts (`features.py:132-146`) use `has_fire[t]` plus lags 1…gap to define
    `episode_start[t]`, and `days_since_episode_start` shifts the last episode start by
    one row (`previous_episode_start`, line 142) — again strictly before `t`.
  * Distance features (`features.py:155-161`) use `counts[max(t-30,0):t]` and
    `episode_start[max(t-30,0):t]` — window ends at `t-1`.
  * Neighbour counts (`features.py:121-122`, 90-98) are only consumed through
    `_window_sum`, so neighbours' target-day counts are excluded too.
* Target-day *fire* is used only as the label, in `build_feature_store`
  (`features.py:257-262`): positives from `fire_cell_day_ref`; `fillna(0)` for negatives.
  The label column is merged **after** all features are built; it is never an input to
  `build_fire_history`.
* `_subset_metrics` (`modeling.py:232-248`) slices evaluation rows using
  `fh_cell_fire_3d`/`fh_neighbor_fire_3d`, which are prior-3-day features; it uses test
  labels only for evaluation, not to build features or train.

### Independent recomputation (strongest evidence)

I re-derived all 18 `fh_*` features from `fire_cell_day_ref` with an independent
implementation (explicit shift-sums for `[t-window, t)`; separate episode/days-since
loops; exact H3 k-ring adjacency from `h3.grid_disk(cell,1)`; haversine pairwise
distances; 2019 included as history) and compared to the files row-by-row
(date-major × grid-cell order; ordering verified identical):

| Dataset | Rows | 18 features matching | Max abs diff |
|---|---:|---|---|
| Smoke history (targets 2020–2022; final labels) | 1,395,208 | **18/18 allclose** | 0 for 16 features; 0.0017 MW for `fh_cell_frp_*` (float32 sum rounding) |
| Final history (targets 2020–2024; final labels) | 2,325,771 | **18/18 allclose** | 0 for 16 features; 0.0019 MW for `fh_cell_frp_*` (float32) |

Invariants checked directly on the files:

* `min(fh_days_since_fire) = 1.0` and `min(fh_days_since_episode_start) = 1.0` — never 0,
  i.e. the target day is never counted as "days since".
* Target cell-days with fire and **no** fire on the previous day: smoke 2,461, final
  3,735; their `fh_cell_fire_1d` is **0** in every case (a leaky target-day-inclusive
  feature would be ≥ 1).
* Rows with fire on day `d-1`: smoke 3,487, final 5,120; all have
  `fh_days_since_fire == 1`.
* A target-day-inclusive ("leaky") alternative for `fh_cell_fire_1d` would differ from
  the published feature on exactly all positive target cell-days: **3,487** smoke /
  **5,120** final — the published files match the strict pre-target version, not the
  leaky one.
* Fire history is built from **AQUA_M-T reference labels**, not all-sats:
  `fh_cell_fire_1d` differs from an all-sats-based history on 16,222 smoke / 26,229 final
  target cell-days and matches the reference-based recomputation on all rows. This
  matches `_fire_cell_day_path` (`features.py:17-22, 108`) and the config
  `labels.primary_table`.

**Verdict:** PASS. No target-day fire/FRP/count appears in any cell, neighbour, episode,
recency or distance feature.

---

## 3. Split alignment and baselines — PASS (final verified)

### Final split alignment (config `pantanal_res6.yaml:20-31`)

| Split | Config dates | Rows | Dates | Rows = 1,273 × dates | Positives | Rate |
|---|---|---:|---|---:|---:|---:|
| train | 2020-01-01 … 2022-12-31 | 1,395,208 | 1,096 | yes | 3,487 | 0.250% |
| calibration | 2023-01-01 … 2023-12-31 | 464,645 | 365 | yes | 730 | 0.157% |
| test | 2024-01-01 … 2024-12-31 | 465,918 | 366 | yes | 903 | 0.194% |

Final store: balanced panel 1,273 × 1,827 = 2,325,771 rows; unique keys; 0 `unused`;
0 rows in 2019; 0 duplicates; splits disjoint/ordered and exactly matching the config
dates; labels = ref positives per year (2020 3,013; 2021 355; 2022 119; 2023 730;
2024 903; total 5,120); 2019 ref positives excluded.

### Smoke split alignment (config `pantanal_res6_smoke.yaml:14-24`)

| Split | Config dates | Rows | Dates | Rows = 1,273 × dates | Positives | Rate |
|---|---|---:|---|---:|---:|---:|
| train | 2020-01-01 … 2020-12-31 | 465,918 | 366 | yes | 3,013 | 0.647% |
| calibration | 2021-01-01 … 2021-12-31 | 464,645 | 365 | yes | 355 | 0.076% |
| test | 2022-01-01 … 2022-12-31 | 464,645 | 365 | yes | 119 | 0.026% |

* Store is a balanced panel of 1,273 grid cells × 1,096 dates (2020-01-01 … 2022-12-31),
  unique `(h3_cell, local_date)` keys, 0 `unused` rows, 0 rows outside 2020–2022; 2019
  is present only in history (not as feature rows).
* Splits are disjoint and ordered; the split column is derived from the config dates
  (`features.py:264-274`) and each date range matches the config exactly.
* Labels align exactly with `fire_cell_day_ref`: store positives (3,487) = ref positives
  for 2020–2022 (3,013 + 355 + 119); sets are identical; 2019 ref positives are absent
  from the store; all-sats positives for 2020–2022 (16,454) are **not** used.
* Final config (`pantanal_res6.yaml:20-31`) is contiguous: train
  2020-01-01…2022-12-31, calibration 2023, test 2024. The rebuilt final store matches
  all expected values (2,325,771 rows; 1,395,208 / 464,645 / 465,918; 3,487 / 730 / 903
  positives; 5,120 total; 0 unused/duplicates; balanced) — verified in §10.

### Baselines — no future information

* `_climatology_predictions(train, target)` (`modeling.py:151-165`) uses only `train`
  labels for the global/cell/cell×month rates and merges target keys for lookup;
  called with `(train, test)` / `(train, cal)` (lines 325-328). No test/cal labels.
* `_persistence_predictions(train, target)` (`modeling.py:168-177`) fits a logistic
  regression on **train** labels using `fh_*_1d`/`fh_*_3d` features, which are strictly
  pre-target; it predicts target rows from their own pre-target features.
* `baseline_all_features` and `baseline_weather_wind` are LightGBM models fit on
  `train` only (`modeling.py:318-338`).
* Counterfactual: flipping all test labels (`1 - label`) leaves climatology and
  persistence predictions **bit-identical**; the code never receives test labels.
* Retraining `fire_history`, `weather` and `baseline_all_features` from the train split
  with the same `_lgbm()` and feature order reproduces the saved test predictions with
  **max abs diff 0.000e+00** — the artifacts are train-only fits and deterministic.
  Verified on both smoke (pre-M2 models) and final (post-M2, `subsample_freq=1`) models:
  final retrain diffs are 0.000e+00 for `fire_history` (4.1 s), `weather` (5.2 s) and
  `baseline_all_features` (9.8 s).
* `constant` features are detected on the **train** split only (`modeling.py:268-272`);
  final constants are the same four all-zero/extinguishing columns as smoke
  (`lc_snow_frac`, `lc_mangrove_frac`, `lc_moss_frac`, `road_len_other_km`).
* Final counterfactual: flipping all 2024 test labels leaves climatology and
  persistence predictions bit-identical; meta weights are a function of 2023 only (§7).
  Final test predictions: 465,918 rows (2024-01-01…2024-12-31), 903 positives, keys and
  labels identical to the store test split, 0 NaN, p ∈ [1.9e-05, 0.999993].

**Verdict:** PASS (final). Split/date alignment matches the config exactly; no future
information enters climatology, persistence or any other baseline.

---

## 4. AQUA_M-T reference-like labels vs all-sats secondary — PASS with caveats

* `fire_reference.py:20-78` filters all-satellite `fire_points` to
  `satellite == "AQUA_M-T"` and groups to cell-days. Verified:
  * 16,798 AQUA_M-T points → 5,969 cell-days, 933 cells, by year 849 / 3,013 / 355 / 119
    / 730 / 903 (2019–2024); `n_detections` and `n_frp_valid` match an independent
    AQUA_M-T re-aggregation exactly; `frp_sum` matches; `fire_points_ref.parquet` has
    the same 16,798 rows as the AQUA_M-T subset of `fire_points`.
  * `fire_cell_day_ref` is a strict subset of all-sats positives (all 5,969 ref
    cell-days are also all-sats cell-days); it is 13–23% of all-sats positives per year
    (2019 20.4%, 2020 22.3%, 2021 17.4%, 2022 13.1%, 2023 11.8%, 2024 22.6%).
  * Labels and fire history use `fire_cell_day_ref`; all-sats is untouched and was
    **not** merged into the smoke or final store (no `n_detections`/all-sats columns).
    Final store labels = 5,120 positives exactly equal to ref positives for 2020–2024
    (2019 excluded); all-sats 2020–2024 would be 26,630 positives.
* **External `Brasil_sat_ref` cross-check is documented but not reproducible from the
  repo alone.** `docs/reference_label_validation.md` (added after interim) records the
  comparison: 6,015 reference cell-days vs 5,969 AQUA_M-T cell-days (common 5,969,
  only-reference 46, only-AQUA 0; **99.24% coverage**, 2019 849/850, 2020 3,013/3,043,
  2021 355/361, 2022 119/120, 2023 730/735, 2024 903/906), strict subset, raw reference
  ZIPs cached only temporarily and not committed, comparison script interactive/not
  committed. No raw `Brasil_sat_ref` download/manifest remains in the workspace
  (`data/raw` holds only `fire`, `static`, `weather`). The primary labels are therefore
  **reference-like (AQUA_M-T), not the official `Brasil_sat_ref` series**; 46 reference
  positive cell-days (~0.76%) are not in the primary table. The configuration, README
  and validation memo say this. Severity: informational/low; not leakage.
* **FRP semantics nuance (R2):** `fire_reference.py:32-33` treats `frp > 0` as valid,
  while the all-sats table treats any non-null FRP as valid. AQUA_M-T has 19 detections
  with FRP = 0 and 99 NaN: reference `n_frp_valid` sums to 16,680 vs 16,699 in the
  all-sats AQUA-only rows; `frp_sum` (1,716,096.1 MW), `frp_max` (3,722.5 MW) and the
  fire-history FRP features (`fh_cell_frp_*`, built from `frp_sum`) are unaffected.
* **All-sats secondary is unused (S1):** `labels.secondary_table` appears only in the
  two configs; no code path reads it, and no all-sats sensitivity run exists in
  `artifacts_smoke` or the final `artifacts/` (final metrics/results_tables use only the
  reference-like labels). Not leakage; a documented gap vs architecture/README wording
  ("kept for sensitivity"; README "Next phase" defers reference-vs-all-satellite
  sensitivity). The all-sats table is intact and hash-matches my task-1 output
  (`fee3db3d…`, 30,784 cell-days).

**Verdict:** PASS (labels and history consistently use the reference table; no
all-sats leakage into primary labels), with the reproducibility/semantics caveats above.

---

## 5. Static merge — PASS

* `features.py:237-248`: reads `static_features.parquet`; keeps `h3_cell` + numeric/bool
  columns (`select_dtypes`); explicitly drops `lc_dominant_code`; `lc_dominant` (string)
  is not selected. The merge is `many_to_one` on `h3_cell` and does not change row
  counts.
* Verified against the file: `static_features` has 49 columns — strings are only
  `h3_cell` and `lc_dominant`; 47 numeric columns, of which `lc_dominant_code` is
  dropped and 46 merge into the store (all 46 expected numeric columns present; none
  missing; no unexpected static-like columns).
* `lc_valid_frac` and `terrain_valid_frac` are numeric and **are in the store**, but
  are in `EXCLUDE` (`modeling.py:55-57`) and appear in no specialist or baseline; no
  constant/unused feature leaks into a model. The four static columns constant on the
  train split (`lc_snow_frac`, `lc_mangrove_frac`, `lc_moss_frac`, `road_len_other_km`)
  are dropped before training (`modeling.py:268-272`), based on train only.
* Static values are constant over time per cell and identical to
  `static_features.parquet` (checked for sample columns). No target/fire columns are
  present: the only `*frp*` matches in the store are the two pre-target fire-history
  features `fh_cell_frp_30d/365d`; INPE `risco_fogo`, `numero_dias_sem_chuva`,
  `precipitacao`, `n_detections`, satellite/state/biome fields are absent.
* Feature-group reconstruction matches the saved `feature_groups.json` exactly
  (weather 13, wind 11, fire_history 18, road 17, terrain 20, settlement 12, fuel 14;
  **76 unique model features**; no feature assigned only via the unassigned→fuel
  fallback; all model features numeric).
* **Caveat (not target leakage):** static covariates are not point-in-time — WorldCover
  2021, DEM, and an OSM snapshot from 2026-12-17 are applied to 2020–2024
  (`docs/static_features_notes.md:70-78`; README lines 160-162). This is a fixed
  covariate assumption documented as a limitation, not label leakage.

**Verdict:** PASS.

---

## 6. Dtypes / NaNs in the feature store — PASS (final verified)

Final `data/processed/feature_store.parquet`: **2,325,771 × 87**; 0 duplicate keys;
**0 missing values in any column** (all 18 `wx_*`, 18 `fh_*`, 46 static numeric, label,
split, flags); balanced panel 1,273 × 1,827; same 87-column schema and dtypes as smoke:
60 float64, 18 float32, 3 string (`h3_cell`, `local_date`, `split`), 3 int64, 1 int16
(`wx_dry_spell_days`), 1 int8 (`label`), 1 bool (`is_spatial_holdout`). All 76 model
features are numeric; 4 constant static columns + 2 validity fractions +
`is_spatial_holdout`/keys/label are not model inputs. No NaN in fire history or weather;
`weather_cell_day` has 0 missing on 2,325,771 rows. Labels are int8 `{0, 1}`.

Smoke store (`8b68d5e1…`, 1,395,208 × 87) has the same schema and 0 NaN; it is superseded.

**Verdict:** PASS (final).

---

## 7. Meta / calibration — PASS

* Split isolation: `train`/`cal`/`test` are read from the store's `split` column
  (`modeling.py:255-262`); specialist fits use only `train[features]`/`y_train`
  (`modeling.py:290-306`). No validation split is used for hyperparameter selection;
  `_lgbm()` is fixed (`modeling.py:95-109`).
* Specialist outputs are raw LightGBM probabilities (`predict_proba`, lines 294-295);
  the saved joblib files contain only `{"model", "features"}` — no Platt/isotonic
  calibrator. `raw_cal`/`raw_test` are used only for the meta and equal-average.
* Meta: `X_cal`/`X_test` are logits of raw probabilities (clipped to 1e-7…1−1e-7);
  `_fit_meta(X_cal, y_cal)` (`modeling.py:112-128, 308-313`) fits a logistic loss with
  non-negative weights (bounds 0…5), free intercept (bounds −10…10), L2 1e-5 on weights
  only. 2023/cal labels are used only here; test labels are used only for `evaluate`.
* **Final reproduction (2024 test / 2023 calibration):**
  * recomputed meta weights (fit on 2023 only) = `{weather 0.421441, wind 0.031134,
    fire_history 0.837075, road 0, terrain 0.258908, settlement 0, fuel 0.026800}`,
    intercept `4.104053` — matches `meta.json` and `metrics["meta"]` to <1e-8; all
    weights ≥ 0; sum 1.5754; normalized weights match `meta.json` (fire_history 0.531,
    weather 0.268, terrain 0.164, wind 0.020, fuel 0.017);
  * `p_final == expit(intercept + X_test @ w)` exactly; final test metrics: PR-AUC
    **0.22177**, ROC-AUC **0.96492**, Brier 0.00215, log-loss 0.00908, top-10% recall
    0.927, lift 9.27; calibration-split PR-AUC 0.18995 (in-sample for the meta);
  * fitting the same meta on **test** labels gives different weights (`fire_history
    0.872`, `wind 0.107`, `terrain 0.187`, `weather 0.018`, `fuel 0.083`, `settlement
    0.022`, intercept differs), so the artifact is a 2023 fit, not a test fit;
  * raw specialist predictions reproduce `p_<name>` columns bit-exactly and all metrics
    (7/7); equal average (PR-AUC 0.0777), all-features baseline (0.2265), weather+wind
    (0.0101), climatology (0.0154) and persistence (0.1562) all reproduce their saved
    predictions/metrics; retraining reproduces final artifacts exactly (§3);
  * smoke reproduction (fit on 2021, test 2022) behaved the same way: weights/intercept
    matched `artifacts_smoke`, test PR-AUC 0.05267, calibration PR-AUC 0.1442.
* Calibration metrics are **in-sample for the meta**: the reported "calibration" PR-AUC
  (final 0.18995 on 2023; smoke 0.1442 on 2021) is the meta's own fit period; only the
  test year (final 2024 with 903 positives, PR-AUC 0.22177; smoke 2022, 119 positives)
  is out-of-sample. Specialist calibration metrics are out-of-sample for the specialists
  (trained on train only), but the test year is the primary comparison and is untouched.
  No double-dipping found: no per-specialist calibrator is fit on the calibration split,
  and there is no final recalibration on test. `_fit_meta` uses a single 2023 fit; 2024
  is evaluated once. The final report (results_tables) presents test metrics and does not
  present the in-sample meta calibration as a validation result; README notes the meta
  Brier/log loss are worse than the single LightGBM.
* `_shap_summary` (`modeling.py:206-229`) runs on a 5,000-row **test feature** sample
  (seed 0) for interpretation only; it does not use labels and does not affect
  training/meta. It is present in the final artifacts (`top_shap` for all 7 specialists
  and the all-feature baseline; smoke lacked it); no leakage.

**Verdict:** PASS (final).

---

## 8. Other cross-year / target-day checks

| Area | Check | Result |
|---|---|---|
| Fire-history windows | 7/30/365-day counts, FRP, episodes, days-since, distance across 2019→2024 boundaries | **PASS** — exact independent recompute (§2); no year reset (min days-since = 1; 2020-01-01 windows use 2019-12-31; 365-day windows span years) |
| Fire episodes | gap-3 logic across year boundary | **PASS** — independent recompute of `fh_cell_episodes_365d`/`fh_neighbor_episodes_365d`/days-since matches exactly |
| Weather rolling rain/dry-spell | cross-year continuity | **PASS (final, fixed)** — 54 raw files → 177,552 grid-days (81 × 2,192); rebuild from raw identical; independent trailing 7/30/60/90 recompute from 2019 max diff **0**; dry-spell and season match; 2020-01-01 30d = **128.2 mm** (was 12.5; includes Dec 2019); 2024-01-01 30d = 135.8; final cell-days 2,325,771 with 0 missing; final store differs from pre-fix smoke exactly on the expected rows (7d 22,906; 30d 110,743; 60d 225,313; 90d 339,883; dry 349) (§9 W1) |
| Weather target day | target-day weather allowed by design; no future weather | **PASS by design** — daily aggregates use the target date; rolling windows are trailing, current-day-inclusive, no forward days; target-day ERA5 is an oracle caveat, documented (`architecture.md`; README limitations; `review_notes.md`). Not label leakage |
| Seasonality | `wx_season_*` from day-of-year | **PASS** — no state across years, verified in memory |
| Static | time-invariant | **PASS** — constant per cell; snapshot-timing caveat (§5) |
| Labels | reference table; local date; no 2019 targets | **PASS (final)** — 5,120 store positives = ref 2020–2024; 2019 absent from store; all-sats not used |
| Baselines | climatology/persistence/weather+wind/all-features | **PASS (final)** — train-only; counterfactual label flip unchanged; retrain identical; predictions reproduce artifacts |
| Meta | only calibration split; no test labels | **PASS (final)** — reconstructed from 2023; test-fit differs; no calibrators; §7 |
| Split | 2020/2021/2022 (smoke), 2020–22/2023/2024 (final) | **PASS (final)** — 1,395,208 / 464,645 / 465,918; 3,487 / 730 / 903 positives; balanced, disjoint |

No other stateful feature, rolling window, lag, encoder fit, imputer, scaler or
target-derived statistic was found that crosses a split boundary or uses target-day
fire. `is_spatial_holdout` is time-invariant and is not a model input.

---

## 9. Findings (bugs, metadata, caveats)

### W1 — Weather rolling rain / dry-spell reset every 1 January — **Medium** (non-leakage; **fixed and verified in final**)
* **What/where:** pre-fix `weather.py` called `_hourly_to_daily()` per payload, i.e. per
  (9-point grid chunk, single calendar year); `rolling(7/30/60/90)` and `_dry_spell`
  were computed inside each payload/year, so January values never saw December of the
  previous year. (Current code: `_hourly_to_daily` returns base daily values only,
  `weather.py:95-126`; `_add_sequence_features` runs after concatenating all years,
  `weather.py:129-157`; `build_grid_daily` lines 160-179.)
* **Evidence:** smoke `weather_grid_daily` matches a per-year-reset recomputation
  exactly (max diff ≤2.3e-13); vs true trailing windows from 2019 on the smoke panel
  (2020–2022): `wx_rain_7d_sum` 22,906 cell-days wrong (1.64%); 30d 110,743 (7.94%);
  60d 225,313 (16.15%); 90d 339,883 (24.36%); `wx_dry_spell_days` 349 (0.03%); all
  mismatches in Jan–Mar of each year. Example grid (-16.0, -56.75), 2020-01-01: stored
  30d 12.5 mm vs true 128.2 mm; 2021-01-01 stored 30d 0.4 vs 152.2.
* **Leakage?** No — it under-uses past data, never future data. It is a feature-correctness
  bug affecting early-year weather features.
* **Status (final):** fixed by the lead at 11:39 (independently found); the patched
  functions were verified in memory on cached 2019–2022 raw, then **verified on the
  final 2019–2024 build**: rebuilding `weather_grid_daily` from the 54 raw files
  reproduces the built table exactly (max diff 0 over all 21 columns); an independent
  trailing-window recomputation from 2019 matches `wx_rain_7d/30d/60d/90d_sum` (max diff
  0), `wx_dry_spell_days` and `wx_season_*`; 2020-01-01 30d = 128.2 mm (was 12.5),
  2024-01-01 30d = 135.8 mm; the final store's 2020–2022 weather differs from the
  pre-fix smoke store on exactly the expected rows (7d 22,906; 30d 110,743; 60d
  225,313; 90d 339,883; dry 349) and matches the fixed values. **Smoke artifacts remain
  stale** and were not used for final numbers. Effect on results: the smoke metrics used
  pre-fix weather features; final metrics are built from the fixed store (§10).
  **Not leakage:** the old bug never used future rows; it truncated the past window.

### M1 — Hard-coded split labels in artifact metadata — **Low** (no numeric impact; smoke metadata wrong; **fixed after interim, verified in final**)
* **Pre-fix:** `modeling.py` hard-coded `setting` `train 2020-2022 / calibration 2023 /
  test 2024`, `meta.json` `calibration_split: "2023"`/`test_split: "2024"` and the note
  "fitted on 2023"; `notes.specialist_probabilities` also said "calibrated on 2023".
  Actual smoke run used `pantanal_res6_smoke.yaml` (train 2020, cal 2021, test 2022), so
  `artifacts_smoke/meta.json` says 2023/2024 and `artifacts_smoke/metrics.json["setting"]`
  says 2020-2022/2023/2024 while the splits are 2020/2021/2022 (row counts prove it).
  No leakage and no numeric effect; smoke metadata must not be cited as final.
* **Fixed in current code (verified after interim):** `setting` now derives from
  `cfg["time"]` (`modeling.py:373-380`), `meta.json` `calibration_split`/`test_split`
  and note derive from `cfg["time"]` (`modeling.py:403-410`), and
  `normalized_weights` is exported. **Verified in final artifacts:** `artifacts/meta.json`
  has `calibration_split: "2023-01-01..2023-12-31"`, `test_split:
  "2024-01-01..2024-12-31"`, and `metrics["setting"]` has train
  `"2020-01-01..2022-12-31"`, calibration `"2023-01-01..2023-12-31"`, test
  `"2024-01-01..2024-12-31"`. **`artifacts_smoke` were not rebuilt**, so they still
  contain the old 2023/2024 strings; they are development evidence only.

### M2 — `subsample=0.8` in `_lgbm` is a no-op — **Low** (no leakage; **fixed after interim**)
* Pre-fix: `subsample=0.8` without `subsample_freq`; saved smoke models show
  `subsample_freq: 0`, so row bagging was disabled (LightGBM only samples rows when
  `subsample_freq > 0`); effective model was deterministic full-data boosting with
  column subsampling.
* **Fixed in current code:** `subsample_freq=1` added (`modeling.py:103`), so
  `subsample=0.8` is now active. **Verified in final models:** saved params show
  `subsample=0.8`, `subsample_freq=1`; retraining `fire_history`, `weather` and
  `baseline_all_features` from train with current `_lgbm()` reproduces the final
  predictions with **max diff 0.000e+00**. **Smoke artifacts were trained without row
  bagging** (and before the weather fix), so smoke metrics are not comparable to the
  final ones. Not a leakage issue.

### M3 — `is_spatial_holdout` is prepared but unused; stale docstring — **Low/Info** (**docstring fixed after interim**)
* The flag is created in `features.py:200-217, 275-277` and carried into predictions
  (`modeling.py:385`), but appears nowhere else in modeling/metrics (only `EXCLUDE` line
  55 and the prediction column); it is not used to exclude cells from training, not
  used to fit the meta, and no spatial metrics are reported.
* **Fixed:** the `_spatial_holdout` docstring now says it is "prepared for a future
  spatial-generalisation experiment; the MVP does not exclude these cells from
  training, so it is not a spatial validation" (`features.py:205-206`), matching
  `architecture.md:233-236, 379-380`, README limitations and `review_notes.md:42-44`.
  Verified in the final artifacts: no spatial metrics exist, and the flag is used only
  as the prediction column (75,762 of 465,918 test rows flagged, 16.26%). No leakage;
  no effect on temporal results. A single-block eastern-strip holdout was added after
  this audit (see §13); full blocked spatial CV remains deferred (a stricter check would
  also hold out those cells from history features and weather).

### R1 — External `Brasil_sat_ref` validation — **Low/Info** (**documented after interim**)
* The comparison is now documented in `docs/reference_label_validation.md`
  (`8035e521…`, 11:45:12): 6,015 reference cell-days vs 5,969 AQUA_M-T cell-days (common
  5,969, only-reference 46, only-AQUA 0), coverage 99.24%, strict subset, raw reference
  ZIPs cached only temporarily and not committed, comparison script interactive/not
  committed. Verified internally: primary table = exact AQUA_M-T subset, subset of
  all-sats. This resolves R1 as a documented caveat, though the external comparison is
  still not independently reproducible from the repository alone. Not leakage.

### R2 — Reference FRP validity uses `frp > 0` — **Low** (semantics; negligible; **documented after interim**)
* `fire_reference.py:32-33`: 19 AQUA_M-T detections with FRP = 0 are counted in
  `n_detections` but not `n_frp_valid` (ref 16,680 vs all-sats 16,699); `frp_sum`,
  `frp_max` and all fire-history FRP features are unchanged. Documented in
  `docs/reference_label_validation.md:40-43`; align the convention if `n_frp_valid` is
  compared across tables.

### S1 — All-satellite secondary table is not used — **Info** (open)
* `labels.secondary_table` is only in configs; no code path reads
  `fire_cell_day.parquet` and no sensitivity run exists in `artifacts_smoke` or the
  final `artifacts/`. The all-sats table is intact (`fee3db3d…`, 30,784 cell-days); the "secondary/sensitivity"
  claim is currently aspirational (README "Next phase" lists reference-vs-all-satellite
  sensitivity). Not leakage.

### P1 — Reproducibility of smoke artifacts through scripts — **Low** (**fixed after interim**)
* Pre-fix: `scripts/04_build_feature_store.py` and `05_train_specialists.py` called
  `load_config()` with no `--config`, so the smoke config could not be built through the
  CLI; smoke artifacts were evidently built with module functions directly, and the
  smoke weather store predates the weather fix.
* **Fixed:** `--config` added to `scripts/04`, `05`, `07` (`06` already had it);
  `src/h3wildfire/reporting.py` and `mapping.py` and `docs/map_notes.md` now exist, and
  the final `artifacts/` (metrics, meta, predictions, results tables, models, map) are
  present, so README references are satisfied. Also `scripts/05`'s docstring still says
  "calibrate them" although no per-specialist calibrator is fitted (cosmetic; consider
  "train ... and fit the meta combiner").

### E1 — SHAP diagnostics added after smoke — **Info** (present in final)
* Current `modeling.py` adds `_shap_summary` (`modeling.py:206-229`) and `top_shap` in
  metrics (`303, 358`); smoke artifacts lack them, while final artifacts include
  `top_shap` for all 7 specialists and the all-feature baseline (5,000-row sample,
  seed 0). SHAP uses test **features** only (no labels), is interpretation-only and does
  not touch training or the meta. No leakage.

### V1 — Map date selection metrics are label-free; map manifest covers the 09-12 run — **Info** (reporting; no leakage)
* **Corrected after checking `mapping.py:371-393`:** the daily selection metrics
  `top10_mean`, `p_sum`, `p_max` are computed **only from `p_final`** (mean/sum/max of
  predicted probabilities); `label_row` is used only for `n_observed` captions/overlays.
  Date selection is therefore **label-free**. An earlier interim note suggesting
  label-aware selection was wrong and is withdrawn.
* Final `artifacts/map/`: `map_manifest.json` and `risk_map_time_slider.html`
  (12:09:49) correspond to the **2024-09-12** run with `--date 2024-09-12`
  (`user_specified: true`; daily `top10_mean` of `p_final` = 0.8639; 28 observed
  positives; PNG `risk_map_2024-09-12.png`). `risk_map_2024-09-13.png` (12:08:55) is
  from an earlier run; 2024-09-13 is the highest label-free `top10_mean` `p_final` date
  (0.8954, also max `p_sum`/`p_max`, **0 observed positives**). README lines 134–149
  document both PNGs and the contrast. The lead's handoff "selected 2024-09-13" is
  imprecise: the HTML/manifest selected **09-12**; both PNGs are intentional. If 09-13
  is meant to be the primary map, regenerate the manifest/HTML for it and remove the
  stale PNG; otherwise nothing is wrong. No leakage; no effect on model results.

### V2 — Absolute paths and map-manifest coverage in generated reports — **Info** (portability)
* `artifacts/results_tables.md` line 3 embeds the absolute Windows path to
  `metrics.json` (`D:\…\artifacts\metrics.json`), and `artifacts/map/map_manifest.json`
  embeds absolute input/output paths; relative paths would be portable. Minor.
* `map_manifest.json` describes only the last map run (09-12); the 09-13 PNG has no
  separate manifest/HTML (README documents it). If both maps are deliverables, emit two
  manifests or a combined index. Cosmetic/reporting; no leakage.
* `artifacts/results_tables.md` line 3 says "All numbers are on the untouched 2024 test
  split", but the file also includes 2023-fitted meta weights and 2019–2024 primary-label
  counts; harmless imprecision (the model metrics and SHAP sample are test-only; weights
  and label counts are clearly labelled in their sections). No leakage.

### E2 — Target-day ERA5 is an oracle; rain windows are current-day-inclusive — **Design caveat, not leakage**
* All weather features for the target day (temperature, RH, rain, wind, dry-spell,
  season) are derived from ERA5 reanalysis for the target date; this is a perfect-forecast
  upper bound, explicitly documented (`architecture.md:27, 366`; README limitations;
  `review_notes.md:11`). It is not label leakage (labels are fire detections; weather is
  a legitimate covariate, though not an operational forecast).
* `wx_rain_7d/30d/60d/90d_sum` and `wx_dry_spell_days` include the target day itself
  (rolling window ending at `d`); there is no future day. If "previous N days" strictly
  excluding the target day were intended, shift the window by one; the README/architecture
  describe target-day weather as part of the feature set, so current behaviour is
  consistent with the design. Fire-history features remain strictly pre-target.

### Other checks that passed
* `feature_groups.json` reproduced exactly from store columns + constant filter; no
  fallback assignment; no excluded/target column in any group; all model features
  numeric; 4 constants (train-only) dropped; 76 unique features.
* No `label`/`split`/`is_spatial_holdout`/ID/coordinates/validity fractions in model
  features; no INPE `risco_fogo`/dry-days/precipitation; no target-day fire/FRP.
* Final test predictions: 465,918 rows (2024-01-01…2024-12-31), 903 positives, keys and
  labels equal store test rows, 0 NaN, p in [1.9e-05, 0.999993]; meta, equal average and
  all baseline columns reproduce.
* `fire_history` file ordering is date-major × grid-cell order; 2020–2022 values are
  identical between the smoke and final files (final is a superset); final fire history
  matches final ref and the strict pre-target recompute; final store merge is 100%
  (2,325,771 both).
* Final `meta.json`/`metrics.json` split strings derive from config (M1); final SHAP
  present; `results_tables.md` and README numbers match metrics (903 test positives,
  465,918 test rows; meta PR-AUC 0.2218; all-features 0.2265); final `artifacts/` (not
  `artifacts_smoke/`) is referenced.

---

## 10. Final re-check — all items verified (2026-12-17 12:05–12:12)

| # | Check | Criterion | Final observed | Verdict |
|---|---|---|---|---|
| 1 | Weather tables | 54 raw files; 177,552 grid-days (81 × 2,192); 2,325,771 cell-days; 0 NaN | 54; 177,552; 2,325,771; 0 missing | **PASS** |
| 2 | Weather trailing windows | continuous from 2019; 2020-01-01 30d = 128.2; no future days | raw rebuild identical (max diff 0 over all cols); independent trailing 7/30/60/90 from 2019 max diff **0**; dry-spell & season match; 2020-01-01 30d **128.2** (was 12.5), 7d 31.1; 2024-01-01 30d 135.8; current-day-inclusive, no forward days | **PASS** |
| 3 | Final store structure | 2,325,771 × 87; 0 NaN; balanced; unique; 0 unused; no 2019 rows | all; 0 NaN; 1,273 × 1,827; 0 dup; 0 unused; 0 rows in 2019 | **PASS** |
| 4 | Final splits | train 2020-01-01…2022-12-31 1,395,208 (3,487); cal 2023 464,645 (730); test 2024 465,918 (903) | all; disjoint; config dates | **PASS** |
| 5 | Labels | = ref 2020–2024 (5,120); 2019 excluded; all-sats unused | identical sets (5,120); 2019 absent; all-sats not merged | **PASS** |
| 6 | Fire history | strict pre-target; 18/18 recompute; min days-since 1; new-fire `fh_cell_fire_1d`=0; leaky differs on 5,120 | 18/18; min 1; 3,735 new-fire rows all 0; leaky differs on 5,120; store merge 100% (2,325,771) | **PASS** |
| 7 | Static / groups | 46 numeric; no identifiers/non-numeric; no INPE/target; groups = artifact; 76 | all; 4 constants; `lc_dominant*` absent; groups match `artifacts/feature_groups.json`; 76 | **PASS** |
| 8 | Specialists | raw probabilities; train-only; retrain identical; `subsample_freq=1` | 7/7 predictions & metrics exact; retrain diff 0.000e+00; params confirmed; joblib only `model`+`features` | **PASS** |
| 9 | Meta | fit on 2023 only; weights/intercept match; `p_final`; test-fit differs; no calibrators | weights/intercept match <1e-8; `p_final` exact; test-fit differs; calibration PR-AUC 0.18995 (in-sample), test PR-AUC 0.22177 | **PASS** |
| 10 | Baselines | train-only; label-flip invariant; reproduce artifacts | all match; flip unchanged; retrain identical | **PASS** |
| 11 | Final artifacts | 465,918 predictions / 903 positives / 2024; no NaN; keys+labels; metadata; SHAP; results; maps | all; 0 NaN; p ∈ [1.9e-05, 0.999993]; metadata dates derived; SHAP present; results & maps present | **PASS** |
| 12 | Reporting | final artifacts (not smoke); README numbers; map documented | results_tables uses `artifacts`; README 465,918/903; both maps documented; V1/V2 notes only | **PASS with notes** |
| 13 | Open / deferred | S1 all-sats sensitivity; R1 external ref reproducibility; M3 spatial validation | not implemented / documented | **OPEN** (not leakage) |

**Final headline numbers:** meta test PR-AUC **0.2218**, ROC-AUC **0.9649**, Brier 0.00215,
log-loss 0.00908, top-10% recall 0.927, lift 9.27; all-features baseline PR-AUC 0.2265
(meta is close but not better); fire_history specialist 0.2021; equal average 0.0777;
persistence 0.1562; climatology 0.0154; weather+wind 0.0101; weather 0.0070; wind 0.0057;
road 0.0138; terrain 0.0159; settlement 0.0122; fuel 0.0213. Test base rate
903 / 465,918 = 0.194%. Meta weights: weather 0.4214, wind 0.0311, fire_history 0.8371,
road 0, terrain 0.2589, settlement 0, fuel 0.0268; intercept 4.1041 (fit on 2023 only).
The meta's Brier/log loss are worse than the single all-feature LightGBM (README notes
this); both PR-AUC values are on the untouched 2024 test year.

Expected reference label counts (for label-alignment check):
2020 3,013; 2021 355; 2022 119; 2023 730; 2024 903; total 5,120 (2019 849 = history
only). All-sats secondary: 30,784 positive cell-days; 2020 13,503; 2021 2,044; 2022 907;
2023 6,176; 2024 4,000; 26,630 for 2020–2024.

---

## 11. Reproduce this audit

All checks are read-only and can be re-run against the final data by adapting the paths.
Representative Python checks used:

```python
# fire history: independent strict-pre-target recomputation
from h3wildfire.features import _window_sum  # reference; but recompute independently
# (explicit shift sums for [t-window, t), separate episode/days-since loops,
#  h3.grid_disk(cell,1) adjacency, haversine distances, dates from history_start)
# compare all 18 fh_* columns on (h3_cell, local_date) for smoke and final

# label / split / static / weather checks
store = pd.read_parquet("data/smoke_processed/feature_store.parquet")
ref   = pd.read_parquet("data/smoke_processed/fire_cell_day_ref.parquet")
assert set(zip(store.loc[store.label==1,"h3_cell"], store.loc[store.label==1,"local_date"])) == \
       set(zip(ref.loc[(ref.local_date>=pd.Timestamp("2020-01-01")) & (ref.local_date<=pd.Timestamp("2022-12-31")),"h3_cell"],
                 ref.loc[(ref.local_date>=pd.Timestamp("2020-01-01")) & (ref.local_date<=pd.Timestamp("2022-12-31")),"local_date"].astype(str)))
# model/meta reproduction: load joblib models, predict cal/test; modeling._fit_meta(X_cal, y_cal);
# compare weights/intercept to meta.json; p_final = expit(intercept + X_test @ w)
```

Environment: Windows, Python 3.13.2, pandas 3.0.2, numpy 2.3.5, h3 4.5.1, LightGBM 4.7,
scikit-learn 1.8, joblib, pyarrow 24.0.0. Audit ran 2026-12-17 ~11:35–12:12 Europe/Paris
(interim 11:50; final 12:05–12:12). Final checks added: raw-weather rebuild and trailing
recomputation; final-store structure/labels/static/groups; final specialist/meta/baseline
reproduction and retraining; final artifact/metadata/results/map checks. No project files
other than this memo were modified by the auditor; no model or data were rebuilt by the
auditor (all final builds were done by the lead; the auditor only read and recomputed in
memory).

## 12. Audit limitations

* The final weather/store/artifacts are fully audited in §10. `data/smoke_*` and
  `artifacts_smoke/` are retained as pre-fix development evidence; their weather,
  metadata and metrics are superseded and must not be cited as final.
* `Brasil_sat_ref` raw data are not in the workspace; its overlap with AQUA_M-T rests on
  the lead's comparison documented in `docs/reference_label_validation.md` (raw reference
  ZIPs were temporary). The primary labels are reference-like AQUA_M-T, not exact
  `Brasil_sat_ref` (46 reference cell-days / 0.76% not covered).
* Static rasters/DEM/OSM were not independently re-derived; the merge/leakage properties
  of the static table were audited, not the geospatial computation (see
  `docs/static_features_notes.md`). Static covariates are 2021/2026 snapshots applied to
  2020–2024 (documented limitation, not target leakage).
* Some report metadata is not covered by automated tests: `map_manifest.json` reflects
  only the last run (09-12; the 09-13 PNG is documented in README), and generated reports
  embed absolute paths (V1/V2, cosmetic). `results_tables.md`/README numbers were
  cross-checked against `metrics.json`.
* The audit is a manual code review plus targeted independent recomputation and
  reproduction, not a formal proof; the exact-recompute, counterfactual and retraining
  checks provide strong evidence for the final files. All-satellite sensitivity remains
  deferred (S1). A single-block spatial holdout was added after the main audit — see the
  post-audit addendum in §13.

---

## 13. Post-audit addendum: spatial block holdout (2026-12-17 ~12:20–12:28)

**Scope (read-only):** `src/h3wildfire/spatial_check.py` (`920e1f2f…`, 7,481 B,
12:17:44), `scripts/08_spatial_check.py` (`7d9658ba…`, 611 B, 12:17:42),
`artifacts/spatial_validation.json` (`5fdb43d0…`, 15,672 B, 12:18:37), spatial sections
of `artifacts/results_tables.md` (`a70a5ee7…`, 12:19:45), `README.md` (`0340af2d…`,
15,001 B, 12:19:20), `docs/architecture.md` (`df4df4ab…`, 23,100 B, 12:19:24), plus
independent recomputation against the final feature store. Only this memo was written.

**Verdict:** **PASS** on holdout exclusion, baseline refits, counts/area and artifact
reproducibility. **No leakage found.** The spatial block adds an honest, clearly
caveated generalisation check; the meta combiner does not beat the single all-feature
LightGBM on the holdout. Caveats are substantive but documented/quantified below
(history not masked; weather grid not held out; one non-random block with low
prevalence). Reporting: `results_tables.md`/architecture/README narrative are consistent
with the artifact, except **two README table errata** (see §13.4).

### 13.1 PASS/FAIL

| # | Check | Verdict | Evidence |
|---|---|---|---|
| 1 | Holdout definition / geometry / area | **PASS** | 207 cells / 7 res-4 parents / **7,754.33 km²**; easternmost 7 of 34 res-4 parents (`round(34×0.2)=7`), deterministic from parent longitude only (no labels); 1 connected component under H3 adjacency; 16.26% of cells / 16.46% of AOI area; matches artifact and README |
| 2 | Holdout excluded from specialist + meta fitting | **PASS** | `spatial_check.py:35-40,57-60,77`; fitting sets: train 1,168,336 rows (3,244 positives, 1,066 cells), cal 389,090 (675, 1,066 cells), both ∩ holdout = 0; meta fit on non-holdout 2023 only; 2023 holdout (75,555 rows / 55 positives) evaluated only; 2024 holdout (75,762 / 63) evaluated only |
| 3 | Baselines refit on non-holdout train | **PASS** | all-feature baseline fit on 1,168,336 non-holdout train rows (`spatial_check.py:84-86`); persistence/climatology fit on non-holdout train (`:92-97`); reproduced exactly; climatology holdout is constant global rate (ROC 0.5) because holdout cells are absent from training — expected, not a bug |
| 4 | Counts / positives / row arithmetic | **PASS** | Holdout rows: train 226,872 (243 positives), 2023 75,555 (55), 2024 75,762 (63) = 378,189; 207×1,096 / 207×365 / 207×366; seen 2024 390,156 (840) + holdout 75,762 (63) = 465,918 (903); cal 389,090 (675) + holdout 75,555 (55) = 464,645 (730); train 1,168,336 (3,244) + 226,872 (243) = 1,395,208 (3,487); artifact counts all match |
| 5 | Artifact reproduction (independent refit) | **PASS** | Refitting 7 specialists, meta, all-feature baseline, persistence and climatology on the non-holdout subsets reproduces **every** spatial artifact value: meta weights/intercept `{weather 0.442047, wind 0.028017, fire_history 0.832769, road 0, terrain 0.238860, settlement 0, fuel 0.025309}`, intercept 4.040026; meta holdout 2024 PR-AUC **0.10787** / ROC **0.84845**; seen 2024 **0.22819** / 0.97189; holdout 2023 0.08544 / 0.91415; pooled 2023–2024 0.08467 / 0.88083; all-feature holdout 2024 **0.15606** / 0.87372, seen **0.24251** / 0.97227; persistence holdout 0.08899, seen 0.16321; climatology holdout 0.00083 / ROC 0.5, seen 0.01663 |
| 6 | No holdout-label leakage in code | **PASS** | Only non-holdout `train`/`cal` enter fits; fixed hyperparameters (`_lgbm`, no selection on holdout); feature groups/constants are label-independent (and identical when computed on non-holdout train); holdout labels used only in `evaluate`/ranking; target-day exclusion still holds on holdout rows (min `fh_days_since_fire` = 1; 361 holdout positives, of which 74 have `fh_cell_fire_1d` > 0 and 287 are new-fire rows all with `fh_cell_fire_1d` = 0; every holdout row with fire on the previous day has `days_since` = 1) |
| 7 | History features not masked (caveat) | **CAVEAT (quantified)** | Holdout cells' past fires and neighbours' fires remain in `fh_*`: 13,999/75,762 holdout-2024 rows (18.48%) have `fh_cell_fire_365d` > 0; 28/63 holdout-2024 positives; 6,303/31,671 fire-season rows; the 55 holdout-2023 positives enter 2024 history; 48 non-holdout boundary cells (52,608 train rows) have k-ring-1 neighbour features that can include holdout fires; all 207 holdout cells have a holdout neighbour. Not label leakage (past fires are observable at inference; target day still excluded), but this is a **blocked-label holdout**, not a clean-room spatial holdout |
| 8 | Shared weather block (caveat) | **CAVEAT (quantified)** | 22 weather grid points are used by holdout cells: **10 shared** with non-holdout cells, **12 holdout-only** (minimum distance to a training grid point: 0.25° for 9 of them, 0.354° for 1 and 0.5° for 2); 79/207 holdout cells sit on shared points; 0.25° grid averages 15.7 cells/point. Weather is not held out; "weather cells are shared" is true for 10/22 points but the eastern edge also has holdout-only points adjacent to training points |
| 9 | One block / uncertainty / prevalence | **CAVEAT (quantified)** | Single contiguous eastern strip (7/34 res-4 parents), non-random; 2024 holdout has only **63 positives** (55 in 2023; 118 pooled); no confidence intervals/bootstrap; holdout base rate 0.083% vs seen 0.215% (2023: 0.073% vs 0.173%). PR-AUC is prevalence-dependent: meta holdout PR-AUC/base ≈ 130× vs seen ≈ 106×; the ranking metrics show a genuine gap (ROC 0.848 vs 0.972; top-10% recall 0.698 vs 0.942; lift 6.98 vs 9.42), and the all-feature model generalises better on both (holdout 0.156 / ROC 0.874; seen 0.243) |
| 10 | Reporting consistency | **PASS with errata** | `results_tables.md` spatial section + caveat (line 173) and architecture (lines 239-243, 370-373, 405, 421-422) are consistent with the artifact; README narrative (134-155, 241-246) matches. **README errata:** line 145 all-feature "Seen 2024 PR-AUC" is `0.2320` but artifact/results_tables give **0.2425**; line 145 top-10% recall is `0.684` but artifact is 0.68254 → **0.683** (results_tables has 0.683). README omits seen persistence/climatology (results_tables reports 0.1632 / 0.0166) — not an error |

### 13.2 What is solid

* The spatial check is a clean **label-holdout**: no holdout cell's 2020–2024 label is
  used to fit any specialist, the meta or any baseline; 2023 holdout labels are held out
  from the meta fit (which uses non-holdout 2023 only). This is verified both by code
  inspection and by exact reproduction of the artifact from non-holdout subsets.
* Hyperparameters are fixed; no model selection, early stopping or feature selection uses
  the holdout. `feature_groups.json` comes from the full-train run, but the four constant
  features are identical on non-holdout train, and feature selection uses no labels.
* Holdout geometry/counts are internally consistent and reproducible: 207 cells, 7
  parents, 7,754.33 km² (7,753.3 / 7,754.9 km² under EPSG:6933 / 5880, so the area is
  robust to projection), 16.26% of cells, 16.46% of AOI area. The block is the
  easternmost 20% of res-4 parents (34 parents → 7), chosen only by parent longitude and
  contiguous (one H3-connected component).
* The conclusion is appropriately cautious: meta holdout PR-AUC 0.108 vs 0.228 seen; the
  single all-feature model is better on the holdout (0.156) and on seen cells (0.243);
  README states the temporal result should not be read as expected performance in a new
  region and that full blocked spatial CV remains future work.

### 13.3 Caveats / limitations (beyond the above)

1. **History not masked** — the main caveat. `fire_history_cell_day.parquet` was built
   once from the full reference table (target-day excluded, strictly pre-target), so
   holdout cells keep their own past-fire features and their neighbours' history; the
   block's 2023 fires also enter 2024 features. This is legitimate past information if
   the history table is available at inference, but it means the holdout tests *new-cell
   labels* rather than a completely unseen region. A stricter test would rebuild history
   without holdout-cell fires (architecture lists this as future work).
2. **Weather not spatially held out** — 10/22 holdout weather grid points are shared
   with training and the 12 holdout-only points are adjacent (0.25–0.5°); 0.25° ERA5 is
   much coarser than the H3 cells. Weather skill under a genuinely new climate region is
   not tested.
3. **One non-random block, low prevalence, small positive count** — 63 holdout positives
   in 2024 (55 in 2023; 118 pooled); no CIs; the eastern strip is not a random sample and
   has a lower base rate than the seen cells, so PR-AUC levels are not directly
   comparable across holdout and seen. The ranking gap (ROC/top-10% recall/lift) is the
   more robust signal. Note also that the spatial-check "seen 2024" numbers are on
   the non-holdout subset of test (390,156 rows, base rate 0.215%) rather than the full
   test year (465,918 rows, 0.194%), and the specialists/meta were retrained without
   the holdout; they are therefore not directly comparable to the main 2024 metrics
   (e.g. meta seen PR-AUC 0.228 vs main 0.222; all-feature 0.243 vs 0.227).
4. **Static covariates remain available** for holdout cells (WorldCover/DEM/OSM are
   cell-level and legitimate at inference; snapshots are 2021/2026 — same caveat as the
   main audit).
5. **Climatology holdout is degenerate** (constant global rate, ROC 0.5, PR-AUC = base
   rate) because holdout cells have no training-period history in the cell rates; this is
   expected and correctly reported (it is not a meaningful baseline for unseen cells).
6. **Not full spatial CV**: one block, one realization; no rolling/blocked folds, no
   block-bootstrap; results should be presented as a single stress test, not an estimate
   of spatial-generalisation variance.

### 13.4 Recommended (small) follow-ups

* Fix the two README table values (all-feature seen PR-AUC 0.2320 → **0.2425**; top-10%
  recall 0.684 → **0.683**) so README matches `spatial_validation.json`/`results_tables.md`.
* Optionally reword "weather cells are shared with training" → "weather is coarse and
  only partially shared: 10/22 holdout grid points are shared, the rest are adjacent".
* If a stricter spatial test is desired later: rebuild fire-history features with
  holdout-cell fires masked (and optionally hold out the eastern weather strip), and add
  block/bootstrapped uncertainty over the 118 pooled positives.
* Keep the holdout out of model/hyperparameter selection — it is currently an evaluation
  stress test only, which is the right use.

**Addendum verdict:** **PASS** (holdout exclusion, baseline refits, counts/area, artifact
reproduction, no leakage); **caveats documented** (history not masked, shared/coarse
weather, one non-random low-prevalence block); two README numeric errata to fix.
`results_tables.md`, architecture and README narrative otherwise agree with the artifact.
