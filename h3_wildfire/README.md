# H3 Wildfire Monitoring — small specialist-model MVP

A reproducible **H3-grid wildfire detection-risk** pipeline for the eastern
Pantanal (Brazil), built to be small, interpretable and honest about its
limits. It is part of the
[`JackyHuang75414/Wildfire-Monitoring`](https://github.com/JackyHuang75414/Wildfire-Monitoring)
fork.

> **What the output is:** the probability that the AQUA_M-T reference-like
> subset of INPE BDQueimadas reports at least one active-fire detection in an
> H3 cell during a target local day, given reanalysis weather and past fire
> history. It is a **detection-risk proxy**, not a verified ignition,
> burned-area, fire-front or operational alert probability.

## Pilot and status

| Item | Value |
|---|---|
| AOI | eastern Pantanal, Brazil: `lon -57.0 … -55.0`, `lat -18.0 … -16.0` |
| Grid | H3 resolution 6, **1,273 cells** (~36 km² each), clipped to Brazil |
| Time | local day, `America/Cuiaba`; 2019 history warm-up; train 2020–2022; calibration 2023; test 2024 |
| Primary label | ≥1 AQUA_M-T detection in cell on target local day (5,969 positive cell-days; 933 cells) |
| Secondary | all-satellite INPE table (30,784 positive cell-days; 17 sensors; documented) |
| Weather | Open-Meteo/ERA5 on a 0.25° grid (81 points), hourly → daily/wind/rain/dry-spell |
| Static | ESA WorldCover 2021 (10 m), Copernicus DEM GLO-30, OSM roads/places (snapshot 2026) |
| Models | 7 shallow-LightGBM specialists + non-negative logistic meta combiner |
| Evaluation | temporal holdout, PR-AUC/ROC-AUC/Brier/loss, top-10% lift, fire season, new/unburned vs continuation, per-day precision@K |
| Status | data pipelines, specialists, baselines, metrics, sample map and Leaflet time slider implemented |

## Data and label definition

- **INPE BDQueimadas** `focos_br_todos-sats` 2019–2024: 568,444 AOI detections
  (17 sensors). All-satellite data is kept for context and sensitivity.
- **Primary labels** use the **AQUA_M-T** subset: 16,798 points, 5,969 positive
  cell-days. The official INPE `Brasil_sat_ref` cell-day positives in the pilot
  overlap this subset to 99%+ (e.g. 2019 849/850, 2020 3,013/3,043, 2023
  730/735, 2024 903/906). AQUA_M-T also carries FRP. This avoids mixing
  geostationary and polar sensors with very different detection rates.
- **All-satellite caveats** (FRP coverage changes, fleet changes, exact
  duplicates) are documented in [`docs/fire_ingest_notes.md`](docs/fire_ingest_notes.md).
- **Labels are detections**, not fire events; cloud cover, overpass timing and
  sensor sensitivity bias them. INPE-derived `risco_fogo`,
  `numero_dias_sem_chuva` and `precipitacao` are never used as features.
- A target-day fire is never used in fire-history features. History is computed
  strictly before the target local day, with 2019 as warm-up.

## Model workflow

The full diagram and design rationale are in
[`docs/architecture.md`](docs/architecture.md). In short:

1. **Fire history:** for each cell and H3 k-ring 1, counts in the previous
   1/3/7/30/365 days; FRP sums over 30/365 days; episode-start proxies (a new
   episode after ≥3 fire-free days); days since last detection/episode; and
   distance to the nearest previous fire cell or episode-start cell (30-day
   window). All strictly pre-target.
2. **Weather and wind:** daily temperature, RH, rain, 7/30/60/90-day rainfall,
   dry-spell length, season; wind speed/gust/vector components; altitude and an
   elevation-derived oxygen partial-pressure proxy (`oxygen_proxy_hpa`).
3. **Static domains:** road length/density/distances, terrain elevation/slope/
   aspect, built-up/place/settlement features, WorldCover fuel fractions. Each
   static specialist also receives shared daily weather context, otherwise it
   would be constant per cell over time. This overlap is documented; weights are
   not independent causal attributions.
4. **Specialists:** seven shallow LightGBM classifiers (weather, wind,
   fire_history, road, terrain, settlement, fuel) with fixed hyperparameters.
   They output raw probabilities.
5. **Meta combiner:** non-negative logistic regression on the seven raw logits,
   fitted on 2023 only; intercept = final calibration. No per-specialist Platt
   calibration and no 2024 recalibration.
6. **Baselines:** train-only cell × month climatology, persistence logistic
   (1d/3d history), weather+wind, single all-feature LightGBM, and equal-weight
   average.

## Results

The evaluation is the untouched **2024** test year: **465,918 cell-days, 903
AQUA_M-T positive cell-days** (base rate 0.194%). Full tables are in
[`artifacts/results_tables.md`](artifacts/results_tables.md); raw JSON is in
[`artifacts/metrics.json`](artifacts/metrics.json).

### Headline test metrics

| Model | PR-AUC | ROC-AUC | Brier | Log loss | Top-10% recall | Top-10% lift |
|---|---:|---:|---:|---:|---:|---:|
| Meta combiner (7 specialists) | 0.2218 | 0.9649 | 0.00215 | 0.00908 | 0.927 | 9.27 |
| Single all-feature LightGBM | 0.2265 | 0.9666 | 0.00168 | 0.00754 | 0.927 | 9.27 |
| Fire-history specialist | 0.2021 | 0.9573 | 0.00168 | 0.00754 | 0.907 | 9.07 |
| Persistence logistic (1d/3d) | 0.1562 | 0.8840 | 0.00206 | 0.01233 | 0.790 | 7.90 |
| Equal specialist average | 0.0777 | 0.9390 | 0.00187 | 0.01057 | 0.843 | 8.43 |
| Climatology (cell × month) | 0.0154 | 0.7130 | 0.00193 | 0.01246 | 0.578 | 5.78 |

**Meta weights** (fit on 2023 raw logits): fire history **0.837**, weather
**0.421**, terrain **0.259**, wind **0.031**, fuel **0.027**, road **0.000**,
settlement **0.000** (weight sum 1.576; intercept 4.104). Normalised shares are
53.1% fire history, 26.8% weather, 16.4% terrain, 2.0% wind, 1.7% fuel.

### What the results say

- **The specialist stack is competitive but not better than the single
  all-feature model** on the untouched test year: the single model is slightly
  better on PR-AUC (0.2265 vs 0.2218), ROC-AUC, Brier and log loss, while top-10%
  recall/lift is identical (0.927 / 9.27). The meta stack beats persistence and
  climatology, and is close to the single model, but a simpler all-feature model
  is the honest default for raw probability quality. The specialist stack's
  value is decomposition and diagnostics, not proven extra accuracy.
- **Fire history + weather dominate.** Fire-history distance to recent fire /
  episode start is the strongest signal; trailing 60/90-day rain, temperature
  and RH also matter. The road, settlement, wind and fuel specialists receive
  little or no meta weight.
- **Static-domain specialists are weather-conditioned and weak after controls.**
  Their SHAP top features are mostly the shared weather context; road density,
  built-up/place and land-cover proxies contribute little at this grid and
  resolution. We cannot claim a robust positive/negative road effect from this
  pilot; road/terrain/settlement associations are reported only as weak,
  non-causal diagnostics. The terrain specialist's weight is largely shared
  weather plus minor elevation signal.
- **Continuation vs new/unburned rows differ sharply.** For new/unburned rows
  (no fire in the cell or k-ring in the previous 3 days), PR-AUC is **0.0114**
  (201 positives, base 0.044%); for continuation rows it is **0.2752** (702
  positives, base 8.74%). The model is much better at anticipating continuing
  active fire than at ranking genuinely new fire starts. In the July–November
  fire season, PR-AUC is **0.2319** and top-10% lift 9.20; outside the season it
  is 0.0054 (41 positives).
- **Per-day ranking** (days with ≥1 observed positive, 100 days): meta
  precision@5 = 0.286, recall@5 = 0.172; precision@10 = 0.246, recall@10 = 0.264.
  The single all-feature model is nearly identical; persistence and climatology
  are weaker.
- **Calibration:** meta Brier/log loss (0.00215 / 0.00908) are worse than the
  single lightGBM (0.00168 / 0.00754), so the meta probabilities are not better
  calibrated. The 2023→2024 prevalence shift and the no-per-model-calibration
  design are relevant; reliability is reported from raw test predictions only.

### Spatial block holdout

The 2024 temporal result is optimistic for unseen areas. A contiguous eastern
strip (207 H3 cells, 7 res-4 parents, 7,754 km², 16.3% of the grid) was removed
from base-specialist training and meta fitting; 2023 and 2024 holdout cells were
then evaluated (`scripts/08_spatial_check.py`,
`artifacts/spatial_validation.json`).

| Model | Holdout 2024 PR-AUC | Holdout ROC-AUC | Holdout top-10% recall | Seen 2024 PR-AUC |
|---|---:|---:|---:|---:|
| Meta combiner | 0.1079 | 0.8485 | 0.698 | 0.2282 |
| Single all-feature LightGBM | 0.1561 | 0.8737 | 0.683 | 0.2425 |
| Persistence logistic | 0.0890 | 0.7505 | 0.524 | — |
| Climatology | 0.0008 | 0.5000 | 0.048 | — |

The holdout has only **63 positives in 2024** (75,762 rows, base 0.083%; 55 more
in 2023), and the block is one coarse region. The 0.25° weather grid is only
partially held out: 10 of 22 holdout grid points are shared with training and the
rest are adjacent. Prior fire history is not masked (18.5% of holdout-2024 rows
have prior-year cell fire history; 2023 holdout fires enter 2024 features), and
past fires are legitimate at inference but mean this is a **blocked-label**, not
clean-room, spatial holdout. The meta combiner loses substantial PR-AUC on
unseen cells (0.108 vs 0.228 seen); the single all-feature LightGBM generalises
better on both this block (0.156) and seen cells (0.243). There is therefore
**evidence of a spatial-generalisation gap**, and the 2024 temporal numbers
should not be read as expected performance in a new region. Full blocked spatial
cross-validation with masked history and uncertainty intervals remains future
work.

The map on **2024-09-12** (28 observed positives) and the **2024-09-13**
highest-top-10-mean date (0 observed) illustrate both alignment and the
rarity/noise of daily positive cells; the time slider contains all 366 test
dates. Maps are retrospective detection-risk proxies, not alerts.

### Visuals

- [`artifacts/map/risk_map_2024-09-12.png`](artifacts/map/) — high-risk date with
  28 observed AQUA_M-T positives; top-3 predicted cells include observed cells.
- [`artifacts/map/risk_map_2024-09-13.png`](artifacts/map/) — date with the
  highest top-10 mean `p_final` (0.895), but 0 observed positives; illustrates
  that high risk is not a guarantee of a detection.
- [`artifacts/map/risk_map_time_slider.html`](artifacts/map/) — self-contained
  Leaflet page for all 366 test dates with a date slider, play/prev/next,
  observed overlay and top-cells panel (2-D MVP; Leaflet loaded from CDN, no
  basemap tiles).
- Development/smoke outputs are under `artifacts_smoke/map/` and are not part of
  the final result. The maps are retrospective detection-risk proxies, not
  ignition or operational alert maps.

## Quick start

Run from the repository root (`Wildfire-Monitoring`) or from this folder.

```bash
python -m pip install -r h3_wildfire/requirements.txt

# Full rebuild (large public downloads; data/ is git-ignored)
python h3_wildfire/scripts/00_build_h3_grid.py
python h3_wildfire/scripts/01_download_fire.py          # INPE all-satellite, cached + hash-pinned
python h3_wildfire/scripts/01b_build_reference_labels.py  # AQUA_M-T reference-like labels
python h3_wildfire/scripts/02_download_weather.py       # Open-Meteo; can be re-run to resume
python h3_wildfire/scripts/03_build_static_features.py  # WorldCover + DEM + OSM

python h3_wildfire/scripts/04_build_feature_store.py
python h3_wildfire/scripts/05_train_specialists.py
python h3_wildfire/scripts/07_make_report.py
python h3_wildfire/scripts/06_predict_and_map.py
python h3_wildfire/scripts/08_spatial_check.py   # optional contiguous block holdout
```

Open-Meteo's free API is weighted and rate-limited (5,000 weighted calls/hour at
the time of writing); the weather script caches each year/point chunk under
`data/raw/weather/` and resumes. Do not run it in parallel with other large
Open-Meteo requests. Raw data, cached weather and the feature store are not
committed.

## Configuration and key files

- [`configs/pantanal_res6.yaml`](configs/pantanal_res6.yaml) — AOI, H3, time
  splits, sources and paths.
- [`src/h3wildfire/`](src/h3wildfire/) — grid, fire ingestion, reference labels,
  weather, static features, history/feature store, modeling, report and mapping.
- [`docs/architecture.md`](docs/architecture.md) — workflow diagram, feature
  groups, validation design, limitations and next steps.
- [`docs/review_notes.md`](docs/review_notes.md) — independent review summary
  from four external models and the changes made in response.
- [`docs/fire_ingest_notes.md`](docs/fire_ingest_notes.md) — source/labels
  provenance, satellite mix, FRP caveats and reconciliation checks.
- [`docs/reference_label_validation.md`](docs/reference_label_validation.md) —
  AQUA_M-T vs INPE `Brasil_sat_ref` cell-day comparison (5,969/6,015 = 99.24%).
- [`docs/static_features_notes.md`](docs/static_features_notes.md) — WorldCover,
  DEM and OSM methods, CRS/resolution and caveats.
- [`docs/leakage_audit.md`](docs/leakage_audit.md) — independent leakage audit
  (target-day exclusion, splits, meta/calibration, static merge).
- [`docs/map_notes.md`](docs/map_notes.md) — map/time-slider usage.

## Environment

The MVP is small-model CPU-friendly; static raster/OSM processing is the heavy
part. The development environment was Windows with Python 3.13, `h3` 4.5.1,
LightGBM 4.7, scikit-learn 1.8, pandas/pyarrow, rasterio, geopandas, osmnx and
matplotlib. The YOLO/SAM3 image track is separate and uses a CUDA GPU for
inference; see the integrated notebook.

## Limitations (short version)

1. The label is a **detection**, not ignition or burned area; AQUA_M-T is one
   polar sensor, and cloud/overpass bias remains.
2. Target-day ERA5/reanalysis weather is an **oracle**; the MVP is a
   retrospective/nowcast detection-risk model, not a day-ahead forecast. Archived
   forecast issue times are needed for operational use.
3. The model can exploit active-fire **persistence**; new/unburned rows are
   evaluated separately and a persistence baseline is reported.
4. **Spatial generalisation is only partly tested.** One contiguous eastern-strip
   block holdout (207 cells, 7,754 km²) shows a clear gap: 2024 holdout meta
   PR-AUC 0.108 vs 0.228 on seen cells, with the single all-feature model at
   0.156. The block is coarse, weather cells are shared, holdout history was not
   masked, and the 2024 holdout has only 63 positives; full blocked spatial CV
   is future work.
5. 0.25° weather is shared by many res-6 cells; WorldCover 2021 and OSM 2026 are
   fixed context for 2020–2024; the Pantanal is mostly flat, so aspect and the
   oxygen proxy are weak.
6. Static-domain specialists are conditioned on shared weather; overlap means
   meta weights are not causal or independent domain trust.
7. This is a research/classroom risk score, **not an operational alert system**.

## Next phase

- Point-in-time forecast contract (archived forecasts, issue time, lead time).
- Cloud/observation-opportunity covariates; reference-vs-all-satellite
  sensitivity.
- New-episode target and blocked spatial cross-validation.
- Fuel-moisture/surface-water seasonality and higher-resolution weather.
- 1 h / 3 h / 6 h and time-slider/3-D handoff; Kimi 3-D scene and optional
  DS-assistant UI.
