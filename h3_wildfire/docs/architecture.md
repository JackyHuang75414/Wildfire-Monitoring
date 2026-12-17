# H3 Wildfire Monitoring — Architecture and MVP Plan

This document describes the small-model wildfire-risk MVP built on a Brazilian
pilot area. It reflects both the original design and the changes made after an
independent review by four external models (Gemini, GLM, Qwen and Kimi via
OpenCode Go). The code and results live in this repository; this file is the
method and hand-off reference.

## 1. Scope, label, and what the output means

- **Pilot area:** eastern Pantanal (Brazil), bounding box `lon -57.0 … -55.0`,
  `lat -18.0 … -16.0`, clipped to H3 cells whose centres are inside Brazil.
- **Spatial unit:** H3 resolution **6** (about 36 km² per cell; 1,273 cells in
  the pilot).
- **Time unit (MVP):** one row per H3 cell per **local day** in
  `America/Cuiaba`.
- **Primary target:** `y = 1` if the **AQUA_M-T** reference-like subset of INPE
  BDQueimadas reports at least one active-fire detection in the cell during the
  target local day, else `0`. The reference-satellite product
  `Brasil_sat_ref` matches this subset to ~99% on cell-days, and AQUA_M-T
  retains FRP. The all-satellite table is kept as a secondary/sensitivity
  product.
- **Why a single sensor:** all-satellite data mixes geostationary and polar
  sensors with different detection rates. Using AQUA_M-T reduces label drift
  across 2019–2024. All-satellite counts are reported for context, not used as
  the primary label. AQUA_M-T cell-days cover 5,969 / 6,015 = 99.24% of official
  `Brasil_sat_ref` cell-days (46 reference cell-days are not included); the
  labels are explicitly **reference-like**, not exact reference labels. See
  `docs/reference_label_validation.md`.
- **Prediction frame:** features include target-day weather (a forecast would
  be used in operation) and only fire history **strictly before** the target
  day. The MVP is therefore a **daily retrospective/nowcast detection-risk
  model given reanalysis weather**, not a verified operational forecast.
  Archived forecast issue times are the next step.
- **What the output means:** a probability of **AQUA_M-T active-fire
  detection** in the cell on the target local day. It is not a verified
  ignition, burned-area, fire-front, or operational alert probability. Cloud
  cover, overpass timing and sensor sensitivity bias the label.

## 2. Data sources

| Group | Source | Main fields / use | Known limitations |
|---|---|---|---|
| Fire raw ingestion | [INPE BDQueimadas](https://dataserver-coids.inpe.br/queimadas/queimadas/focos/csv/anual/Brasil_todos_sats/) annual `focos_br_todos-sats_YYYY.zip` (2019–2024) | `latitude`, `longitude`, `data_pas`, `satelite`, `frp`, state, municipality, biome; used for all-satellite reference table and FRP | Hotspots are detections, not complete fire events; multiple satellites can see the same fire; satellite mix changes over time |
| Primary labels and history | AQUA_M-T rows of the all-satellite table (reference-like), cross-checked against [INPE Brasil_sat_ref](https://dataserver-coids.inpe.br/queimadas/queimadas/focos/csv/anual/Brasil_sat_ref/) | cell-day detections, FRP sums/max, fire episodes, history | AQUA_M-T is one polar sensor; fewer detections than all-sats; detection bias remains; true ignition points unavailable |
| Weather and wind | Open-Meteo Archive API (ERA5), 0.25° grid; forecast API for live inference | temperature, relative humidity, precipitation, wind speed/direction, gusts → daily features and 7/30/60/90-day rainfall, dry spell | Coarser than H3 cells (81 grid points for 1,273 cells); target-day reanalysis is a perfect-forecast upper bound; no measured fuel moisture |
| Vegetation / fuel | ESA WorldCover 2021 v200, 10 m, native pixel counts | land-cover class fractions per H3 cell, burnable fraction, dominant class fraction | Static 2021 land cover (observed after the 2020 megafires); fuel weights are proxies; no live fuel-moisture state |
| Terrain | Copernicus DEM GLO-30 | elevation mean/min/max/std/range, slope mean/max/p90, aspect sin/cos and strength | 30 m DSM includes canopy/buildings; flat Pantanal makes aspect weak; oxygen proxy is almost constant |
| Roads | OpenStreetMap via Overpass (snapshot December 2026) | road length/density by class, distance to nearest road/major road, paved/unpaved lengths | OSM is a current snapshot, not a 2019–2024 time series; completeness varies; roads are not guaranteed firebreaks |
| Settlements / human activity | WorldCover built-up fraction, OSM places/settlements | built-up fraction, distance to built-up/place/settlement, place counts | No population or temporal land-use history; dispersed rural settlements are under-mapped |
| Reference observation context | Pyro-SDIS / D-Fire image side (previous phase) | YOLO + SAM3 image detections and masks | D-Fire images lack per-image coordinates/time; image detection stays a separate product line |

The image side (YOLO + SAM3) and the H3 tabular side are **two separate inputs
to the eventual alert system**: the detector says what an image shows; the H3
model estimates grid-cell detection risk. They must not be merged without a
real georeferencing step.

## 3. Model workflow

```mermaid
flowchart TD
    subgraph DATA["Data acquisition (cached on disk)"]
        FIRE["INPE all-satellite active fire<br/>2019–2024"]
        WX["Open-Meteo / ERA5<br/>hourly weather & wind"]
        LC["ESA WorldCover 2021<br/>land cover"]
        DEM["Copernicus DEM GLO-30<br/>elevation"]
        OSM["OSM roads & places<br/>2026 snapshot"]
    end

    subgraph GRID["H3 pilot grid"]
        CELLS["H3 resolution 6 cells<br/>+ centroids + geometry"]
    end

    subgraph PRIMARY["Point-in-time history and labels"]
        REF["AQUA_M-T reference-like<br/>cell-day labels + FRP"]
        HIST["Fire history strictly before target day<br/>counts, FRP, episodes, distances"]
    end

    FIRE --> REF
    REF --> HIST
    WX --> WXCELL["Daily weather/wind + trailing rain<br/>nearest 0.25° grid point"]
    LC --> FUEL["Fuel / land-cover fractions"]
    DEM --> TERRAIN["Terrain features"]
    OSM --> ROADFEAT["Road, place, settlement features"]
    CELLS --> HIST
    CELLS --> WXCELL
    CELLS --> FUEL
    CELLS --> TERRAIN
    CELLS --> ROADFEAT

    HIST --> STORE["Feature store: cell × local day<br/>label + split + feature groups"]
    WXCELL --> STORE
    FUEL --> STORE
    TERRAIN --> STORE
    ROADFEAT --> STORE

    subgraph MODELS["Small domain specialists (shallow LightGBM)"]
        W1["Weather + season"]
        W2["Wind + altitude/O2"]
        W3["Fire history"]
        W4["Road (+ weather context)"]
        W5["Terrain (+ weather context)"]
        W6["Settlement (+ weather context)"]
        W7["Fuel (+ weather context)"]
    end

    STORE --> W1
    STORE --> W2
    STORE --> W3
    STORE --> W4
    STORE --> W5
    STORE --> W6
    STORE --> W7

    W1 --> META["Non-negative logistic stack<br/>on raw specialist logits<br/>weights fit on 2023 only"]
    W2 --> META
    W3 --> META
    W4 --> META
    W5 --> META
    W6 --> META
    W7 --> META

    META --> PROB["H3 probability (cell, target day)"]
    PROB --> TAB["test_predictions.parquet<br/>specialist + final + baselines"]
    PROB --> EVAL["Evaluation: overall, fire season,<br/>new/unburned vs continuation,<br/>per-day precision@K, reliability"]
    PROB --> MAP["time-indexed H3 heatmap / sample map"]

    subgraph BASE["Baselines for honest comparison"]
        CLIM["Train-only cell × month climatology"]
        PERS["Persistence logistic (1d/3d history)"]
        WW["Weather + wind model"]
        ALL["Single all-feature LightGBM"]
    end
    STORE --> CLIM
    STORE --> PERS
    STORE --> WW
    STORE --> ALL
    ALL --> EVAL
    CLIM --> EVAL
    PERS --> EVAL
    WW --> EVAL

    PROB -. next phase .-> UI["Interactive time slider<br/>+ optional DS API assistant"]
    PROB -. next phase .-> K3D["Kimi: 3D geospatial scene"]
```

### Why specialists, and how they are made non-degenerate

The small models separate concerns and make each domain's signal visible. The
original plan gave road, terrain, settlement and fuel models only static
features. Reviewers correctly pointed out that those models would be constant
over time for a given cell and would mostly learn cell-level base rates. We
therefore give every static-domain specialist a **shared daily weather
context** (wind, rain, temperature/RH, season) in addition to its primary
domain features. The trees can learn interactions such as road × wind,
slope × wind, or fuel × dryness. The cost is that groups overlap: the learned
meta weights are **domain contributions conditioned on shared weather**, not
independent measures of trust. This is stated in the results.

- MVP model: fixed shallow LightGBM (`num_leaves=15`, `max_depth=3`,
  `n_estimators=200`, learning rate 0.05) per specialist. Hyperparameters were
  frozen before touching 2023; no per-group model selection was performed.
- A single all-feature LightGBM, a weather+wind model, climatology and
  persistence baselines are trained for comparison. If the specialist stack
  does not beat the simpler model on untouched 2024 data, the simpler model is
  the honest recommendation.
- Regularised logistic specialists are a useful interpretability extension but
  were not necessary for the MVP; the fixed shallow trees are already small.

## 4. Feature groups

All history features at target day `d` use detections strictly before `d`
(no target-day count/FRP). INPE's hotspot-derived `risco_fogo`,
`numero_dias_sem_chuva` and `precipitacao` fields are excluded: they are defined
only at detections and are another model's outputs.

### 4.1 Weather (weather specialist)
Target-day temperature mean/max/min, relative-humidity mean/min, precipitation
sum, 7/30/60/90-day trailing rainfall, dry-spell length, day-of-year sin/cos.
Rainfall and drought context are computed from the full hourly series before
daily assignment to cells.

### 4.2 Wind (wind specialist)
Wind speed mean/max, gust max, vector wind components (u/v), altitude (elevation
mean/min/max/std/range) and an oxygen-partial-pressure proxy derived from mean
elevation (`oxygen_proxy_hpa`). No local oxygen measurement exists; at Pantanal
elevations (~90–775 m) this feature varies little and is not over-interpreted.

### 4.3 Fire history (fire-history specialist)
For the cell and its H3 k-ring 1 neighbourhood, strictly before the target day:

- detection counts in the previous 1, 3, 7, 30 and 365 days;
- FRP sums over the previous 30 and 365 days (size/intensity proxy);
- fire-episode proxies: a new episode starts when a cell has fire after at least
  3 fire-free days; counts over 365 days for cell and neighbours;
- days since the last detection and days since the last episode start;
- straight-line distance to the nearest fire-affected cell and to the nearest
  episode-start cell in the previous 30 days (100 km when none).

True ignition points are unavailable in the open active-fire product, so
episode-start and distance features are explicit proxies. The target label can
include continuing fires; this is why persistence baselines and new/unburned
vs continuation metrics are reported.

### 4.4 Road (road specialist + weather context)
Road length (total and major/minor/track/path), road density, paved/unpaved
lengths, distance to nearest road/major road (centroid and cell-polygon), plus
wind, 30-day rain and season context. The sign of road effects is an
association, not proof of a firebreak or wind effect.

### 4.5 Terrain (terrain specialist + weather context)
Elevation mean/min/max/std/range, slope mean/max/p90/std, aspect sin/cos and
aspect strength, plus wind/temperature/RH/rain/season context.

### 4.6 Settlement (settlement specialist + weather context)
WorldCover built-up fraction, distance to built-up, OSM place/settlement counts
and distances, plus temperature/RH/rain/season context.

### 4.7 Fuel (fuel specialist + weather context)
WorldCover class fractions (tree, shrub, grass, crop, bare, water, wetland,
etc.), dominant-class fraction, burnable fraction, plus temperature/RH/rain and
season context. These are teaching proxies, not measured fuel models.

## 5. Labels, time, and validation

- **Train:** 2020-01-01 to 2022-12-31.
- **Calibration/meta fit:** 2023.
- **Test:** 2024, untouched until the final evaluation.
- **History warm-up:** 2019 (fire history only).
- **Primary label:** AQUA_M-T active-fire detection in the cell on the target
  local day; reference-like subset validated against INPE `Brasil_sat_ref`.
- **No leakage:** target-day fire counts/FRP are excluded; history ends before
  the target day; climatology uses training years only; 2023 is not used for
  hyperparameter selection, and no per-specialist calibrator is fit before the
  meta stack.
- **Spatial check:** the primary evaluation is temporal, but a contiguous
  eastern-strip block (207 H3 cells, 7 res-4 parents, 7,754 km², 16.3% of cells)
  is excluded from base-specialist training and meta fitting and evaluated as
  an unseen block in 2023/2024 (`scripts/08_spatial_check.py`,
  `artifacts/spatial_validation.json`). Holdout 2024 has 75,762 rows / 63
  positives (base 0.083%). Meta PR-AUC is 0.1079 on holdout versus 0.2282 on
  seen cells; the single all-feature model is 0.1561 on holdout and 0.2425 on
  seen cells. The 0.25° weather grid is only partially held out (10 of 22
  holdout points shared, the rest adjacent); prior-year fire history is not
  masked (18.5% of holdout-2024 rows have prior-year cell fire history). This is
  one coarse blocked-label holdout, not full spatial CV; it shows a clear
  spatial-generalisation gap.
- **Metrics:** PR-AUC (primary, rare positive class), ROC-AUC, Brier score, log
  loss, top-10% precision/recall/lift, reliability/calibration; metrics
  separately for the July–November fire season, for new/unburned rows (no fire
  in cell or k-ring in the previous 3 days) versus continuation rows, and
  per-day precision@5/10/20 among cells on days with at least one positive.
- **Baselines:** train-only cell × month climatology, a persistence logistic
  model on 1-day/3-day cell and neighbour history, a weather+wind model, a
  single all-feature LightGBM, and an equal-weight average of specialist
  probabilities.
- Known evaluation risks: 2020 (a megafire year) is in training; 2023 is mild
  and 2024 is different; target-day reanalysis weather is an upper bound; cloud
  cover is not observed; weather is shared by ~15 cells per 0.25° point; the
  reference sensor has a 1–4 km geolocation footprint comparable to an H3 res-6
  edge.

## 6. Meta combiner

Each specialist emits a raw probability `p_k` from its shallow LightGBM. The
combiner works on raw logits:

```text
logit(p_final) = b + Σ_k w_k · logit(p_k)
```

with `w_k >= 0` learned by constrained logistic regression on the 2023 rows,
with a small L2 penalty. The intercept is the final calibration term. There is
no per-specialist Platt/isotonic calibration and no final recalibration on 2024.
The 2024 test set is evaluated once. This removes the calibration/meta
double-dipping identified in review.

Weights answer "how much should each specialist's score be trusted relative to
the others", not "which variable caused the fire". Because static specialists
share weather context and elevation is repeated in wind/terrain, weights are
not independent domain attributions. Failed/weak specialists should have small
weights; the single all-feature model remains a transparent comparator.

## 7. Repository / data contract

```
h3_wildfire/
  configs/pantanal_res6.yaml
  src/h3wildfire/
    config.py
    grid.py               # H3 cells
    fire_data.py          # INPE all-sat ingestion (all satellites)
    fire_reference.py     # AQUA_M-T reference-like labels
    weather.py            # Open-Meteo fetch + daily/wind/rain/dry-spell features
    static_features.py    # WorldCover, DEM, OSM, settlements
    features.py           # fire history, feature store, oxygen proxy if needed
    modeling.py           # specialists, baselines, meta, metrics
    reporting.py          # results_tables.md generation
    mapping.py            # static map + Leaflet time-slider HTML
  scripts/
    00_build_h3_grid.py
    01_download_fire.py
    01b_build_reference_labels.py
    02_download_weather.py
    03_build_static_features.py
    04_build_feature_store.py
    05_train_specialists.py
    06_predict_and_map.py
    07_make_report.py
    08_spatial_check.py
  docs/architecture.md
  docs/fire_ingest_notes.md
  docs/reference_label_validation.md
  docs/static_features_notes.md
  docs/review_notes.md
  docs/leakage_audit.md
  docs/map_notes.md
  README.md
```

Core tables:

- `data/grid/Pantanal_E_res6_cells.parquet`: `h3_cell`, `h3_res`,
  `parent_h3_res4`, `lat`, `lon`, `geometry` (1,273 rows).
- `data/processed/fire_cell_day.parquet`: all-satellite positive cell-days
  (30,784 rows; secondary).
- `data/processed/fire_cell_day_ref.parquet`: AQUA_M-T reference-like positive
  cell-days (5,969 rows; primary labels).
- `data/processed/static_features.parquet`: one row per cell, 48 numeric
  features from WorldCover/DEM/OSM.
- `data/processed/weather_cell_day.parquet`: cell × local day weather features.
- `data/interim/fire_history_cell_day.parquet`: history features (strictly
  before target day).
- `data/processed/feature_store.parquet`: merged model input with `label`,
  `split`, `is_spatial_holdout`.
- `artifacts/test_predictions.parquet`: specialist, meta, and baseline
  probabilities for 2024 with H3 cell, local date, label and spatial flag.
- `artifacts/metrics.json`, `artifacts/meta.json`,
  `artifacts/feature_groups.json`, `artifacts/results_tables.md`,
  `artifacts/spatial_validation.json`; per-model joblib files under
  `artifacts/models/`; static map and time-slider HTML under `artifacts/map/`.
- `artifacts/test_predictions.parquet` is the hand-off file for a future UI /
  Kimi 3-D scene; `data/processed/fire_cell_day_ref_summary.json` records the
  primary label counts.

The future UI and the Kimi 3D work can consume `test_predictions.parquet` (or
a full prediction table) plus H3 geometry without knowing the training
internals.

## 8. Execution plan and what changed after review

| Block | Work | Deliverable |
|---|---|---|
| Day 1, morning | H3 grid, config, INPE fire ingestion, reference-satellite labels | H3 cells + fire tables + notes |
| Day 1, midday | Open-Meteo weather, hourly→daily/wind/rain/dry-spell, nearest-grid cell assignment | Weather table |
| Day 1, afternoon | WorldCover, DEM, OSM roads/places static features | Static table + notes |
| Day 1, evening | Fire-history features, feature store, baselines, first specialist fits | Feature store + first metrics |
| Day 2, morning | All specialists, meta weights, temporal validation, ablations | Model artifacts + metrics |
| Day 2, midday | Predictions, sample H3 map, review-driven checks | Predictions + map |
| Day 2, afternoon | README, limitations, reproducible commands, handoff | Updated repository |

Review-driven changes:

1. **Primary labels** switched from all-satellite to the AQUA_M-T
   reference-like subset; all-satellite remains for sensitivity.
2. **Static specialists** receive shared dynamic weather context, and feature
   overlap is documented.
3. **Per-model calibration removed**; the meta logistic uses raw logits fit on
   2023, and 2024 is locked for one final evaluation.
4. **Persistence and new/unburned vs continuation metrics** added, plus
   per-day precision@K and fire-season breakdowns.
5. **Spatial check added:** a single contiguous eastern-strip block holdout was
   run after the main results (207 cells, 7,754 km²; holdout 2024 meta PR-AUC
   0.108, single model 0.156) and shows a spatial gap. **Still deferred/cut for
   the MVP:** full blocked spatial cross-validation, archived forecast issue
   times, cloud-cover covariates, per-group logistic models, and OSM temporal
   reconstruction. These are listed as next steps.
6. The independent reviews themselves are summarised in
   `docs/review_notes.md`.

## 9. Limitations and guardrails

1. **Detection, not fire:** the label is an AQUA_M-T active-fire detection;
   cloud cover, overpass timing, sensor sensitivity and geolocation error bias
   it. Absence of a detection is not proof of no fire.
2. **Persistence contamination:** active fires can persist for days; history
   features capture this. Metrics on new/unburned rows and persistence
   baselines are reported so continuation skill is not mistaken for ignition
   prediction.
3. **Same-day weather is an oracle:** target-day ERA5/reanalysis features are
   not available at forecast issue time. Results are a retrospective risk map /
   perfect-weather upper bound. Archived forecasts and a fixed issue cutoff are
   required for operational day-ahead use. Same-day rainfall can be partly
   post-ignition.
4. **Effective sample size:** 81 weather points are shared by 1,273 cells; the
   weather specialist's effective spatial sample is small. 2020 is an extreme
   year in training and 2023 is mild; interannual prevalence shifts are large.
5. **Static products have temporal mismatch:** WorldCover 2021 and OSM 2026 are
   used as fixed context for 2020–2024. OSM roads/places did not exist as a
   time series here.
6. **Scale:** FRP is intensity/size proxy, not burned area; H3 res 6 is coarse;
   the Pantanal is mostly flat; aspect and oxygen are weak features.
7. **Spatial generalisation is weak and only partly tested:** a single contiguous
   eastern-strip block was held out from training and evaluated (2024 holdout
   PR-AUC 0.108 meta / 0.156 single model vs 0.228 / 0.232 on seen cells;
   63 holdout positives). This is one coarse block with shared weather cells,
   not full spatial cross-validation; holdout history was not recomputed with
   holdout cells masked. Temporal metrics should not be read as new-region
   performance.
8. **Association, not causation:** road, wind, terrain and settlement effects
   are learned associations. Causal claims need experiments or physical models.
9. **No operational alerts:** output is a research risk score. Human review and
   local validation are required before any use.

## 10. Next steps

- Build a **point-in-time data contract**: archived forecast issue times and
  lead times, weather cutoff, target horizon; evaluate a true day-ahead model.
- Add cloud/observation-opportunity covariates (ERA5 cloud cover or satellite
  cloud masks) and sensor-stratified analysis.
- Evaluate a **new-episode target** (first detection of spatio-temporally
  clustered episodes) against persistence.
- Exclude spatial blocks from training and history features for a valid
  spatial-generalisation check; report block area/count and bootstrap CIs.
- Replace/extend labels with burned-area polygons (e.g. MapBiomas Fogo) and
  ignition reports; use AQUA_M-T + TERRA_M-T sensitivity or a longer reference
  series.
- Add fuel-moisture / surface-water seasonality, higher-resolution weather
  (ERA5-Land 0.1°), and H3 resolution sensitivity (res 5 vs 6).
- Add 1 h / 3 h / 6 h forecast bins and a time-slider H3 heatmap; then the Kimi
  3D scene and optional DS API assistant.

## 11. Phase 2 — dynamic BridgeNet, local spread and interactive demo

Phase 2 keeps the Phase-1 specialists and meta layer frozen and adds a bridge
layer, a local spread engine and a runnable dashboard. Full method/results are
in `docs/bridge_notes.md`, `docs/spread_notes.md` and `docs/demo_notes.md`; the
end-to-end workflow, equations and data flow are in
[`phase2_bridge_spread_demo.md`](phase2_bridge_spread_demo.md).

### 11.1 BridgeNet (dynamic gate + cross-domain bridge)

- Seven frozen specialist probabilities → logits `L_k`.
- Per-cell-day softmax gate `g = softmax(a + Z B^T)` over the seven experts,
  using five context drivers: city proximity, 30-day rain, road density, wind,
  recent burn (`fh_days_since_fire <= 30`).
- Gate-only `p_gate = sigmoid(b_g + s_g * sum_k g_k L_k)` and full
  `p_full = sigmoid(b + s * sum_k g_k L_k + sum_j v_j I_j)` with four pooled
  cross-domain terms: road×wind, built-up×rain, slope×wind, burned×neighbour
  fire. No per-expert interaction matrix (only 730 calibration positives).
- Fitted on 2023 only; 2024 untouched. 3-fold day-blocked CV on 2023 selected
  the cross/pooled hyperparameters; the expressive gate preset `lambda=1e-4`
  was chosen for visible context shifts. Fixed meta and pooled logistic are
  reported as comparators.
- Final 2024 temporal PR-AUC: fixed 0.2218, gate-only 0.2200, full 0.2231,
  pooled logistic 0.2328, single all-feature 0.2265. **BridgeNet spatial holdout
  is not evaluated** under a true unseen-block protocol (the frozen base
  specialists saw the phase-1 eastern block); the valid phase-1 block reference
  is fixed 0.1079 / single 0.1561. The gate is real but modest: fire_history is
  the argmax in 99.92% of rows; road/settlement weights stay near zero;
  heavy-rain/near-city/recent-burn slices show small shifts.
- `p_new_ignition_heur = p_bridge_full * (1 - 0.9 * burn_scar_30d)` is a
  clearly labelled heuristic, not a trained new-ignition model. The target
  remains AQUA_M-T active-fire **detection**; 601/903 2024 positives are on
  recently burned cells (persistence).
- Artifacts: `src/h3wildfire/bridge.py`, `scripts/09_train_bridge.py`,
  `artifacts/bridge/*`, `artifacts/bridge_predictions.parquet` (465,918 × 56).
- What-if presets (`dry_windy`, `post_rain`, `near_city`, `recently_burned`)
  move coupled gate/cross context with expert logits frozen; `p_fixed` is
  unchanged. They are sensitivity illustrations, not forecasts/causal claims.

### 11.2 Local spread engine (res 8)

- `src/h3wildfire/hourly_weather.py` builds a compact 2024 hourly weather table
  (81 grid points × 8,784 hours) from the raw Open-Meteo cache; wind
  from→toward uses `+180°`.
- `src/h3wildfire/spread.py` builds a res-8 mesh within 25 km of an ignition
  (AOI res-6 parents only), assigns parent-res-6 fuel/terrain/road/built-up
  priors, applies a 30-day parent burn mask (burned = low residual fuel,
  ROS ×0.12; water/built-up/low-fuel = hard masks), and runs time-dependent
  earliest-arrival (Dijkstra-style) spread with hourly wind/RH/rain.
- Outputs: cells with arrival/burn flags, 1/3/6/12/24 h isochrones, leading-
  edge head-fire bearing (circular mean), farthest-cell bearing (noisy),
  wind/weather snapshot, burn mask, and 11 caveats. 24 h example from the clean
  unburned cell `86a8594f7ffffff`: 151 cells, 115.1 km², 9.21 km, head 175° (S);
  burned-edge `86a85baf7ffffff`: 10 cells, 7.7 km²; water
  `86a85bba7ffffff`: ignition blocked.
- `scripts/10_spread_demo.py` writes examples/PNGs/manifest and runs 19
  self-tests (all pass); `artifacts/spread/self_test_report.json`.
- Caveats: uncalibrated kinematic/macro-roughness heuristic, archived
  hindsight weather, parent-res-6 priors broadcast to res 8, conservative
  parent burn mask, no spotting/suppression/fuel-moisture dynamics; 1–6 h most
  defensible, 12 h low confidence, 24 h speculative.

### 11.3 Interactive demo

- `demo/server.py` is stdlib HTTP (no FastAPI); `demo/backends.py` adapts the
  bridge and spread modules; `demo/static/` is a zero-build Leaflet 1.9.4 UI
  (vendored). APIs: `/api/health`, `/api/meta`, `/api/dates`, `/api/risk`,
  `/api/cell`, `/api/spread`, `/api/whatif`.
- UX: risk map for all 366 dates; BridgeNet/fixed/new-ignition views; top
  cells; seven weight bars; context cards; curated what-if presets; click/enter
  any AOI coordinate and ignite with 1/3/6/12/24 h spread animation; isochrones,
  wind/head arrows, burn/water warnings; evidence/failure-mode card; method
  card. Persistent HUD disclosures include temporal/spatial PR-AUC, base rate,
  active-fire-detection semantics and the unvalidated spread warning.
- Brand: the user-supplied circular Pantanal emblem (tuiuiú + fire + bridge +
  wetland water; `demo/static/assets/logo.png`, `border-radius: 50%`) at 40 px
  in the header (34 px mobile) + favicon, in a deep-green/river-blue/gold
  "Field Observatory" shell. The tiled topbar background is a Pantanal wildlife
  strip stitched from three illustration strips (`topbar_pantanal.jpg`):
  `background-size: auto 100%`, `background-repeat: repeat`, with a 50%
  deep-green veil (50% transparent image). The compact topbar is 54 px desktop
  / 86 px mobile (was 77/106 px; separate kicker removed, date/hour labels
  inlined). The
  Detection likelihood H3 layer uses **40% fill opacity** in normal view (13%
  during spread) so the OSM basemap remains visible; the layer panel and legend
  label the 40% fill. See `docs/logo_notes.md`.
- Default ignition is the clean unburned `86a8594f7ffffff`; the burned top cell
  `86a85baf7ffffff` is a separate persistence warning. `--strict` disables mock
  fallback; otherwise the server labels mocks in `/api/health` and the UI.
- `demo/verify_demo.py` runs 62 core Playwright checks (plus an optional
  informational OSM tile-failure row; all pass, latest run 62/62, or 63/63 with
  the info row; 0 console/page errors) and writes
  `demo/verification_report.json` plus 10 screenshots.
- How the seven small models connect and how data flows is summarised in
  [`docs/model_dataflow.md`](model_dataflow.md), with rendered diagrams in
  [`docs/diagrams/`](diagrams/) (model connections and end-to-end data flow).
- Runtime: startup ~4–7 s; `/api/risk` ~0.02 s; `/api/spread` ~0.2 s cold and
  cached after; `/api/whatif` ~0.07 s. The demo needs the hourly weather table
  under `data/processed/` (git-ignored; rebuild with script 10 from the raw
  cache).

### 11.4 Phase-2 guardrails

- The dynamic gate is not a large accuracy win; report the pooled logistic
  comparator and the single all-feature model alongside it.
- Never present active-fire detection likelihood as new-ignition probability;
  the new-ignition view is a heuristic and its PR-AUC against detection labels
  is not a like-for-like validation.
- Spread is an unvalidated kinematic heuristic with hindsight weather; it is
  not a forecast, and 12 h/24 h horizons are speculative.
- The spatial holdout gap remains (one coarse block, 63 positives, shared
  weather cells, unmasked history); do not read temporal metrics as new-region
  performance. **BridgeNet itself has no valid spatial-holdout score**: its
  frozen base experts saw that block, so only the Phase-1 fixed/single block
  reference (0.1079 / 0.1561) is reported; a true blocked bridge evaluation is
  future work.
