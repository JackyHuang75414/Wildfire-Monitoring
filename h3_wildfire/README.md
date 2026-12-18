# H3 Wildfire Monitoring — specialist models, dynamic BridgeNet, local spread and interactive demo

<p align="center"><img src="demo/static/assets/logo.png" alt="Pantanal FireBridge logo: a tuiuiú and fire above a bridge over Pantanal wetland water, in deep green, gold, ember orange and teal" width="120"></p>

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
| Models | 7 shallow-LightGBM specialists + non-negative logistic meta; Phase 2: dynamic softmax gate + pooled cross-domain bridge, res-8 kinematic spread |
| Evaluation | temporal holdout, PR-AUC/ROC-AUC/Brier/loss, top-10% lift, fire season, new/unburned vs continuation, per-day precision@K; Phase 2 bridge ablations, gate slices, what-if and spread self-tests; Phase-1 spatial block reference (BridgeNet holdout not evaluated) |
| Status | Phase 1 MVP + Phase 2 BridgeNet, local spread engine and interactive Leaflet demo implemented and verified (Playwright: 62/62 core; 63/63 with the optional informational OSM tile row) |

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

## Phase 2 — dynamic BridgeNet, local spread and interactive demo

Phase 2 keeps the Phase-1 specialists frozen and adds three feasibility
layers. The honest headline: **the dynamic gate is real but modest; the pooled
logistic comparator is the best bridge ranker; the single all-feature model
still wins on PR-AUC; and the spread engine is an unvalidated kinematic
heuristic.** Details are in [`docs/bridge_notes.md`](docs/bridge_notes.md),
[`docs/spread_notes.md`](docs/spread_notes.md) and
[`docs/demo_notes.md`](docs/demo_notes.md). A visual summary of how the seven
specialists connect and how data moves through the pipeline is in
[`docs/model_dataflow.md`](docs/model_dataflow.md).

### BridgeNet: dynamic weights + same-level cross-domain bridge

The seven specialist probabilities are converted to logits `L_k` and combined
with a per-cell-day softmax gate over seven experts:

```
g      = softmax(a + Z B^T)                    # 5 context drivers
p_gate = sigmoid(b_g + s_g * sum_k g_k L_k)
p_full = sigmoid(b + s * sum_k g_k L_k + sum_j v_j I_j)
```

Gate drivers: city proximity, 30-day rain, road density, wind, recent burn.
Cross-domain terms: road×wind, built-up×rain, slope×wind, burned×neighbour
fire (pooled coefficients, not per-expert matrices). Fit on 2023 only; 2024 is
untouched. The gate/cross hyperparameters were selected by 3-fold day-blocked
CV on 2023; the expressive-gate preset (`lambda=1e-4`) was chosen for visible
context-dependent weights, at a PR-AUC cost.

| Model (2024 test) | PR-AUC | ROC-AUC | Brier | Log loss | Top-10% recall | Δ PR-AUC vs fixed |
|---|---:|---:|---:|---:|---:|---:|
| Fixed meta (Phase 1) | 0.22177 | 0.96492 | 0.002153 | 0.009083 | 0.9269 | 0.00000 |
| Fixed meta + interactions | 0.22172 | 0.96492 | 0.002143 | 0.009057 | 0.9269 | -0.00006 |
| **Pooled logistic (best)** | **0.23277** | **0.96572** | **0.001924** | **0.008335** | **0.9291** | **+0.01100** |
| Bridge gate only | 0.21995 | 0.96482 | 0.002233 | 0.009298 | 0.9258 | -0.00182 |
| Bridge full (gate + cross) | 0.22313 | 0.96481 | 0.002222 | 0.009274 | 0.9280 | +0.00136 |

**Spatial holdout is not claimed for BridgeNet.** The phase-1 spatial block is
the same 207-cell / 63-positive eastern strip; the base specialists used by
BridgeNet were trained on 2020–2022 **including** those cells, so a holdout-cell
score for BridgeNet would not be unseen-block evidence. The valid phase-1 block
reference (specialists retrained without the block) is fixed meta **0.108** and
single all-feature **0.156** (see `artifacts/spatial_validation.json`). BridgeNet
/ gate-only / pooled / new-ignition holdout scores are therefore not reported;
the demo HUD shows only the phase-1 fixed/single holdout reference.

**What moves:** 2024 mean gate weights are fire_history 0.536, weather 0.287,
terrain 0.141, wind 0.019, fuel 0.017, road/settlement ~0. Heavy rain raises
weather by ~+0.006 and lowers fire history by ~-0.012; near-city shifts weather
+0.029 / fire history -0.035; recent burn shifts terrain +0.064 / weather
-0.047. Individual cells vary more (weight std: weather 0.023, fire_history
0.023, terrain 0.013). `fire_history` is still the argmax expert in 99.92% of
rows; road/settlement stay near zero. What-if presets move mean L1 gate weights
by 0.040–0.132, but mean probability deltas are small because most rows are
low-risk; the largest per-cell shifts are much larger. These are associations
and scenario levers, not causal effects.

**Active-fire detection vs new ignition:** the target is AQUA_M-T detection;
601 of 903 2024 positives (66.6%) are on cells with prior-30-day fire. High
scores on burned cells are persistence, not new ignition.
`p_new_ignition_heur = p_bridge_full * (1 - 0.9 * burn_scar_30d)` is a clearly
labelled heuristic, not a trained new-ignition model; its PR-AUC against
detection labels (0.078) is a target-mismatch diagnostic.

### Local spread engine (res 8)

`simulate_spread(lat, lon, local_date, start_hour, horizon_hours=24,
radius_km=25)` builds a local H3 res-8 mesh (AOI parents only), runs
time-dependent earliest-arrival (Dijkstra-style) spread with archived hourly
2024 wind/RH/rain/temperature, parent-res-6 fuel/terrain/road/built-up priors,
and a 30-day parent burn mask. Burned parents spread at residual fuel
(ROS ×0.12); water/built-up/low-fuel parents are hard-masked. It returns
cells, 1/3/6/12/24 h isochrones, head-fire bearing (leading-edge circular
mean), farthest-cell bearing (noisy, reported separately), wind/weather,
burn mask, and 11 embedded caveats.

Example (2024-09-12 12:00, clean unburned cell `86a8594f7ffffff`): wind from
356° at 3.7 m/s → toward 176°; 24 h footprint 151 cells / 115.1 km² / 9.21 km
max distance, head bearing 175° (S). The burned-edge cell `86a85baf7ffffff`
spreads only 10 cells / 7.7 km² (low residual fuel); the water cell
`86a85bba7ffffff` is blocked. This is an **uncalibrated kinematic
heuristic** with hindsight weather and parent-level priors, not a forecast or
operational spread model; 1–6 h horizons are the most defensible, 12 h is low
confidence, 24 h speculative.

### Interactive demo

A local stdlib-HTTP + Leaflet dashboard joins the 2024 risk layer, dynamic
gate weights, what-if presets, and the spread simulation. It uses the
user-supplied circular Pantanal emblem (tuiuiú, fire, bridge and wetland water;
header + favicon) and a deep-green/river-blue/gold "Field Observatory" visual
system; the Detection likelihood H3 overlay is drawn at **40% fill opacity** in
the normal view (13% while spread is active) so the OSM basemap stays visible.
The topbar is compact (54 px desktop / 86 px mobile, 40 px logo) to leave more
room for the map; its background is a tiled Pantanal wildlife collage
(`demo/static/assets/topbar_pantanal.jpg`, stitched from three illustration
strips) scaled by height, repeated, and 50% transparent over the deep-green
header. Brand-mark notes are in [`docs/logo_notes.md`](docs/logo_notes.md).

```bash
python h3_wildfire/demo/server.py --port 8765 --strict
# open http://127.0.0.1:8765/
python h3_wildfire/demo/verify_demo.py --base-url http://127.0.0.1:8765/
```

The UI shows risk maps for all 366 dates, BridgeNet/fixed/new-ignition score
views, per-cell weights and context, what-if base-vs-scenario bars, click/enter
ignition with spread animation and isochrones, and persistent HUD disclosures
(temporal 0.222 / BridgeNet 0.223 / single 0.227; phase-1 spatial holdout 0.108
fixed / 0.156 single, BridgeNet holdout not evaluated; base rate 0.194%;
unvalidated spread heuristic). The default ignition is the
clean unburned cell; the burned top cell is a separate persistence warning.
The latest Playwright run passed **62/62 checks** (**63/63** when the optional
informational OSM tile-failure row is added) with no console/page errors;
see [`demo/verification_report.json`](demo/verification_report.json) and
[`demo/screenshots/`](demo/screenshots/).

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

# Phase 2: BridgeNet + local spread + demo (after the feature store/models exist)
python h3_wildfire/scripts/09_train_bridge.py     # 2023 CV, final fit, 2024 eval (~6 min CPU)
python h3_wildfire/scripts/10_spread_demo.py --mode all  # examples, self-tests, hourly weather table
python h3_wildfire/demo/server.py --port 8765 --strict
python h3_wildfire/demo/verify_demo.py --base-url http://127.0.0.1:8765/
```

The spread engine needs `data/processed/weather_hourly_2024.parquet`; the
script builds it from the raw hourly Open-Meteo cache (no network) if missing.
`data/` is not committed, so a fresh clone must re-download the raw data (or
bring the cache) before rebuilding the hourly table and the demo.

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
- [`docs/architecture.md`](docs/architecture.md) — plain-language guide to the
  current architecture: the two branches (risk and spread), time split, seven
  experts, fixed meta, BridgeNet, demo flow, limitations and glossary.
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
- [`docs/bridge_notes.md`](docs/bridge_notes.md) — BridgeNet equations, gate/cross
  selection, 2024 ablations, what-if effects, spatial-holdout caveat and limitations.
- [`docs/phase2_bridge_spread_demo.md`](docs/phase2_bridge_spread_demo.md) — end-to-end
  phase-2 workflow, equations, demo data flow/API, and honest results.
- [`docs/spread_notes.md`](docs/spread_notes.md) — res-8 mesh, hourly weather,
  burn mask, Dijkstra/isochrones, examples, self-tests and caveats.
- [`docs/demo_notes.md`](docs/demo_notes.md) — demo API, UI, semantics, Playwright
  verification and screenshots.
- [`docs/logo_notes.md`](docs/logo_notes.md) — user-supplied circular Pantanal
  emblem, compact topbar, map-layer opacity and frontend visual identity.
- [`docs/model_dataflow.md`](docs/model_dataflow.md) — how the seven small models
  connect and how data flows (model-connection and data-flow diagrams in
  [`docs/diagrams/`](docs/diagrams/)).
- [`docs/diagrams/`](docs/diagrams/) — rendered model-connection and data-flow
  diagrams (PNG/SVG) plus their Mermaid sources.
- [`docs/presentation/Pantanal_FireBridge_Phase2.pptx`](docs/presentation/Pantanal_FireBridge_Phase2.pptx)
  — 8-slide English presentation: cover (user logo + Pantanal collage background),
  what it is, website architecture, interactive features, model workflow, small-
  model training and formulas, BridgeNet innovation formulas, boundaries & demo.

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
8. **Dynamic gate is modest and not the best ranker.** Fire history remains the
   argmax expert in ~99.9% of 2024 rows, road/settlement weights stay near zero,
   and the pooled logistic comparator is stronger on temporal PR-AUC (0.233) than
   the gated bridge (0.223). The gate buys interpretability and coupled what-if
   exploration, not a large accuracy win. BridgeNet spatial holdout is **not
   evaluated** under a true unseen-block protocol (frozen base experts saw the
   block); the valid phase-1 block reference is fixed 0.108 / single 0.156.
9. **BridgeNet cannot learn new domain signals** (expert logits are frozen) and
   has no valid spatial-holdout claim yet; a true blocked bridge evaluation
   (specialists retrained without the block + bridge refit) is future work.
   `p_new_ignition_heur` is a burn-scar-suppression heuristic, not a validated
   new-ignition model; the target labels include continuation/ongoing fire.
10. **The spread engine is an uncalibrated kinematic/macro-roughness heuristic.**
    It uses archived hindsight weather, parent-res-6 priors broadcast to res 8,
    a conservative parent-level 30-day burn mask, and no spotting/suppression,
    fuel-moisture dynamics or perimeter calibration. It is not a forecast, and
    12 h/24 h horizons are low-confidence/speculative.

## Next phase

- Point-in-time forecast contract (archived forecasts, issue time, lead time).
- Cloud/observation-opportunity covariates; reference-vs-all-satellite
  sensitivity.
- New-episode target and blocked spatial cross-validation; report uncertainty
  intervals.
- Calibrate/validate the spread engine against observed perimeters or
  active-fire progression; native res-8 static sampling and hourly forecast
  weather.
- Fuel-moisture/surface-water seasonality and higher-resolution weather.
- Kimi 3-D scene and optional DS-assistant UI; 1 h / 3 h / 6 h forecast bins
  beyond the current local spread isochrones.
