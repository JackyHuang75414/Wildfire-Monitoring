# Wildfire Monitoring

Repository: <https://github.com/JackyHuang75414/Wildfire-Monitoring>. This is a
fork of the course repository `rjlobosco/Efrei`, adapted into a **Wildfire
Monitoring** project. It contains two connected but deliberately separate
tracks:

1. **Roadside computer vision (image level)** — a pretrained D-Fire YOLOv8n
   fire/smoke detector, SAM3 box-prompt mask refinement, a real georeferenced
   Pyronear/Pyro-SDIS observation, a real WMS orthophoto and a 1/3/6 h spread
   scenario. No YOLO or SAM3 training is performed. The integrated notebook is
   [`Roadside_Wildfire_Computer_Vision_YOLO_SAM3_4h_Colab.ipynb`](Roadside_Wildfire_Computer_Vision_YOLO_SAM3_4h_Colab.ipynb).
2. **H3 grid risk (tabular/geospatial level)** — a reproducible small-model
   MVP in [`h3_wildfire/`](h3_wildfire/README.md) using INPE active-fire labels,
   Open-Meteo/ERA5 weather, ESA WorldCover, Copernicus DEM, OpenStreetMap and
   seven shallow domain specialists combined by a learned non-negative
   meta-model.
3. **Phase-2 feasibility demo (new)** — a dynamic **BridgeNet** (context-dependent
   expert weights + same-level cross-domain interactions), a local H3 res-8
   **ignition-to-spread** simulation, and an interactive Leaflet panel at
   **http://127.0.0.1:8765/** when the demo server is running.

The detector and the H3 risk model are **not merged** without a real
georeferencing step. D-Fire images have no per-image coordinates/time; the H3
labels come from satellite fire detections.

## Quick links

- [Open the integrated computer-vision notebook in Colab](https://colab.research.google.com/github/JackyHuang75414/Wildfire-Monitoring/blob/main/Roadside_Wildfire_Computer_Vision_YOLO_SAM3_4h_Colab.ipynb)
- [H3 wildfire MVP README](h3_wildfire/README.md)
- [H3 architecture — plain-language guide (risk and spread branches)](h3_wildfire/docs/architecture.md)
- [Independent multi-model review notes](h3_wildfire/docs/review_notes.md)
- [INPE fire ingestion notes](h3_wildfire/docs/fire_ingest_notes.md)
- [Reference-label validation](h3_wildfire/docs/reference_label_validation.md)
- [Static features notes](h3_wildfire/docs/static_features_notes.md)
- [Independent leakage audit](h3_wildfire/docs/leakage_audit.md)
- [Map and time-slider notes](h3_wildfire/docs/map_notes.md)
- [H3 results tables](h3_wildfire/artifacts/results_tables.md)
- [Spatial block holdout metrics](h3_wildfire/artifacts/spatial_validation.json)
- [Phase-2 BridgeNet notes](h3_wildfire/docs/bridge_notes.md)
- [Phase-2 spread-engine notes](h3_wildfire/docs/spread_notes.md)
- [Phase-2 interactive demo notes](h3_wildfire/docs/demo_notes.md)
- [Phase-2 architecture and workflow](h3_wildfire/docs/phase2_bridge_spread_demo.md)
- [Phase-2 short presentation (English PPTX, 8 slides)](h3_wildfire/docs/presentation/Pantanal_FireBridge_Phase2.pptx)

## Repository layout

```text
.
├── Roadside_Wildfire_Computer_Vision_YOLO_SAM3_4h_Colab.ipynb  # integrated CV + geospatial scenario
├── h3_wildfire/                    # H3 risk MVP (models, data pipeline, docs, maps)
├── 04_Super_Resolution_Wildfire_Monitoring_Didactic.ipynb      # original course material
├── 05_era5_and_integration*.ipynb  # original course material
├── fire_detection_yolo.ipynb       # original D-Fire training example
├── Forest_Fire_Detection_YOLO11_using_roboflow.ipynb
├── vegetation_detection_sylva.ipynb
└── ...
```

The original course notebooks are retained for provenance. The two project
deliverables above are the integrated notebook and `h3_wildfire/`.

## H3 MVP at a glance

- **AOI:** eastern Pantanal, Brazil, `lon -57 … -55`, `lat -18 … -16`; H3
  resolution 6; 1,273 cells.
- **Time unit:** local day (`America/Cuiaba`); train 2020–2022, calibration/meta
  fit 2023, untouched test 2024; 2019 fire-history warm-up.
- **Primary label:** at least one **AQUA_M-T** active-fire detection in the cell
  on the target local day. AQUA_M-T is INPE's reference satellite; its rows in
  the all-satellite product match the official `Brasil_sat_ref` cell-days to
  ~99% while retaining FRP (the reference archive itself has no FRP). All-satellite
  data (568,444 detections) is documented separately for context and sensitivity.
- **Features:** fire history strictly before the target day (1/3/7/30/365-day
  cell and neighbour counts, FRP, episode proxies, distance to past fire and
  episode start), daily weather/wind, trailing 7/30/60/90-day rainfall and dry
  spells, WorldCover fractions, DEM terrain, OSM roads/places, and altitude/
  oxygen proxies.
- **Models:** seven small shallow-LightGBM specialists (weather, wind, fire
  history, road, terrain, settlement, fuel); static domains receive shared
  weather context so they are not constant per cell. A non-negative logistic
  meta-combiner is fitted on 2023 raw specialist logits; 2024 is evaluated once.
  Baselines: train-only cell × month climatology, persistence logistic
  (1d/3d history), weather+wind, single all-feature LightGBM and equal average.
- **Validation:** PR-AUC, ROC-AUC, Brier, log loss, top-10% lift, fire-season
  breakdown, new/unburned vs continuation subsets, per-day precision@K, and a
  contiguous eastern-strip spatial block holdout (207 cells, 7,754 km²).
- **Phase-2 BridgeNet (new):** a context-dependent softmax gate over the seven
  frozen expert logits (city/built-up proximity, 30-day rain, road density, wind,
  recently burned) plus a pooled cross-domain interaction bridge (road×wind,
  built-up×rain, slope×wind, burned×neighbour fire); fitted on 2023, evaluated on
  2024. It is a feasibility/interpretability layer, not an accuracy win.
- **Phase-2 ignition spread (new):** click any lat/lon and simulate 1/3/6/12/24 h
  spread on a local H3 res-8 mesh using hourly archived weather, parent-res-6
  fuel/terrain/road priors and a 30-day burn mask. Uncalibrated kinematic
  heuristic, not a forecast.
- **Phase-2 interactive demo (new):** Leaflet panel with risk views (BridgeNet /
  fixed meta / new-ignition heuristic), dynamic expert weights, curated what-if
  presets, click-to-ignite spread animation/time slider and honest HUD numbers.

### Results

The untouched 2024 test year has **465,918 cell-days and 903 AQUA_M-T positive
cell-days** (base rate 0.194%). The learned seven-specialist meta combiner
reaches **PR-AUC 0.2218, ROC-AUC 0.9649, top-10% recall 0.927 and top-10% lift
9.27**; a single all-feature LightGBM is slightly better (PR-AUC 0.2265,
ROC-AUC 0.9666, same top-10% recall), while the persistence baseline is 0.1562.
The learned weights put most mass on fire history (0.837), weather (0.421) and
terrain (0.259); road and settlement receive zero weight. New/unburned rows
(PR-AUC 0.0114) are much harder than continuation rows (0.2752) — the model is
better at monitoring continuing fire than predicting genuinely new fire starts.
On a contiguous eastern-strip spatial holdout (207 cells, 7,754 km², 63
positives in 2024), meta PR-AUC drops to **0.1079** (0.2282 on seen cells) and
the single all-feature model reaches **0.1561**, showing a real spatial
generalisation gap. The full tables, meta weights, subgroup checks, spatial
block results and SHAP diagnostics are in
[`h3_wildfire/artifacts/results_tables.md`](h3_wildfire/artifacts/results_tables.md)
and [`h3_wildfire/README.md`](h3_wildfire/README.md).

## Phase 2 — dynamic BridgeNet, ignition spread and interactive demo

The phase-2 feasibility work is documented in
[`h3_wildfire/docs/phase2_bridge_spread_demo.md`](h3_wildfire/docs/phase2_bridge_spread_demo.md),
with full method/results in
[`bridge_notes.md`](h3_wildfire/docs/bridge_notes.md),
[`spread_notes.md`](h3_wildfire/docs/spread_notes.md) and
[`demo_notes.md`](h3_wildfire/docs/demo_notes.md).

### Dynamic bridge (BridgeNet)

Instead of one fixed set of expert weights, the bridge computes per-row softmax
weights `g_k` from five pre-specified context drivers — city/built-up proximity,
30-day rain, road density, wind and recent burn — and adds a strongly regularized
pooled cross-domain residual with four interactions (road×wind, built-up×rain,
slope×wind, burned×neighbour fire). It is fitted on 2023 only; 2024 is untouched.
The frozen expert logits are never refitted.

| 2024 test variant | PR-AUC | Log loss |
|---|---:|---:|
| Fixed meta (phase 1) | 0.2218 | 0.009083 |
| Fixed + pooled interactions | 0.2217 | 0.009057 |
| **Pooled logistic (7 logits + 4 interactions)** | **0.2328** | **0.008335** |
| Dynamic gate only | 0.2200 | 0.009298 |
| Dynamic gate + pooled interactions (`p_bridge_full`) | 0.2231 | 0.009274 |

Honest reading:

- The dynamic gate visibly re-weights experts (max weight std 0.0234; near-city
  shifts weather +0.029 / fire_history −0.035; burned shifts terrain +0.066 /
  weather −0.047). But `fire_history` remains the argmax expert in ~99.9% of
  rows, and dynamic gating is essentially flat vs fixed meta (+0.0014 PR-AUC,
  worse log loss). It is a feasibility/interpretability layer, not an accuracy
  win. The pooled cross-domain bridge is the strongest 2024 ranker.
- BridgeNet spatial holdout is **not evaluated** under a true unseen-block
  protocol because the frozen base experts saw the phase-1 eastern block. The
  valid phase-1 block reference remains fixed meta 0.108 / single all-feature
  0.156.
- **Burn semantics:** the label is AQUA_M-T active-fire **detection**. In 2024,
  601/903 positives (66.6%) are on cells with prior-30-day fire; high scores on
  burned cells reflect persistence, not reburn. `p_bridge_full` keeps active-fire
  risk; a clearly labelled heuristic `p_new_ignition_heur = p_bridge_full ×
  (1 − 0.9·burn_scar_30d)` provides a separate new-ignition view (not a validated
  new-fire model).

### Ignition-to-spread simulation

`simulate_spread(lat, lon, local_date, start_hour, horizon_hours=24)` builds a
local H3 res-8 mesh (25 km, AOI parents), uses archived hourly 2024 weather and
parent-res-6 fuel/terrain/road priors, and runs time-dependent earliest-arrival
spread with wind/upslope direction, moisture/fuel/road factors and a 30-day burn
mask. Burned parents are low residual fuel (ROS ×0.12); water/built-up/low-fuel
hard masks are impassable. At 2024-09-12 12:00, clean unburned cell
`86a8594f7ffffff` gives head S 175° (wind from N), 9.21 km, 151 cells, 115.1 km²
over 24 h; the 2024-09-13 peak day has top-10 mean 0.902 with 0 observed
positives. This is an **uncalibrated kinematic/macro-roughness heuristic**, not
a forecast or a calibrated fire-behaviour model; 1–6 h are the most defensible
horizons, 24 h is speculative.

### Interactive panel

```bash
cd h3_wildfire
python demo/server.py --port 8765 --strict
# open http://127.0.0.1:8765/
```

The panel supports all 366 test dates, click/enter-coordinate ignition, res-8
spread playback/time slider, BridgeNet/fixed/new-ignition risk views, dynamic
weight bars, context cards, curated what-if presets, burn warnings and a visible
Evidence/failure card (peak false alarm, persistence confound, holdout gap).
The header uses the user-supplied circular Pantanal emblem (tuiuiú, fire,
bridge, wetland water; `h3_wildfire/demo/static/assets/logo.png`) in a compact
topbar; its background is a tiled Pantanal wildlife collage
(`topbar_pantanal.jpg`, stitched from three strips, scaled by height, repeated,
50% transparent). The Detection likelihood overlay is at 40% opacity so the
basemap stays visible. Playwright verification: **62/62 core checks (63/63 with
the optional informational OSM tile row), 0 console/page errors**;
screenshots in
[`h3_wildfire/demo/screenshots/`](h3_wildfire/demo/screenshots/). The server
requires the locally built data/artifacts (not a standalone clone-and-run);
restart it after artifact changes and keep exactly one listener on 8765.

### Visual outputs

- Static H3 risk maps for `2024-09-12` (28 observed positives; high-risk date)
  and `2024-09-13` (highest top-10-mean date, 0 observed positives), plus a
  self-contained Leaflet time-slider HTML for all 366 test dates, are in
  [`h3_wildfire/artifacts/map/`](h3_wildfire/artifacts/map/).
- The maps are **retrospective detection-risk proxies**, not ignition or
  operational alert maps. The time slider is a 2-D MVP; the Kimi 3-D scene and
  optional DS-assistant UI are the next phase.
- Phase-2 interactive panel screenshots (risk overview, persistence warning,
  what-if, new-ignition, spread playback, burned/water cases, evidence card,
  mobile) are in [`h3_wildfire/demo/screenshots/`](h3_wildfire/demo/screenshots/).

## Quick start (H3 MVP)

Raw source archives, cached weather and the feature store are not committed; the
pipeline downloads/caches public data. Final metrics, models, test predictions
and maps under `h3_wildfire/artifacts/` are included in the repository. Run
from the repository root or the `h3_wildfire` folder.

```bash
python -m pip install -r h3_wildfire/requirements.txt

# Optional full rebuild from raw sources (large downloads, ~1 GB+ and weather)
python h3_wildfire/scripts/00_build_h3_grid.py
python h3_wildfire/scripts/01_download_fire.py
python h3_wildfire/scripts/01b_build_reference_labels.py
python h3_wildfire/scripts/02_download_weather.py
python h3_wildfire/scripts/03_build_static_features.py

# Feature store -> specialists -> report -> map
python h3_wildfire/scripts/04_build_feature_store.py
python h3_wildfire/scripts/05_train_specialists.py
python h3_wildfire/scripts/07_make_report.py
python h3_wildfire/scripts/06_predict_and_map.py
python h3_wildfire/scripts/08_spatial_check.py   # optional contiguous block holdout

# Phase 2: dynamic bridge, spread examples, demo panel
python h3_wildfire/scripts/09_train_bridge.py
python h3_wildfire/scripts/10_spread_demo.py
python h3_wildfire/demo/server.py --port 8765 --strict   # then open http://127.0.0.1:8765/
```

Open-Meteo's free API has weighted hourly limits; the weather script caches each
chunk under `h3_wildfire/data/raw/weather/` and can be re-run. Details and
caveats are in `h3_wildfire/docs/` and `h3_wildfire/README.md`.

## Computer-vision track (summary)

- Pretrained D-Fire YOLOv8n on the full D-Fire test set: mAP50 **0.7521**,
  mAP50-95 **0.4312**; smoke AP50 **0.8125**, fire AP50 **0.6917**.
- YOLO → SAM3 box-prompt inference on 100 images: 145 detections, all masked;
  mask-envelope vs YOLO-box mean IoU **0.855**; SAM3 zero-shot text-prompt mAP50
  **0.4914** vs YOLO's **0.8341** on the same subset. These are consistency and
  comparison checks, not mask ground-truth accuracy.
- Real observation: Pyro-SDIS/Pyronear Croix-Augas camera (SDIS 77), image
  `2024-09-15T08:20:57` Europe/Paris, camera 48.42675, 2.71071, estimated
  smoke-base 48.42466, 2.70825 (136.9 m elevation, ~299 m from camera). Label
  the smoke base as an estimate, not a fire front.
- Real WMS orthophoto from Géoportail; historical Open-Meteo/ERA5 weather; 1/3/6
  h process-based spread snapshots. The observed humid morning case has a very
  low relative spread field; it is a weather-sensitivity teaching result, not
  evidence of harmlessness.

## Data sources and licences

- **INPE BDQueimadas** active-fire archives (`focos_br_todos-sats_YYYY.zip`),
  CC BY-SA 4.0; see `h3_wildfire/docs/fire_ingest_notes.md` for attribution and
  caveats.
- **Open-Meteo** weather (ERA5 archive, forecast API for live inference),
  CC BY 4.0; attribution required.
- **ESA WorldCover 2021 v200**, CC BY 4.0.
- **Copernicus DEM GLO-30**, Copernicus licence; see static notes.
- **OpenStreetMap** via Overpass, ODbL; snapshot December 2026.
- **Pyro-SDIS / Pyronear** sample image and camera metadata (Apache-2.0), plus
  Géoportail WMS orthophoto (Licence Ouverte / Etalab).
- D-Fire dataset and pretrained YOLO weights; SAM3 weights are gated and are not
  redistributed here (`weights/sam3.pt` must be supplied locally).

## Honest limitations

The H3 model predicts **AQUA_M-T detection likelihood**, not verified ignition
or burned-area probability. Target-day reanalysis weather is a perfect-forecast
upper bound; an operational day-ahead model needs archived forecast issue times.
Temporal metrics are optimistic: a single coarse spatial holdout shows a clear
generalisation gap (meta PR-AUC 0.108 on unseen cells vs 0.228 on seen cells),
and full blocked spatial CV is future work. The Pantanal is mostly flat, the
reference-sensor footprint is comparable to an H3 res-6 cell, and WorldCover
2021 / OSM 2026 are fixed context for 2020–2024.

For phase 2: the dynamic gate re-weights modestly and does **not** beat the fixed
meta on temporal PR-AUC; `fire_history` remains argmax ~99.9% of rows; pooled
logistic (0.2328) is the strongest ranker but is not mapped. BridgeNet spatial
holdout is not evaluated under a true unseen-block protocol. The spread engine is
an uncalibrated kinematic macro-roughness heuristic with archived hindsight
weather and parent-res-6 priors broadcast to res 8; 1–6 h are the most defensible
horizons and 24 h is speculative. Burned cells stay high in **active-fire
detection** risk via persistence; the `p_new_ignition_heur` toggle is a heuristic,
not a validated new-fire model. Results are research/classroom risk scores and a
feasibility demo, not emergency alerts.

## Security note

The original course notebook `05_era5_and_integration_.ipynb` contained a
hard-coded CDS API key. It has been replaced in the current working tree with an
environment-variable lookup (`CDSAPI_KEY`). The old key remains in the inherited
Git history and must be **rotated/revoked**; do not reuse it. No credentials are
used by the H3 pipeline.
