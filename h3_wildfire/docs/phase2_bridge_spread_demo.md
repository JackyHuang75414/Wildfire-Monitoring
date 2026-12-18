# Phase 2 — dynamic BridgeNet, ignition spread and interactive demo

This document is the end-to-end reference for the Phase-2 feasibility prototype.
It complements the detailed method/results notes in
[`bridge_notes.md`](bridge_notes.md), [`spread_notes.md`](spread_notes.md) and
[`demo_notes.md`](demo_notes.md), and the plain-language overview in
[`architecture.md`](architecture.md) (with Phase-1 history in its appendix).

**One-line summary:** keep the seven Phase-1 specialists frozen; learn a
context-dependent bridge over their logits plus four same-level cross-domain
interactions; add a separate uncalibrated H3 res-8 ignition-to-spread heuristic;
expose both through a local interactive Leaflet panel. The demo is a feasibility
prototype, not an operational forecast.

---

## 1. Why this layer exists

Phase 1 combined the seven specialists with fixed weights. The user asked for
three things that fixed weights cannot express:

1. specialist influence should depend on **where and when** the cell is (city
   proximity, heavy rain, recent burn, wind, roads);
2. domains should influence each other at the same level (for example road ×
   wind, rain × fuel, burned × neighbour fire);
3. a user should be able to click a coordinate, ignite there, and see a
   plausible spread direction and time trend.

The bridge is therefore a small interpretability/feasibility layer, not a claim
of operational ignition prediction. External design reviews (Kimi K3.1 Pro,
GLM-5.4, Gemini 4 Argon) warned that 730 calibration positives are too few for a
large gate or a per-expert interaction matrix; the implementation deliberately
uses five gate drivers, four pooled interactions, strong regularization and
honest ablations. See [`review_notes.md`](review_notes.md).

## 2. Workflow

```mermaid
flowchart LR
    subgraph L1["Phase 1 — frozen level-1 specialists (trained 2020–2022)"]
        W[weather]
        WD[wind]
        FH[fire_history]
        RD[road]
        TR[terrain]
        ST[settlement]
        FL[fuel]
    end

    FS[(feature_store.parquet<br/>2019–2024, 0 NaN)] --> W & WD & FH & RD & TR & ST & FL
    W & WD & FH & RD & TR & ST & FL --> LOGIT["logits L_k<br/>2023 fit / 2024 test"]
    CTX[(context table<br/>city · rain · road · wind · burned)] --> GATE["softmax gate g(z)<br/>5 context drivers"]
    CTX --> CROSS["pooled cross-domain terms I_j<br/>road×wind · built-up×rain · slope×wind · burned×neighbour fire"]
    LOGIT --> GATE
    LOGIT --> RISK["p_fixed, p_gate, p_full<br/>p_pooled_bridge"]
    GATE --> RISK
    CROSS --> RISK
    RISK --> HEUR["p_new_ignition_heur<br/>p_bridge × (1 − 0.9·burn_scar)"]
    RISK --> DEMO[("bridge_predictions.parquet<br/>465,918 × 56")]
    HEUR --> DEMO

    GRID[(H3 res-6 grid + static priors<br/>fuel · terrain · roads · built-up)] --> MESH["local H3 res-8 mesh<br/>25 km, AOI parents"]
    WX[(hourly 2024 weather<br/>81 points × 8,784 h)] --> SPREAD["time-dependent earliest-arrival spread<br/>+ 30-day burn mask"]
    MESH --> SPREAD
    DEMO --> PANEL["Leaflet panel + stdlib HTTP API<br/>risk · weights · what-if · spread"]
    SPREAD --> PANEL
    PANEL --> VERIFY["Playwright verify_demo.py<br/>62 checks + screenshots"]
```

### Reproduce

From the repository root, after the Phase-1 feature store and specialist models
exist:

```bash
python h3_wildfire/scripts/04_build_feature_store.py
python h3_wildfire/scripts/05_train_specialists.py
python h3_wildfire/scripts/06_predict_and_map.py
python h3_wildfire/scripts/08_spatial_check.py        # Phase-1 spatial reference

# Phase 2
python h3_wildfire/scripts/09_train_bridge.py         # 2023 fit/CV, 2024 evaluation, bridge artifacts
python h3_wildfire/scripts/10_spread_demo.py --mode all   # hourly weather, examples, 19 self-tests
python h3_wildfire/demo/server.py --port 8765 --strict    # http://127.0.0.1:8765/
python h3_wildfire/demo/verify_demo.py --base-url http://127.0.0.1:8765/
```

`data/` is git-ignored, so a fresh clone must rebuild the feature store and raw
weather cache before running scripts 09/10 and the demo. The large
`artifacts/bridge_predictions.parquet` (87.4 MB) is the frozen 2024 bridge output;
the demo also reads `context_2024.parquet`, `bridge_model.json` and the Phase-1
artifacts. Keep exactly one server listener on 8765; restart after any artifact
change.

## 3. BridgeNet

### 3.1 Model

Let `L_k = logit(p_k)` for the seven frozen specialists (weather, wind,
fire_history, road, terrain, settlement, fuel). The per-cell-day gate is

```
g      = softmax(a + Z B^T)                       # 5 context drivers
p_gate = sigmoid(b_g + s_g * sum_k g_k L_k)
p_full = sigmoid(b + s * sum_k g_k L_k + sum_j v_j I_j)
```

- **Gate drivers (5):** `log1p(dist_nearest_builtup_m)` (city proximity),
  `wx_rain_30d_sum` (heavy rain), `road_density_km_per_km2`,
  `wx_wind_speed_mean`, and `burned_recent = 1[fh_days_since_fire <= 30]`.
  Standardized on 2023; softmax initialized at the fixed meta prior.
- **Cross-domain terms (4):** road×wind, built-up×rain, slope×wind,
  burned×neighbour fire. Pooled coefficients, not a 7×7 interaction matrix.
- **Fit:** 2023 calibration only (464,645 rows / 730 positives); 2024 is untouched.
  Frozen expert logits are never refitted. Three-fold day-blocked CV on 2023
  selected hyperparameters; the expressive gate preset `lambda_gate=1e-4` was
  chosen to make context-dependent weight movement visible, at some PR-AUC cost.
- **No new domain signal:** BridgeNet can only re-weight and interact with
  existing logits; it cannot learn a new fire signal.

### 3.2 2024 test results (fixed experts)

| Variant | PR-AUC | Log loss |
|---|---:|---:|
| Fixed meta (Phase 1) | 0.22177 | 0.009083 |
| Fixed meta + interactions | 0.22172 | 0.009057 |
| **Pooled logistic (7 logits + 4 interactions)** | **0.23277** | **0.008335** |
| Dynamic gate only | 0.21995 | 0.009298 |
| Dynamic gate + pooled interactions (`p_bridge_full`) | 0.22313 | 0.009274 |

The pooled logistic comparator is the best 2024 ranker and is exposed as
`p_pooled_bridge`; it has no dynamic weights and no what-if. The single
all-feature LightGBM remains 0.2265. **The dynamic gate is essentially flat vs
fixed meta (+0.0014 PR-AUC, worse log loss).** Its value is interpretability and
coupled scenario exploration, not a large accuracy gain.

### 3.3 Gate dynamics (what actually moves)

2024 overall mean weights: fire_history 0.5359, weather 0.2872, terrain 0.1406,
wind 0.0192, fuel 0.0171, road/settlement ~0. Gate entropy ~1.112; mean L1
distance from the fixed prior 0.0687; max weight std 0.0234. Slice shifts vs
complement:

| Context | Shift |
|---|---|
| Heavy 30-day rain | weather +0.0060, fire_history −0.0124 |
| Near city | weather +0.0291, fire_history −0.0350 |
| Recently burned | terrain +0.0656, weather −0.0474, fire_history −0.0142 |

Caveat: **fire_history remains the argmax expert in 99.92% of rows.** This is
continuous re-weighting among fire_history/weather/terrain, not a regime switch.
Road/settlement stay near 0; the heavy-rain 2024 slice has only 6 positives.
What-if presets (`dry_windy`, `post_rain`, `near_city`, `recently_burned`) move
coupled context drivers with expert logits frozen; mean L1 gate changes are
0.040–0.132, and 97.5–100% of rows move >0.005. These are sensitivity
illustrations, not causal effects.

### 3.4 Spatial holdout — corrected limitation (important)

**BridgeNet has no valid spatial-holdout score here.** The Phase-1 eastern block
(207 cells, 63 positives in 2024) is a valid holdout only for models retrained
without those cells. BridgeNet's frozen base specialists were trained on
2020–2022 **including** that block, so computing PR-AUC from
`bridge_predictions.parquet` on `is_spatial_holdout` would be a seen-cell score,
not an unseen-block estimate. It is not reported.

The valid Phase-1 block reference (specialists retrained without the block):
fixed meta **0.1079**, single all-feature **0.1561** on holdout (63 positives;
seen-cell meta 0.228, single 0.243; shared weather cells and unmasked history
remain caveats). A true blocked BridgeNet evaluation would require retraining
all seven specialists without the block and refitting the gate/cross/pooled
bridge on 2023; it is future work.

The demo HUD and all Phase-2 documentation follow this rule (no 0.147/0.1278
"holdout" claim for BridgeNet); the server computes holdout scores only for the
Phase-1 models.

### 3.5 Active-fire detection vs new ignition

The target is AQUA_M-T **active-fire detection**, which includes persistence on
recently burned cells: 601 of 903 2024 positives (66.6%) have prior-30-day fire.
On 2024-09-12 the top-10 detection cells are all recently burned; the top cell
`86a85baf7ffffff` has 24 prior-30-day detections and last fire 2 days before.

- `p_bridge_full` remains an active-fire detection score; burned cells are
  **not** forced low.
- `p_new_ignition_heur = p_bridge_full × (1 − 0.9 × burn_scar_30d)` is a
  clearly-labelled burn-scar-suppression heuristic, not a trained new-fire model.
  Its PR-AUC against detection labels is 0.0779 (target mismatch); it is not
  used in fitting or selection. On 2024-09-12 the clean cell `86a8594f7ffffff`
  has active-fire 0.817 and new-ignition heuristic 0.817; under the
  `recently_burned` preset it drops to 0.081.
- Ignition/spread tests should use unburned cells; recently burned cells are
  flagged and their spread fuel is strongly reduced.

## 4. Ignition spread engine

`simulate_spread(lat, lon, local_date, start_hour, horizon_hours=24,
radius_km=25.0, *, include_unreached=True, include_rings=True,
time_dependent=True)`:

- builds a local H3 res-8 mesh within 25 km (AOI res-6 parents only; about
  2,500–2,600 cells, truncated at the AOI edge);
- samples parent-res-6 fuel/terrain/road/built-up priors onto each res-8 cell
  (native res-8 sampling is future work; this is macro-roughness);
- applies a conservative parent-level 30-day burn mask: burned parents are
  low residual fuel (ROS ×0.12), not a hard wall; water/built-up/low-fuel
  parents are hard masks;
- uses archived hourly 2024 wind/RH/rain/temperature at the nearest 0.25°
  grid point (~27 km), with a time-dependent earliest-arrival (Dijkstra-style)
  search;
- returns cells with arrival times, 1/3/6/12/24 h isochrones/fronts, leading-edge
  head-fire bearing, farthest-cell bearing separately, wind/weather timeline,
  burn mask, summary and caveats.

**2024-09-12 12:00 examples:**

| Ignition | Geometry | 24 h result |
|---|---|---|
| `86a8594f7ffffff` (−16.3811, −56.1148), unburned high-risk | wind from 356° 3.7 m/s → toward 176° | head S 175°, farthest SSE 163°; 151 cells, 115.1 km², 9.21 km; 1/3/6/12/24 h = 1/7/18/58/151 cells |
| `86a85baf7ffffff` (−16.0009, −55.9586), recent burn + north edge | wind from 2° 3.95 m/s → toward 182° | `spread_limited_recently_burned`; low fuel ×0.12; 10 cells, 1.93 km, 7.67 km²; head SSW 200.7° |
| `86a85bba7ffffff`, water-dominant parent | — | `ignition_blocked_water`; 0 cells |
| `86a85b547ffffff`, unburned crop near road | — | head SSW 199.1°, 489 cells, 22.35 km, 377.5 km² |

It is an **uncalibrated kinematic/macro-roughness heuristic**, not a calibrated
fire-behaviour model or forecast: archived hindsight weather, parent-level
priors, no spotting/vortices/crown transition/suppression/fuel-moisture
dynamics, and no perimeter validation. 1–6 h are the most defensible horizons,
12 h low confidence, 24 h speculative. Self-tests: 19/19 pass; warm-up 0.7–1.8 s,
first click 100–170 ms, warm repeats 44–65 ms, JSON 0.7–1.4 MB.

## 5. Interactive panel

```bash
cd h3_wildfire
python demo/server.py --port 8765 --strict
# open http://127.0.0.1:8765/
```

- **Two separated layers:** Phase-2 BridgeNet risk on H3 res 6 (daily) and local
  spread on H3 res 8; do not read the spread footprint as a calibrated perimeter.
- **Brand and visual refresh:** the user-supplied circular Pantanal emblem
  (tuiuiú + fire + bridge + wetland water; `demo/static/assets/logo.png`,
  `border-radius: 50%`) at 40 px/34 px in the header + favicon, with a
  deep-green/river-blue/gold "Field Observatory" shell (see
  `docs/logo_notes.md`). The compact topbar is 54 px desktop / 86 px mobile
  (down from 77/106 px) to leave more room for the map; its background is the
  tiled Pantanal wildlife strip `topbar_pantanal.jpg` (three illustration
  strips stitched), `auto 100%` by height, repeated, with a 50% deep-green veil
  for 50% transparency. The **Detection
  likelihood** H3 layer is 40% fill opacity in the normal view (13% while
  spread is active) so the OSM basemap stays visible; both the layer panel and
  legend label the 40% fill.
- **Model connection and data-flow diagrams:** `docs/model_dataflow.md` has the
  seven-specialist → logits → meta/gate/cross/pooled/heuristic connection diagram
  and the end-to-end data-flow diagram (with editable Mermaid sources under
  `docs/diagrams/`).
- **Risk views:** BridgeNet `p_bridge_full`, fixed meta `p_fixed`, and the
  new-ignition heuristic. Sidebar shows fixed/gate/full/pooled/new scores,
  top cells, seven expert weights, what-if baseline-vs-scenario bars and context
  cards (built-up, road, rain, wind, burn, fuel, terrain).
- **What-if:** four curated coupled presets; no arbitrary sliders. Expert logits
  are frozen and `p_fixed` is unchanged; server labels these as sensitivity, not
  forecasts/causal effects.
- **Ignition and spread:** click the map or enter a lat/lon, choose hour and
  horizon, press Ignite; playback/time slider, isochrones, wind/head arrows,
  burn/water warnings, summary, caveats. Default ignition is the clean unburned
  `86a8594f7ffffff`; the burned top cell is a separate persistence warning.
- **Evidence panel:** temporal metrics, Phase-1 spatial reference, base rate,
  peak-day false alarm (2024-09-13 top-10 mean 0.902 with 0 observed), demo-day
  misses (28 observed; top-10 7 observed / 10 burned), worst observed rank
  903/1,273, persistence share 66.6%, holdout gap and methods.
- **Verification:** `demo/verify_demo.py` — 62 core checks plus an optional
  informational OSM tile-failure row (latest run 62/62, or 63/63 with the info
  row), 0 console/page errors, 0 failed app requests; 10 canonical screenshots
  in `demo/screenshots/`.

Server API: `/api/health`, `/api/meta`, `/api/dates`, `/api/risk?date=`,
`/api/cell?date=&h3=`, `/api/spread?lat=&lon=&date=&hour=&horizon=`,
`/api/whatif` (POST `{date,h3,preset}`). Startup ~4–7 s; `/api/risk` ~0.02 s;
`/api/spread` ~0.2 s cold / cached; `/api/whatif` ~0.07 s. The server uses
stdlib `ThreadingHTTPServer` + gzip/LRU caches; no FastAPI/Flask dependency.
`--strict` disables mock fallback; `/api/health` reports modes.

### Demo cells

| H3 cell | Context | Use |
|---|---|---|
| `86a8594f7ffffff` | unburned, label 1, p_bridge 0.817 | default clean ignition |
| `86a85baf7ffffff` | top risk, 24 prior-30d detections, 2 days since fire | persistence warning; low-fuel spread |
| `86a859397ffffff` | near city (built-up 6.6%, 127 m), unburned | dynamic weights / near-city what-if |
| `86a859767ffffff` | near city + prior burn | context contrast |
| `86a85b547ffffff` | unburned crop near road, spatial-holdout cell | clean near-road spread |

## 6. Honest results and failure modes

- Dynamic gating is real but modest (re-weighting, not regime switching);
  pooled logistic is the strongest temporal ranker; single all-feature remains
  best among the Phase-1 models.
- BridgeNet has no valid spatial-holdout result; the one coarse Phase-1 block
  shows a clear gap (fixed 0.108 / single 0.156 holdout vs seen 0.228 / 0.243).
- 2024-09-13 is a visible false-alarm day: top-10 mean 0.902, 0 observed.
- On the demo day, high scores are dominated by persistence: top-10 7 observed
  and 10 recently burned; 601/903 positives are burned-recent.
- The spread engine is unvalidated; its burned mask is conservative and its
  priors are parent-level. Do not present it as a forecast or perimeter.
- Target-day weather is reanalysis (oracle); this is a retrospective detection
  proxy, not a day-ahead forecast.

## 7. Limitations and future work

- True blocked spatial BridgeNet evaluation (retrain all base specialists and
  bridge with the block excluded) and full blocked spatial CV.
- Pooled logistic as an optional risk-quality layer with its own disclosure.
- New-episode / ignition labels (burned-area polygons or ignition reports) and
  a properly trained new-ignition model; current new-ignition is a heuristic.
- Spread calibration against observed active-fire progression/perimeters,
  native res-8 static/fuel sampling, forecast weather with issue times, and
  uncertainty bands.
- Additional covariates (fuel moisture, cloud/overpass opportunity) and
  resolution sensitivity (res 5/6/8).
- Kimi 3D scene and 1/3/6 h forecast bins remain future presentation/forecast
  work.
