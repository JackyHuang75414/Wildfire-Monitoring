# H3 Wildfire Monitoring — Architecture

**A plain-language guide to the current (Phase 2) system**  
Last updated: 2026-12-18

This guide explains how the pieces fit together in plain English. It replaces an
earlier version of `architecture.md` that combined the Phase 1 plan, review
notes and a Phase 2 appendix, which made it hard to see what the system
currently does. Detailed methods and results live in the linked notes.

> **Two systems, not one.** The project has two separate branches:
> a **risk** score (is this cell-day detected as an active fire?) and a
> **spread** simulation (if a fire starts here, where might it go?).
> They share data, but they do **not** share models. The spread branch does not
> use the seven expert models or the BridgeNet risk score.

---

## 1. At a glance

```text
                     SHARED INPUTS
  satellite labels · weather · land cover · terrain · roads/places · H3 grid
                             │
              ┌──────────────┴──────────────┐
              ▼                             ▼
        RISK BRANCH                    SPREAD BRANCH
  "Is this cell-day detected         "If fire starts at this point,
   as an active fire?"                where might it go?"
              │                             │
   feature store → 7 experts          ignition + hourly weather
              │ → logits                + parent land features
              ▼                          + 30-day burn mask
   fixed meta / BridgeNet                    │
              │                              ▼
              ▼                        res-8 mesh → arrival times
   p_fixed / p_bridge_full                 → isochrones / area
              │                              │
              └──────────────┬───────────────┘
                             ▼
              local demo: HTTP server + Leaflet map
```

| | **Risk branch** | **Spread branch** |
|---|---|---|
| Question | Is this cell-day detected as an active fire? | Given ignition at a point and time, where could fire reach? |
| Unit | H3 resolution 6 cell × local day (~36 km² per cell) | H3 resolution 8 cells (~0.76 km² each) around the ignition, 1–24 h |
| Uses the 7 experts? | **Yes** | **No** |
| Trained? | Yes: experts 2020–22, combiners 2023 | **No**; hand-set kinematic rules |
| Output | `p_fixed`, `p_bridge_full`, etc. | Arrival times, area, head direction, isochrones |
| Not | Ignition probability, burned area, operational alert | A forecast, calibrated perimeter, or suppression model |

**Phase 1 vs Phase 2**

- **Phase 1 ("MVP")**: the seven small experts plus a **fixed meta combiner**
  (a second-level model with one fixed weight per expert). This is still the
  baseline and is still shown in the demo.
- **Phase 2 (current)**: the same frozen experts and fixed meta, plus
  **BridgeNet** (context-dependent expert weights and cross-domain terms), the
  **local spread engine**, and the **interactive demo**.
- The old name `p_final` is now `p_fixed`. Phase 1 predictions are in
  `test_predictions.parquet`; Phase 2 predictions are in
  `bridge_predictions.parquet`.

**In one sentence:** seven small models look at different domains of the same
cell-day and produce scores; two combiners turn those scores into a daily risk
map; separately, a rule-based simulator draws where a fire could travel from a
chosen ignition.

---

## 2. What the system predicts

- **Area:** eastern Pantanal, Brazil. H3 resolution 6 (a global hexagonal grid;
  resolution 6 cells are about 36 km²). **1,273 cells** in the pilot area.
- **Time:** one row per H3 cell per **local day** (time zone
  `America/Cuiaba`). A **cell-day** is one cell on one day.
- **Target:** `y = 1` if the **AQUA_M-T** sensor (one satellite sensor in the
  fire-detection product from INPE, Brazil's National Institute for Space
  Research) reports at least one active-fire detection in that cell on that
  local day; otherwise `0`.
- **Active-fire detection** means a satellite saw a hotspot. It is **not**
  the same as an ignition (a new fire starting), burned area, or a fire front.
- **Persistence:** the same fire can be detected on several days. In 2024, **601
  of 903 positives (66.6%)** were on cells with a fire in the previous 30 days.
  A high score on a recently burned cell usually means "fire is still there",
  not "a new fire just started".
- **2024 test set:** 465,918 cell-days, 903 positives, base rate **0.194%**.
  This is a rare-event problem: almost every cell-day is 0.
- **What the score means:** a probability of AQUA_M-T active-fire detection.
  It is not an ignition probability, not burned area, not a fire front, and not
  an operational alert. Cloud cover, satellite overpass timing and sensor
  sensitivity all affect the label.

**About the label ("reference-like"):** the primary label is built from the
AQUA_M-T subset of INPE BDQueimadas. It covers 99.24% of the official
`Brasil_sat_ref` reference cell-days, but it is not an exact official reference
label. The all-satellite table is kept as a secondary/sensitivity product. In
plain terms: one consistent sensor family was chosen to avoid mixing
geostationary and polar sensors with different detection rates, at the cost of
missing some detections. See
[`reference_label_validation.md`](reference_label_validation.md).

**Weather timing:** target-day weather comes from reanalysis (a hindsight
weather field), not a forecast available before the day. This makes the risk
map a **retrospective/nowcast** exercise, not a verified day-ahead forecast.

---

## 3. Data and time split

| Input | Used for | Plain-language limitation |
|---|---|---|
| INPE BDQueimadas AQUA_M-T | Primary labels and fire history | One sensor; hotspots are detections, not complete fire events; geolocation footprint is roughly 1–4 km |
| ERA5 (a gridded historical weather dataset) via Open-Meteo | Daily weather/wind and trailing rainfall; hourly 2024 weather for spread | 0.25° grid (~27 km), coarser than H3 cells; target-day weather is hindsight reanalysis |
| ESA WorldCover 2021 (a global land-cover map) | Fuel/land-cover fractions | One static snapshot; fuel weights are proxies; no live fuel-moisture state |
| Copernicus DEM GLO-30 (a digital elevation model) | Elevation, slope, aspect | Pantanal is mostly flat, so aspect and slope are weak signals |
| OpenStreetMap (OSM; a collaborative map dataset) roads and places | Road/settlement features | A 2026 snapshot, not a 2019–2024 time series; completeness varies; roads are not guaranteed firebreaks |
| H3 grid | Spatial unit for both branches | Res-6 is coarse (~36 km²); spread uses a res-8 mesh inside a res-6 parent |

**Feature store:** a table with one row per cell-day, containing the label,
split, and all model inputs. Fire-history features are strictly **before** the
target day; target-day fire counts/FRP are excluded. Target-day weather is
included (as reanalysis).

### Time split

| Period | What it is used for |
|---|---|
| 2019 | Fire-history warm-up only |
| 2020–2022 | Train the seven experts (3,487 positives) |
| 2023 | Fit the fixed meta; fit the BridgeNet gate/cross terms; select bridge hyperparameters (730 positives) |
| 2024 | Untouched test year (903 positives); used only for final evaluation |

Rules that protect the test year:

- The seven experts are **frozen** after 2020–22 training. Phase 2 never
  retrains them.
- 2023 is the **calibration** year: it is used to fit the combiners. No expert
  model is selected on 2023, and no per-expert probability calibrator is fit
  before the meta layer (this would be "double-dipping": calibrating twice on
  the same year).
- 2024 is **not** used for fitting, hyperparameter selection, calibration or
  early stopping. It is evaluated once.
- Bridge hyperparameters are chosen with 3-fold **day-blocked CV** (cross-validation: fit on two folds, score on the third) on 2023: three folds made from contiguous 14-day blocks, so nearby days are not split across train/validation.
- A **spatial holdout** (a region removed from training) was added in Phase 1;
  its results are reported in §4.3 and §8. It is one coarse block, not full
  spatial cross-validation.

---

## 4. Risk branch: seven experts → fixed meta → BridgeNet

### 4.1 The seven experts

An **expert** (or **specialist**) is a small model for one domain. All seven
predict the same binary target (AQUA_M-T detection) but see different input
columns. They are shallow LightGBM classifiers (tree-based gradient boosting
with few levels), trained on 2020–22, with frozen hyperparameters.

| Expert | Main inputs (examples) | Why this domain exists |
|---|---|---|
| **weather** | Temperature, humidity, rain totals (7/30/60/90 days), dry-spell length, season | Fuel dryness and weather risk |
| **wind** | Wind speed, gusts, direction; elevation/oxygen proxy | Wind-driven spread and burning conditions |
| **fire_history** | Past fire counts in the cell and neighbours (1/3/7/30/365 days), FRP (fire radiative power, a heat/intensity proxy), days since fire, distance to recent fire | Where fire is active and whether it is persisting |
| **road** | Road density, road lengths, distance to roads | Human access and roadside ignition context |
| **terrain** | Elevation, slope, aspect (direction a slope faces) | Terrain effects on fire behaviour |
| **settlement** | Built-up fraction, distance to built-up, OSM places/settlements | Human presence and ignition context |
| **fuel** | WorldCover fractions (grass, shrub, tree, crop, wetland, water, bare, etc.) | What can burn |

**Why seven?** It separates concerns: each domain can be inspected on its own,
and the combiner can show which domains it trusts. It is a candidate pool, not
a guarantee that all seven are useful. In the current fit, five of seven carry
effective weight (see §4.2).

Two design details matter:

- **Static domains get shared weather context.** Road, terrain, settlement and
  fuel features do not change from day to day for a given cell. They therefore
  also receive daily weather/wind/season context; otherwise they would mostly
  learn a constant cell-level base rate. The cost is that feature groups
  overlap: learned weights are **conditional domain contributions**, not
  independent measures of trust.
- **Experts are frozen.** The bridge can only reweight their outputs and add
  interactions; it cannot learn a new raw-feature signal.

Each expert produces a probability `p_k`; the combiner uses its **logit**
(log-odds: `log(p / (1 - p))`, a scale on which probabilities can be added
linearly):

```text
L_k = logit(p_k)
```

### 4.2 Fixed meta: how the fixed weights are calculated

The **fixed meta** is the Phase-1 **meta combiner**: a second-level model that
sees only the seven expert scores (it never sees the raw features). It is a
non-negative logistic regression: a linear model that outputs a probability,
with all expert weights constrained to be ≥ 0.

**Fit data:** 2023 calibration, 464,645 rows / 730 positives. Experts are
frozen; raw expert logits go into the combiner (no per-expert probability
calibration).

```text
p_fixed = sigmoid(b + Σ_k w_k · L_k)        # sigmoid turns log-odds into 0–1
```

The weights are found by minimising binary cross-entropy (the standard
log-loss for 0/1 labels) with a small L2 penalty (a penalty on large weights):

```text
min_{b, w ≥ 0}  (1/n) Σ_i [ log(1 + exp(η_i)) − y_i · η_i ] + 1e-5 · Σ_k w_k²
where η_i = b + Σ_k w_k · L_ik
```

- Bounds: `w_k ∈ [0, 5]`, intercept `b ∈ [-10, 10]`.
- Optimiser: L-BFGS-B, starting from `b = 0`, `w_k = 1/7`.
- Why non-negative? It keeps the combiner monotone and interpretable: more
  trust in an expert can only raise the score, never lower it. It also prevents
  one expert from cancelling another with a large negative weight.
- The intercept is the calibration offset that sets the overall base rate. It
  is large here (4.104) because most expert logits are negative; it is fitted,
  not hand-set.

**Fitted weights (2023):**

| Expert | Raw coefficient `w_k` | Share `w_k / Σw` |
|---|---:|---:|
| fire_history | **0.837** | **53.1%** |
| weather | **0.421** | **26.8%** |
| terrain | **0.259** | **16.4%** |
| wind | 0.031 | 2.0% |
| fuel | 0.027 | 1.7% |
| road | 0.000 | 0.0% |
| settlement | 0.000 | 0.0% |
| **intercept** | **4.104** | — |

So the fitted model is:

```text
p_fixed = sigmoid(
  4.104
  + 0.421·L_weather + 0.031·L_wind + 0.837·L_fire_history
  + 0.000·L_road + 0.259·L_terrain + 0.000·L_settlement
  + 0.027·L_fuel
)
```

**How to read these numbers**

- The raw coefficients are what the model actually uses. The share column is
  only for display (and for initialising the BridgeNet gate); 53.1% is **not**
  "53% probability" and it is **not** a direct weight in a probability average.
- This is **not** an average of the seven `p_k` values. It is a weighted sum of
  logits plus an intercept, so most experts can be low while one strong
  expert plus the intercept still gives a high probability.
- **road and settlement reaching 0** means the non-negative fit found no
  positive incremental signal for those two expert scores on 2023, after the
  other five were included. It does **not** mean roads or settlements are
  irrelevant. Their raw features still appear in the BridgeNet gate drivers and
  cross terms (§4.3), and the pooled logistic comparator uses their logits with
  **negative** coefficients.
- "Fixed" means the weights are the same for every cell-day. It does not mean
  hand-set: they are fitted once on 2023.

> **Seven trained, five effective.** In the current fit, road and settlement
> expert scores get weight 0 in the fixed meta. BridgeNet's gate starts from
> those fixed shares, so their gate weights remain ~0 too (mean and maximum
> `g` ≈ 1e-6 in 2024). The risk score therefore effectively combines **five**
> expert logits: fire_history, weather, terrain, wind and fuel. Road/settlement
> raw features still enter through the gate and cross terms. This is a
> limitation and a research finding, not a bug; it is also why two of the seven
> weight bars in the demo are at zero. See the note on negative weights below.

**Could road and settlement be negatively weighted?** Your intuition is
plausible: near roads and people, small fires may be detected and suppressed
faster, so they may be less likely to become persistent, satellite-visible
fires; roads also bring more human ignitions. The net sign for the detection
label is an empirical question. The current non-negative gate cannot express
negative trust; the pooled logistic comparator can, and gives road/settlement
negative coefficients (see §4.3). That is a clue, not proof: a negative
coefficient can also be a calibration/correction effect after controlling for
other experts. Testing the suppression hypothesis properly needs signed-weight
ablations and better outcomes (fire size, persistence, response times), not
just a forced negative prior.

### 4.3 BridgeNet: dynamic weights + cross-domain bridge

**Why build it?** Fixed weights cannot express two things:

1. The reliability of an expert may depend on context (near a city, heavy rain,
   recently burned, windy, road access).
2. Domains can interact at the same level (e.g. road access × wind, slope ×
   wind, built-up × rain, burned × neighbour fire). Each expert only sees its
   own domain.

BridgeNet is a small, interpretable **feasibility layer** to test both ideas.
It is not a large accuracy claim.

```text
L_k    = logit(clip(p_k, 1e-7, 1-1e-7))          # frozen expert logits
Z      = 5 standardised context drivers          # city, rain, road, wind, burn
g      = softmax(a + Z Bᵀ)                       # weights over experts, sum to 1
p_gate = sigmoid(b_g + s_g · Σ_k g_k L_k)        # gate-only ablation
p_full = sigmoid(b + s · Σ_k g_k L_k + Σ_j v_j I_j)   # BridgeNet full
```

- **Gate drivers (5):** city proximity (`log1p` distance to built-up),
  30-day rain, road density, wind speed, and a recent-burn flag
  (`fh_days_since_fire ≤ 30`). They are standardised using 2023 statistics.
- **Softmax (a function that turns scores into positive weights summing to 1)**
  makes `g_k` a per-cell-day trust share over experts. `B` is a 7×5 matrix
  (one row per expert, one column per driver); `a` is a 7-vector.
- **Cross-domain terms (4):** road density × wind, built-up fraction × rain,
  slope × wind, and recent burn × neighbour fire. These are **pooled**: each
  term has one shared coefficient, not a separate coefficient per expert.
  There are only 730 calibration positives, so a 7×7 interaction matrix would
  be too large and easy to overfit.
- **Starts from the fixed meta.** `a` is initialised at the log of the fixed
  normalised weights; `B = 0`; `s` (a learned scale on the expert logits) starts
  at the sum of fixed weights. Before training, the gate is essentially the
  fixed meta. The bridge has to earn any change; the prior is also an ablation.
- **Fit:** 2023 only; frozen expert logits; 3-fold day-blocked CV on 2023 for
  hyperparameters; 2024 untouched. Regularisation is L2 on gate/cross terms
  with a reduced prior anchor. Gate-only/full use the expressive preset
  `lambda = 1e-4` (chosen for visible context movement; stronger regularisation
  makes the gate collapse toward the fixed prior). This costs some ranking
  quality and is a deliberate feasibility trade-off.
- **No new domain signal:** BridgeNet only reweights and interacts with the
  seven logits; it cannot learn from raw features.

**What actually moves (2024 overall mean gate weights):**

| Expert | Mean gate weight |
|---|---:|
| fire_history | 53.6% |
| weather | 28.7% |
| terrain | 14.1% |
| wind | 1.9% |
| fuel | 1.7% |
| road / settlement | ~0% |

The gate is real but modest: fire_history is the largest weight in **99.92%**
of 2024 rows. Context shifts are small: heavy rain raises weather weight by
~0.6 percentage points; near-city raises weather by ~2.9 and lowers
fire_history by ~3.5; recent burn raises terrain by ~6.4 and lowers weather by
~4.7. This is continuous reweighting, not a regime switch.

**2024 temporal results (PR-AUC: area under the precision-recall curve; higher
is better, especially for rare positives):**

| Model | 2024 PR-AUC |
|---|---:|
| Fixed meta (Phase 1 baseline) | 0.2218 |
| Dynamic gate only (no cross terms) | 0.2200 |
| **BridgeNet full (gate + cross terms)** | **0.2231** |
| Pooled logistic (7 logits + 4 interactions) | **0.2328** |
| Single all-feature LightGBM (no experts) | 0.2265 |

- Gate-only is slightly worse than fixed meta; the full bridge gains a little
  over fixed meta. Most of the small gain comes from the cross terms.
- **Pooled logistic** is the best 2024 ranker. It has no gate and no what-if; it
  uses signed coefficients on all 7 logits plus the 4 interactions. Its
  road/settlement coefficients are negative (−0.141 / −0.126), which is the
  clue behind the negative-weight question above. It is exposed as
  `p_pooled_bridge` in the predictions, but it is not one of the three map
  views.
- The single all-feature LightGBM (0.2265) is better than BridgeNet full. If the
  only goal were ranking accuracy, the simpler single model or pooled logistic
  would be the honest recommendation.
- BridgeNet's value is therefore **interpretability and scenario
  sensitivity** (who is trusted, and how that changes with context), not an
  accuracy breakthrough.
- **No valid BridgeNet spatial holdout.** The Phase-1 eastern block (207 cells,
  63 positives in 2024) was not seen by the Phase-1 experts, but the frozen
  experts used by BridgeNet were trained on 2020–22 *including* that block.
  Scoring BridgeNet on that block would be leaky. Only the valid Phase-1
  reference is reported: fixed meta 0.108 / single all-feature 0.156 holdout
  PR-AUC (vs seen-cell ~0.228 / ~0.243). Temporal scores must not be read as
  new-region performance. A true bridge holdout requires retraining all seven
  experts without the block and refitting the bridge.

**What-if (a sensitivity scenario, not a forecast):** the demo has four curated
context presets (dry & windy, post-rain, near-city, recently burned). They move
the five context drivers and recompute the gate and cross terms with **expert
logits frozen**; `p_fixed` does not change. They are sensitivity illustrations,
not forecasts or causal effects.

**New-ignition heuristic (not a trained model):**

```text
p_new_ignition_heur = p_bridge_full × (1 − 0.9 × burn_scar_30d)
```

A cell with prior-30-day fire is multiplied by 0.1. It is a display heuristic
to downweight persistence and highlight unburned candidates; it is not trained
or validated as a new-ignition model, and its PR-AUC against detection labels
is a target-mismatch diagnostic (0.078), not a like-for-like validation.

---

## 5. Spread branch: a separate what-if simulator

The spread branch answers a different question: **given an ignition point and
start time, where could the fire travel, and roughly when?** It is a
`spread_v1_macro_kinematic_uncalibrated` engine. It does **not** read the seven
expert outputs, `p_bridge_full`, `p_fixed`, or the new-ignition heuristic.

**Inputs**

- Ignition point (lat/lon) and start hour/local date.
- Hourly 2024 weather (wind, gust, wind direction, relative humidity,
  temperature, rain) from the nearest 0.25° grid point.
- Parent res-6 land features: fuel/land-cover fractions, slope/aspect, road
  density, built-up fraction. These are broadcast to the res-8 mesh
  ("macro-roughness": one res-6 parent is ~36 km², so fine-scale fuel breaks
  and tracks are unresolved).
- Parent 30-day burn mask and fire-history context (e.g. neighbour fire).
- H3 res-8 mesh within 25 km of the ignition (only cells whose res-6 parent is
  inside the 1,273-cell pilot area; this pilot area is the **AOI**, or "area of
  interest").

**Process**

1. Build a local res-8 mesh around the ignition.
2. For each directed edge, compute a rate of spread (ROS, in km/h) from fuel,
   moisture, wind, wind alignment, slope/aspect, road and built-up factors.
   Weather is updated at each hop's departure hour.
3. Use time-dependent earliest-arrival search (Dijkstra's algorithm: a
   shortest-path method; here the "cost" is travel time) to get arrival times.
4. Report cells, 1/3/6/12/24 h isochrones (boundaries of where fire could
   reach by then), leading-edge head-fire bearing, farthest cell, burn mask and
   caveats.

**Road and built-up effects in spread (hand-set, not learned):**

```text
R_j = 1 − 0.25 · clip(road_density_j / 2, 0, 1)   # at most 25% slower
B_j = clip(1 − 0.6 · builtup_frac_j, 0.4, 1)       # built-up slows spread
```

- Burned parents (prior 30 days) are not hard walls: fire can creep through at
  12% of normal ROS (residual fuel).
- Water-dominant, built-up-dominant and low-fuel parents are hard masks (never
  traversed). In this AOI only one parent is water-dominant; none reaches
  built-up ≥ 0.5, so built-up mostly acts through fuel weight and attenuation.
- There is **no** suppression/firefighting module, no spotting/firebrands, no
  crown-fire transition, and no live fuel-moisture dynamics.

**So:** your intuition that roads and people should reduce spread is partly
represented here as fixed attenuation (and hard masks), but it is a hand-set
assumption, not a learned or validated suppression effect. Nothing in the
spread branch uses the seven expert "votes".

**Example 2024-09-12 12:00 runs (24 h; head direction):**

| Ignition | Situation | Result |
|---|---|---|
| `86a8594f7ffffff` | Unburned, high risk | Head S (175°); 151 cells, 115.1 km², 9.21 km |
| `86a85baf7ffffff` | Recent burn, north edge | `spread_limited_recently_burned`; 10 cells, 7.67 km², 1.93 km, head SSW (200.7°) |
| `86a85bba7ffffff` | Water-dominant parent | `ignition_blocked_water`; 0 cells |
| `86a85b547ffffff` | Unburned crop near road | Head SSW (199.1°); 489 cells, 22.35 km, 377.5 km² |

This is an **uncalibrated kinematic heuristic** (rules based on plausible
spread speeds and directions, not fitted to observed fire perimeters), driven
by **hindsight** weather. 1–6 h horizons are the most defensible; 12 h is low
confidence; 24 h is speculative. It is not a forecast or a calibrated fire
perimeter. The 19 self-tests cover direction, burn masks, water blocking, edge
cases and determinism; see [`spread_notes.md`](spread_notes.md).

---

## 6. Demo: how people use it

The demo is a local, zero-build web application:

- **Server:** `demo/server.py`, Python standard library HTTP server (no
  FastAPI/Flask). It reads precomputed Phase-1 and Phase-2 artifacts; spread is
  computed locally by the spread engine when requested.
- **Front-end:** `demo/static/`, Leaflet 1.9.4 (a JavaScript map library,
  vendored locally). OSM map tiles are the only external resource.
- **Two separate layers:** daily risk on H3 res 6 (BridgeNet / fixed /
  new-ignition view) and local spread on H3 res 8. Clicking a high-risk cell to
  ignite is a user choice; the spread engine does not read the risk score.
- **Risk features:** 366 dates, 1,273 cells, observed/recent-burn/holdout
  overlays, 40% map-fill opacity by default (13% while spread is active), top
  cells, seven expert weight bars, context cards, what-if presets, persistence
  warnings and an evidence/failure-mode panel.
- **Spread features:** click or type a lat/lon, choose hour/horizon, ignite,
  animate/scrub 1–24 h, see isochrones, wind/head arrows, burn/water warnings,
  summary and caveats. Default ignition is the clean unburned
  `86a8594f7ffffff`; the top-risk cell `86a85baf7ffffff` is a separate
  persistence warning.
- **APIs:** `/api/health`, `/api/meta`, `/api/dates`, `/api/risk`, `/api/cell`,
  `/api/spread`, `/api/whatif` (POST). `--strict` disables mock fallback; health
  reports whether risk/spread are real.
- **Verification:** `demo/verify_demo.py` runs 62 core Playwright checks (latest
  run 62/62, or 63/63 when an optional informational OSM tile row is present),
  with 0 console/page errors; 10 screenshots are under `demo/screenshots/`.
- **Brand:** the user-supplied circular Pantanal emblem and the tiled wildlife
  topbar are visual details, not model architecture; see
  [`logo_notes.md`](logo_notes.md) and [`demo_notes.md`](demo_notes.md).

---

## 7. Repository map and reading order

Current high-level layout (Phase 2):

```text
h3_wildfire/
  configs/pantanal_res6.yaml
  scripts/
    00_build_h3_grid.py           # H3 cells
    01_download_fire.py           # INPE active-fire ingestion
    01b_build_reference_labels.py # AQUA_M-T reference-like labels
    02_download_weather.py        # ERA5/Open-Meteo weather
    03_build_static_features.py   # WorldCover, DEM, OSM, settlements
    04_build_feature_store.py     # cell × day feature table
    05_train_specialists.py       # 7 experts + baselines + fixed meta
    06_predict_and_map.py         # Phase-1 predictions and map
    07_make_report.py             # results tables
    08_spatial_check.py           # Phase-1 spatial block check
    09_train_bridge.py            # BridgeNet fit/CV + 2024 predictions
    10_spread_demo.py             # hourly weather, spread examples, 19 tests
  src/h3wildfire/
    grid.py fire_data.py fire_reference.py weather.py static_features.py
    features.py modeling.py reporting.py mapping.py
    bridge.py                     # gate, cross terms, what-if, heuristic
    hourly_weather.py             # compact 2024 hourly weather table
    spread.py                     # res-8 spread engine
  data/                           # git-ignored; rebuild with scripts 00–04/10
    processed/feature_store.parquet
    processed/weather_hourly_2024.parquet
  artifacts/
    test_predictions.parquet      # Phase-1 predictions (p_final = p_fixed)
    bridge_predictions.parquet    # Phase-2 risk predictions (465,918 × 56)
    bridge/                       # bridge_model.json, context_2024, metrics,
                                  # weight slices, features_used
    spread/                       # examples, PNGs, manifest, self-tests
    models/                       # joblib expert models
    meta.json, metrics.json, ...  # Phase-1 weights and metrics
  demo/
    server.py backends.py verify_demo.py
    static/                       # Leaflet UI, vendored assets, logo, topbar
    screenshots/ verification_report.json
  docs/
    architecture.md               # this guide
    phase2_bridge_spread_demo.md  # Phase-2 end-to-end reference
    model_dataflow.md             # model-connection and data-flow diagrams
    bridge_notes.md spread_notes.md demo_notes.md
    logo_notes.md review_notes.md reference_label_validation.md
    static_features_notes.md fire_ingest_notes.md leakage_audit.md
    diagrams/                     # PNG/SVG/MMD diagrams
  README.md
```

**Which prediction file is which?**

| File | Meaning |
|---|---|
| `artifacts/test_predictions.parquet` | Phase-1 predictions; includes experts, `p_final` (= `p_fixed`), baselines |
| `artifacts/bridge_predictions.parquet` | Phase-2 2024 predictions; includes `p_fixed`, `p_bridge_gate`, `p_bridge_full`, `p_pooled_bridge`, `p_new_ignition_heur`, expert probabilities, gate weights, cross contributions, context |
| `artifacts/bridge/context_2024.parquet` | Context columns used by the demo for gate/cross/what-if |
| `artifacts/bridge/bridge_model.json` | Fitted gate/cross parameters, prior, feature contract |
| `data/processed/weather_hourly_2024.parquet` | Hourly weather for the spread engine |
| `data/processed/feature_store.parquet` | Phase-1 cell-day model input (label, split, features) |

`data/` is git-ignored, so a fresh clone must rebuild the raw/processed data
and artifacts before scripts 09/10 or the demo will work. See
[`phase2_bridge_spread_demo.md`](phase2_bridge_spread_demo.md) for commands.

**Suggested reading order**

1. This guide (how the pieces fit).
2. [`phase2_bridge_spread_demo.md`](phase2_bridge_spread_demo.md) (Phase-2
   end-to-end reference, workflows and numbers).
3. [`model_dataflow.md`](model_dataflow.md) (model-connection and data-flow
   diagrams; see also `docs/diagrams/`).
4. [`bridge_notes.md`](bridge_notes.md) (BridgeNet formulas, ablations, gate
   dynamics, limitations).
5. [`spread_notes.md`](spread_notes.md) (spread equations, API, tests, caveats).
6. [`demo_notes.md`](demo_notes.md) (API, UI, verification).
7. Appendix below for Phase-1 history and review-driven changes.

---

## 8. Limits and guardrails

- **Detection, not fire:** the label is AQUA_M-T active-fire detection.
  Absence of a detection is not proof of no fire; cloud cover, overpass timing,
  sensor sensitivity and geolocation error all bias it.
- **Persistence:** 66.6% of 2024 positives are on recently burned cells. The
  default score is a detection/persistence score, not a new-ignition score.
  The new-ignition view is only a heuristic.
- **Hindsight weather:** target-day ERA5 is reanalysis. This is a retrospective
  risk map / perfect-weather upper bound, not a day-ahead forecast. A real
  forecast needs archived forecast issue times and a fixed cutoff.
- **Small sample:** 730 calibration positives and 903 test positives. Subgroup
  estimates (especially heavy rain) are unstable. The seven experts share
  weather context, so weights are not independent causal attributions.
- **Seven trained, five effective:** road and settlement expert votes are
  effectively zero in the current fixed/gate model. This is a real limitation
  of the current fit. Their raw features still enter the gate and cross terms;
  the pooled logistic comparator uses their logits with negative coefficients.
  The suppression hypothesis is plausible but not yet tested.
- **Spatial generalisation is weak and only partly tested:** one coarse
  Phase-1 eastern block (207 cells, 63 positives) was held out from Phase-1
  training: fixed meta 0.108 / single all-feature 0.156 holdout PR-AUC (vs seen
  ~0.228 / ~0.243). BridgeNet has **no valid spatial holdout** because its
  frozen experts saw that block. A true blocked evaluation needs retraining the
  experts and refitting the bridge.
- **Static inputs:** WorldCover 2021 and OSM 2026 are fixed snapshots for
  2020–2024; roads/settlements are not a historical time series, and OSM
  completeness varies.
- **Spread is uncalibrated:** it is a kinematic/macro-roughness heuristic with
  parent-level priors and hindsight weather; no perimeter validation, no
  suppression/firefighting, no spotting, no fuel-moisture dynamics. 1–6 h are
  the most defensible horizons; 24 h is speculative.
- **Not causal:** road, wind, terrain, settlement and cross-term effects are
  learned associations. A negative coefficient or a hand-set attenuation is
  not proof that roads cause less fire.
- **Not operational:** this is a research feasibility prototype. Human review
  and local validation are required before any operational use.

**What not to claim**

- Do not call the risk score an ignition probability or a forecast.
- Do not call the new-ignition view a validated model.
- Do not read temporal metrics as new-region performance.
- Do not present the spread footprint as a calibrated perimeter or evacuation
  product.
- Do not say all seven experts meaningfully vote in the current fit; say seven
  were trained and five are effective.

---

## 9. Glossary

| Term | Plain-language meaning |
|---|---|
| **AQUA_M-T** | One satellite sensor family used for the primary active-fire label; chosen for consistency across years |
| **active-fire detection** | A satellite seeing a hotspot in a cell on a day; not necessarily a new fire |
| **calibration** | The 2023 year used to fit the second-level combiners; not to be confused with probability calibration |
| **cell-day** | One H3 cell on one local day; the unit of the risk model |
| **cross-domain term** | An interaction between two features from different domains (e.g. road density × wind) |
| **Dijkstra** | A shortest-path algorithm; here it computes earliest fire arrival times |
| **expert / specialist** | A small model that only sees one domain (weather, wind, fire history, etc.) |
| **feature store** | The table with one row per cell-day and all model inputs |
| **fixed meta** | The Phase-1 second-level combiner with one fixed weight per expert |
| **gate** | Per-cell-day expert weights; in BridgeNet they come from a softmax over context scores |
| **H3 / res-6 / res-8** | A global hexagonal grid; res-6 cells are about 36 km², res-8 cells about 0.76 km² |
| **isochrone** | A boundary showing where fire could reach by a given hour |
| **kinematic heuristic** | Rules based on plausible spread speeds and directions; not fitted to observed fires |
| **LightGBM** | A tree-based gradient-boosting classifier; "shallow" means few tree levels |
| **logit / sigmoid** | Logit = log-odds, the scale on which probabilities are added; sigmoid turns log-odds back into 0–1 |
| **new-ignition heuristic** | A display rule that downweights prior-30-day burned cells; not a trained model |
| **pooled** | One shared coefficient for a term, instead of a separate coefficient per expert |
| **PR-AUC** | Area under the precision-recall curve; a ranking score for rare positives |
| **reference-like label** | AQUA_M-T labels matching the official reference ~99%; not exact official reference |
| **ROS** | Rate of spread (km/h) used by the spread engine |
| **spatial holdout** | Evaluation on a region removed from training, to test new-area performance |
| **test / untouched** | The 2024 year, used only for final evaluation and never for fitting or selection |
| **what-if** | A scenario where context inputs change and the score is recomputed; sensitivity, not causal effect |

---

## Appendix: Phase 1, review history, and what changed

- **Original Phase-1 design ("MVP"):** H3 res-6 grid; AQUA_M-T labels; seven
  domain specialists; a fixed non-negative logistic meta; temporal split
  2020–22 / 2023 / 2024; numerous baselines (climatology, persistence,
  weather+wind, single all-feature LightGBM) and metrics.
- **Review-driven changes** (external review by Gemini, GLM, Qwen and Kimi):
  - switched the primary label from all-satellite to the AQUA_M-T
    reference-like subset, keeping all-satellite for sensitivity;
  - gave static-domain specialists shared weather context so they are not
    constant over time, and documented feature overlap;
  - removed per-specialist probability calibration; the meta uses raw logits
    and 2024 is locked for one evaluation;
  - added persistence and new/unburned-vs-continuation metrics, per-day
    precision@K and fire-season breakdowns;
  - added one contiguous spatial-block holdout (207 cells, 7,754 km²) to expose
    the spatial generalisation gap;
  - documented remaining gaps: full blocked spatial CV, archived forecast
    issue times, cloud-cover covariates, temporal OSM, and new-ignition labels.
- **Phase 2 additions:** BridgeNet (dynamic gate + pooled cross-domain
  interactions), local res-8 spread engine, and the interactive Leaflet demo.
  The original "next phase" UI items are now implemented as the demo; the Kimi
  3D scene and day-ahead risk forecast bins remain future work.
- **What changed in this document:** the old `architecture.md` was a Phase-1
  plan with a Phase-2 appendix and an outdated Phase-1-only Mermaid diagram and
  file tree. This version is the current plain-language reference; detailed
  history and methodology are preserved in the linked notes and the repo
  history.

**More detail:** [`bridge_notes.md`](bridge_notes.md),
[`spread_notes.md`](spread_notes.md), [`demo_notes.md`](demo_notes.md),
[`review_notes.md`](review_notes.md),
[`reference_label_validation.md`](reference_label_validation.md),
[`model_dataflow.md`](model_dataflow.md).
