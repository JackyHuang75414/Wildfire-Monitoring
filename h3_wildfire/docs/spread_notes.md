# Local H3 res-8 ignition-to-spread engine (feasibility prototype)

Status: **implemented, tested, integrated** (task-6). Model version
`spread_v1_macro_kinematic_uncalibrated`; engine `h3wildfire.spread`.

This note documents the local ignition-to-spread simulation built for the
tomorrow demo: hourly 2024 weather, an H3 resolution-8 local mesh around a
user-chosen ignition point, parent res-6 fuel/terrain/road/built-up priors, a
parent-level 30-day burn mask, a simple process-inspired ROS model and a
timedependent Dijkstra arrival-time solver.

> **What it is / is not.** A physically plausible, interactive *kinematic
> heuristic* to demonstrate the expected spread **direction**, the spread
> **trend** at 1/3/6/12/24 h, and the **burned-cell fuel rule**. It is
> **uncalibrated**, is driven by **archived (hindsight) 2024 reanalysis weather**,
> and is **not** a validated fire-spread model, forecast, or operational /
> safety / suppression tool. Accuracy is not the claim.

## 1. Deliverables

| Path | Role |
|---|---|
| `src/h3wildfire/hourly_weather.py` | Read raw 2024 Open-Meteo cache → compact hourly parquet; nearest-0.25° lookup; `weather_at` / `weather_series` |
| `data/processed/weather_hourly_2024.parquet` | 711,504 rows (81 grid points × 8,784 local hours), 6.15 MB, no gaps |
| `src/h3wildfire/spread.py` | `simulate_spread(...)`, `warm_up()`, mesh/burn/ROS/Dijkstra/isochrones/head-fire; model constants |
| `scripts/10_spread_demo.py` | 7 example runs (JSON + PNG), `manifest.json`, 19-test self-test suite |
| `artifacts/spread/` | `example_*.json`, `example_*.png`, `manifest.json`, `self_test_report.json` |
| `docs/spread_notes.md` | This document |

Reproduce (from the project root; no network is used):

```bash
python scripts/10_spread_demo.py                 # examples + PNGs + manifest (~4 s)
python scripts/10_spread_demo.py --mode tests    # 19 self-tests -> self_test_report.json
python scripts/10_spread_demo.py --mode all      # both; updates manifest.self_test_report
python scripts/10_spread_demo.py --rebuild-weather   # rebuild hourly parquet from raw cache first
python scripts/10_spread_demo.py --lat -16.38 --lon -56.11 --date 2024-09-12 --hour 12 --horizon 24 --out artifacts/spread/custom.json
```

## 2. Data sources and conventions

| Input | Use in spread | Notes |
|---|---|---|
| `data/raw/weather/hourly_2024-*.json` (9 files, 81 points) | source for hourly weather; **no network calls** | Open-Meteo ERA5 archive; local `America/Cuiaba` wall time (UTC−4, no DST); 2024 is a leap year (8,784 h) |
| `data/processed/weather_hourly_2024.parquet` | hourly wind/RH/temp/rain lookups | long table: `time, grid_lat, grid_lon, temperature_c, rh_pct, precip_mm, wind_speed_ms, wind_from_deg, wind_toward_deg, wind_gust_ms`; in-memory adds `wind_u_ms`, `wind_v_ms` |
| `data/processed/static_features.parquet` | parent res-6 fuel (WorldCover 2021 fractions), terrain (`slope_mean_deg`, `aspect_sin/cos`, `aspect_strength`), roads (`road_density_km_per_km2`), built-up (`lc_builtup_frac`), `lc_dominant` | broadcast to res-8 children (coarse; see limitations) |
| `data/processed/feature_store.parquet` | 2024 daily context at parent: `fh_cell_fire_30d` (burn mask), `wx_rain_30d_sum`, `wx_dry_spell_days`, `fh_days_since_fire`, `fh_neighbor_fire_30d` | `fh_*` windows are **strictly prior** to the target date (target day excluded) |
| `data/grid/Pantanal_E_res6_cells.parquet` | AOI parent list and centroids; ignition lat/lon for examples | 1,273 AOI parents; AOI bbox `[-57, -18, -55, -16]` |
| `artifacts/test_predictions.parquet` | used **offline only** to pick illustrative demo cells (p_final, label) | never read by the simulation |

### 2.1 Hourly weather table

`hourly_weather.build_hourly_table()` reads the 9 raw 2024 files (81 points on
the 0.25° grid: 9 latitudes × 9 longitudes over the AOI), flattens them into
711,504 rows and writes the parquet. Current cache: 81/81 points, 8,784/8,784
hours, **no missing values**; build 2.7 s, load 0.32 s. The table is rebuilt
automatically if absent; raw cache is never modified and no HTTP request is
made.

Defensive gap handling (not exercised by the current complete cache):
`_repair_long` / `_repair_matrix` interpolate sporadic gaps in time per grid
point, fill wholly missing grid points from the nearest available point, and
clamp `RH` to 0–100. `hourly_weather.py` therefore degrades gracefully if a
payload/chunk is missing or partially populated. If a requested date is not in
the table (only 2024 exists), `simulate_spread` raises a clear `ValueError`.

Wind conventions (validated in tests):

* Open-Meteo reports the direction the wind blows **from** (0° = N, 90° = E).
* `wind_toward_deg = (wind_from_deg + 180) % 360`; this is the direction a
  wind-driven fire head spreads.
* `wind_u = −speed·sin(from)`, `wind_v = −speed·cos(from)` (eastward/northward).
* At the top-risk cell `86a85baf7ffffff`, nearest grid `(−16.0, −56.0)` (4.42 km),
  `2024-09-12 12:00`: T 38.7 °C, RH 19 %, wind from **2° at 3.95 m/s**, gust
  9.5 m/s → wind toward **182° (S)**, rain 0 mm.
* At `86a8594f7ffffff`, nearest grid `(−16.5, −56.0)` (18.02 km): T 38.5 °C,
  RH 19 %, wind from **356° at 3.71 m/s**, gust 9.4 → toward **176° (S)**.

### 2.2 Local res-8 mesh

* Ignition point → H3 res-8 cell (`h3.latlng_to_cell`), and its res-6 parent.
* Mesh = res-8 cells within `radius_km` (default 25, allowed 1–25) of the
  ignition res-8 cell centroid, **whose res-6 parent is in the 1,273-cell AOI
  grid**. `grid_disk` radius is `k = ceil(radius/0.79 − 1)` (k = 31 for 25 km),
  then an exact haversine filter enforces the radius. Interior AOI: ~2,576
  cells (`25 km`); at the AOI border: ~1,307–1,337 cells because cells whose
  parent is outside the AOI grid are excluded.
* Cells can lie slightly outside the AOI bbox where their AOI parent straddles
  the bbox edge; filtering is by **parent availability** as specified.
* A few points inside the bbox map to a res-6 parent outside the grid (border
  gaps, ~0.8 % of sampled points); those raise a helpful `ValueError`
  ("outside the pilot AOI H3 parent grid; nearest AOI parent … km away").
* Each cell carries its cached 6-vertex boundary (`ring`: `[[lat, lon], …]`,
  Leaflet order, not closed), area (`h3.cell_area`; ~0.76 km² here), centroid
  and parent. Neighbour edges store centroid-to-centroid length + initial
  bearing.

## 3. Model

### 3.1 Equations

For a directed res-8 edge `i → j` (destination `j`) at departure hour `h` (the
integer hour of the fire's arrival at `i`; weather refreshed at each hop):

```
ROS_ij(h) = ROS_REF · F_j · M_j(h) · W_j(h) · D_ij(h) · S_ij · R_j · B_j      [km/h]

F_j  = Σ_c lc_frac_j(c) · fuel_weight(c)           fuel suitability (0..1)
M_j  = RHfactor_j(h) · RainDayFactor_j
       · DrySpellFactor_j · Rain30Factor_j         moisture damping (0..1)
W_j  = 0.35 + 0.65 · clip(wind_eff_j(h) / 5, 0, 2)  wind-speed factor (0.35..1.65)
       wind_eff = 0.8 · wind_speed_10m + 0.2 · gust
D_ij = 1 + 0.8 · cos(edge_bearing(i→j) − wind_toward_j(h))   wind alignment (0.2..1.8)
S_ij = clip(1 + 0.6 · (slope_j/10) · aspect_strength_j
            · cos(edge_bearing(i→j) − upslope_j), 0.4, 2.0)  upslope/downslope
R_j  = 1 − 0.25 · clip(road_density_j / 2, 0, 1)     mild road attenuation (0.75..1)
B_j  = clip(1 − 0.6 · builtup_frac_j, 0.4, 1)        built-up attenuation
```

* `F_j`: grass 1.00, shrub 0.85, crop 0.60, tree 0.55, wetland 0.30, moss 0.20,
  mangrove 0.15, bare 0.04, built-up 0.03, water/snow 0.00.
* `M_j`: `RHfactor = clip((100 − RH)/70, 0.10, 1)`; `RainDayFactor =
  exp(−rain_day_mm/5)`; `DrySpellFactor = 0.70 + 0.30·(1 − exp(−dry_spell_days/14))`;
  `Rain30Factor = exp(−rain_30d_mm/50)`. `rain_day_mm` is the total
  precipitation on the local **start date** (from hourly weather), held
  constant over the horizon; `dry_spell_days` / `rain_30d_mm` come from the
  parent context in the feature store.
* `aspect_sin`/`aspect_cos` encode the **downslope** bearing (clockwise from
  N); `upslope = downslope + 180°`. `aspect_strength` (0..1) tempers the
  terrain term; flat cells contribute no directional terrain effect.
* `S_ij` and the weather terms use the **destination** cell's parent
  static/weather; `R_j`, `B_j`, `F_j` are parent-level static.
* `ROS_ij` is clamped to `[0.005, 8.0]` km/h. Edge travel time is
  `edge_km / ROS_ij`; arrival time is the earliest-arrival label from
  **time-dependent Dijkstra** on the res-8 neighbour graph.
* `ROS_REF = 1.2 km/h` is the head ROS at reference conditions `F=1, M=1,
  wind_eff=5 m/s, flat, no road/built-up`; the wind-aligned head factor is 1.8×
  (backing 0.2×, flank 1.0×).
* Start-hour potential head ROS shown per cell (`ros_head_kph`) is
  `ROS_REF·F_eff·R·B·M(h=0)·W(h=0)·1.8·S_head(h=0)`.
* Burned low-fuel: `F_eff = F · 0.12` when the parent is in the 30-day burn
  mask (see §4); water/built-up/low-fuel hard masks set `ROS = 0` (never
  traversed).

All constants are exposed in each response under `model` and are defined at
the top of `src/h3wildfire/spread.py`.

### 3.2 Weather time-dependence

`time_dependent=True` (default): for each hop, the destination cell's nearest
0.25° grid point supplies wind speed/gust/from-direction and RH at the
departure hour (`int(arrival_h)`); weather is held constant within the hour
and refreshed at the next hop. Daily rain is fixed for the run; 30-day rain and
dry-spell come from the feature store at the selected date.

`time_dependent=False` holds the start-hour weather for the whole run (ablation
only). At `2024-09-12 12:00` the difference is large because the 24 h window
crosses the night: wind weakens from ~4 m/s to ~1.8–2.5 m/s and RH rises from
19 % to ~50 % (and up to 52 %), so the time-dependent footprint is much smaller
than a start-hour-held run (see §6.5). The 2024-09-12 wind also **veers**:
from N/NNW at noon → NE in the evening (toward SW) → NW in the early morning
(toward SE) → N again next midday. That is why a 24 h footprint can fan
S/SSW/SW even though the start-hour head is S.

### 3.3 Arrival, isochrones, fronts, head fire

* Arrival times are reported to 0.01 h, and **isochrone/front membership uses
  those same rounded values**, so `arrival_h <= t` in `cells` exactly matches
  each isochrone's `n_cells`/`area_km2`.
* Checkpoints: `{1, 3, 6, 12, 24} ∩ [1, horizon] ∪ {horizon}` (e.g. horizon 8 →
  `1, 3, 6, 8`). `times_h` lists them.
* `isochrones["t"]`: `n_cells`, `area_km2`, `max_distance_km`, `head_cell`,
  `head_bearing_deg`, `head_compass`, `farthest_cell_bearing_deg/compass`,
  `n_front`, `front` (cells newly reached in the last hour before `t`:
  `t−1 < arrival ≤ t`), `confidence`.
* **Head-fire bearing** (`head_fire_bearing_deg`, per-isochrone
  `head_bearing_deg`): distance²-weighted circular mean bearing of the
  **leading reached cells** (cells at ≥ 80 % of the maximum reached distance;
  all reached cells when fewer than 3 lead). A single farthest cell is a noisy
  direction on a hex lattice (two branches can differ by tens of metres), so
  the farthest cell is reported separately as `farthest_cell_bearing_deg` /
  `head_fire.h3_cell` / `head_fire.path`. When only the ignition cell is
  reached (or ignition is hard-masked) head bearings are `null`.
* `head_fire.path`: contiguous neighbour chain from ignition to the farthest
  reached cell (from Dijkstra predecessors); useful for a direction arrow.
* `burned_area_km2` = sum of res-8 cell areas for reached **fire-carrying**
  (`not hard_masked`) cells; `max_distance_km` is the largest haversine distance
  from the requested ignition point to those cell centroids; the mesh radius is
  measured from the ignition res-8 cell centroid. Distances/bearings use the
  requested point; the ignition cell's `distance_km`/`bearing_deg` are 0.
* Horizon confidence labels: ≤3 h `moderate`, ≤6 h `low`, ≤12 h `very_low`,
  >12 h `speculative`. 1–6 h is the most defensible range; 24 h is an
  extrapolation.

### 3.4 Time-dependent Dijkstra caveat

Earliest-arrival labels are maintained with strict improvement (`nt < arrival[j] − 1e-12`).
Because hourly ROS can strengthen or weaken, the FIFO property is not
guaranteed: a later departure could in principle arrive earlier than the
stored label. Waiting/smouldering is not modelled. For this AOI/period the wind
generally weakens overnight, so earliest-arrival paths dominate; the caveat is
recorded in every response.

## 4. Burned-cell rule and non-burnable masks

Implemented in `classify_fuel()` (scalar, unit-tested) and identically
vectorised over the mesh.

**Burned-recent (30-day) mask — low-fuel residual.** A parent res-6 cell is
`burned_recent` when `fh_cell_fire_30d > 0` at the selected date, i.e. at least
one prior active-fire detection in the 30 days **before** the selected date
(verified equivalent to `fh_days_since_fire <= 30` on all 465,918 2024 rows;
the selected day is excluded). On `2024-09-12`, 82 / 1,273 parents are in the
mask. Burned parents are **not** hard walls: their cells are traversable at
**12 % of the normal ROS** (residual/regrowth fuel), are flagged
`burned_recent=true`, `low_fuel=true`, `burnable=false`, `burn_factor=0.12`,
`fuel_effective = 0.12 · fuel_factor`. A spread front entering a burn scar
therefore slows sharply but can creep through it.

**Igniting inside a burned parent.** Flagged explicitly rather than rejected:
`ignition.burned_recent=true`, `ignition.ignition_burned=true`,
`ignition.ignition_status="recently_burned"`, `ignition.burnable=false`,
`ignition.low_fuel=true`, `ignition.blocked_reason=null`; summary/ignition
`status="spread_limited_recently_burned"`; `burn_mask.ignition_burned=true`.
Propagation still runs at residual fuel, producing a small creep footprint
(usually contained in the burn scar). The UI warning is: *recently burned
(prior 30 d); low-fuel residual — spread strongly reduced*.

**Hard masks — non-burnable / impassable.** A parent is hard-masked when
`lc_water_frac >= 0.5` or `lc_dominant == "water"` (`blocked_reason="water"`),
or `lc_builtup_frac >= 0.5` or `lc_dominant == "builtup"`
(`blocked_reason="builtup"`), or `fuel_factor < 0.05`
(`blocked_reason="low_fuel"`). Hard-masked cells are never traversed; they
appear in `cells` with `hard_masked=true`, `burnable=false`, and either
`arrival_h=null` or (if it is the ignition cell) `arrival_h=0.0`. Footprint
metrics, isochrones and `head_fire` exclude them.

* In this AOI only **one** parent is water-dominant
  (`86a85bba7ffffff`, `lc_water_frac=0.502`); **no** parent reaches
  built-up ≥ 0.5 (max `lc_builtup_frac=0.07`). Built-up therefore mostly acts
  through the low fuel weight and attenuation factor; the built-up hard-mask
  rule is implemented and unit-tested synthetically.
* Ignition on a hard-masked cell: `status="ignition_blocked_water"` (or
  `_builtup`, `_low_fuel`), `ignition_status` = `"water"` / `"builtup"` /
  `"low_fuel"`, `ignition.hard_masked=true`, `ignition.burnable=false`; only
  the ignition cell is listed with `arrival_h=0.0`; `n_cells_burned=0`,
  `n_cells_spread=0`, `burned_area_km2=0`, `max_distance_km=0`, head fields and
  `head_fire` are `null`; all isochrones are empty.
* Water bodies divert spread: igniting at `86a85bbafffffff` (just north of the
  water parent) gives a southward start that bends **E** around the hard-masked
  water body (`head_fire_compass="E"`; isochrone heads S → ESE → E). This is a
  useful, physically plausible demo of the non-burnable mask.

**Metric semantics for blocked / burned ignitions**

| Field | Meaning |
|---|---|
| `n_cells_in_mesh` | all AOI res-8 cells within radius (reached or not) |
| `n_cells_reached` | cells with finite arrival time, **including** the ignition cell even if hard-masked |
| `n_cells_burned` | reached cells with `not hard_masked` (footprint; includes burned residual cells and ignition when carryable) |
| `n_cells_spread` | `n_cells_burned` minus the ignition cell (cells reached by propagation) |
| `burned_area_km2` | sum of `area_km2` over cells counted in `n_cells_burned` (0 for hard-blocked ignition) |
| `max_distance_km` | farthest such cell from the requested ignition point (0 for hard-blocked ignition) |
| `n_cells_burned_recent_reached` / `n_cells_burned_recent` | footprint cells inside the 30-day burn mask |
| `n_mesh_cells_burned_recent` | all mesh cells (reached or not) whose parent is in the burn mask |
| `n_mesh_cells_hard_masked` / `n_mesh_cells_burnable` | hard-masked cells / cells with `burnable=true` (normal fuel) |

Example: at `2024-09-12 12:00` the top-risk cell `86a85baf7ffffff` is itself in
the burn mask (`fh_cell_fire_30d=24`, `fh_days_since_fire=2`; last prior fire
2024-09-10). Igniting exactly there yields `spread_limited_recently_burned`:
10 cells, 7.67 km², 1.93 km max distance, leading edge SSW (200.7°), start-hour
wind toward S (182°); it is also the north-edge case (1,464 of 2,977 disk cells
excluded as outside the AOI parent grid).

## 5. API for the demo server

```python
# add <project>/src to sys.path first (demo/backends.py already does)
from h3wildfire.spread import simulate_spread, warm_up

warm_up()   # once at server start: preloads parent features + hourly weather (~0.7-1.8 s)

result = simulate_spread(
    lat, lon,                 # WGS84 ignition point inside AOI + AOI parent grid
    local_date,               # "YYYY-MM-DD" local America/Cuiaba; 2024 only
    start_hour,               # int 0..23 local
    horizon_hours=24,         # int 1..24 (cap 24)
    radius_km=25.0,           # optional; 1..25 km
    # keyword-only options:
    include_unreached=True,   # include mesh cells with arrival_h=null (default True)
    include_rings=True,       # include 6-vertex [[lat,lon]] rings (default True)
    time_dependent=True,      # hourly weather at each hop (default); False = start-hour hold (ablation)
)
```

* **Thread-safe**: caches are read-only after lazy load; per-call state is
  local. Verified with 6 concurrent calls (identical to sequential) and with
  the demo server's `SpreadBackend`. `warm_up()` is idempotent.
* **Errors**: raises `ValueError` with a user-safe message for outside-AOI /
  outside-parent-grid points, dates outside 2024, bad hour/horizon/radius,
  non-finite coordinates, and dates without context. The demo wraps it as HTTP
  400.
* **Deterministic**: identical inputs → byte-identical JSON (no timestamps in
  the response). Example JSON is strict (`allow_nan=False`).

### 5.1 Response schema (top-level keys)

`engine`, `model_version`, `request`, `aoi`, `model`, `ignition`, `weather`,
`weather_timeline`, `burn_mask`, `times_h`, `cells`, `isochrones`, `head_fire`,
`summary`, `caveats`.

* `request`: `lat, lon, local_date, start_hour, horizon_hours, radius_km,
  include_unreached, include_rings, time_dependent`.
* `aoi`: `name, bbox_wgs84, parent_resolution=6, mesh_resolution=8,
  n_parent_cells=1273`.
* `model`: name/version/engine, uncalibrated flag, and all constants
  (`ros_ref_kph`, `fuel_weights`, `burned_fuel_factor`, `wind_align_gain`,
  `wind_factor`, `slope_gain`, `road_suppression`, `builtup_suppression`,
  `moisture`, `hard_mask`, `burn_mask_window_days`, …).
* `ignition`: `lat, lon, h3_cell_res8, cell_lat, cell_lon, parent_h3,
  parent_lat, parent_lon, in_aoi, status, ignition_status, burned_recent,
  ignition_burned, burnable, hard_masked, low_fuel, blocked_reason,
  burn_factor, dominant_landcover, fuel_class, fuel_factor, fuel_effective,
  ros_head_kph, fh_cell_fire_30d, fh_days_since_fire, fh_neighbor_fire_30d,
  wx_rain_30d_sum_mm, wx_dry_spell_days, rain_30d_mm, dry_spell_days`.
* `weather` (snapshot at the ignition point's nearest 0.25° grid point, start
  hour): `time_local, local_date, hour, grid_lat, grid_lon, grid_distance_km,
  temperature_c, rh_pct, rain_mm, rain_day_mm, wind_speed_ms, wind_gust_ms,
  wind_from_deg, wind_toward_deg, wind_from_compass, wind_toward_compass,
  rain_30d_mm, dry_spell_days, wind_effective_ms, time_mode, source`.
* `weather_timeline`: `horizon+1` entries (`hour_offset` 0..horizon):
  `local_time, clamped, temperature_c, rh_pct, rain_mm, wind_speed_ms,
  wind_gust_ms, wind_from_deg, wind_toward_deg, wind_from_compass,
  wind_toward_compass`. (Ignition point's nearest grid point; per-cell weather
  in the solver may differ slightly across the mesh.)
* `burn_mask`: `rule, window_days=30, source, effect, hard_mask_rule,
  ignition_burned, burned_parents_in_mesh, n_burned_parents,
  n_mesh_cells_burned_recent, n_mesh_cells_burnable, n_mesh_cells_hard_masked`.
* `cells`: all mesh cells (or reached only with `include_unreached=False`),
  reached first sorted by `arrival_h`, unreached last by `distance_km`.
  Keys: `h3_cell, parent_h3, lat, lon, ring, arrival_h, distance_km,
  bearing_deg, area_km2, fuel_factor, fuel_effective, dominant_landcover,
  burn_factor, burnable, hard_masked, burned_recent, low_fuel, blocked_reason,
  is_ignition, ros_head_kph`.
  - `ring = [[lat, lon], ...]` (6 vertices, Leaflet-ready, not closed).
  - `arrival_h = null` for unreached; `0.0` for the ignition cell.
  - `burnable = (not hard_masked) and (not burned_recent)`;
    `hard_masked = blocked_reason is not None`;
    `low_fuel = burned_recent or fuel_factor < 0.15`.
  - draw spread cells with `arrival_h != null`; burn overlay with
    `burned_recent`; hard-masked with `hard_masked` (or `blocked_reason`).
* `isochrones`: dict keyed `"1"`, `"3"`, `"6"`, `"12"`, `"24"` (as applicable)
  → `hour, n_cells, area_km2, max_distance_km, head_cell, head_bearing_deg,
  head_compass, farthest_cell_bearing_deg, farthest_cell_compass, n_front,
  front: [{h3_cell, lat, lon, arrival_h, distance_km, bearing_deg}],
  confidence`.
* `head_fire`: `null` when nothing is reached; otherwise `h3_cell, lat, lon,
  distance_km, arrival_h, bearing_deg, compass, farthest_cell_bearing_deg,
  farthest_cell_compass, bearing_method, path`. When only the ignition cell is
  reached, `bearing_deg`/`compass` are `null` and `path=[ignition]`.
* `summary`: `status, ignition_status, ignition_burned, horizon_hours,
  horizon_confidence, head_fire_bearing_deg, head_fire_compass, head_fire_cell,
  head_fire_distance_km, farthest_cell_bearing_deg, head_fire_bearing_method,
  wind_from_deg, wind_toward_deg, wind_toward_compass, max_distance_km,
  burned_area_km2, n_cells_in_mesh, n_cells_reached, n_cells_burned,
  n_cells_spread, n_cells_burned_recent_reached, n_cells_burned_recent,
  n_burned_parents, n_mesh_cells_burned_recent, n_mesh_cells_hard_masked,
  n_mesh_cells_burnable, mean_arrival_h, weather_hours_clamped, mesh`.
  `mesh = {radius_km, grid_disk_k, n_cells, n_parents,
  n_disk_cells_before_aoi_filter, n_excluded_outside_aoi,
  n_excluded_beyond_radius}`; the three exclusion counts add up to the disk
  count.
* `status` values: `"spread"`, `"spread_limited_recently_burned"`,
  `"ignition_blocked_water"`, `"ignition_blocked_builtup"`,
  `"ignition_blocked_low_fuel"`. `ignition_status`: `"ok"`,
  `"recently_burned"`, `"water"`, `"builtup"`, `"low_fuel"`.
* `caveats`: 11 plain-language strings repeated in every response (see §8).

### 5.2 Demo integration notes

`demo/backends.py::SpreadBackend` was checked against this response
(read-only integration run): `real=True`, `warm_up≈1.06 s`, and normalisation
of the unburned, burned-edge and water cases succeeded. The normaliser reads
`ignition.h3_cell_res8`, `ignition.burned_recent`, `ignition.low_fuel`,
`ignition.fuel_class`, `ignition.dry_spell_days`, `ignition.rain_30d_mm`,
`weather.*`, `summary.*`, `burn_mask.*`, `head_fire.*`, `isochrones` (dict),
and per-cell keys; all are present. `n_cells_burned_recent` and
`fuel_class`/`dry_spell_days`/`rain_30d_mm` aliases were added specifically to
match the demo normaliser.

Suggested demo ignition points (2024-09-12 12:00):

| Cell | lat, lon | Role |
|---|---|---|
| `86a8594f7ffffff` | −16.381092, −56.114795 | **Default/headline unburned high-risk** (p_final 0.795, label=1, unburned); head S, 9.2 km, 151 cells |
| `86a85baf7ffffff` | −16.000942, −55.958639 | **Top risk + burned + north edge** (p_final 0.925; `fh_cell_fire_30d=24`, `days_since=2`); flagged low-fuel creep, 1.9 km, 10 cells |
| `86a85ba07ffffff` | −16.109724, −56.003258 | Unburned alternative 13 km south of the top-risk cell; head SSW, 11.5 km |
| `86a85b547ffffff` | −16.089719, −55.296098 | Unburned moderate-risk crop cell near road (p_final 0.584, road density 0.55, 170 m to road); large 22.4 km SSW footprint |
| `86a85bba7ffffff` | −16.254476, −55.888252 | Water-dominant parent → `ignition_blocked_water` |
| `86a85bbafffffff` | −16.20623, −55.92661 | Unburned near road, **adjacent to the water parent**; spread starts S then diverts E around the hard-masked water |
| `86a85b0a7ffffff` | −16.05404, −55.45650 | Unburned alternative |

Note: any cell whose parent is in the 30-day burn mask at the selected date
will trigger the low-fuel flag; the burned mask changes with the date, so
check `ignition.burned_recent` rather than hard-coding cell ids.

## 6. Validation and measured behaviour

Self-test suite: **19/19 passed** (`artifacts/spread/self_test_report.json`).
Tests cover: weather table/lookup/compass; missing-value repair; wind
conversion and direction reversal; unburned high-risk case; burned+edge case;
water hard-mask; AOI edge meshes and radius scaling; horizons/confidence;
time-dependent vs static and wet season; cells/isochrones contract; head path;
burn-mask rule vs feature store; fuel classification rules; invalid requests;
determinism/strict JSON; thread safety; option flags; runtime/JSON budget;
examples/manifest presence.

### 6.1 Headline examples (`artifacts/spread/`)

`2024-09-12 12:00` unless noted; horizon 24 h; default options.

| Example JSON | Cell | Status | Head (robust) | Farthest cell | Max km | Area km² | Cells | JSON MB | Runtime ms |
|---|---|---|---|---|---|---|---|---|---|
| `example_2024-09-12_12h_unburned_86a8594f` | 86a8594f | spread | **S 174.9°** | SSE 162.8° | 9.21 | 115.10 | 151 / 2576 | 1.39 | 135 |
| `example_2024-09-12_12h_burned_edge_86a85baf` | 86a85baf | spread_limited_recently_burned | **SSW 200.7°** | SE 142.7° | 1.93 | 7.67 | 10 / 1307 | 0.71 | 51 |
| `example_2024-09-12_12h_near_target_unburned_86a85ba07` | 86a85ba07 | spread | SSW 199.9° | SW 218.2° | 11.48 | 156.15 | 204 / 2076 | 1.13 | 60 |
| `example_2024-09-12_12h_infra_unburned_86a85b547` | 86a85b547 | spread | SSW 199.1° | SSW 201.5° | 22.35 | 377.54 | 489 / 1865 | 1.02 | 76 |
| `example_2024-09-12_12h_water_blocked_86a85bba` | 86a85bba | ignition_blocked_water | — | — | 0.00 | 0.00 | 0 / 2567 | 1.38 | 73 |
| `example_2024-08-12_12h_southerly_wind_86a8594f` | 86a8594f | spread | **N 358.4°** | NNE 18.5° | 15.34 | 240.32 | 315 / 2576 | 1.39 | 49 |
| `example_2024-12-15_12h_wet_season_86a8594f` | 86a8594f | spread | — | — | 0.00 | 0.76 | 1 / 2576 | 1.38 | 52 |

Each example also has a static PNG (`example_*.png`) showing arrival-time
colours, unreached / burned-low-fuel / hard-masked cells, burned-parent
outlines, head path, ignition star and a wind arrow. `manifest.json` indexes
requests, weather snapshots, summaries, JSON sizes, runtimes and benchmark
numbers. Runtimes are single-run wall clock on this machine and include the
first mesh build for each cell; repeated calls on the same cell reuse cached
mesh geometry and are ~40–65 ms (see §6.4).

### 6.2 Direction validation (wind from → toward +180)

* North wind: `86a8594f`, 2024-09-12 12:00, wind from **356°** → toward
  **176° (S)**; `head_fire_compass="S"`, head 174.9°; all isochrone heads
  (3/6/12/24 h) are **S**. The farthest single cell is SSE (162.8°), 1.2 km
  from the robust head — a good illustration of why the leading-edge circular
  mean is used.
* Same wind at the burned top-risk cell: from **2°** → toward **182° (S)**;
  footprint creeps S/SSW/SW; leading edge **SSW 200.7°**; start-hour head is
  due S and the first hop is SSW (201.5°, 6.87 h) followed by SE (142.7°,
  7.76 h) and W (264°, 10.85 h) — the residual creep is only weakly
  directional.
* South wind (direction reversal): `86a8594f`, **2024-08-12 12:00**, wind from
  **165°** at 3.94 m/s (toward **345° / NNW**), RH 19 %; footprint heads
  **N 358.4°** (all isochrones N), 15.34 km, 315 cells. This confirms the
  from→toward conversion is not accidentally inverted.
* Wet season: `86a8594f`, **2024-12-15 12:00**, RH 76 %, 8.3 mm rain on the day,
  139.4 mm in the prior 30 days, 0 dry-spell days, 0.91 m/s wind → moisture
  damping leaves only the ignition cell (1 cell, 0.76 km², 0 km) in 24 h.

### 6.3 Edge of AOI

| Extreme parent | Mesh cells | Excluded outside AOI | Excluded beyond radius | Status | Head |
|---|---|---|---|---|---|
| north `86a85baf` (top risk, burned) | 1307 | 1464 | 206 | spread_limited_recently_burned | SSW |
| south `86a85c397` | 1328 | 1464 | 185 | spread | ENE |
| west `86a85d377` | 1337 | 1464 | 176 | spread | ESE |
| east `86a85e257` | 1313 | 1464 | 200 | spread | SSW |

Disk k=31 gives 2,977 candidate cells; the three counts always sum to 2,977.
For the north-edge target, an independent recomputation of the mesh size
(res-8 cells inside 25 km whose res-6 parent is in the AOI grid) matches 1307
exactly. Cells outside the AOI parent grid are not simulated; a fire heading
out of the AOI is therefore truncated (recorded in caveats).

Radius scaling (interior cell): 5 km → 105 cells; 10 km → 417; 15 km → 928;
20 km → 1,659; 25 km → 2,576; measured max centroid distance is within 0.01 km
of the requested radius. `include_unreached=False` returns only reached cells
(headline: 151 cells, 100 KB JSON vs 1.39 MB default); `include_rings=False`
removes rings (79 KB). These options keep a future smaller payload possible if
needed.

### 6.4 Performance and JSON size

Measured in a fresh process (`python` on this machine):

| Measurement | Value |
|---|---|
| `warm_up()` (parent static + 2024 context + weather store) | **0.7–1.8 s** cold (1.06 s via demo backend; 1.16 s fresh script; 0.77 s in the example run with warm OS cache); ~0 s once loaded |
| First `simulate_spread` call on a new cell (includes mesh build) | **~100–170 ms** (headline 135 ms; fresh benchmark cell 172 ms; demo-backend unburned 228 ms including wrapper) |
| Repeated call on the same cell (mesh + weather cached) | **~44–65 ms** (median 43.7 ms over 3 repeats; 22–87 ms observed) |
| 6 different cells concurrently (6 threads) | **~200–225 ms** total, identical to sequential results |
| JSON size, 24 h, all mesh cells + rings + 25-h timeline | **0.7–1.4 MB** (headline 1.39 MB; 2,576 cells) |
| JSON size, reached only + rings | 100 KB (headline) |
| JSON size, reached only, no rings | 79 KB |
| Header/weather timeline overhead | ~15 KB |

Runtimes vary run to run; treat the numbers above as indicative on this
machine, not a rigorous benchmark. `warm_up()` should be called once at server
start; after that, clicks are ~40–170 ms. The mesh cache holds up to 12 recent
`(r8, radius)` meshes; parent and cell-geometry caches are global. Cache growth
is bounded.

### 6.5 Time-dependent vs start-hour-held ablation

| Cell (2024-09-12 12:00, 24 h) | time-dependent (default) | start-hour hold (`time_dependent=False`) |
|---|---|---|
| `86a8594f` unburned | 151 cells, 115.1 km², 9.21 km, head S | 426 cells, 324.6 km², 18.49 km, head S |
| `86a85baf` burned edge | 10 cells, 7.67 km², 1.93 km, head SSW | 15 cells, 11.51 km², 2.89 km, head S |
| `86a85b547` infra unburned | 489 cells, 377.5 km², 22.35 km, head SSW | 817 cells, 630.7 km², 24.90 km, head S |
| `86a85bbaff` near water | 75 cells, 57.4 km², 6.61 km, head E | 118 cells, 90.4 km², 11.79 km, head ESE |

The time-dependent run is much smaller for a noon start because the 24 h
window includes the night (weaker wind, higher RH) and the wind veers S→SW→SE.
This is the intended physical behaviour; the static mode exists only as an
ablation / sanity check.

### 6.6 Determinism, threading and strict JSON

* Two identical calls produce byte-identical JSON (`sort_keys=True`); JSON
  passes `allow_nan=False` (no `NaN`/`Infinity`).
* 6 concurrent calls (different cells) are identical to the sequential results;
  `warm_up()` is idempotent.
* Burn mask: for every reached cell `burned_recent` equals
  `feature_store.fh_cell_fire_30d > 0` at the date; no hard-masked cell is ever
  reached; `burned_parents_in_mesh` matches the feature-store rule; 82 burned
  parents on 2024-09-12; target cell context `fh_cell_fire_30d=24`,
  `fh_days_since_fire=2`.
* AOI/grid: every mesh cell's parent is in the 1,273-parent grid; ignition
  cells are first in `cells`; rings match `h3.cell_to_boundary`; parent links
  match `h3.cell_to_parent`; isochrone membership (`arrival_h <= t`) exactly
  matches `n_cells` and `front` membership exactly matches `(t−1, t]`;
  `head_fire.path` is a contiguous neighbour chain with nondecreasing arrival.
* Hourly weather table: 81 points × 8,784 hours, no gaps/repaired values;
  target snapshot values match the raw payload; nearest grid point and compass
  labels verified; missing-value repair tested synthetically.

## 7. Interpretation: spread trend/direction and the burned-cell rule

**Direction.** The start-hour wind-toward direction (Open-Meteo `from` + 180°)
sets the initial head; the solver projects each directed edge bearing onto
that wind-toward vector (`D_ij`) and onto upslope (`S_ij`, from parent aspect/
slope). At the top-risk cell the wind is from N → head S; at `86a8594f` the
robust head is S (174.9°) and all 3/6/12/24 h isochrone heads are S. On
2024-08-12 the wind is from S → head N. Later wind shifts change the net 24 h
head (SSW/SW for most noon-start 24 h runs, E when a water body blocks the
southward path), which is visible in the per-isochrone heads and the 25 h
`weather_timeline` (e.g. wind from N at noon → from NE in the evening → from
NW in the early morning).

**Trend (1/3/6/12/24 h).** For the headline unburned cell, the isochrones give
1/7/18/58/151 cells, 0.76/5.34/13.72/44.22/115.10 km² and 0.00/1.85/2.89/5.78/
9.21 km at 1/3/6/12/24 h, with `front` lists for the last-hour fireline
(0/4/3/4/18 cells) and confidence labels (moderate/low/very_low/speculative).
A demo time slider can colour cells by `arrival_h` and reveal
`arrival_h <= t`; the JSON also gives per-isochrone area/distance/head and
front cells directly. 1–6 h is the most defensible range; 12 h is low
confidence and 24 h speculative.

**Burned-cell rule.** The 30-day parent mask is evaluated at the selected date
(strictly prior, target day excluded). Igniting inside it is allowed but
flagged (`spread_limited_recently_burned`, `ignition_burned=true`, low-fuel
ROS ×0.12); the fire creeps through residual fuel and the burn scar acts as a
strong fuel break (e.g. 10 cells / 1.93 km at the top-risk burned cell vs
151 cells / 9.21 km at the nearby unburned high-risk cell). If a user ignites
on hard-masked water/built-up/low-fuel, the engine returns
`ignition_blocked_*` with a zero footprint instead of inventing spread.

## 8. Caveats and limitations

The 11 caveats are embedded in every response; summarized:

1. **Uncalibrated kinematic heuristic.** No fitting to observed fire perimeters
   or rates of spread; not for operational, safety or suppression decisions.
2. **Parent res-6 priors broadcast to res-8 (macro-roughness).** Fuel, terrain,
   road and built-up values come from the ~36 km² res-6 parent; sub-cell fuel
   breaks, streams, tracks and fine-scale terrain are unresolved. This surface
   is explicitly a **macro-roughness / kinematic heuristic**; **native res-8
   static sampling is future work**.
3. **Coarse, hindsight weather.** ERA5 reanalysis at the nearest 0.25° point
   (~27 km), evaluated at each hop's departure hour, held constant within the
   hour; archived 2024 conditions, not forecasts. Daily rain is the start-date
   total held constant; no hourly rain switch-on or fuel-moisture dynamics.
4. **Time-dependent Dijkstra is heuristic.** Earliest-arrival labels; FIFO is
   not guaranteed when hourly ROS changes; waiting/smouldering is not modelled.
5. **Horizon confidence.** 1–6 h most defensible; 12 h low; 24 h speculative;
   spread heading out of the AOI is truncated; AOI border gaps raise errors.
6. **Conservative parent-level burn mask.** Any prior 30-day detection marks the
   whole parent as low-fuel; the mask is not a burn-scar perimeter; burned area
   is not subtracted from the footprint; re-ignition is flagged and creeps at
   residual fuel.
7. **No spotting/firebrands, plume/vortex dynamics, crown-fire transition,
   diurnal fuel curing, suppression, firefighting, or fuel-moisture dynamics.**
   Water/built-up/low-fuel hard masks use thresholds; only one AOI parent is
   water-dominant and none built-up-dominant, so built-up mostly acts through
   fuel weight + attenuation.
8. **Roads/built-up are associations, not causal firebreaks.** OSM is a
   coarse snapshot; road attenuation is mild (density ≥ 2 km/km² → ROS ×0.75).
9. **Footprint geometry.** Burned area = sum of res-8 cell areas (~0.76 km²),
   not a perimeter-accurate map; distances are from the requested point to cell
   centroids; mesh radius is from the ignition cell centroid.
10. **2024 only.** Hourly weather is available only for 2024; other dates raise
    `ValueError`. Runs extending past 2024-12-31 23:00 local clamp to the last
    cached hour (`summary.weather_hours_clamped`).
11. **Head metric.** Head bearing is a leading-edge circular mean; the single
    farthest cell's bearing is noisy on a hex lattice and reported separately.
    A veering 24 h wind can make the net head differ from the start-hour
    wind-toward; per-isochrone heads show the trend.

Additional notes: the spread model's fuel/road/built-up weights and moisture
constants are chosen for physical plausibility, not fitted; the 24 h footprint
size is sensitive to `ROS_REF`, the burned factor and the moisture terms. The
res-6 parent burn mask can mark a cell as burned when only part of the parent
burned; this is deliberately conservative for the demo and documented in the
UI. AOI border gaps (0.75 % of sampled bbox points map to a parent outside the
country-filtered grid) are not simulated; the engine returns a clear error.

## 9. Future work

* Native res-8 (or finer) static sampling for fuel, terrain, roads and
  water/built-up masks (replacing parent broadcast).
* Calibrate/validate ROS and direction against observed burned areas or
  perimeter/active-fire progression (e.g. multi-day AQUA_M-T detections,
  FIRMS/MODIS burned-area products); report error distributions.
* Time-expanded or label-correcting shortest paths for exact time-dependent
  arrival; optional waiting/smouldering; hourly rain switch-on; diurnal fuel
  curing / live fuel moisture.
* Elliptical/spotting modules, plume/terrain interaction, suppression and
  road-crossing logic; finer build-up masks from OSM buildings.
* Hourly weather for other years / forecast ensembles (the 2019–2024 raw cache
  already exists; only 2024 is flattened and used here); extend AOI coverage.
* Add per-isochrone GeoJSON/contours and a compact `cells` mode for larger
  meshes.

## 10. Handoff / integration

* API: `from h3wildfire.spread import simulate_spread, warm_up` (add `src/` to
  `sys.path`); weather table at `data/processed/weather_hourly_2024.parquet`.
* Demo panel: `demo/backends.py::SpreadBackend` was exercised against this
  module and normalised the unburned, burned-edge and water responses
  successfully (`engine="real"`). Suggested default: `86a8594f7ffffff`; burned
  warning demo: `86a85baf7ffffff`; water-blocked demo:
  `86a85bba7ffffff`; alternative unburned near-road cells: `86a85b547ffffff`
  (crop, 170 m to road, large 22 km footprint) or `86a85bbafffffff` (water
  diversion → head E). See §5.2.
* Scope respected: only `src/h3wildfire/hourly_weather.py`,
  `src/h3wildfire/spread.py`, `scripts/10_spread_demo.py`,
  `data/processed/weather_hourly_2024.parquet`, `artifacts/spread/` and
  `docs/spread_notes.md` were created/modified. `bridge.py`, `demo/`,
  `README.md`, `architecture.md`, `config`, `features.py`, `modeling.py` and
  other agents' files were not edited.
* `PHASE2_HANDOFF.md` was not present in the project root when this note was
  written; this document plus `artifacts/spread/manifest.json` and
  `artifacts/spread/self_test_report.json` are the handoff sources for the
  spread engine.
