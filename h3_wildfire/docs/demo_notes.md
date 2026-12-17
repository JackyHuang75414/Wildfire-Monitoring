# FireBridge interactive demo — notes and verification

The Phase-2 demo is a local, zero-build Leaflet dashboard that joins the
BridgeNet 2024 detection-likelihood layer, the seven frozen specialist weights,
curated what-if presets, and the res-8 local spread heuristic. It is a
**feasibility prototype**, not an operational alert or forecast system.

## 1. Run it

```bash
# from the project root (the folder containing demo/, src/, artifacts/)
python demo/server.py --port 8765 --strict
# open http://127.0.0.1:8765/

# in another terminal, run the headless browser verification
python demo/verify_demo.py --base-url http://127.0.0.1:8765/
```

- `--strict` refuses to start unless the real bridge artifacts and the real
  spread engine are available. Without it, the server falls back to clearly
  labelled mock data and exposes that state in `/api/health` and the UI banner.
- The server is **stdlib HTTP** (no FastAPI/Flask), plus numpy/pandas/h3. It
  serves `demo/static/` and the JSON API below.
- Startup loads the 366 × 1,273 risk frame, bridge context, specialist
  probabilities, and warms the spread engine (~4–7 s in this environment).
- The demo requires `artifacts/bridge_predictions.parquet`,
  `artifacts/bridge/bridge_model.json`, `artifacts/bridge/context_2024.parquet`,
  and `data/processed/weather_hourly_2024.parquet`. The last file is under
  `data/` (git-ignored) and can be rebuilt from the raw hourly cache with
  `python scripts/10_spread_demo.py --rebuild-weather` (or via
  `python -m h3wildfire.hourly_weather` from `src/`).
- OSM basemap tiles are optional; if the network is unavailable, the overlay
  still works and a small note appears.

## 2. Files

| Path | Purpose |
|---|---|
| `demo/server.py` | Stdlib HTTP server, `DemoStore`, API and static file serving |
| `demo/backends.py` | `BridgeBackend` / `SpreadBackend` adapters and curated what-if labels |
| `demo/static/index.html` | App shell |
| `demo/static/app.js` | Map, risk modes, weights, what-if, spread playback, disclosures |
| `demo/static/style.css` | Visual system and responsive layout |
| `demo/static/vendor/leaflet/` | Vendored Leaflet 1.9.4 (no CDN required) |
| `demo/static/assets/logo.png` | User-supplied circular Pantanal emblem (tuiuiú, fire, bridge, wetland); 512 px PNG, `border-radius: 50%`, 40 px header + favicon |
| `demo/static/assets/topbar_pantanal.jpg` | Stitched 4080×254 Pantanal wildlife strip; tiled `#topbar` background at 50% transparency |
| `demo/verify_demo.py` | Headless Chromium verification (62 core checks + optional informational OSM tile row) |
| `demo/verification_report.json` | Latest report: 62/62 passed (63/63 when the optional OSM info row is present), 0 console/page errors |
| `demo/screenshots/` | 10 desktop/mobile screenshots from the latest run |

## 3. API

| Endpoint | Method | Parameters | Returns |
|---|---|---|---|
| `/api/health` | GET | — | Backend modes, date range, column availability, warnings |
| `/api/meta` | GET | — | Risk modes, bins, gate metadata, ablations, disclosure numbers, examples |
| `/api/dates` | GET | — | 366 dates, suggested demo/peak days, per-date summary |
| `/api/risk` | GET | `date=YYYY-MM-DD` | 1,273 cells with `p_fixed`, `p_gate`, `p_bridge`, `p_new`, observed/burn flags; top lists |
| `/api/cell` | GET | `date`, `h3` | Scores, weights, expert probabilities, cross terms, burn/context cards, what-if availability |
| `/api/spread` | GET | `lat`, `lon`, `date`, `hour`, `horizon` | Real res-8 mesh cells, isochrones, head/wind, burn mask, caveats |
| `/api/whatif` | POST | JSON `{date, h3, preset}` | Base/scenario gate weights and bridge probabilities; frozen expert logits |

Measured on the final artifacts (this environment): `/api/risk` ~0.02 s and
~0.39 MB, `/api/spread` ~0.2 s and ~1.38 MB uncompressed (gzip is used by the
server when the client accepts it), `/api/whatif` ~0.07 s. Spread results are
cached per (rounded lat/lon, date, hour, horizon).

## 4. What the UI shows

- **Brand and visual system:** the interface uses a "Field Observatory" shell
  (deep Pantanal green, river blue, golden highlights, cream paper cards) and
  the user-supplied circular emblem — a tuiuiú and fire above a bridge over
  teal Pantanal water. The 512 px PNG is cropped to the badge bounds and shown
  with `border-radius: 50%`; it appears at 40 px in the header and is the
  favicon (`assets/logo.png`). The earlier generated concept marks were removed.
  Brand-mark notes are in [`logo_notes.md`](logo_notes.md). The **topbar is
  compact** (54 px desktop / 86 px mobile; 40 px/34 px logo) after removing the
  separate kicker line and inlining the date/hour labels; the map gets the
  reclaimed height. Its background is the tiled Pantanal wildlife strip
  (`assets/topbar_pantanal.jpg`, stitched from three illustration strips):
  `background-size: auto 100%` fills by height, `background-repeat: repeat`
  tiles it, and a 50% deep-green veil makes it 50% transparent. Model logic,
  API routes, defaults and disclosure wording/numbers were not changed.
- **Likelihood layer opacity (important):** the H3 "Detection likelihood"
  overlay is drawn at **40% fill opacity** in the normal view, so the OSM
  basemap remains visible beneath the cells; it is dimmed to ~13% while the
  spread overlay is active. The layer panel and risk legend both label the 40%
  fill. The score bins, strokes and observed/burn markers remain readable.
- **Risk map (2024):** H3 res-6 cells coloured by the selected score view;
  observed AQUA_M-T detections, recent burn (30 d), and optional spatial-holdout
  overlay. Date picker/prev/next for all 366 test dates. The default is
  **2024-09-12**; the peak top-10 day is also offered.
- **Score views:** `BridgeNet` (`p_bridge_full`), `Fixed meta` (`p_fixed`), and
  `New-ignition heuristic` (`p_new_ignition`, burn-scar suppressed). The
  selected cell card and the map banner both change wording with the view.
- **Selected cell:** H3 id, coordinates, observed/burn badges, score, comparison
  with fixed/gate/full/new-ignition, burn warning, top-cells list, and five
  curated demo cells (clean unburned, burn scar/top, near city, near city +
  burn, clean near road). The default ignition is the clean unburned cell
  `86a8594f7ffffff`; the burned top cell `86a85baf7ffffff` is deliberately a
  separate warning example.
- **Expert gate weights:** seven bars from `g_*`, with a "dynamic gate" tag.
  The method card explains the 2024 variation and the fixed prior; the
  what-if card shows baseline (ghost) vs scenario bars and percentage-point
  deltas.
- **Context cards:** built-up/road/rain/wind/burn/fuel/terrain values for the
  selected cell-day, from the bridge context table.
- **What-if presets:** Dry & windy, Post-rain, Near city, Recently burned. They
  move coupled context drivers together; expert logits are frozen, `p_fixed` is
  unchanged, and the UI labels the result as a bridge-only sensitivity
  scenario, not a forecast.
- **Local spread:** click the map or enter lat/lon; choose horizon (1/3/6/12/24
  h) and ignition hour; press **Ignite & simulate**. The UI animates the
  arrival-time layer, shows isochrone bands, wind/head arrows, burn-mask notes,
  head-fire bearing (leading-edge mean), farthest-cell bearing (noisy), max
  distance, area, and the spread caveats. Water/built-up/low-fuel parents block
  ignition; recently burned parents spread at low residual fuel.
- **Evidence & failure modes:** temporal vs spatial-holdout PR-AUC, the
  persistence confound, the peak-day false-alarm example, the demo-day misses,
  and the spatial-holdout gap.
- **Method card:** equations, gate/cross definitions, ablations (including the
  pooled logistic comparator), what-if and spread limitations, data sources.
- **Diagrams:** how the seven small models connect and how data flows is in
  [`model_dataflow.md`](model_dataflow.md) (model-connection and end-to-end
  data-flow diagrams, with Mermaid sources under
  [`diagrams/`](diagrams/)).

## 5. Semantics that must stay visible

- The primary target is **AQUA_M-T active-fire detection likelihood**; it is
  **not** a new-ignition probability. 601 of 903 2024 positives (66.6%) are on
  cells with prior-30-day fire; high scores on burned cells usually mean
  persistence/continuation.
- The **new-ignition view** is
  `p_new_ignition = p_bridge_full * (1 - 0.9 * burn_scar_30d)`. It is a
  clearly-labelled heuristic, not a trained or validated new-ignition model.
  Its PR-AUC against detection labels (0.078) is a target-mismatch diagnostic.
- The **spread engine** is an uncalibrated kinematic/macro-roughness heuristic
  with archived hindsight weather, parent-res-6 priors broadcast to res 8, a
  conservative 30-day parent burn mask, and no spotting/suppression. 1–6 h
  horizons are the most defensible; 12 h is low confidence and 24 h speculative.
- **Spatial generalisation gap:** 2024 temporal PR-AUC is fixed 0.222 /
  BridgeNet 0.223 / single 0.227. The valid phase-1 spatial-block holdout
  (models retrained without the block) is fixed 0.108 / single 0.156; BridgeNet
  holdout is **not evaluated** under that protocol because its frozen base
  experts saw the holdout cells. The pooled logistic comparator reaches 0.233
  temporal. The map is a retrospective detection-risk proxy, not an operational
  alert.
- **No target-day forecast:** target-day ERA5 is reanalysis (oracle); the demo
  is not a day-ahead forecast.

## 6. Verification

`demo/verify_demo.py` runs headless Chromium against a running server and
writes `demo/verification_report.json` plus screenshots. The latest run:

- **62/62 checks passed** (63/63 when the optional informational OSM
  tile-failure row is added), 0 console errors, 0 uncaught page errors, 0 failed
  application requests (OSM tiles excluded).
- Covers: real bridge/spread modes; HUD disclosures; score-view switches;
  persistence/burn warnings; default clean ignition; top-cell ordering; weight
  rows and context cards; all four what-if presets (score changes, `p_fixed`
  unchanged, gate weights move, reset); new-ignition view and caveat; clean,
  burned-edge and water-blocked spread cases; playback slider; isochrones;
  head/wind arrows; layer toggles; date switch to the peak day; API shapes and
  latency; mobile no-overflow check; no console/page errors.
- Screenshots (1600×1000 desktop, 390×844 mobile):
  `01_risk_overview_2024-09-12.png`, `02_persistence_burn_warning.png`,
  `03_whatif_near_city.png`, `04_new_ignition_heuristic.png`,
  `05_spread_clean_unburned_t8.png`, `06_spread_summary_and_legend.png`,
  `07_burned_ignition_limited.png`, `08_water_ignition_blocked.png`,
  `09_evidence_and_peak_day.png`, `10_mobile.png`.
- The verification script asserts behaviour and wording; numeric values are
  read from the running API and are not re-derived. Re-run it after changing
  artifacts, and expect the numbers to move if the bridge/spread models change.

## 7. Known limitations / future work

- The demo is a local research prototype; no authentication, no persistence, no
  multi-user state, no production hardening.
- OSM tiles require network access; the overlay and all data remain local.
- The spread engine is 2024-only (hourly weather table) and AOI-only; it returns
  clear `ValueError` messages for unsupported dates/points.
- The dynamic gate is modest: fire history remains the argmax expert in ~99.9%
  of rows, road/settlement weights stay near zero, and the pooled logistic
  comparator is the best risk ranker. The demo shows this honestly rather than
  overselling the gate.
- The burn mask is parent-res-6 and conservative; the spread footprint is not a
  perimeter, and burned area is not subtracted.
- Native res-8 static features, calibrated spread, forecast weather, and full
  blocked spatial CV remain future work.
