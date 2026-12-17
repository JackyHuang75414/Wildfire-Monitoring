# H3 risk map and time-slider notes (MVP visualization)

Status: **smoke (2022) and final (2024) runs complete.** The script was run on
`artifacts_smoke/test_predictions.parquet` and, once final predictions became
available, on `artifacts/test_predictions.parquet`; final outputs are in
`artifacts/map/` (see [Final run (2024)](#final-run-2024) below). An earlier revision
of this note said final predictions were not ready; that statement is **superseded**.

## What this produces

A compact MVP visual for the daily H3 detection-risk predictions. No 3D, no external
basemap/tiles, no dashboard server; the interactive page is a single HTML file that
loads only Leaflet 1.9.4 from a CDN.

- **Static PNG** for a selected / highest-risk date: H3 polygons colored by `p_final`,
  observed AQUA_M-T positive cells outlined in dashed black with black centroid
  markers, a fixed-bin colorbar, map axes (no basemap) and a top-10 cells table.
- **Interactive Leaflet HTML**: date slider with prev/next/Play, H3 cell colors by
  `p_final`, observed-fire overlay (outline + markers, toggleable), fixed legend,
  running date/observed summary, top-cells panel, click-to-focus popup, and a
  "Highest-risk day" jump button. All dates are embedded, so every day is available
  without an API.
- **`map_manifest.json`**: selected date, metrics, top cells, observed cells, color
  bins, input/output paths, counts and file sizes (machine-readable for the report).

Smoke outputs (all under `artifacts_smoke/map/`):

| File | Size | Notes |
|---|---|---|
| `risk_map_2022-10-05.png` | 832,239 bytes (~0.83 MB) | 2280 x 1470 px, 150 dpi |
| `risk_map_time_slider.html` | 1,580,012 bytes (~1.58 MB) | 365 dates x 1,273 cells, 464,645 probabilities |
| `map_manifest.json` | 9,090 bytes | selection + counts + file metadata |

Final outputs (all under `artifacts/map/`, 2024 test predictions, produced by the lead
with this script; details in [Final run (2024)](#final-run-2024)):

| File | Size | Notes |
|---|---|---|
| `risk_map_2024-09-12.png` | 853,681 bytes (~0.85 MB) | `--date 2024-09-12`; 28 observed positives; 7 of top 10 observed |
| `risk_map_2024-09-13.png` | 829,204 bytes (~0.83 MB) | default highest-risk date; 0 observed positives |
| `risk_map_time_slider.html` | 1,701,545 bytes (~1.70 MB) | 366 dates x 1,273 cells, 465,918 probabilities; initial day 2024-09-12 |
| `map_manifest.json` | 12,052 bytes | describes the last run (2024-09-12); the 2024-09-13 manifest was overwritten |

Code: `src/h3wildfire/mapping.py` (reusable helpers) and
`scripts/06_predict_and_map.py` (CLI). Run time on the smoke data: ~10-14 s
(cold first run ~14 s; warm ~10 s).

## Smoke run details

- Inputs: `data/grid/Pantanal_E_res6_cells.parquet` (1,273 H3 res-6 cells) and
  `artifacts_smoke/test_predictions.parquet` (464,645 rows = 365 dates
  2022-01-01..2022-12-31 x 1,273 cells; 119 observed AQUA_M-T positive cell-days in
  86 cells, on 59 dates).
- Selected date: **2022-10-05**, chosen by default as the date with the highest
  *top-10 mean `p_final`* (0.1279) across the 365 dates. Same-day summary:
  `p_sum` = 1.711, `p_max` = 0.229, 2 observed positives.
  Top 3 cells: `86a8598b7ffffff` = 0.229, `86a859997ffffff` = 0.226,
  `86a85999fffffff` = 0.219 (observed, rank 3). The second observed cell
  (`86a85c797ffffff`, p = 8.7e-5) is outlined on the map but is outside the top 10.
- `label` semantics: `label == 1` means at least one AQUA_M-T active-fire detection in
  the cell on that local day. For the smoke run the label cells match
  `data/processed/fire_cell_day_ref.parquet` exactly (119 cell-days on 86 cells), so
  the overlay is "observed AQUA_M-T positive", not the all-satellite table.
  `label == 0` means no reference detection, which is not proof of no fire.
- The PNG and HTML use the **same fixed probability bins** (below), so colors are
  comparable across dates and between the two outputs; there is no per-day
  normalization. A cell-day without a prediction would be gray.

### Probability bins and encoding

Global thresholds (fixed across dates): `1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 5e-3, 2e-2`.
Labels/colors: `< 1e-4`, `1e-4 - 2e-4`, `2e-4 - 3e-4`, `3e-4 - 5e-4`,
`5e-4 - 1e-3`, `1e-3 - 5e-3`, `5e-3 - 2e-2`, `>= 2e-2`; 8-step YlOrRd-style palette
plus gray for no prediction. Bins are `[lower, upper)`; the last bin is unbounded
above. Observed overlay: black dashed cell outline + black dot with white halo.

For the HTML, `p_final` is embedded per cell-day as an integer scaled by 100,000
(5-decimal precision; `p_final * 1e5`, `-1` for missing), coordinates are rounded to
5 decimals (~1 m) and cell rings are stored as `[lat, lon]`. The page embeds
`365 x 1,273 = 464,645` probabilities plus 1,273 compact H3 rings; the payload is
~1.5 MB of the 1.58 MB file. The PNG and manifest keep full precision. The HTML
header shows the date range and source; the sidebar contains the legend, top cells
and the detection-risk-proxy note. Leaflet is loaded from
`https://unpkg.com/leaflet@1.9.4/dist/` (CSS + JS); there is no other network use
and no tile server. If the CDN cannot be reached, a fallback card tells the user to
open the PNG or use a local Leaflet copy.

## Run commands

Run from the repo root (`h3_wildfire/`) or anywhere; relative paths resolve against
the project root. Smoke run (explicit):

```bash
cd h3_wildfire
python -m pip install -r requirements.txt
python scripts/06_predict_and_map.py \
  --predictions artifacts_smoke/test_predictions.parquet \
  --out-dir artifacts_smoke/map
```

Default command: uses `artifacts/test_predictions.parquet` when it exists (writes
`artifacts/map/`); if that file is missing, it falls back to
`artifacts_smoke/test_predictions.parquet` and writes `artifacts_smoke/map/` with a
warning. With final predictions now present, the bare default command runs on 2024:

```bash
python scripts/06_predict_and_map.py        # final 2024 -> artifacts/map/
```

Useful options:

```bash
--date 2022-11-08                 # map a specific date (PNG + initial HTML day)
--select-metric {top10_mean,p_sum,p_max}   # default highest-risk criterion (default top10_mean)
--top-k 10                        # rows in the top-cells table/panel (default 10)
--dpi 150                         # PNG resolution
--title "..."                     # override map title
--grid <path>                     # override grid parquet
```

`top10_mean` always uses the mean of the 10 highest `p_final` values for date
selection, independent of `--top-k`; ties go to the earliest date. `--date` overrides
selection and is reported in the manifest as user-specified. Invalid dates fail with
a clear error listing the available range.

Smoke alternatives were spot-checked in temporary out-dirs: `--date 2022-11-08`
(7 observed positives; 5-row table) and `--select-metric p_max` (selects 2022-08-25,
`p_max` = 0.430, 0 observed positives). Both produced the PNG/HTML/manifest set.

## Final run (2024)

Final predictions became available after the smoke MVP; the script was run on
`artifacts/test_predictions.parquet` with **no code changes**. Inputs: 465,918 rows =
366 dates (2024-01-01..2024-12-31) x 1,273 cells; 903 observed AQUA_M-T positive
cell-days in 287 cells on 100 dates (mean 2.47/day; max 64 on 2024-10-06);
`p_final` range 1.90e-5..0.9487 (smoke: 3.1e-5..0.4305). The fixed smoke bins were
kept for comparability; see limitation 3 about top-bin saturation.

Runs, in order (as run by the lead):

| Run | Selection | Date | top-10 mean | p_sum | p_max | Observed positives | Outputs |
|---|---|---|---|---|---|---|---|
| 1 | default (`top10_mean`) | **2024-09-13** | 0.8954 (reported 0.895) | 88.72 | 0.9487 | **0** | `risk_map_2024-09-13.png` (829,204 B, ~0.83 MB) |
| 2 | `--date 2024-09-12` | **2024-09-12** | 0.8639 (~0.864) | 76.03 | 0.9252 | **28** | `risk_map_2024-09-12.png` (853,681 B, ~0.85 MB); HTML 1,701,545 B (~1.70 MB); manifest 12,052 B |

Run 1 is the genuine top-10-mean maximum over 2024: a model hotspot day with **no
AQUA_M-T reference detections** on that date. That is a useful reminder that the
selection heuristic is not an evaluation metric (see limitation 5). Run 2 pins a
day with 28 observed positives: top 3 cells are `86a85baf7ffffff` = 0.9252
(observed), `86a8594c7ffffff` = 0.8900 (observed), `86a85bb2fffffff` = 0.8823 (not
observed); 7 of the top 10 cells were observed that day. The HTML's initial day is
2024-09-12 and embeds all 366 dates x 1,273 cells = 465,918 probabilities (quantized
to 1e-5) plus 903 observed cell-days; it loads only Leaflet 1.9.4 from unpkg and no
tiles. The PNG's subtitle/footer identify `artifacts/test_predictions.parquet`
(test-year predictions), and the top table highlights the 7 observed rows.

Note on the manifest: the second run overwrote `map_manifest.json`, so the manifest
currently describes the 2024-09-12 run (`user_specified=True`; selected 2024-09-12;
28 observed positives). The 2024-09-13 facts above come from the first run's output;
re-running the default command without `--date` reproduces them, and the
`risk_map_2024-09-13.png` file is still in `artifacts/map/` (limitation 8).

Commands for these runs:

```bash
cd h3_wildfire
# run 1: default -> selects the highest top-10-mean day (2024-09-13)
python scripts/06_predict_and_map.py
# run 2: pin the day with observed positives
python scripts/06_predict_and_map.py --date 2024-09-12
# explicit-path equivalent:
python scripts/06_predict_and_map.py \
  --predictions artifacts/test_predictions.parquet --out-dir artifacts/map --date 2024-09-12
```

## Verification performed

- Script compiled (`py_compile`) and ran repeatedly; PNG reviewed visually; HTML
  opened from a `file://` URI under a non-ASCII Windows path (`D:\软件工程\...`).
- Headless Chromium (Playwright) checks on the smoke HTML:
  - initial state: 365 days, 1,273 cells, initial day index 277 (`2022-10-05`),
    10 top rows, 8 legend bins, 2 observed positives, 1 canvas renderer;
  - slider to 2022-11-08: date/panel updated, 7 observed positives, 10 top rows;
  - top-row click and map cell click both opened a popup with the cell id, date,
    `p_final` and observed flag; "Highest-risk day" returned to 2022-10-05;
  - observed overlay toggle, prev/next and Play/Pause worked (Play advanced days,
    Pause stopped); no console errors, page errors or failed network requests;
  - blocking unpkg.com showed the offline fallback card and hid the map;
  - a 390 x 844 mobile viewport rendered map + sidebar + controls stacked
    (56vh map, sidebar below, controls at the bottom).
- Final run artifacts inspected read-only (no code change for the final run): the
  manifest (`generated_utc` 2026-12-17T11:09:49Z, runtime 9.29 s) records the
  `--date 2024-09-12` run: 366 dates x 1,273 cells, 465,918 rows, 903 observed
  cell-days in 287 cells on 100 dates, `p_final` 1.90e-5..0.9487. The final HTML
  payload round-trips to `artifacts/test_predictions.parquet` at 1e-5 (max scaled
  difference 0) and matches all 903 observed cell-days; its only external URLs are
  the unpkg Leaflet CSS/JS. A read-only headless load of the final HTML showed initial
  day 2024-09-12 (index 255), 28 observed positives that day, 10 top rows, 7 observed
  rows in the top table, and no console/page errors. The 2024-09-12 PNG was reviewed
  visually: 28 observed outlines/markers and the 7 observed top cells are shown; the
  top color bin is saturated (limitation 3). Interaction tests (slider, popups,
  toggle, play, fallback, mobile) were run on the smoke HTML, which uses the same
  template and code.
- A rebuilt smoke run reproduces the PNG exactly (`sha256` prefix
  `93c30d7304c2e65b`); the HTML differs only in the embedded `generatedUtc`
  timestamp (current hash prefix `061853b99011ac5a`). Timestamps and runtime in the
  manifest vary. The manifest JSON parses and records the selected date, bins,
  top/observed cells, input counts and output sizes; the embedded payload
  round-trips to the parquet `p_final` values at the 1e-5 quantization (max scaled
  difference 0) and reproduces the 119 observed cell-days.

## Limitations and caveats

1. **Detection-risk proxy, not ignition or burned area.** `p_final` is the
   meta-combined probability that at least one AQUA_M-T active-fire detection occurs
   in the cell-day. It inherits the active-fire label's detection bias (satellite
   overpass, clouds, sensor changes). `label == 0` does not mean no fire.
2. **Retrospective, not a forecast UI.** The slider replays held-out test-period
   predictions (smoke: 2022; final: 2024). It is not an operational warning product
   and does not expose forecast issue times or 1 h/3 h/6 h bins.
3. **Smoke vs final probability scale / top-bin saturation.** The smoke run (2022)
   has 119 positives and very low probabilities (median ~2e-4, max 0.43), so the
   fixed bins were tuned for that rare-event range. The final 2024 run has 903
   positives and much higher probabilities (2024-09-12 daily mean 0.0597, max 0.925;
   overall max 0.949): most cells fall in the upper bins and all top cells
   (0.82–0.93) land in the open-ended darkest bin (`>= 2e-2`), so that bin saturates
   and cannot distinguish 0.03 from 0.95. The spatial pattern and observed overlay
   still read clearly, but a finer high-probability scale would need extra breaks
   (e.g. 0.1 / 0.25 / 0.5) in `COLOR_THRESHOLDS`; that is a visual choice, not a
   correctness issue, and no code change was made for the final run.
4. **No basemap.** There are no roads, rivers, state borders or place labels on the
   map; the PNG has lon/lat axes and the HTML has a scale bar + zoom, so geographic
   context is limited to cell positions. This keeps both artefacts self-contained
   and avoids tile-service dependencies. The interactive page needs internet access
   only for the Leaflet CDN; the PNG needs none.
5. **Selection is a display heuristic.** "Highest-risk day" maximizes top-10 mean
   `p_final` (or `p_sum`/`p_max` when requested). It is not a model-evaluation
   statistic and should not be read as a forecast skill claim. Smoke positives are
   very sparse (max 7/day); in 2024 observed positives per day range 0–64 (mean 2.47),
   and the default-selected 2024-09-13 had **0** observed positives while a pinned
   2024-09-12 had **28** — selection and observed outcome are different questions.
   See `artifacts_smoke/metrics.json` for the model evaluation.
6. **Observed overlay is sparse and reference-only.** Only AQUA_M-T positive
   cell-days are shown, not all satellites; a top-ranked cell can be unobserved and a
   low-ranked cell can be observed (e.g. the second observed cell on 2022-10-05 is
   rank 1,172 of 1,273 with p = 8.7e-5), which is expected at this base rate.
7. **Quantization for the browser.** HTML probabilities are rounded to 5 decimals
   and coordinates to 5 decimals; legend/top values in the HTML use the rounded
   values, while the PNG and manifest use full precision. This can change values at
   bin edges by <1e-5 and doesn't affect the visual message.
8. **One output per run.** Re-running overwrites `risk_map_time_slider.html`,
   `map_manifest.json` and the same-date PNG; PNGs for other dates in the same
   directory are left in place. There is no cache/versioning beyond the manifest's
   `generated_utc` and paths. In the final run this left `risk_map_2024-09-13.png`
   next to the 2024-09-12 PNG/HTML/manifest; the manifest describes only the last
   run (2024-09-12), and the HTML's initial day is 2024-09-12.
9. **No per-specialist breakdown, spatial-holdout overlay or uncertainty bands.** The
   map shows `p_final` only; individual `p_*` columns exist in the predictions parquet
   and could be added later. `is_spatial_holdout` is not visualized.
10. **Static features behind the model still carry their own limits** (OSM snapshot
    2026, WorldCover 2021, 30 m DSM, straight-line distances, etc. — see
    `docs/static_features_notes.md` and `docs/review_notes.md`). The map does not
    cure those data limitations.
11. **No 3D and no animation export.** The MVP is a 2D Leaflet map and a static PNG;
    the 3D scene and animated time heatmap are future work.
12. **Browser/runtime assumptions.** Modern Chromium/Firefox/Safari with canvas and
    ES2015+ (tested in headless Chromium); `file://` works with network access to
    unpkg. On a phone the layout stacks, but the page is designed for desktop review.

## Files touched

- `src/h3wildfire/mapping.py` — reusable load/validation, static PNG, HTML and
  manifest builders; visual constants live at the top of this file.
- `scripts/06_predict_and_map.py` — CLI with smoke fallback and project-root path
  resolution.
- `artifacts_smoke/map/` — smoke outputs listed above.
- `artifacts/map/` — final 2024 outputs listed above (produced with the same script).
- `docs/map_notes.md` — this note (updated after the final 2024 run; no code changed).

No config, feature/modeling code, README or architecture files were modified. The
only source changes in this task were `mapping.py` and `06_predict_and_map.py`; the
final run and this note update required no code changes.
