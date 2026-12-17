# Independent review notes (multi-model)

The first architecture draft was reviewed by four external models through
OpenCode Go on 2026-12-17, in parallel with data engineering. The reviews were
used as critical input, not as instructions. Raw outputs are intermediate files
in the local workspace (`data/llm_reviews*`); this note records what changed.

| Model | Focus | Main critique | Action taken in the MVP |
|---|---|---|---|
| Gemini 4 Argon | Validation and label persistence | Single 2023 split reused for calibration and stacking; static-only specialists are constant per cell; active-fire persistence inflates metrics; seasonality inflates pooled metrics; spatial holdout leaks | Removed per-model calibration; meta weights fit once on 2023, 2024 locked; static specialists get shared weather context; added persistence/climatology baselines, new/unburned vs continuation splits, fire-season metrics and per-day precision@K; a contiguous spatial block holdout was added after the main run (full spatial CV still deferred) |
| GLM-5.4 | Model architecture and calibration | Static models degenerate; feature overlap; calibration/meta double-dipping; sensor drift; target-day ERA5 is an oracle; 2020 dominates | AQUA_M-T reference-like labels; no per-model calibrators; meta on raw logits; overlap documented; perfect-weather and regime-shift caveats made explicit |
| Qwen4 Max | Brazilian data and geospatial validity | All-satellite labels mix sensors; reference-satellite-only primary label; INPE derived fields are leakage; point-in-time contract; effective sample size; OSM/WorldCover feasibility | Primary labels restricted to AQUA_M-T and checked against `Brasil_sat_ref`; INPE `risco_fogo`/dry-days/precipitation excluded; 81-point weather and static-product caveats documented; static data delivered with WorldCover/DEM/OSM |
| Kimi K3.1 Pro | Label and validation design | Separate persistence vs new-episode tasks; point-in-time forecast issue cutoff; merge static experts; require specialists to beat persistence and all-feature baselines; narrow MVP | Target labelled as detected active-fire occurrence; explicit persistence baselines and continuation/new-unburned subsets; forecast issue-time work deferred and stated; all-feature and persistence comparisons required in results; static experts retained with weather context to satisfy the project brief |

## Changes that are visible in the code

- `configs/pantanal_res6.yaml`: primary table `fire_cell_day_ref.parquet`
  (AQUA_M-T), reference satellite documented; secondary all-satellite table
  retained; 1-day/3-day windows and episode gap added.
- `src/h3wildfire/fire_reference.py` and `scripts/01b...`: reference-like label
  derivation and validation against `Brasil_sat_ref`.
- `src/h3wildfire/features.py`: strictly pre-target history, 1/3/7/30/365-day
  cell and neighbour counts, episode-start proxies, distance to nearest
  fire/episode-start cell, feature-store assembly, no INPE derived fields.
- `src/h3wildfire/modeling.py`: fixed shallow LightGBM specialists, shared
  dynamic context for static domains, non-negative meta on raw logits fit on
  2023 only, persistence/climatology/weather+wind/all-feature baselines,
  new/unburned vs continuation metrics, fire-season metrics, per-day
  precision@K.
- `docs/architecture.md`: updated to match; spatial CV, archived forecast issue
  times, cloud covariates and per-group logistic models are explicitly listed
  as deferred.

## Post-review outcome (final 2024 test run)

The reviewers' caution about stacking and static experts was borne out in the
final run:

- The seven-specialist meta combiner reached **PR-AUC 0.2218 / ROC-AUC 0.9649 /
  top-10% recall 0.927**; the single all-feature LightGBM reached **0.2265 /
  0.9666 / 0.927** and had better Brier/log loss. The existing meta weights were
  learned on 2023 raw logits; no per-model calibration was applied.
- Road and settlement specialists received **zero** meta weight; wind and fuel
  received small weights. Their SHAP top features are mostly shared weather
  context, not their domain features. A robust positive/negative road effect
  cannot be claimed from this pilot.
- New/unburned rows have PR-AUC **0.0114** versus **0.2752** for continuation
  rows; skill is concentrated in monitoring continuing active fire. A naive
  1d/3d persistence logistic reaches PR-AUC 0.1562.
- These findings are reported in `README.md` and `artifacts/results_tables.md`;
  the single all-feature model is the honest default if raw probability quality
  is the only criterion, while the specialist stack remains useful as a
  diagnostic decomposition.

## Remaining disagreements / open items

- The reviewers preferred merging road/terrain/settlement/fuel into one
  static-context model and dropping oxygen. The project brief asks for separate
  domain models and altitude/oxygen variables, so the MVP keeps seven domains
  with shared weather context and reports the oxygen feature's weakness. The
  all-feature single model is the comparator that tests whether this complexity
  is justified.
- The reviewers asked for a true new-episode target and a spatial holdout.
  The new-episode target remains deferred (the primary label is active-fire
  detection). A single contiguous eastern-strip block holdout was added after
  the main run (`scripts/08_spatial_check.py`, `artifacts/spatial_validation.json`)
  and shows a clear spatial gap: 2024 holdout meta PR-AUC 0.108 vs 0.228 on
  seen cells, with the single all-feature model at 0.156 on holdout and 0.243 on
  seen cells. This is one coarse blocked-label holdout (weather only partially
  held out; prior fire history not masked); full blocked spatial CV remains
  future work.
- Forecast issue times are not available in the chosen historical source; the
  MVP is framed as retrospective/nowcast detection risk with reanalysis weather.

## Phase-2 design review (dynamic BridgeNet, cross-domain bridge, spread, demo)

Kimi K3.1 Pro, GLM-5.4 and Gemini 4 Argon reviewed the Phase-2 proposal and the
simplified implementation plan (raw outputs under `data/llm_reviews_bridge/` in
the working environment; not committed). Main guidance and how it was handled:

- **Too few positives for a large bridge.** 730 calibration positives cannot
  support a full 7×7 per-expert interaction matrix or a high-capacity gate. Kept
  only five pre-specified gate drivers and four pooled cross-domain terms, strong
  L2/prior anchoring, 2023-only fitting, day-blocked CV, and a full ablation
  table including fixed meta and a pooled logistic comparator.
- **Dynamic gating may not improve accuracy.** After the initial gate collapsed,
  an expressive preset (`lambda_gate=1e-4`) was selected to make context shifts
  visible; the honest result is that it remains essentially flat on temporal
  PR-AUC and costs some rank quality. The pooled logistic (0.2328) is the best
  ranker and is reported as such; the dynamic gate is a feasibility/interpretability
  layer, not an accuracy claim.
- **Identifiability and causality.** The gate/cross coefficients are associations
  and coupled scenario levers, not causal mechanisms (for example road → wind).
  What-if presets are four curated coupled presets with frozen expert logits; no
  arbitrary independent sliders.
- **Burned cells and persistence.** Active-fire detection labels include
  continuation; burned cells can legitimately stay high-risk. Burn scar is
  retained in the gate/cross terms, and a separate clearly-labelled
  `p_new_ignition_heur` toggle was added rather than forcing burned cells low.
  The heuristic is not a validated new-fire model.
- **Spread is a separate, unvalidated heuristic.** The spread engine uses local
  H3 res-8 cells, hourly archived 2024 weather, parent-res-6 priors broadcast to
  res 8 and a 30-day burn mask; it is not parameterized by the daily ML risk and
  is not a forecast. 1–6 h horizons are the most defensible.
- **Spatial holdout honesty.** External and internal checks caught that a
  BridgeNet holdout score computed from `bridge_predictions` would be invalid
  because the frozen base experts saw the Phase-1 eastern block. That score is
  not reported; only the valid Phase-1 block reference (fixed 0.1079 / single
  0.1561) is shown in the demo HUD and docs. A true blocked BridgeNet evaluation
  is future work.
- **Demo guardrails.** The HUD states "MODEL SCORE, NOT A FORECAST", persistence
  included, not new-ignition probability; shows temporal and Phase-1 spatial
  numbers, the 0.194% base rate, the new-ignition heuristic caveat, a persistent
  unvalidated-spread watermark, and failure cases (2024-09-13 false-alarm peak;
  demo-day misses). Playwright verifies the 62 core checks (plus an optional
  informational OSM tile row) with no console/page errors.
