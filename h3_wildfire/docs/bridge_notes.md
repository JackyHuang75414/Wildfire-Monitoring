# BridgeNet — dynamic expert gate + pooled cross-domain bridge (Phase 2)

This note documents the Phase-2 bridge layer built on top of the seven frozen
Phase-1 specialists. It is a **feasibility / interpretability layer**, not a
claim of operational ignition prediction. The target remains the AQUA_M-T
active-fire **detection** label, which includes persistence on recently burned
cells.

## 1. Files and API

| Path | Purpose |
|---|---|
| `src/h3wildfire/bridge.py` | Gate/cross-domain inference, what-if presets, new-ignition heuristic |
| `scripts/09_train_bridge.py` | 2023 fit, 3-fold day-blocked CV, 2024 evaluation, artifact writing |
| `artifacts/bridge/bridge_model.json` | Fitted gate/cross parameters, priors, context/prediction column lists |
| `artifacts/bridge/bridge_metrics.json` | Ablations, CV grid, subgroups, gate slices, what-if effects, limitations |
| `artifacts/bridge/weight_slices.json` | Per-slice gate weights and diagnostics |
| `artifacts/bridge/context_2024.parquet` | 2024 gate/cross context used by the demo and inference |
| `artifacts/bridge/features_used.json` | Exact feature/column contract |
| `artifacts/bridge_predictions.parquet` | 465,918 × 56 2024 predictions (87 MB) |
| `artifacts/bridge/train_run.log` | Training log (git-ignored via `*.log`) |

Public inference helpers (import from `h3wildfire.bridge`):

- `load_bridge_model(path=None)` → parameters dict
- `compute_gate(context, model=None)` → per-row softmax weights `g_*`
- `predict_bridge(context, expert_probs, model=None)` → fixed/gate/full probabilities
- `predict_bridge_row(...)` → single-row convenience wrapper
- `predict_pooled_bridge(...)` → pooled logistic comparator (no gate)
- `predict_whatif(context, expert_probs, preset, model=None)` → base/scenario gate + probabilities
- `new_ignition_heuristic(p, burned_recent, suppression=0.9)`
- `list_whatif_presets()` → curated preset descriptions
- `raw_gate_drivers`, `raw_cross_components`, `raw_cross_interactions`, `compute_cross_terms`

`bridge_predictions.parquet` columns: `h3_cell`, `local_date`, `label`,
`is_spatial_holdout`, `p_fixed`, `p_bridge_gate`, `p_bridge_full`,
`p_pooled_bridge`, `p_new_ignition_heur`, `p_new_ignition` (alias),
`p_new_ignition_fixed_heur`, the seven `g_*` gate weights, `gate_entropy`,
the seven `p_*` expert probabilities, `cross_contrib` and the four `cross_*`
terms, plus context columns (city/road/rain/wind/burn/fuel/terrain).

## 2. Data, split and selection

- **Fit:** 2023 calibration, 464,645 rows / 730 positives.
- **Test:** 2024, 465,918 rows / 903 positives (base rate 0.194%).
- **Experts:** the seven Phase-1 specialist probabilities are frozen; the bridge
  only reweights them and adds a pooled cross-domain residual.
- **2024 is not used for fitting or selection.**
- **CV:** 3-fold day-blocked CV on 2023 (14-day contiguous blocks shuffled by
  block, seed 0); primary criterion OOF log loss, OOF PR-AUC reported.
- **Final selection:** gate-only/full use the expressive-gate preset
  `lambda = 1e-4` (chosen from 2023 fold evidence for visible context-dependent
  weights); cross-only `lambda = 0.01`; pooled logistic `C = 0.5`. The full
  OOF grid is in `bridge_metrics.json`.
- The 1e-2 gate collapses toward the fixed prior; 1e-3 is intermediate; 1e-4
  shows the largest learned context shifts at a PR-AUC cost. This is an
  explicit feasibility trade-off, not a 2024-tuned choice.

## 3. Model

For expert probabilities `p_k` (k = weather, wind, fire_history, road, terrain,
settlement, fuel):

```
L_k    = logit(clip(p_k, 1e-7, 1-1e-7))          # frozen expert logits
Z      = 5 standardized context drivers          # city, rain, road, wind, burn
g      = softmax(a + Z B^T)                      # per cell-day expert weights
p_gate = sigmoid(b_g + s_g * sum_k g_k L_k)      # gate-only ablation
p_full = sigmoid(b + s * sum_k g_k L_k + sum_j v_j I_j)
```

- **Gate drivers (5):** distance to built-up/city, 30-day rain (heavy rain),
  road density, wind speed, recent burn (`fh_days_since_fire <= 30`).
- **Cross-domain terms (4):** road density × wind, built-up × rain,
  slope × wind, burned × neighbour fire. The bridge uses **pooled**
  coefficients (`v_j`), not a per-expert interaction matrix, following the
  external design review (only 730 calibration positives).
- **Pooled logistic comparator:** 7 frozen logits + the same 4 interactions,
  standardized, no gate. It is the strongest risk-quality variant.
- **Regularization:** L2 on gate/cross parameters with reduced prior anchoring;
  fixed-meta prior from `artifacts/meta.json`. The prior gate is an ablation,
  not the only dynamic model.

## 4. Final 2024 results (untouched test year)

| Model | PR-AUC | ROC-AUC | Brier | Log loss | Top-10% recall | Top-10% lift | Δ PR-AUC vs fixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed meta (Phase 1) | 0.22177 | 0.96492 | 0.002153 | 0.009083 | 0.9269 | 9.269 | 0.00000 |
| Fixed meta + interactions | 0.22172 | 0.96492 | 0.002143 | 0.009057 | 0.9269 | 9.269 | -0.00006 |
| **Pooled logistic (best)** | **0.23277** | **0.96572** | **0.001924** | **0.008335** | **0.9291** | **9.291** | **+0.01100** |
| Bridge gate only | 0.21995 | 0.96482 | 0.002233 | 0.009298 | 0.9258 | 9.258 | -0.00182 |
| Bridge full (gate + cross) | 0.22313 | 0.96481 | 0.002222 | 0.009274 | 0.9280 | 9.280 | +0.00136 |

The pooled logistic comparator is the best ranker. The full bridge is slightly
better than fixed meta on temporal PR-AUC, while the gate-only ablation is
slightly worse; the cross-domain residual, not the gate alone, provides the
small gain. None of these beats the Phase-1 single all-feature LightGBM on
temporal PR-AUC (0.2265).

### Spatial block holdout — not evaluated for BridgeNet

The Phase-1 spatial block (207 cells, 63 positives in 2024) was held out from
the Phase-1 base-specialist training, and the valid Phase-1 block reference is
fixed meta 0.1079 / single all-feature 0.1561 holdout PR-AUC. **BridgeNet is not
evaluated under that protocol**: its frozen base experts were trained on
2020–2022 including the Phase-1 eastern holdout cells, so a score computed on
those cells would not be unseen-block evidence. Any holdout PR-AUC computed
from `bridge_predictions.parquet` + `is_spatial_holdout` is therefore leaky and
is **not reported**. A true spatial-block bridge evaluation would require
retraining the base specialists without the block and refitting the bridge.

The temporal-vs-spatial gap is still real for the Phase-1 stack; do not read
the temporal BridgeNet numbers as new-region performance.

## 5. Gate dynamics — what actually moves

2024 overall mean weights (full bridge): weather 0.2872, wind 0.0192,
fire_history 0.5359, road 0.0000, terrain 0.1406, settlement 0.0000, fuel
0.0171. Gate entropy mean 1.112 (max ln 7 = 1.946); mean L1 distance from the
fixed prior 0.0687. `fire_history` is the argmax expert in 99.92% of 2024 rows.

| 2024 slice | Weather | Fire history | Terrain | Wind | Fuel | Road/Settlement |
|---|---:|---:|---:|---:|---:|---:|
| Overall | 0.2872 | 0.5359 | 0.1406 | 0.0192 | 0.0171 | ~0 |
| Heavy 30-day rain | 0.2925 | 0.5250 | 0.1457 | 0.0190 | 0.0178 | ~0 |
| Near city | 0.3090 | 0.5096 | 0.1434 | 0.0200 | 0.0180 | ~0 |
| Recently burned (30 d) | 0.2410 | 0.5220 | 0.2046 | 0.0188 | 0.0136 | ~0 |
| Cold start (no fire 365 d) | 0.2891 | 0.5355 | 0.1390 | 0.0192 | 0.0172 | ~0 |

- Heavy rain raises the weather weight by ~+0.006 and lowers fire-history by
  ~-0.012; near-city shifts weather +0.029 / fire-history -0.035; recent burn
  shifts terrain +0.064 / weather -0.047. Individual cells vary more than slice
  means (gate-weight std: weather 0.0234, fire_history 0.0226, terrain 0.0126).
- Road and settlement weights remain ~0; the gate is not a regime switch among
  all seven experts. Fire history stays the argmax almost everywhere.
- Heavy-rain slice has only 6 positives in 2024; treat that slice as
  illustrative, not a stable estimate.

What-if presets (mean over a 20,000-row 2024 sample; expert logits frozen):

| Preset | Mean L1 Δg | Mean Δp (full) | Mean abs Δp | Max abs Δp |
|---|---:|---:|---:|---:|
| Dry & windy | 0.0752 | +0.000419 | 0.000942 | 0.746 |
| Post-rain | 0.0400 | -0.000071 | 0.000330 | 0.197 |
| Near city | 0.0562 | -0.000069 | 0.000394 | 0.055 |
| Recently burned | 0.1322 | -0.000047 | 0.000197 | 0.062 |

These are sensitivity/coupling illustrations, not forecasts or causal effects.
The mean probability deltas are small because most cell-days are low-risk; the
largest per-cell shifts are much larger. The gate was chosen for visible
context-dependent weight movement, and it costs some rank quality.

## 6. New-ignition heuristic (clearly not a trained model)

`p_new_ignition_heur = p_bridge_full * (1 - 0.9 * burned_recent)`, with
`burned_recent = 1` when `fh_days_since_fire <= 30`. It suppresses 11,441 2024
rows, including 601 of 903 positives (66.6%) — the persistence/continuation
component of the detection label. Scored against detection labels it gets
PR-AUC 0.0779 (temporal; no spatial-holdout score is reported for the reason in
section 4); that is a target-mismatch diagnostic, not a validation of a
new-ignition model. No new-ignition labels exist in the open INPE files used here.

## 7. Interpretation and limitations

- **The dynamic gate is real but modest.** The final lambda=1e-4 model has
  visible context shifts (heavy rain, near city, recently burned) and is not
  flagged as collapsed; however, fire history remains the argmax expert in
  ~99.9% of rows and road/settlement weights stay near zero.
- **The best risk ranker is the pooled logistic comparator**, not the dynamic
  gate. It has no gate or what-if and is exposed as `p_pooled_bridge` in the
  predictions artifact; the demo shows it in the ablation table.
- **The bridge cannot learn new domain signals**; expert logits are frozen.
- **Spatial generalisation is not evaluated for BridgeNet** under a true
  unseen-block protocol (frozen base experts saw the block); the phase-1 block
  reference (fixed 0.108 / single 0.156) remains the valid spatial warning.
  A true blocked bridge evaluation is future work.
- **Active-fire detection vs ignition:** high scores on recently burned cells
  are persistence/continuation; the demo must keep this label visible.
- **Target-day weather is reanalysis (oracle)**; the bridge is not a day-ahead
  forecast.
- **What-if presets are scenario levers**, not causal claims and not forecasts.
- **Small positive count:** 730 calibration / 903 test positives; subgroup
  estimates (especially heavy rain) are unstable.

Reproduce:

```bash
python h3_wildfire/scripts/09_train_bridge.py            # CV + final fit + 2024 eval (~6 min CPU)
python h3_wildfire/scripts/10_spread_demo.py             # spread examples/self-test (optional)
python h3_wildfire/demo/server.py --port 8765 --strict   # interactive demo
python h3_wildfire/demo/verify_demo.py --base-url http://127.0.0.1:8765/
```
