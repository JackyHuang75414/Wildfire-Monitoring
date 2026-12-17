# Small-model connections and data flow

This note answers two questions:

1. **How do the seven small models connect?**
2. **How does data flow through the Phase-2 pipeline and the demo?**

The diagrams are in `docs/diagrams/` (PNG + SVG + editable Mermaid `.mmd`).
The detailed methods and numbers are in
[`bridge_notes.md`](bridge_notes.md), [`spread_notes.md`](spread_notes.md) and
[`demo_notes.md`](demo_notes.md).

## 1. Model connections

![Seven small models and their combiners](diagrams/model_connections.png)

**The seven specialists are independent.** There are no edges between
`weather`, `wind`, `fire_history`, `road`, `terrain`, `settlement` and `fuel`.
Each is a shallow LightGBM trained on 2020–2022 and then frozen. For a common
cell-day each outputs one probability `p_k`. Those seven probabilities meet
only at the logits layer:

```
L_k = logit(clip(p_k, 1e-7, 1 - 1e-7))            # 7 frozen expert logits
```

The 2023 calibration year is used to fit the combiners; 2024 is not used for
fitting or selection:

| Combiner | Formula | Output |
|---|---|---|
| Fixed meta | non-negative logistic on `L_k` | `p_fixed` |
| Gate-only ablation | `sigmoid(b_g + s_g * sum_k g_k L_k)` | `p_bridge_gate` |
| Dynamic gate | `g = softmax(a + Z B^T)` from 5 context drivers | `g_k` |
| Cross-domain terms | 4 pooled terms: road×wind, built-up×rain, slope×wind, burned×neighbour | `I_j` |
| BridgeNet full | `sigmoid(b + s * sum_k g_k L_k + sum_j v_j I_j)` | `p_bridge_full` |
| Pooled logistic comparator | 7 logits + the 4 interactions, **no gate** | `p_pooled_bridge` |
| New-ignition heuristic | `p_bridge_full * (1 - 0.9 * burn_scar_30d)` | `p_new_ignition_heur` |

- **Gate drivers (5):** city/built-up proximity, heavy 30-day rain, road
  density, wind, recent burn (`fh_days_since_fire <= 30`).
- **Cross-domain terms (4, pooled):** road×wind, built-up×rain, slope×wind,
  burned×neighbour fire. These are pooled coefficients, not a 7×7
  per-expert interaction matrix.
- **2024 temporal PR-AUC:** fixed meta 0.22177, gate-only 0.21995, BridgeNet
  full 0.22313, pooled logistic 0.23277 (best), single all-feature 0.2265.
  The gate is real but modest: `fire_history` remains the argmax expert in
  99.92% of rows; road/settlement weights stay near zero.
- **Spatial holdout is not claimed for BridgeNet:** its frozen base experts
  were trained on 2020–2022 including the Phase-1 eastern block. The valid
  Phase-1 block reference (models retrained without the block) is fixed meta
  0.1079 / single all-feature 0.1561.
- **Target semantics:** the primary label is AQUA_M-T active-fire **detection**
  (601/903 2024 positives are on recently burned cells — persistence). The
  new-ignition heuristic is clearly labelled, not a trained new-ignition model.

## 2. Data flow

![End-to-end data flow](diagrams/data_flow.png)

```
INPE AQUA_M-T labels + fire history + ERA5 daily weather + WorldCover/DEM/OSM
                         |
                         v
              feature_store.parquet
       (2020-22 train | 2023 calibration | 2024 test)
                         |
      +------------------+-------------------+
      |                                      |
      v                                      v
7 shallow LightGBM specialists         2023 calibration
(train 2020-2022, frozen)              (fit meta / gate / cross / pooled)
      |                                      |
      +-------- p_k -> L_k ------------------+
                         |
                         v
             2024 scores from the frozen specialists + frozen combiners
                         |
                         v
      artifacts/bridge_predictions.parquet (465,918 x 56)
      artifacts/bridge/context_2024.parquet + bridge_model.json
                         |
                         v
      demo/server.py (/api/risk, /api/cell, /api/whatif, /api/spread)
                         |
                         v
             Leaflet UI (map, weights, context, what-if)

Separate spread branch (NOT driven by p_bridge or the daily risk scores):
ignition lat/lon/date/hour + weather_hourly_2024.parquet
+ parent-res-6 priors + 30-day burn mask
        -> res-8 mesh <= 25 km -> time-dependent earliest-arrival Dijkstra
        -> cells / isochrones / head bearing -> demo/server.py -> UI
```

### Files and contracts

| Step | File(s) | Notes |
|---|---|---|
| Feature store | `data/processed/feature_store.parquet` | 2020–22 train, 2023 calibration (730 positives), 2024 test (903 positives) |
| Specialists | `artifacts/models/*.joblib` | 7 frozen LightGBM; static specialists also receive shared daily weather context |
| Bridge fit | `scripts/09_train_bridge.py`, `artifacts/bridge/bridge_model.json` | 3-fold day-blocked CV on 2023; 2024 not used |
| Bridge outputs | `artifacts/bridge_predictions.parquet`, `artifacts/bridge/context_2024.parquet` | 465,918 × 56; `p_fixed`, `p_bridge_gate`, `p_bridge_full`, `p_pooled_bridge`, `p_new_ignition_heur`, `g_*`, `p_*`, `cross_*`, context |
| Bridge diagnostics | `artifacts/bridge/bridge_metrics.json`, `weight_slices.json`, `features_used.json` | ablations, CV grid, slices, what-if effects, limitations |
| Demo server | `demo/server.py`, `demo/backends.py` | stdlib HTTP; joins predictions, bridge model, context and `spread.simulate_spread` |
| UI | `demo/static/` | vendored Leaflet 1.9.4; map, weights, context, what-if, spread animation, method/evidence |
| Spread | `src/h3wildfire/spread.py`, `src/h3wildfire/hourly_weather.py`, `artifacts/spread/` | local res-8 mesh, hourly 2024 weather, burn mask, isochrones; unvalidated heuristic |

**What-if:** the UI sends a date, cell and preset to `/api/whatif`. The server
modifies only the context drivers and recomputes the gate/cross contributions
using the frozen bridge parameters and frozen expert logits; `p_fixed` is
unchanged. It is a sensitivity/scenario view, not a refit or a forecast.

**Spread:** the ignition point, date and hour select a separate res-8 mesh.
The engine samples parent-res-6 fuel/terrain/road/built-up priors, applies a
conservative 30-day parent burn mask (burned cells become low residual fuel,
not a hard wall; water/built-up/low-fuel are hard masks), and runs a
time-dependent earliest-arrival Dijkstra with archived hourly weather. It does
not consume `p_bridge` or the daily risk weights. It is an uncalibrated
kinematic/macro-roughness heuristic with hindsight weather, not a forecast;
1–6 h horizons are the most defensible, 12 h low confidence, 24 h speculative.

## 3. 中文速讀

- **七個小模型彼此不直接相連**：各自的 `p_k` 在 logits `L_k` 匯合，再由固定
  meta、dynamic gate、cross-domain terms 與 pooled logistic 組合。
- **時間切分**：7 個 specialist 用 2020–2022 訓練後凍結；meta / gate / cross /
  pooled 只用 2023 校準 fit；2024 完全不碰，是最終 test。
- **四個輸出**：`p_fixed`（固定 meta）、`p_bridge_full`（gate + 跨域項）、
  `p_pooled_bridge`（最佳 temporal PR-AUC 的 comparator）、
  `p_new_ignition_heur`（不是訓練模型，只是 burn-scar suppression heuristic）。
- **What-if**：只改情境輸入，用凍結的 expert logits 與 bridge 參數重算
  gate/cross；`p_fixed` 不變，不重新 fit。
- **Spread 是另一條分支**：吃點火座標、逐時天氣、parent priors 與 30 日 burn
  mask，不讀 `p_bridge`，也不是 ML 每日風險的加權。未校準 kinematic
  heuristic、hindsight weather、非預報。
- **重要限制**：BridgeNet 沒有有效的 spatial holdout（frozen base experts
  看過 phase-1 block）；phase-1 block 的 fixed 0.108 / single 0.156 仍是唯一有效
  的空間參考。Active-fire detection 包含 persistence，601/903 2024 positives
  在近期燒過的 cell；新點火 heuristic 對 detection labels 的 PR-AUC 0.078
  只是 target-mismatch 診斷。

## 4. Diagram source

The diagrams are generated from the Mermaid sources
[`diagrams/model_connections.mmd`](diagrams/model_connections.mmd) and
[`diagrams/data_flow.mmd`](diagrams/data_flow.mmd); PNG and SVG versions are
committed for viewing. The `.mmd` files can be edited and re-rendered with
Mermaid CLI if the model or data contract changes. Detailed equations, CV
selection, ablation tables and caveats remain in
[`bridge_notes.md`](bridge_notes.md) and
[`phase2_bridge_spread_demo.md`](phase2_bridge_spread_demo.md).
