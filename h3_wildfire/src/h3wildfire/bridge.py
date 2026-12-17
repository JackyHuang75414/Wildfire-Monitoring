"""BridgeNet: dynamic expert gating + pooled cross-domain residual for the H3 MVP.

This module is the **inference API** (pure numpy/pandas/JSON; no torch, sklearn,
lightgbm or joblib needed) for the second-phase bridge layer that sits on top of
the seven frozen specialist models from ``artifacts/models/*.joblib``.

Model
-----
For each cell-day row we have seven frozen expert logits ``L_k`` (k = weather,
wind, fire_history, road, terrain, settlement, fuel) and a small set of raw
context values.  The bridge has two components:

1. **DynamicGate** -- exponentiated-softmax expert weights
   ``g = softmax(a + Z B^T)`` where ``Z`` are 5 pre-specified, 2023-standardized
   drivers (city/built-up proximity, 30-day rain, road density, wind speed,
   recent burn).  ``a`` and ``B`` are initialized at the fixed meta prior
   (``B = 0``, ``softmax(a) = normalized meta weights``) and regularized strongly
   toward it.  ``B`` has all 7 experts x 5 drivers = 35 parameters.

2. **CrossDomainBridge** -- a *pooled* interaction residual (not an expert x
   interaction matrix): ``cross = sum_j v_j * I_j`` with four shared interaction
   terms (road_density x wind, built-up x 30-day rain, slope x wind,
   burned_recent x neighbour fire) and four coefficients ``v``.

The combined log-odds is::

    eta_full  = b + s * sum_k g_k * L_k + cross
    p_bridge_full = sigmoid(eta_full)
    p_bridge_gate = sigmoid(b_g + s_g * sum_k g_gate_k * L_k)   # gate-only ablation

``s = exp(log_s)``, initialized at the sum of the fixed meta weights so the
model starts exactly at the fixed meta (up to a tiny softmax floor for the two
zero-weight experts).  ``p_fixed`` is the fixed meta from ``artifacts/meta.json``.
A third comparator, ``p_pooled_bridge``, is the pooled logistic regression on the
seven expert logits + four interactions (no gate; coefficients stored in
``models.pooled_logistic``); it is exposed as an alternative risk score (in the
main 2024 evaluation it is the strongest of the model variants).

The model is fitted **only on the 2023 calibration split** (730 positives) with
strong L2 regularization; 2024 is never used for fitting or selection.  See
``docs/bridge_notes.md`` for the ablation table, gate slices and caveats.

Burn scar / new-ignition heuristic
----------------------------------
The target is AQUA_M-T active-fire **detection**, which includes ongoing /
persistence detections on recently burned cells.  ``p_fixed`` and
``p_bridge_full`` are active-fire detection likelihoods and are deliberately
**not** forced low for recently burned cells.  For the demo only we expose a
clearly-labelled heuristic::

    p_new_ignition_heur = p_bridge_full * (1 - 0.9 * burned_recent)
    burned_recent = 1 if fh_days_since_fire <= 30 else 0

It is **not** a validated new-ignition model and is not used in the primary
metrics.  ``burned_recent`` (alias ``burn_scar_30d``) is a 30-day burn-scar /
recent-fire flag; 2024 positives are dominated by it (601/903).

What-if (demo)
--------------
Expert logits stay frozen.  ``predict_whatif(row, preset=...)`` applies one of
four curated, physically consistent context presets (``dry_windy``,
``post_rain``, ``near_city``, ``recently_burned``) or custom levers
(``rain_30d_multiplier``, ``road_density_multiplier``,
``builtup_proximity_multiplier``) and recomputes the gate weights and bridge
probabilities.  ``p_fixed`` is unchanged by construction; the scenario is a
bridge-only "what-if" on context, not a new expert prediction.

Quick API
---------
::

    from h3wildfire.bridge import (
        load_bridge_model, predict_bridge, predict_whatif,
        new_ignition_heuristic, CONTEXT_COLUMNS,
    )
    model = load_bridge_model()                    # artifacts/bridge/bridge_model.json
    out = predict_bridge(context_df, expert_probs_or_logits, model=model)
    row = predict_whatif(context_row, p_row, preset="dry_windy", model=model)

``predict_bridge`` accepts a DataFrame/dict/Series of raw context values and
expert probabilities (``p_*``) or logits (``L_*`` / array).  See the function
docstrings and ``artifacts/bridge/features_used.json`` for exact columns.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Public constants / specifications
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "artifacts" / "bridge" / "bridge_model.json"
DEFAULT_PREDICTIONS_PATH = PROJECT_ROOT / "artifacts" / "bridge_predictions.parquet"
DEFAULT_CONTEXT_PATH = PROJECT_ROOT / "artifacts" / "bridge" / "context_2024.parquet"

EXPERTS: tuple[str, ...] = (
    "weather",
    "wind",
    "fire_history",
    "road",
    "terrain",
    "settlement",
    "fuel",
)

#: 5 pre-specified gate drivers (one per user-facing context example).
GATE_DRIVER_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "city_proximity",
        "source": "dist_nearest_builtup_m",
        "transform": "log1p",
        "description": "log1p distance to nearest built-up cell (lower = closer to city); what-if: built-up proximity multiplier",
    },
    {
        "name": "heavy_rain",
        "source": "wx_rain_30d_sum",
        "transform": "identity",
        "description": "30-day rainfall (mm, target-day-inclusive); what-if: rain_30d multiplier",
    },
    {
        "name": "road_density",
        "source": "road_density_km_per_km2",
        "transform": "identity",
        "description": "OSM road density (km/km2); what-if: road density multiplier",
    },
    {
        "name": "wind",
        "source": "wx_wind_speed_mean",
        "transform": "identity",
        "description": "daily mean wind speed (m/s)",
    },
    {
        "name": "burned_recent",
        "source": "fh_days_since_fire",
        "transform": "indicator_le",
        "threshold": 30,
        "description": "1 if cell had a reference fire in the previous 30 days (recent burn / persistence context), else 0",
    },
)

#: Four pooled cross-domain interaction terms.  Names are used as ``cross_<name>``.
CROSS_TERM_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "road_wind",
        "description": "road density x wind speed (roads as access/ignition context interacting with wind)",
        "left": {"name": "road_density", "source": "road_density_km_per_km2", "transform": "identity"},
        "right": {"name": "wind", "source": "wx_wind_speed_mean", "transform": "identity"},
    },
    {
        "name": "builtup_rain",
        "description": "built-up fraction x 30-day rain (human-interface context interacting with wetness)",
        "left": {"name": "builtup", "source": "lc_builtup_frac", "transform": "identity"},
        "right": {"name": "rain30", "source": "wx_rain_30d_sum", "transform": "identity"},
    },
    {
        "name": "slope_wind",
        "description": "mean slope x wind speed (terrain/wind interaction)",
        "left": {"name": "slope", "source": "slope_mean_deg", "transform": "identity"},
        "right": {"name": "wind", "source": "wx_wind_speed_mean", "transform": "identity"},
    },
    {
        "name": "burned_neighbor",
        "description": "recent burn x neighbour fire (30d) (fire-history context on recently burned cells)",
        "left": {"name": "burned_recent", "source": "fh_days_since_fire", "transform": "indicator_le", "threshold": 30},
        "right": {"name": "neighbor_fire_30d", "source": "fh_neighbor_fire_30d", "transform": "log1p"},
    },
)

BURNED_RECENT_MAX_DAYS = 30
NEW_IGNITION_SUPPRESSION = 0.9

#: Raw context columns exported with the 2024 predictions and context table.
CONTEXT_COLUMNS: tuple[str, ...] = (
    "dist_nearest_builtup_m",
    "dist_nearest_place_m",
    "dist_nearest_road_m",
    "lc_builtup_frac",
    "road_density_km_per_km2",
    "wx_rain_7d_sum",
    "wx_rain_30d_sum",
    "wx_rain_90d_sum",
    "wx_rh_mean",
    "wx_dry_spell_days",
    "wx_wind_speed_mean",
    "wx_wind_gust_max",
    "wx_season_sin",
    "wx_season_cos",
    "elev_mean_m",
    "slope_mean_deg",
    "lc_wetland_frac",
    "lc_grass_frac",
    "lc_burnable_frac",
    "fh_days_since_fire",
    "fh_cell_fire_30d",
    "fh_cell_fire_365d",
    "fh_neighbor_fire_30d",
)

#: Derived burn-scar columns added to predictions and context tables.
BURN_COLUMNS: tuple[str, ...] = ("burned_recent", "burn_scar_30d")

#: What-if presets (curated, physically consistent context overrides; expert
#: logits are frozen).  Operations are applied to raw context columns; columns
#: that are not present in the supplied row are skipped.
WHATIF_PRESET_SPECS: dict[str, dict[str, Any]] = {
    "dry_windy": {
        "description": "Drier and windier scenario: 7/30-day rain x0.15 (90-day x0.5), wind speed/gust x1.8, dry spell x1.8, RH x0.85.",
        "operations": [
            {"column": "wx_rain_7d_sum", "op": "mul", "value": 0.15},
            {"column": "wx_rain_30d_sum", "op": "mul", "value": 0.15},
            {"column": "wx_rain_90d_sum", "op": "mul", "value": 0.5},
            {"column": "wx_wind_speed_mean", "op": "mul", "value": 1.8},
            {"column": "wx_wind_gust_max", "op": "mul", "value": 1.8},
            {"column": "wx_dry_spell_days", "op": "mul", "value": 1.8},
            {"column": "wx_rh_mean", "op": "mul", "value": 0.85},
        ],
    },
    "post_rain": {
        "description": "Wetter and calmer scenario: 7/30-day rain x3.0 (90-day x2.5), wind speed/gust x0.6, dry spell x0.15, RH x1.08.",
        "operations": [
            {"column": "wx_rain_7d_sum", "op": "mul", "value": 3.0},
            {"column": "wx_rain_30d_sum", "op": "mul", "value": 3.0},
            {"column": "wx_rain_90d_sum", "op": "mul", "value": 2.5},
            {"column": "wx_wind_speed_mean", "op": "mul", "value": 0.6},
            {"column": "wx_wind_gust_max", "op": "mul", "value": 0.6},
            {"column": "wx_dry_spell_days", "op": "mul", "value": 0.15},
            {"column": "wx_rh_mean", "op": "mul", "value": 1.08},
        ],
    },
    "near_city": {
        "description": "Closer to built-up/roads scenario: built-up distance /5 (floor 50 m), place distance /2 (floor 50 m), road distance x0.6, road density x1.5; built-up fraction unchanged.",
        "operations": [
            {"column": "dist_nearest_builtup_m", "op": "div_floor", "value": 5.0, "floor": 50.0},
            {"column": "dist_nearest_place_m", "op": "div_floor", "value": 2.0, "floor": 50.0},
            {"column": "dist_nearest_road_m", "op": "mul", "value": 0.6},
            {"column": "road_density_km_per_km2", "op": "mul", "value": 1.5},
        ],
    },
    "recently_burned": {
        "description": "Treat the cell as recently burned: fh_days_since_fire=5, fh_cell_fire_30d>=1, fh_neighbor_fire_30d>=1, fh_cell_fire_365d>=1; expert logits stay frozen.",
        "operations": [
            {"column": "fh_days_since_fire", "op": "set", "value": 5.0},
            {"column": "fh_cell_fire_30d", "op": "max", "value": 1.0},
            {"column": "fh_neighbor_fire_30d", "op": "max", "value": 1.0},
            {"column": "fh_cell_fire_365d", "op": "max", "value": 1.0},
        ],
    },
}

#: Full expected schema of ``artifacts/bridge_predictions.parquet``.
PREDICTION_COLUMNS: tuple[str, ...] = (
    "h3_cell",
    "local_date",
    "label",
    "is_spatial_holdout",
    "p_fixed",
    "p_bridge_gate",
    "p_bridge_full",
    "p_pooled_bridge",
    "p_new_ignition_heur",
    "p_new_ignition",
    "p_new_ignition_fixed_heur",
    *[f"g_{expert}" for expert in EXPERTS],
    "gate_entropy",
    *[f"p_{expert}" for expert in EXPERTS],
    "cross_contrib",
    *[f"cross_{term['name']}" for term in CROSS_TERM_SPECS],
    *BURN_COLUMNS,
    *CONTEXT_COLUMNS,
)

#: Columns of ``artifacts/bridge/context_2024.parquet``.
CONTEXT_TABLE_COLUMNS: tuple[str, ...] = (
    "h3_cell",
    "local_date",
    *CONTEXT_COLUMNS,
    *BURN_COLUMNS,
)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _as_frame(context: Any) -> pd.DataFrame:
    """Coerce a context row/table (dict, Series, DataFrame) to a DataFrame."""
    if isinstance(context, pd.DataFrame):
        return context.copy()
    if isinstance(context, pd.Series):
        return context.to_frame().T
    if isinstance(context, Mapping):
        return pd.DataFrame([dict(context)])
    raise TypeError(
        "context must be a pandas DataFrame, Series or mapping of raw context columns; "
        f"got {type(context).__name__}"
    )


def _apply_transform(values: Sequence[float] | np.ndarray, transform: str | None, threshold: float | None = None) -> np.ndarray:
    """Apply one of the supported context transforms."""
    arr = np.asarray(values, dtype=float)
    name = transform or "identity"
    if name == "identity":
        return arr
    if name == "log1p":
        return np.log1p(np.clip(arr, 0.0, None))
    if name == "indicator_le":
        if threshold is None:
            raise ValueError("indicator_le transform requires a threshold")
        return (arr <= float(threshold)).astype(float)
    raise ValueError(f"Unsupported transform {name!r}")


def _require_columns(df: pd.DataFrame, columns: Sequence[str], what: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing {what} column(s) in context: {missing}")


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=float)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def logits_from_probs(probabilities: Any, eps: float = 1e-7) -> np.ndarray:
    """Convert expert probabilities (array or ``p_*`` columns) to logits."""
    if isinstance(probabilities, pd.DataFrame):
        cols = [f"p_{e}" for e in EXPERTS]
        if not all(c in probabilities.columns for c in cols):
            raise ValueError(f"probabilities DataFrame must contain {cols}")
        arr = probabilities[cols].to_numpy(dtype=float)
    elif isinstance(probabilities, pd.Series):
        cols = [f"p_{e}" for e in EXPERTS]
        if not all(c in probabilities.index for c in cols):
            raise ValueError(f"probabilities Series must contain {cols}")
        arr = probabilities[cols].to_numpy(dtype=float).reshape(1, -1)
    elif isinstance(probabilities, Mapping):
        cols = [f"p_{e}" for e in EXPERTS]
        missing = [c for c in cols if c not in probabilities]
        if missing:
            raise ValueError(f"probabilities mapping must contain {cols}; missing {missing}")
        arr = np.array([[float(probabilities[c]) for c in cols]], dtype=float)
    else:
        arr = np.asarray(probabilities, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != len(EXPERTS):
        raise ValueError(f"expected shape (n, {len(EXPERTS)}) probabilities; got {arr.shape}")
    clipped = np.clip(arr, eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def _coerce_expert_logits(expert_input: Any, n_rows: int) -> np.ndarray:
    """Accept expert logits (array / ``L_*`` columns) or probabilities (``p_*``)."""
    if isinstance(expert_input, pd.DataFrame):
        lcols = [f"L_{e}" for e in EXPERTS]
        pcols = [f"p_{e}" for e in EXPERTS]
        if all(c in expert_input.columns for c in lcols):
            arr = expert_input[lcols].to_numpy(dtype=float)
        elif all(c in expert_input.columns for c in pcols):
            arr = logits_from_probs(expert_input)
        else:
            raise ValueError(f"expert DataFrame must contain {lcols} or {pcols}")
    elif isinstance(expert_input, pd.Series):
        lcols = [f"L_{e}" for e in EXPERTS]
        pcols = [f"p_{e}" for e in EXPERTS]
        if all(c in expert_input.index for c in lcols):
            arr = expert_input[lcols].to_numpy(dtype=float).reshape(1, -1)
        elif all(c in expert_input.index for c in pcols):
            arr = logits_from_probs(expert_input)
        else:
            raise ValueError(f"expert Series must contain {lcols} or {pcols}")
    elif isinstance(expert_input, Mapping):
        lcols = [f"L_{e}" for e in EXPERTS]
        pcols = [f"p_{e}" for e in EXPERTS]
        if all(c in expert_input for c in lcols):
            arr = np.array([[float(expert_input[c]) for c in lcols]], dtype=float)
        elif all(c in expert_input for c in pcols):
            arr = logits_from_probs(expert_input)
        else:
            raise ValueError(f"expert mapping must contain {lcols} or {pcols}")
    else:
        arr = np.asarray(expert_input, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

    if arr.ndim != 2 or arr.shape[1] != len(EXPERTS):
        raise ValueError(f"expected expert logits with shape (n, {len(EXPERTS)}); got {arr.shape}")
    if arr.shape[0] == 1 and n_rows != 1:
        arr = np.repeat(arr, n_rows, axis=0)
    if arr.shape[0] != n_rows:
        raise ValueError(f"expert logits have {arr.shape[0]} rows but context has {n_rows}")
    return arr


def _get_specs(specs: Sequence[Mapping[str, Any]] | None, default: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [dict(s) for s in (specs if specs is not None else default)]


def burned_recent_flag(fh_days_since_fire: Any, max_days: int = BURNED_RECENT_MAX_DAYS) -> np.ndarray:
    """Return 1 for ``fh_days_since_fire <= max_days`` (recent burn), else 0."""
    arr = np.asarray(fh_days_since_fire, dtype=float)
    return (arr <= float(max_days)).astype(float)


def new_ignition_heuristic(
    p: Any,
    burned_recent: Any,
    suppression: float = NEW_IGNITION_SUPPRESSION,
) -> np.ndarray:
    """Clearly-labelled new-ignition heuristic: ``p * (1 - suppression * burned_recent)``.

    NOT a validated new-ignition model; only a demo aid to separate active-fire
    continuation/persistence from a burn-scar-suppressed view.  The primary
    active-fire probabilities ``p_fixed``/``p_bridge_full`` are unchanged.
    """
    p_arr = np.asarray(p, dtype=float)
    burn = np.asarray(burned_recent, dtype=float)
    return p_arr * (1.0 - float(suppression) * burn)


# Backwards/forwards-friendly alias mentioned in the task handoff.
new_ignition_from_bridge = new_ignition_heuristic


# ---------------------------------------------------------------------------
# Raw context -> gate / cross designs
# ---------------------------------------------------------------------------


def raw_gate_drivers(context: Any, specs: Sequence[Mapping[str, Any]] | None = None) -> pd.DataFrame:
    """Return the raw (transformed, not standardized) gate driver values.

    Columns are the driver names (default: ``city_proximity``, ``heavy_rain``,
    ``road_density``, ``wind``, ``burned_recent``).  Missing source columns raise
    a clear ``ValueError``.
    """
    df = _as_frame(context)
    driver_specs = _get_specs(specs, GATE_DRIVER_SPECS)
    sources = [s["source"] for s in driver_specs]
    _require_columns(df, sources, "gate driver")
    out: dict[str, np.ndarray] = {}
    for spec in driver_specs:
        out[spec["name"]] = _apply_transform(
            df[spec["source"]].to_numpy(dtype=float),
            spec.get("transform", "identity"),
            spec.get("threshold"),
        )
    return pd.DataFrame(out, index=df.index)


def raw_cross_components(context: Any, specs: Sequence[Mapping[str, Any]] | None = None) -> pd.DataFrame:
    """Return the raw (transformed, not standardized) cross-domain components."""
    df = _as_frame(context)
    term_specs = _get_specs(specs, CROSS_TERM_SPECS)
    components: dict[str, dict[str, Any]] = {}
    for term in term_specs:
        for side in ("left", "right"):
            comp = term[side]
            components.setdefault(comp["name"], comp)
    sources = [c["source"] for c in components.values()]
    _require_columns(df, sources, "cross-domain component")
    out: dict[str, np.ndarray] = {}
    for name, comp in components.items():
        out[name] = _apply_transform(
            df[comp["source"]].to_numpy(dtype=float),
            comp.get("transform", "identity"),
            comp.get("threshold"),
        )
    return pd.DataFrame(out, index=df.index)


def raw_cross_interactions(
    context: Any,
    specs: Sequence[Mapping[str, Any]] | None = None,
    component_stats: Mapping[str, Mapping[str, float]] | None = None,
) -> pd.DataFrame:
    """Return raw interaction products ``z_left * z_right`` per cross term.

    ``component_stats`` maps component name -> ``{"mean": ..., "std": ...}``.
    When omitted, components are standardized with their sample mean/std over
    the supplied rows (useful while fitting; inference normally uses the stored
    2023 statistics through :func:`build_cross_design`).
    """
    term_specs = _get_specs(specs, CROSS_TERM_SPECS)
    comp = raw_cross_components(context, term_specs)
    if component_stats is None:
        component_stats = {
            name: {"mean": float(comp[name].mean()), "std": float(comp[name].std(ddof=0))}
            for name in comp.columns
        }
    out: dict[str, np.ndarray] = {}
    for term in term_specs:
        left, right = term["left"]["name"], term["right"]["name"]
        zl = (comp[left].to_numpy(float) - float(component_stats[left]["mean"])) / float(component_stats[left]["std"] or 1.0)
        zr = (comp[right].to_numpy(float) - float(component_stats[right]["mean"])) / float(component_stats[right]["std"] or 1.0)
        out[term["name"]] = zl * zr
    return pd.DataFrame(out, index=comp.index)


def build_cross_design(
    context: Any,
    term_specs: Sequence[Mapping[str, Any]],
    component_stats: Mapping[str, Mapping[str, float]],
    term_stats: Mapping[str, Mapping[str, float]],
) -> pd.DataFrame:
    """Return standardized interaction design ``I`` with one column per term."""
    raw = raw_cross_interactions(context, term_specs, component_stats)
    out: dict[str, np.ndarray] = {}
    for name in raw.columns:
        mean = float(term_stats[name]["mean"])
        std = float(term_stats[name]["std"]) or 1.0
        out[name] = (raw[name].to_numpy(float) - mean) / std
    return pd.DataFrame(out, index=raw.index)


def compute_cross_terms(
    context: Any,
    model: Mapping[str, Any] | None = None,
    mode: str = "full",
) -> pd.DataFrame:
    """Return per-term pooled bridge contributions (log-odds) and their sum.

    Columns: ``cross_<term>`` (``coef * standardized interaction``) and
    ``cross_contrib``.  For the gate-only block the contributions are all zero.
    """
    model = load_bridge_model() if model is None else model
    df = _as_frame(context)
    term_specs = model.get("cross_term_specs", list(CROSS_TERM_SPECS))
    design = build_cross_design(
        df,
        term_specs,
        model["cross_component_stats"],
        model["cross_term_stats"],
    )
    coefs = np.asarray(model["models"][mode].get("cross_coefs", [0.0] * len(term_specs)), dtype=float)
    out: dict[str, np.ndarray] = {}
    total = np.zeros(len(df), dtype=float)
    for j, term in enumerate(term_specs):
        contrib = coefs[j] * design[term["name"]].to_numpy(float)
        out[f"cross_{term['name']}"] = contrib
        total += contrib
    out["cross_contrib"] = total
    return pd.DataFrame(out, index=df.index)


# ---------------------------------------------------------------------------
# Model loading / saving
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _load_bridge_model_cached(path_str: str) -> dict[str, Any]:
    with Path(path_str).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_bridge_model(path: str | Path | None = None, use_cache: bool = True) -> dict[str, Any]:
    """Load the BridgeNet parameters (default: ``artifacts/bridge/bridge_model.json``).

    The returned dict is cached; treat it as read-only (copy before mutating).
    """
    model_path = Path(path) if path is not None else DEFAULT_MODEL_PATH
    if not model_path.exists():
        raise FileNotFoundError(
            f"BridgeNet model not found at {model_path}. Run scripts/09_train_bridge.py first."
        )
    if use_cache:
        return _load_bridge_model_cached(str(model_path.resolve()))
    with model_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_bridge_model(model: Mapping[str, Any], path: str | Path | None = None) -> Path:
    """Write bridge parameters as JSON (atomic replace) and return the path."""
    out = Path(path) if path is not None else DEFAULT_MODEL_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(model, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(out)
    try:
        _load_bridge_model_cached.cache_clear()
    except Exception:  # pragma: no cover - cache clear is best-effort
        pass
    return out


def list_whatif_presets(model: Mapping[str, Any] | None = None) -> dict[str, str]:
    """Return ``{preset: description}`` for the curated what-if presets."""
    model = load_bridge_model() if model is None else model
    presets = model.get("whatif_presets", WHATIF_PRESET_SPECS)
    return {name: str(spec.get("description", "")) for name, spec in presets.items()}


# ---------------------------------------------------------------------------
# Gate / prediction
# ---------------------------------------------------------------------------


def _gate_design(context: Any, model: Mapping[str, Any]) -> tuple[pd.DataFrame, np.ndarray]:
    """Return raw driver DataFrame and standardized gate matrix Z."""
    df = _as_frame(context)
    driver_specs = model.get("gate_driver_specs", list(GATE_DRIVER_SPECS))
    raw = raw_gate_drivers(df, driver_specs)
    means = np.asarray(model["gate_stats"]["mean"], dtype=float)
    stds = np.asarray(model["gate_stats"]["std"], dtype=float)
    stds = np.where(np.abs(stds) < 1e-12, 1.0, stds)
    z = (raw.to_numpy(float) - means) / stds
    return raw, z


def compute_gate(
    context: Any,
    model: Mapping[str, Any] | None = None,
    mode: str = "full",
) -> pd.DataFrame:
    """Compute dynamic softmax expert weights ``g`` for context row(s).

    Returns a DataFrame with one column per expert (``g_weather`` … ``g_fuel``);
    rows sum to 1.  ``mode="full"`` uses the primary bridge gate; ``"gate_only"``
    uses the gate-only ablation.
    """
    model = load_bridge_model() if model is None else model
    if mode not in ("full", "gate_only"):
        raise ValueError(f"Unknown gate mode {mode!r}; expected 'full' or 'gate_only'")
    _, z = _gate_design(context, model)
    block = model["models"][mode]
    a = np.asarray(block["a"], dtype=float)
    b_mat = np.asarray(block["B"], dtype=float)
    g = _softmax(a[None, :] + z @ b_mat.T)
    return pd.DataFrame(g, columns=[f"g_{e}" for e in EXPERTS], index=_as_frame(context).index)


def _cross_for_model(context: Any, model: Mapping[str, Any], mode: str) -> tuple[pd.DataFrame, np.ndarray]:
    design = compute_cross_terms(context, model=model, mode=mode)
    terms = [c for c in design.columns if c.startswith("cross_") and c != "cross_contrib"]
    return design, design[terms].to_numpy(float)


def predict_pooled_bridge(
    context: Any,
    expert_logits: Any = None,
    model: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Pooled logistic comparator: 7 expert logits + 4 interactions, no gate.

    Uses the coefficients stored in ``model["models"]["pooled_logistic"]``
    (fit on 2023 only).  Returns a 1-D array of probabilities aligned with the
    context rows.  Expert logits are frozen; only the interaction inputs react to
    context changes.
    """
    model = load_bridge_model() if model is None else model
    df = _as_frame(context)
    n_rows = len(df)
    if expert_logits is None:
        expert_logits = df
    logits = _coerce_expert_logits(expert_logits, n_rows)
    spec = model.get("models", {}).get("pooled_logistic")
    if not spec:
        raise ValueError("This bridge model has no pooled_logistic comparator parameters.")
    term_specs = model.get("cross_term_specs", list(CROSS_TERM_SPECS))
    design = build_cross_design(df, term_specs, model["cross_component_stats"], model["cross_term_stats"])
    inter = design[[t["name"] for t in term_specs]].to_numpy(float)
    X = np.column_stack([logits, inter])
    mean = np.asarray(spec["mean"], dtype=float)
    std = np.asarray(spec["std"], dtype=float)
    std = np.where(np.abs(std) < 1e-12, 1.0, std)
    Xs = (X - mean) / std
    eta = float(spec["intercept"]) + Xs @ np.asarray(spec["coef"], dtype=float)
    return _sigmoid(eta)


def predict_bridge(
    context: Any,
    expert_logits: Any = None,
    model: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Compute fixed-meta, gate-only and full bridge probabilities for row(s).

    Parameters
    ----------
    context:
        DataFrame, Series or mapping of raw context columns.  If it already
        contains ``p_*`` or ``L_*`` expert columns, ``expert_logits`` may be
        omitted.
    expert_logits:
        Expert logits ``(n, 7)``, or a DataFrame/Series/mapping with ``L_*`` or
        ``p_*`` columns.  Expert logits are frozen in the bridge.
    model:
        Bridge model dict (default: loaded from ``artifacts/bridge/bridge_model.json``).

    Returns
    -------
    DataFrame with (where available) keys, ``p_fixed``, ``p_bridge_gate``,
    ``p_bridge_full``, ``p_new_ignition_heur``/``p_new_ignition``,
    ``p_new_ignition_fixed_heur``, ``g_*`` (full model), ``gate_entropy``,
    ``cross_contrib`` and ``cross_*`` contributions, plus ``burned_recent`` /
    ``burn_scar_30d``.
    """
    model = load_bridge_model() if model is None else model
    df = _as_frame(context)
    n_rows = len(df)
    if expert_logits is None:
        expert_logits = df
    logits = _coerce_expert_logits(expert_logits, n_rows)

    driver_specs = model.get("gate_driver_specs", list(GATE_DRIVER_SPECS))
    raw_drivers, z = _gate_design(df, model)
    prior = model["prior"]
    w_prior = np.asarray([float(prior["weights"][e]) for e in EXPERTS], dtype=float)
    b_prior = float(prior["intercept"])
    eta_fixed = b_prior + logits @ w_prior
    p_fixed = _sigmoid(eta_fixed)

    blocks = model["models"]
    # Full model (gate + pooled cross residual).
    full = blocks["full"]
    g_full = _softmax(np.asarray(full["a"], dtype=float)[None, :] + z @ np.asarray(full["B"], dtype=float).T)
    s_full = float(np.exp(full["log_s"]))
    cross_df, cross_matrix = _cross_for_model(df, model, "full")
    cross_contrib = cross_df["cross_contrib"].to_numpy(float)
    eta_full = float(full["b"]) + s_full * (g_full * logits).sum(axis=1) + cross_contrib
    p_full = _sigmoid(eta_full)

    # Pooled logistic (7 expert logits + 4 interactions, no gate); optional.
    p_pooled = predict_pooled_bridge(df, logits, model=model)

    # Gate-only ablation.
    gate_only = blocks["gate_only"]
    g_gate = _softmax(np.asarray(gate_only["a"], dtype=float)[None, :] + z @ np.asarray(gate_only["B"], dtype=float).T)
    s_gate = float(np.exp(gate_only["log_s"]))
    eta_gate = float(gate_only["b"]) + s_gate * (g_gate * logits).sum(axis=1)
    p_gate = _sigmoid(eta_gate)

    burn = burned_recent_flag(df["fh_days_since_fire"], BURNED_RECENT_MAX_DAYS) if "fh_days_since_fire" in df.columns else raw_drivers["burned_recent"].to_numpy(float)
    suppression = float(model.get("burn", {}).get("new_ignition_suppression", NEW_IGNITION_SUPPRESSION))
    p_new_full = new_ignition_heuristic(p_full, burn, suppression)
    p_new_fixed = new_ignition_heuristic(p_fixed, burn, suppression)
    entropy = -np.sum(np.where(g_full > 0, g_full * np.log(np.clip(g_full, 1e-300, None)), 0.0), axis=1)

    out: dict[str, Any] = {}
    for key in ("h3_cell", "local_date", "label", "is_spatial_holdout"):
        if key in df.columns:
            out[key] = df[key].to_numpy()
    out["p_fixed"] = p_fixed
    out["p_bridge_gate"] = p_gate
    out["p_bridge_full"] = p_full
    out["p_pooled_bridge"] = p_pooled
    out["p_new_ignition_heur"] = p_new_full
    out["p_new_ignition"] = p_new_full  # alias for the panel note
    out["p_new_ignition_fixed_heur"] = p_new_fixed
    for j, expert in enumerate(EXPERTS):
        out[f"g_{expert}"] = g_full[:, j]
    out["gate_entropy"] = entropy
    for j, term in enumerate(model.get("cross_term_specs", list(CROSS_TERM_SPECS))):
        out[f"cross_{term['name']}"] = cross_df[f"cross_{term['name']}"].to_numpy(float)
    out["cross_contrib"] = cross_contrib
    out["burned_recent"] = burn
    out["burn_scar_30d"] = burn
    return pd.DataFrame(out, index=df.index)


def predict_bridge_row(
    context_row: Any,
    expert_logits: Any = None,
    model: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Convenience single-row wrapper around :func:`predict_bridge`.

    Returns a plain dict with scalar probabilities, nested ``g`` (expert -> weight),
    ``cross_terms`` (term -> contribution), ``expert_logits`` and raw ``context``.
    Accepts a Series/dict/1-row DataFrame; if ``expert_logits`` is omitted the row
    may carry ``p_*`` or ``L_*`` columns itself.
    """
    model = load_bridge_model() if model is None else model
    df = _as_frame(context_row)
    if len(df) != 1:
        raise ValueError(f"predict_bridge_row expects exactly one row; got {len(df)}")
    pred = predict_bridge(df, expert_logits, model=model).iloc[0]
    logits = _coerce_expert_logits(df if expert_logits is None else expert_logits, 1)
    out: dict[str, Any] = {
        "p_fixed": float(pred["p_fixed"]),
        "p_bridge_gate": float(pred["p_bridge_gate"]),
        "p_bridge_full": float(pred["p_bridge_full"]),
        "p_pooled_bridge": float(pred["p_pooled_bridge"]),
        "p_new_ignition_heur": float(pred["p_new_ignition_heur"]),
        "p_new_ignition": float(pred["p_new_ignition"]),
        "p_new_ignition_fixed_heur": float(pred["p_new_ignition_fixed_heur"]),
        "g": {e: float(pred[f"g_{e}"]) for e in EXPERTS},
        "gate_entropy": float(pred["gate_entropy"]),
        "cross_contrib": float(pred["cross_contrib"]),
        "cross_terms": {
            t["name"]: float(pred[f"cross_{t['name']}"])
            for t in model.get("cross_term_specs", list(CROSS_TERM_SPECS))
        },
        "expert_logits": {e: float(logits[0, j]) for j, e in enumerate(EXPERTS)},
        "burned_recent": float(pred["burned_recent"]),
    }
    for key in ("h3_cell", "local_date", "label", "is_spatial_holdout"):
        if key in df.columns:
            value = df[key].iloc[0]
            out[key] = value.item() if hasattr(value, "item") else value
    ctx_cols = [c for c in model.get("context_columns", CONTEXT_COLUMNS) if c in df.columns]
    out["context"] = {c: (float(df[c].iloc[0]) if pd.api.types.is_numeric_dtype(df[c]) else df[c].iloc[0]) for c in ctx_cols}
    return out


# ---------------------------------------------------------------------------
# What-if levers and presets
# ---------------------------------------------------------------------------


def _apply_operations(df: pd.DataFrame, operations: Sequence[Mapping[str, Any]]) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    changed: list[str] = []
    for op in operations:
        col = op["column"]
        if col not in out.columns:
            continue
        kind = op["op"]
        value = float(op["value"])
        current = out[col].astype(float)
        if kind == "mul":
            out[col] = current * value
        elif kind == "set":
            out[col] = value
        elif kind == "max":
            out[col] = np.maximum(current, value)
        elif kind == "min":
            out[col] = np.minimum(current, value)
        elif kind == "div_floor":
            floor = float(op.get("floor", 0.0))
            out[col] = np.maximum(current / value, floor)
        else:
            raise ValueError(f"Unsupported what-if operation {kind!r}")
        changed.append(col)
    return out, changed


def apply_context_levers(
    context: Any,
    *,
    rain_30d_multiplier: float = 1.0,
    road_density_multiplier: float = 1.0,
    builtup_proximity_multiplier: float = 1.0,
    context_overrides: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Return context copy with custom what-if levers applied.

    * ``rain_30d_multiplier`` scales ``wx_rain_30d_sum`` (gate/cross driver).
    * ``road_density_multiplier`` scales ``road_density_km_per_km2``.
    * ``builtup_proximity_multiplier`` > 1 moves the cell *closer* to built-up
      areas: ``dist_nearest_builtup_m = max(50, distance / multiplier)``.
    * ``context_overrides`` sets any raw context column explicitly (applied last).
    """
    df = _as_frame(context)
    ops: list[dict[str, Any]] = []
    if float(rain_30d_multiplier) != 1.0:
        ops.append({"column": "wx_rain_30d_sum", "op": "mul", "value": float(rain_30d_multiplier)})
    if float(road_density_multiplier) != 1.0:
        ops.append({"column": "road_density_km_per_km2", "op": "mul", "value": float(road_density_multiplier)})
    if float(builtup_proximity_multiplier) != 1.0:
        ops.append(
            {
                "column": "dist_nearest_builtup_m",
                "op": "div_floor",
                "value": float(builtup_proximity_multiplier),
                "floor": 50.0,
            }
        )
    out, _ = _apply_operations(df, ops)
    if context_overrides:
        for col, value in context_overrides.items():
            if col in out.columns:
                out[col] = float(value)
    return out


def apply_whatif_preset(
    context: Any,
    preset: str,
    model: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Return context copy with a curated preset applied (see ``list_whatif_presets``)."""
    model = load_bridge_model() if model is None else model
    presets = model.get("whatif_presets", WHATIF_PRESET_SPECS)
    if preset not in presets:
        raise ValueError(f"Unknown what-if preset {preset!r}; available: {sorted(presets)}")
    df = _as_frame(context)
    out, _ = _apply_operations(df, presets[preset].get("operations", []))
    return out


def predict_whatif(
    context_row: Any,
    expert_logits: Any = None,
    *,
    preset: str | None = None,
    rain_30d_multiplier: float = 1.0,
    road_density_multiplier: float = 1.0,
    builtup_proximity_multiplier: float = 1.0,
    context_overrides: Mapping[str, float] | None = None,
    model: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Recalculate gate weights + bridge probabilities under a context scenario.

    Expert logits are **frozen**; only the raw context, gate weights and the
    pooled cross residual change.  ``p_fixed`` is unchanged by construction.
    Returns ``{"preset", "levers", "changed_columns", "base", "scenario", "delta"}``
    where base/scenario are :func:`predict_bridge_row` dicts and delta includes
    ``p_bridge_full``, ``p_bridge_gate``, ``p_new_ignition_heur`` and per-expert
    gate-weight differences.
    """
    model = load_bridge_model() if model is None else model
    base_df = _as_frame(context_row)
    if len(base_df) != 1:
        raise ValueError(f"predict_whatif expects one context row; got {len(base_df)}")
    if expert_logits is None:
        expert_logits = base_df

    if preset is not None:
        scenario_df = apply_whatif_preset(base_df, preset, model=model)
    else:
        scenario_df = base_df.copy()
    scenario_df = apply_context_levers(
        scenario_df,
        rain_30d_multiplier=rain_30d_multiplier,
        road_density_multiplier=road_density_multiplier,
        builtup_proximity_multiplier=builtup_proximity_multiplier,
        context_overrides=context_overrides,
    )
    changed = [
        c
        for c in scenario_df.columns
        if c in base_df.columns
        and pd.api.types.is_numeric_dtype(scenario_df[c])
        and not np.isclose(float(scenario_df[c].iloc[0]), float(base_df[c].iloc[0]), equal_nan=True)
    ]
    base = predict_bridge_row(base_df, expert_logits, model=model)
    scenario = predict_bridge_row(scenario_df, expert_logits, model=model)
    delta = {
        "p_fixed": scenario["p_fixed"] - base["p_fixed"],
        "p_bridge_gate": scenario["p_bridge_gate"] - base["p_bridge_gate"],
        "p_bridge_full": scenario["p_bridge_full"] - base["p_bridge_full"],
        "p_pooled_bridge": scenario["p_pooled_bridge"] - base["p_pooled_bridge"],
        "p_new_ignition_heur": scenario["p_new_ignition_heur"] - base["p_new_ignition_heur"],
        "p_new_ignition_fixed_heur": scenario["p_new_ignition_fixed_heur"] - base["p_new_ignition_fixed_heur"],
        "g": {e: scenario["g"][e] - base["g"][e] for e in EXPERTS},
        "cross_contrib": scenario["cross_contrib"] - base["cross_contrib"],
    }
    return {
        "preset": preset,
        "levers": {
            "rain_30d_multiplier": float(rain_30d_multiplier),
            "road_density_multiplier": float(road_density_multiplier),
            "builtup_proximity_multiplier": float(builtup_proximity_multiplier),
            "context_overrides": dict(context_overrides or {}),
        },
        "changed_columns": changed,
        "base": base,
        "scenario": scenario,
        "delta": delta,
    }


__all__ = [
    "BURNED_RECENT_MAX_DAYS",
    "BURN_COLUMNS",
    "CONTEXT_COLUMNS",
    "CONTEXT_TABLE_COLUMNS",
    "CROSS_TERM_SPECS",
    "DEFAULT_CONTEXT_PATH",
    "DEFAULT_MODEL_PATH",
    "DEFAULT_PREDICTIONS_PATH",
    "EXPERTS",
    "GATE_DRIVER_SPECS",
    "NEW_IGNITION_SUPPRESSION",
    "PREDICTION_COLUMNS",
    "PROJECT_ROOT",
    "WHATIF_PRESET_SPECS",
    "apply_context_levers",
    "apply_whatif_preset",
    "build_cross_design",
    "burned_recent_flag",
    "compute_cross_terms",
    "compute_gate",
    "list_whatif_presets",
    "load_bridge_model",
    "logits_from_probs",
    "new_ignition_from_bridge",
    "new_ignition_heuristic",
    "predict_bridge",
    "predict_bridge_row",
    "predict_pooled_bridge",
    "predict_whatif",
    "raw_cross_components",
    "raw_cross_interactions",
    "raw_gate_drivers",
    "save_bridge_model",
]
