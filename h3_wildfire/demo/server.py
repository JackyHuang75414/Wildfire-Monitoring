"""Local demo server for the Pantanal FireBridge dashboard (stdlib HTTP only).

Run (from the repo root or anywhere)::

    python demo/server.py --port 8765

Serves ``demo/static/`` and a small read-only JSON API that joins:

* BridgeNet 2024 predictions (``artifacts/bridge_predictions.parquet``) - daily
  AQUA_M-T active-fire detection likelihood, dynamic gate weights, cross-domain
  terms and a burn-scar-suppressed *new-ignition heuristic* if provided;
* local 2024 context from ``data/processed/feature_store.parquet``;
* ignition-to-spread simulation from ``src/h3wildfire/spread.py`` (res-8);
* curated what-if presets from ``src/h3wildfire/bridge.py`` (frozen expert logits).

The server only depends on the Python standard library plus numpy/pandas/h3
(already project dependencies).  Bridge/spread artefacts are being built in
parallel: while missing, the server falls back to clearly-labelled mock data and
exposes that state in ``/api/health`` and the UI banner.  ``--strict`` disables
mocks and refuses to start unless both real backends are available.

Semantics (important):
* The primary score is **AQUA_M-T active-fire detection likelihood** (model
  score, not an operational probability) and includes persistence/ongoing fire on
  recently burned cells.  It is NOT a new-ignition probability.
* ``p_new_ignition`` (when present in bridge artifacts) is a clearly labelled
  heuristic ``p_bridge_full * (1 - 0.9 * burn_scar_30d)``, not a trained model.
* The spread engine is an **unvalidated kinematic heuristic** driven by archived
  (hindsight) reanalysis weather; it is not a forecast.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import mimetypes
import sys
import threading
import time
import traceback
from collections import OrderedDict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import h3
import numpy as np
import pandas as pd

DEMO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DEMO_DIR.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from backends import (  # noqa: E402
    EXPERT_COLORS,
    EXPERT_KEYS,
    EXPERT_LABELS,
    WHATIF_PRESET_MAP,
    WHATIF_PRESETS,
    BridgeBackend,
    SpreadBackend,
    bearing_deg,
    compass,
    haversine_km,
)

try:  # optional; sklearn is a project dependency but keep a numpy fallback
    from sklearn.metrics import average_precision_score as _sk_average_precision
except Exception:  # noqa: BLE001
    _sk_average_precision = None

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEMO_VERSION = "0.1.0"
AOI_NAME = "Pantanal_E"
AOI_BBOX_LONLAT = (-57.0, -18.0, -55.0, -16.0)  # min_lon, min_lat, max_lon, max_lat
DEFAULT_DATE = "2024-09-12"
DEFAULT_HOUR = 12
DEFAULT_HORIZON = 24
HORIZONS = [1, 3, 6, 12, 24]
# Curated demo cells from the lead / spread-engine (validated against the grid at startup).
DEFAULT_IGNITION_H3 = "86a8594f7ffffff"  # clean unburned high-risk (no prior 30d fire)
DEMO_EXAMPLES = [
    {
        "h3": "86a8594f7ffffff",
        "label": "Clean unburned high-risk",
        "role": "default ignition example",
        "note": "No prior 30-day fire; observed positive on 2024-09-12; remote from built-up. Illustrative ignition point.",
    },
    {
        "h3": "86a85baf7ffffff",
        "label": "Burn scar / active (top score)",
        "role": "persistence warning",
        "note": "Prior 30-day fire (24 detections, 2 days since fire). High detection likelihood = ongoing/recent fire, not new ignition.",
    },
    {
        "h3": "86a859397ffffff",
        "label": "Near city",
        "role": "dynamic-weight contrast",
        "note": "Built-up 6.6%, ~127 m to built-up, 3.16 km/km2 roads, 13 place nodes; unburned in prior 30 days.",
    },
    {
        "h3": "86a859767ffffff",
        "label": "Near city (moderate)",
        "role": "near-city + burn context",
        "note": "Built-up 2.7%, ~315 m to built-up; bridge marks prior 30-day fire (burn scar) — useful to compare near-city context with active-fire vs new-ignition view.",
    },
    {
        "h3": "86a85b547ffffff",
        "label": "Clean unburned near road",
        "role": "clean spread alternative",
        "note": "Crop-dominant, 0.55 km/km2 roads, ~170 m to road, unburned prior 30 days; clean south-southwest spread example (head ~199 deg, ~489 cells over 24 h).",
    },
]

# Fixed 2024 probability bins for the map choropleth (chosen from the 2024 score
# distribution so high-risk days stay readable).  They are shared by all risk
# modes so the fixed / bridge / new-ignition views are comparable at a glance.
RISK_BIN_THRESHOLDS = [0.001, 0.005, 0.02, 0.08, 0.2, 0.5, 0.8]
RISK_BIN_LABELS = [
    "< 0.001",
    "0.001 - 0.005",
    "0.005 - 0.02",
    "0.02 - 0.08",
    "0.08 - 0.2",
    "0.2 - 0.5",
    "0.5 - 0.8",
    ">= 0.8",
]
RISK_BIN_COLORS = [
    "#fff7bc",
    "#fee391",
    "#fec44f",
    "#fe9929",
    "#ec7014",
    "#cc4c02",
    "#993404",
    "#662506",
]
MISSING_RISK_COLOR = "#d9d9d9"

CONTEXT_KEYS = [
    "wx_temp_mean",
    "wx_temp_max",
    "wx_rh_mean",
    "wx_rh_min",
    "wx_rain_sum",
    "wx_rain_7d_sum",
    "wx_rain_30d_sum",
    "wx_wind_speed_mean",
    "wx_wind_gust_max",
    "wx_wind_u_mean",
    "wx_wind_v_mean",
    "wx_dry_spell_days",
    "wx_season_sin",
    "wx_season_cos",
    "lc_tree_frac",
    "lc_shrub_frac",
    "lc_grass_frac",
    "lc_crop_frac",
    "lc_wetland_frac",
    "lc_water_frac",
    "lc_bare_frac",
    "lc_builtup_frac",
    "lc_burnable_frac",
    "dist_nearest_builtup_m",
    "dist_nearest_settlement_m",
    "osm_place_count",
    "road_density_km_per_km2",
    "dist_nearest_road_m",
    "elev_mean_m",
    "slope_mean_deg",
    "aspect_sin",
    "aspect_cos",
    "fh_cell_fire_1d",
    "fh_cell_fire_3d",
    "fh_cell_fire_7d",
    "fh_cell_fire_30d",
    "fh_neighbor_fire_30d",
    "fh_days_since_fire",
]

# Columns needed for /api/cell context display.
_CROSS_LABELS = {
    "cross_road_wind": "Road density x wind",
    "cross_builtup_rain": "Built-up x 30d rain",
    "cross_slope_wind": "Slope x wind",
    "cross_burned_neighbor": "Burned x neighbour fire",
    "cross_contrib": "Total cross-domain residual",
}


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:  # noqa: BLE001 - optional metadata
        return default


def _finite(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _r(value: Any, digits: int = 6) -> float | None:
    f = _finite(value)
    return None if f is None else round(f, digits)


def _first_present(d: dict[str, Any], names: list[str], default: Any = None) -> Any:
    for name in names:
        if name in d and d[name] is not None:
            return d[name]
    return default


def _prettify(name: str) -> str:
    known = {
        "weather": "Weather",
        "wind": "Wind",
        "fire_history": "Fire history",
        "road": "Roads",
        "terrain": "Terrain",
        "settlement": "Settlement",
        "fuel": "Fuel",
        "rain": "Rain / moisture",
        "moisture": "Moisture",
        "city": "City proximity",
        "builtup": "Built-up proximity",
        "burn": "Burn history",
        "burned": "Burn history",
        "fire": "Fire history",
        "near_city": "City proximity",
        "heavy_rain": "Heavy rain",
        "recent_burn": "Recent burn",
    }
    key = name[2:] if name.startswith("g_") else name
    if key in known:
        return known[key]
    return key.replace("_", " ").strip().capitalize()


def _gate_meta_from_names(names: list[str]) -> list[dict[str, Any]]:
    palette = ["#3b82f6", "#0ea5e9", "#e8590c", "#a16207", "#64748b", "#c026d3", "#15803d", "#7c3aed"]
    out: list[dict[str, Any]] = []
    for i, name in enumerate(names):
        key = name[2:] if name.startswith("g_") else name
        out.append(
            {
                "key": key,
                "column": name,
                "label": EXPERT_LABELS.get(key, _prettify(name)),
                "color": EXPERT_COLORS.get(key, palette[i % len(palette)]),
            }
        )
    return out


def _pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    mask = np.isfinite(scores) & np.isfinite(y_true)
    if not mask.any():
        return None
    y = y_true[mask].astype(int)
    s = scores[mask].astype(float)
    if y.sum() == 0 or y.sum() == len(y):
        return None
    if _sk_average_precision is not None:
        return float(_sk_average_precision(y, s))
    order = np.argsort(-s, kind="stable")
    y = y[order]
    precision = np.cumsum(y) / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / y.sum())


class ApiError(Exception):
    def __init__(self, status: int, message: str, code: str = "error") -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code


# ---------------------------------------------------------------------------
# Data store
# ---------------------------------------------------------------------------


class DemoStore:
    """Loads and caches everything the demo API needs (read-mostly, thread-safe)."""

    def __init__(self, root: Path, *, log=print, strict: bool = False) -> None:
        self.root = root
        self.log = log
        self.strict = strict
        self.warnings: list[str] = []
        self.started_wall = time.time()
        self._index_cache: dict[tuple[int, int], tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]] = {}
        t0 = time.perf_counter()
        self._load_grid_static()
        self._load_external_meta()
        self._load_predictions()
        self._load_context()
        self._load_bridge_context()
        self._index_cache.clear()
        self.bridge_backend = BridgeBackend(root, log=log)
        self.spread_backend = SpreadBackend(root, log=log)
        self._compute_metrics()
        self._compute_failure_case()
        self._risk_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._cell_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._spread_cache: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._whatif_lock = threading.Lock()
        self._spread_lock = threading.Lock()
        self._suggestion_cache: dict[str, dict[str, Any]] = {}
        self.startup_sec = round(time.perf_counter() - t0, 2)
        self.log(
            f"DemoStore ready in {self.startup_sec}s: {self.n_dates} dates x {self.n_cells} cells, "
            f"bridge={self.bridge_mode}, spread={'real' if self.spread_backend.real else 'mock'}, "
            f"new_ignition={self.new_ignition_available}, whatif={self.bridge_backend.available}"
        )
        if strict:
            problems = []
            if self.bridge_mode != "real":
                problems.append("bridge artifacts/bridge.py not fully available")
            if not self.spread_backend.real:
                problems.append("src/h3wildfire/spread.py not available")
            if problems:
                raise RuntimeError("--strict requires real backends: " + "; ".join(problems))

    # -- loading -----------------------------------------------------------
    def _load_grid_static(self) -> None:
        grid = pd.read_parquet(self.root / "data" / "grid" / f"{AOI_NAME}_res6_cells.parquet")
        static_path = self.root / "data" / "processed" / "static_features.parquet"
        static_map: dict[str, dict[str, Any]] = {}
        if static_path.exists():
            static = pd.read_parquet(static_path)
            static_map = static.set_index("h3_cell").to_dict("index")
        else:
            self.warnings.append("static_features.parquet missing; fuel labels limited")
        cells: list[dict[str, Any]] = []
        for _, row in grid.iterrows():
            h = str(row["h3_cell"])
            lat = float(row["lat"])
            lon = float(row["lon"])
            ring = [
                [round(float(la), 5), round(float(lo), 5)]
                for la, lo in h3.cell_to_boundary(h)
            ]
            st = static_map.get(h, {})
            cells.append(
                {
                    "h3": h,
                    "lat": round(lat, 5),
                    "lon": round(lon, 5),
                    "ring": ring,
                    "lc_dominant": st.get("lc_dominant"),
                    "lc_dominant_frac": _finite(st.get("lc_dominant_frac")),
                    "lc_burnable_frac": _finite(st.get("lc_burnable_frac")),
                    "lc_water_frac": _finite(st.get("lc_water_frac")),
                    "lc_builtup_frac": _finite(st.get("lc_builtup_frac")),
                }
            )
        self.cells = cells
        self.h3_list = [c["h3"] for c in cells]
        self.h3_to_idx = {h: i for i, h in enumerate(self.h3_list)}
        self.n_cells = len(cells)
        self.lat = np.array([c["lat"] for c in cells], dtype=float)
        self.lon = np.array([c["lon"] for c in cells], dtype=float)
        self.aoi_bounds = (
            float(min(lat for c in cells for lat in [c["lat"]])),
            float(min(c["lon"] for c in cells)),
            float(max(c["lat"] for c in cells)),
            float(max(c["lon"] for c in cells)),
        )

    def _load_external_meta(self) -> None:
        self.meta_json = _read_json(self.root / "artifacts" / "meta.json", {}) or {}
        self.metrics_json = _read_json(self.root / "artifacts" / "metrics.json", {}) or {}
        self.spatial_validation = _read_json(self.root / "artifacts" / "spatial_validation.json", {}) or {}
        self.bridge_metrics = _read_json(self.root / "artifacts" / "bridge" / "bridge_metrics.json", {}) or {}
        self.weight_slices = _read_json(self.root / "artifacts" / "bridge" / "weight_slices.json", {}) or {}

    def _indices_for(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fast (day, cell) code arrays for a prediction/context frame (cached per frame).

        ``Series.map(dict)`` on pandas Arrow string columns is very slow for 465k rows;
        pandas Categorical codes are hash-based and reuse the same index for every column.
        """
        key = (id(df), len(df))
        hit = self._index_cache.get(key)
        if hit is not None and hit[0] is df:
            return hit[1], hit[2], hit[3]
        day_codes = pd.Categorical(df["local_date"].astype(str), categories=self.dates).codes.astype(np.int64, copy=False)
        cell_codes = pd.Categorical(df["h3_cell"].astype(str), categories=self.h3_list).codes.astype(np.int64, copy=False)
        mask = (day_codes >= 0) & (cell_codes >= 0)
        res = (df, day_codes[mask], cell_codes[mask], mask)
        self._index_cache[key] = res
        return res[1], res[2], res[3]

    def _fill_matrix(
        self,
        df: pd.DataFrame,
        column: str,
        *,
        dtype: Any = np.float32,
        default: Any = np.nan,
    ) -> np.ndarray:
        arr = np.full((self.n_dates, self.n_cells), default, dtype=dtype)
        if column not in df.columns:
            return arr
        di, ci, mask = self._indices_for(df)
        if not mask.any():
            return arr
        vals = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)[mask]
        if dtype == np.int8:
            arr[di, ci] = np.nan_to_num(vals, nan=0.0).astype(np.int8)
        elif dtype == bool:
            arr[di, ci] = np.nan_to_num(vals, nan=0.0).astype(bool)
        else:
            arr[di, ci] = vals.astype(dtype)
        return arr

    def _load_predictions(self) -> None:
        test_path = self.root / "artifacts" / "test_predictions.parquet"
        if not test_path.exists():
            raise RuntimeError(f"missing base predictions: {test_path}")
        test = pd.read_parquet(test_path)
        test["local_date"] = test["local_date"].astype(str)
        test["h3_cell"] = test["h3_cell"].astype(str)
        self.test_predictions_path = test_path
        self.dates = sorted(test["local_date"].unique().tolist())
        self.date_to_day = {d: i for i, d in enumerate(self.dates)}
        self.n_dates = len(self.dates)
        if DEFAULT_DATE not in self.date_to_day:
            self.warnings.append(f"default date {DEFAULT_DATE} not in predictions")
            self.default_date = self.dates[-1]
        else:
            self.default_date = DEFAULT_DATE

        # Labels, holdout, expert probabilities, baselines from the base test table.
        self.label = self._fill_matrix(test, "label", dtype=np.int8, default=0)
        self.holdout_cell = np.zeros(self.n_cells, dtype=bool)
        ho = test.groupby("h3_cell")["is_spatial_holdout"].max()
        for h, flag in ho.items():
            if h in self.h3_to_idx:
                self.holdout_cell[self.h3_to_idx[h]] = bool(flag)
        self.expert_probs: dict[str, np.ndarray] = {
            key: self._fill_matrix(test, f"p_{key}") for key in EXPERT_KEYS
        }
        self.p_single = self._fill_matrix(test, "p_all_features_baseline")
        self.p_persistence = self._fill_matrix(test, "p_persistence")
        self.p_climatology = self._fill_matrix(test, "p_climatology")
        self.p_final_meta = self._fill_matrix(test, "p_final")

        self.bridge_columns: list[str] = []
        self.bridge_model_version: str | None = None
        self.bridge_columns_meta: dict[str, Any] = {}
        self.bridge_warnings: list[str] = []
        self.bridge_path = self.root / "artifacts" / "bridge_predictions.parquet"
        bridge_real = self.bridge_path.exists()
        if bridge_real:
            bridge = pd.read_parquet(self.bridge_path)
            bridge["local_date"] = bridge["local_date"].astype(str)
            bridge["h3_cell"] = bridge["h3_cell"].astype(str)
            self.bridge_columns = list(bridge.columns)
            p_fixed = self._fill_matrix(bridge, "p_fixed")
            p_gate = self._fill_matrix(bridge, "p_bridge_gate")
            p_bridge = self._fill_matrix(bridge, "p_bridge_full")
            # Fill any gaps from the base p_final so a partial bridge file still works.
            p_fixed = np.where(np.isfinite(p_fixed), p_fixed, self.p_final_meta)
            p_gate = np.where(np.isfinite(p_gate), p_gate, p_fixed)
            p_bridge = np.where(np.isfinite(p_bridge), p_bridge, p_gate)
            # Bridge labels/holdout are authoritative if present.
            if "label" in bridge.columns:
                self.label = self._fill_matrix(bridge, "label", dtype=np.int8, default=0)
            if "is_spatial_holdout" in bridge.columns:
                self.holdout_cell[:] = False
                ho = bridge.groupby("h3_cell")["is_spatial_holdout"].max()
                for h, flag in ho.items():
                    if h in self.h3_to_idx:
                        self.holdout_cell[self.h3_to_idx[h]] = bool(flag)
            if "p_weather" in bridge.columns:
                for key in EXPERT_KEYS:
                    if f"p_{key}" in bridge.columns:
                        self.expert_probs[key] = self._fill_matrix(bridge, f"p_{key}")
            self.p_fixed = p_fixed.astype(np.float32)
            self.p_gate = p_gate.astype(np.float32)
            self.p_bridge = p_bridge.astype(np.float32)
            self.bridge_mode = "real"
            # New-ignition heuristic columns (clearly labelled; not a trained model).
            new_candidates = [
                c
                for c in bridge.columns
                if c in ("p_new_ignition", "p_new_ignition_heur", "p_new_ignition_heuristic", "p_new_ignition_fixed")
                or "new_ignition" in c
            ]
            self.new_ignition_columns = new_candidates
            p_new_col = next(
                (c for c in ("p_new_ignition", "p_new_ignition_heur", "p_new_ignition_heuristic") if c in bridge.columns),
                None,
            )
            self.p_new_ignition = self._fill_matrix(bridge, p_new_col) if p_new_col else None
            p_new_fixed_col = next(
                (c for c in ("p_new_ignition_fixed", "p_new_ignition_fixed_heur") if c in bridge.columns),
                None,
            )
            self.p_new_ignition_fixed = (
                self._fill_matrix(bridge, p_new_fixed_col) if p_new_fixed_col else None
            )
            self.new_ignition_available = bool(
                self.p_new_ignition is not None and np.isfinite(self.p_new_ignition).any()
            )
            # Gate weights and cross-domain terms.
            gate_cols = [c for c in bridge.columns if c.startswith("g_")]
            self.gate_columns = gate_cols
            self.gate_names = [c[2:] for c in gate_cols]
            self.gate_arrays: dict[str, np.ndarray] = {
                c: self._fill_matrix(bridge, c) for c in gate_cols
            }
            self.gate_dynamic = bool(gate_cols)
            if not gate_cols:
                self.bridge_warnings.append("no g_* gate weight columns; using fixed meta weights")
            cross_cols = [c for c in bridge.columns if c.startswith("cross_")]
            self.cross_columns = cross_cols
            self.cross_arrays = {c: self._fill_matrix(bridge, c) for c in cross_cols}
            self.gate_entropy = self._fill_matrix(bridge, "gate_entropy") if "gate_entropy" in bridge.columns else None
            self.burned_recent = (
                self._fill_matrix(bridge, "burned_recent", dtype=np.int8, default=0)
                if "burned_recent" in bridge.columns
                else (
                    self._fill_matrix(bridge, "burn_scar_30d", dtype=np.int8, default=0)
                    if "burn_scar_30d" in bridge.columns
                    else None
                )
            )
            self.burn_source = "bridge_predictions"
            self.bridge_context_path = self.root / "artifacts" / "bridge" / "context_2024.parquet"
            self.bridge_model_path = self.root / "artifacts" / "bridge" / "bridge_model.json"
            model_meta = _read_json(self.bridge_model_path, {}) or {}
            if isinstance(model_meta, dict):
                self.bridge_model_version = str(
                    model_meta.get("format")
                    or model_meta.get("version")
                    or model_meta.get("model_version")
                    or model_meta.get("created_utc")
                    or "bridge_model.json"
                )
            self.bridge_columns_meta = {
                "p_fixed": "p_fixed" in bridge.columns,
                "p_bridge_gate": "p_bridge_gate" in bridge.columns,
                "p_bridge_full": "p_bridge_full" in bridge.columns,
                "gate_columns": gate_cols,
                "cross_columns": cross_cols,
                "new_ignition_columns": new_candidates,
                "burn_columns": [c for c in ("burned_recent", "burn_scar_30d") if c in bridge.columns],
            }
            if not ("p_bridge_full" in bridge.columns or "p_bridge_gate" in bridge.columns):
                self.warnings.append(
                    "bridge_predictions.parquet present but lacks p_bridge_full/p_bridge_gate; using p_fixed"
                )
        else:
            self.bridge_mode = "mock"
            self.p_fixed = self.p_final_meta.astype(np.float32)
            self.p_gate = self.p_fixed.copy()
            self.p_bridge = self.p_fixed.copy()
            self.new_ignition_columns = []
            self.new_ignition_available = False
            self.p_new_ignition = None
            self.p_new_ignition_fixed = None
            self.gate_columns = []
            self.gate_names = list(EXPERT_KEYS)
            self.gate_arrays = {}
            self.gate_dynamic = False
            self.cross_columns = []
            self.cross_arrays = {}
            self.gate_entropy = None
            self.burned_recent = None
            self.burn_source = "computed from fh_cell_fire_30d/fh_days_since_fire (mock)"
            self.bridge_columns_meta = {}
            self.bridge_warnings = ["bridge_predictions.parquet not found; using p_final as fixed/bridge risk"]
            self.warnings.extend(self.bridge_warnings)
            # Fixed meta weights from artifacts/meta.json (normalised).
            weights = (
                (self.meta_json.get("normalized_weights") or {})
                if isinstance(self.meta_json, dict)
                else {}
            )
            if weights:
                total = sum(float(v) for v in weights.values()) or 1.0
                self._mock_gate = {k: float(weights.get(k, 0.0)) / total for k in EXPERT_KEYS}
            else:
                self._mock_gate = {k: 1.0 / len(EXPERT_KEYS) for k in EXPERT_KEYS}

        # Cross-domain bridge delta vs fixed (constant helper arrays).
        self.p_bridge_delta = (self.p_bridge - self.p_fixed).astype(np.float32)
        self.new_ignition_formula = (
            "p_new_ignition = p_bridge_full * (1 - 0.9 * burn_scar_30d); heuristic, not a trained or "
            "validated new-ignition model (target labels are AQUA_M-T detections, including continuation)."
        )

    def _load_context(self) -> None:
        fs_path = self.root / "data" / "processed" / "feature_store.parquet"
        if not fs_path.exists():
            raise RuntimeError(f"missing feature store: {fs_path}")
        cols = ["h3_cell", "local_date", *CONTEXT_KEYS]
        df = pd.read_parquet(
            fs_path,
            columns=cols,
            filters=[("local_date", ">=", "2024-01-01"), ("local_date", "<=", "2024-12-31")],
        )
        df["local_date"] = df["local_date"].astype(str)
        df["h3_cell"] = df["h3_cell"].astype(str)
        self.context_arrays: dict[str, np.ndarray] = {
            key: self._fill_matrix(df, key) for key in CONTEXT_KEYS
        }
        # Recompute burn context when the bridge did not supply it.
        if self.burned_recent is None:
            fh30 = self.context_arrays["fh_cell_fire_30d"]
            days = self.context_arrays["fh_days_since_fire"]
            burn = ((fh30 > 0) | (days <= 30)).astype(np.int8)
            self.burned_recent = burn
            self.burn_source = "computed from feature_store (fh_cell_fire_30d>0 or fh_days_since_fire<=30)"
        # If bridge did not provide p_new_ignition but has burned_recent + p_bridge + a
        # clearly-labelled heuristic column was absent, do NOT fabricate a score.
        self.holdout_flat = np.broadcast_to(self.holdout_cell[None, :], (self.n_dates, self.n_cells)).copy()

    def _load_bridge_context(self) -> None:
        path = getattr(self, "bridge_context_path", None)
        self.bridge_context_df: pd.DataFrame | None = None
        self.bridge_context_columns: list[str] = []
        if path is not None and Path(path).exists():
            try:
                ctx = pd.read_parquet(path)
                ctx["local_date"] = ctx["local_date"].astype(str)
                ctx["h3_cell"] = ctx["h3_cell"].astype(str)
                self.bridge_context_columns = list(ctx.columns)
                self.bridge_context_df = ctx.set_index(["local_date", "h3_cell"])
            except Exception as exc:  # noqa: BLE001
                self.warnings.append(f"could not load bridge context_2024: {exc}")
        if self.bridge_context_df is None:
            self.warnings.append(
                "artifacts/bridge/context_2024.parquet not available; what-if context built from feature_store"
            )

    # -- metrics -----------------------------------------------------------
    def _read_metric(self, section: dict[str, Any], *keys: str) -> float | None:
        obj: Any = section
        for key in keys:
            if not isinstance(obj, dict) or key not in obj:
                return None
            obj = obj[key]
        return _finite(obj)

    def _compute_metrics(self) -> None:
        n = self.n_dates * self.n_cells
        y = self.label.reshape(-1).astype(int)
        hold = self.holdout_flat.reshape(-1).astype(bool)
        seen = ~hold
        self.holdout_cell_count = int(self.holdout_cell.sum())
        self.holdout_cell_fraction = round(float(self.holdout_cell.mean()), 4)

        # Values for the fixed meta and single all-feature baseline are read from the
        # evaluated artifacts; bridge/new-ignition figures are recomputed from the
        # live predictions so the HUD always matches the map data.
        meta_test = (self.metrics_json.get("meta") or {}).get("test") or {}
        single_test = (self.metrics_json.get("single_all_features_baseline") or {}).get("test") or {}
        sv_meta = (self.spatial_validation.get("meta") or {})
        sv_single = (self.spatial_validation.get("single_all_features_baseline") or {})

        disclosure: dict[str, Any] = {
            "label_meaning": (
                "AQUA_M-T active-fire detection likelihood / model score. It includes persistence "
                "and ongoing fire on recently burned cells; it is NOT a new-ignition probability "
                "and not an operational probability."
            ),
            "base_rate_pct": round(float(y.mean()) * 100.0, 3),
            "n_rows": n,
            "positives": int(y.sum()),
            "holdout_fraction_of_cells": self.holdout_cell_fraction,
            "temporal_pr_auc_fixed_meta": _finite(meta_test.get("pr_auc")),
            "temporal_pr_auc_single_model": _finite(single_test.get("pr_auc")),
            "spatial_holdout_pr_auc_fixed_meta": _finite(self._read_metric(sv_meta, "holdout_2024", "pr_auc")),
            "spatial_holdout_pr_auc_single_model": _finite(self._read_metric(sv_single, "holdout_2024", "pr_auc")),
            "seen_pr_auc_fixed_meta": _finite(self._read_metric(sv_meta, "seen_2024", "pr_auc")),
            "seen_pr_auc_single_model": _finite(self._read_metric(sv_single, "seen_2024", "pr_auc")),
            "source_files": {
                "metrics": "artifacts/metrics.json",
                "spatial_validation": "artifacts/spatial_validation.json",
            },
        }
        # Fall back to live computation for fixed/single if the metric files are absent.
        if disclosure["temporal_pr_auc_fixed_meta"] is None:
            disclosure["temporal_pr_auc_fixed_meta"] = _pr_auc(y, self.p_fixed.reshape(-1))
        if disclosure["temporal_pr_auc_single_model"] is None:
            disclosure["temporal_pr_auc_single_model"] = _pr_auc(y, self.p_single.reshape(-1))
        if disclosure["spatial_holdout_pr_auc_fixed_meta"] is None:
            disclosure["spatial_holdout_pr_auc_fixed_meta"] = _pr_auc(y[hold], self.p_fixed.reshape(-1)[hold])
        if disclosure["spatial_holdout_pr_auc_single_model"] is None:
            disclosure["spatial_holdout_pr_auc_single_model"] = _pr_auc(y[hold], self.p_single.reshape(-1)[hold])

        live_models: dict[str, np.ndarray] = {}
        if self.bridge_mode == "real":
            live_models["bridge_full"] = self.p_bridge
            live_models["bridge_gate"] = self.p_gate
        if self.new_ignition_available and self.p_new_ignition is not None:
            live_models["new_ignition_heuristic"] = self.p_new_ignition
            if self.p_new_ignition_fixed is not None:
                live_models["new_ignition_heuristic_fixed"] = self.p_new_ignition_fixed

        self.live_metrics: dict[str, Any] = {}
        for name, arr in live_models.items():
            flat = arr.reshape(-1)
            self.live_metrics[name] = {
                "temporal_pr_auc": _pr_auc(y, flat),
                "spatial_holdout_pr_auc": _pr_auc(y[hold], flat[hold]),
                "seen_pr_auc": _pr_auc(y[seen], flat[seen]),
                "positives_temporal": int(y.sum()),
                "positives_holdout": int(y[hold].sum()),
                "positives_seen": int(y[seen].sum()),
            }
        # The bridge is trained on all 2024 cells' frozen expert predictions; the base
        # specialists were trained on 2020-2022 INCLUDING the phase-1 eastern holdout
        # strip. A holdout-cell PR-AUC for BridgeNet is therefore not a true unseen-block
        # spatial holdout and must not be exposed as one. The phase-1 spatial_validation
        # numbers (fixed meta / single models retrained without the block) remain valid.
        disclosure["spatial_holdout_pr_auc_bridge_full"] = None
        disclosure["spatial_holdout_pr_auc_bridge_gate"] = None
        disclosure["spatial_holdout_pr_auc_new_ignition_heuristic"] = None
        disclosure["bridge_spatial_holdout_note"] = (
            "BridgeNet spatial holdout is not evaluated under a true unseen-block protocol: "
            "its frozen base specialists were trained on 2020-2022 including the phase-1 eastern "
            "holdout cells. Phase-1 block models (trained without the block) remain the valid "
            "spatial reference: fixed meta 0.108, single all-feature 0.156."
        )
        if "bridge_full" in self.live_metrics:
            disclosure["temporal_pr_auc_bridge_full"] = _r(self.live_metrics["bridge_full"]["temporal_pr_auc"], 4)
            disclosure["seen_pr_auc_bridge_full"] = None
        if "bridge_gate" in self.live_metrics:
            disclosure["temporal_pr_auc_bridge_gate"] = _r(self.live_metrics["bridge_gate"]["temporal_pr_auc"], 4)
        if "new_ignition_heuristic" in self.live_metrics:
            disclosure["temporal_pr_auc_new_ignition_heuristic"] = _r(
                self.live_metrics["new_ignition_heuristic"]["temporal_pr_auc"], 4
            )
            disclosure["new_ignition_note"] = (
                "PR-AUC of the burn-scar-suppressed heuristic against AQUA_M-T detection labels is "
                "not a like-for-like score: the labels include continuation/ongoing fire, which the "
                "heuristic deliberately suppresses. It is illustrative, not a trained new-ignition model."
            )
        # How much of the detection target is persistence on recently burned cells?
        if getattr(self, "burned_recent", None) is not None:
            bflat = self.burned_recent.reshape(-1).astype(bool)
            n_pos = int(y.sum())
            n_pos_burn = int(y[bflat].sum())
            disclosure["positives_total"] = n_pos
            disclosure["positives_on_burned_recent"] = n_pos_burn
            disclosure["share_positives_on_burned_recent"] = round(n_pos_burn / max(n_pos, 1), 4)
        # Round main disclosure numbers for display sanity.
        for key in (
            "temporal_pr_auc_fixed_meta",
            "temporal_pr_auc_single_model",
            "spatial_holdout_pr_auc_fixed_meta",
            "spatial_holdout_pr_auc_single_model",
            "seen_pr_auc_fixed_meta",
            "seen_pr_auc_single_model",
        ):
            if disclosure.get(key) is not None:
                disclosure[key] = round(float(disclosure[key]), 4)
        self.disclosure = disclosure

        # Bridge metric summary (if the bridge agent's file is present) for the method panel.
        bm = self.bridge_metrics if isinstance(self.bridge_metrics, dict) else {}
        ablation_rows = ((bm.get("ablations_2024_test") or {}).get("rows") or []) if isinstance(bm, dict) else []
        self.bridge_ablations = [
            {
                "model": str(row.get("model")),
                "pr_auc": _r(row.get("pr_auc"), 5),
                "roc_auc": _r(row.get("roc_auc"), 5),
                "top10_lift": _r(row.get("top10_lift"), 3),
                "delta_pr_auc_vs_fixed": _r(row.get("delta_pr_auc_vs_fixed"), 5),
            }
            for row in ablation_rows
            if isinstance(row, dict) and row.get("model")
        ]
        self.bridge_metrics_summary = {
            "available": bool(bm),
            "path": "artifacts/bridge/bridge_metrics.json",
            "ablations_2024_test": self.bridge_ablations,
            "notes": (
                "BridgeNet ablations are 2024 test-year PR-AUC. The pooled-logistic comparator is the "
                "strongest variant; the dynamic-gate bridge is close to (or slightly below) fixed meta "
                "temporally. The burn-scar-suppressed heuristic is scored against detection labels "
                "(target mismatch; not a trained new-ignition model)."
                if self.bridge_ablations
                else None
            ),
        }
        # Fixed-meta weights from artifacts/meta.json (for the Fixed-meta view).
        norm_weights = (self.meta_json.get("normalized_weights") or {}) if isinstance(self.meta_json, dict) else {}
        total = sum(float(v) for v in norm_weights.values()) or 1.0
        self.fixed_weights = [
            {
                "key": key,
                "label": EXPERT_LABELS[key],
                "color": EXPERT_COLORS[key],
                "weight": round(float(norm_weights.get(key, 0.0)) / total, 5),
            }
            for key in EXPERT_KEYS
        ]
        # How much do the "dynamic" gate weights actually vary across 2024 context slices?
        slices = (((self.weight_slices.get("models") or {}).get("full") or {}).get("slices") or {})
        gate_slices = []
        for name, obj in slices.items():
            if not isinstance(obj, dict):
                continue
            mean = obj.get("mean") or {}
            if isinstance(mean, dict) and mean:
                gate_slices.append(
                    {
                        "slice": name,
                        "n": int(obj.get("n") or 0),
                        "mean": {k: _r(v, 4) for k, v in mean.items()},
                    }
                )
        gate_ranges: dict[str, list[float]] = {}
        if gate_slices:
            for key in EXPERT_KEYS:
                vals = [g["mean"][key] for g in gate_slices if g["mean"].get(key) is not None]
                if vals:
                    gate_ranges[key] = [round(min(vals), 4), round(max(vals), 4)]
        full_ws = ((self.weight_slices.get("models") or {}).get("full") or {})
        overall_raw = full_ws.get("overall") or {}
        if isinstance(overall_raw, dict) and "mean" in overall_raw:
            overall_raw = overall_raw.get("mean") or {}
        overall_weights = {
            k: _r(overall_raw.get(k), 4) for k in EXPERT_KEYS if overall_raw.get(k) is not None
        }
        variation_raw = self.weight_slices.get("variation") or {}
        self.gate_variation = {
            "slices": gate_slices,
            "ranges": gate_ranges,
            "overall": overall_weights,
            "std_by_expert": {
                k: _r((variation_raw.get("std_by_expert") or {}).get(k), 4) for k in EXPERT_KEYS
            },
            "mean_l1_distance_from_prior": _r(variation_raw.get("mean_l1_distance_from_prior"), 4),
            "gate_collapsed_rule_of_thumb": bool(variation_raw.get("gate_collapsed_rule_of_thumb", False)),
            "interpretation": (
                "The gate is dynamic and context-dependent: strong near-city cells shift weight from "
                "fire_history toward weather/terrain (e.g. 86a859397ffffff: weather 0.405, "
                "fire_history 0.366, terrain 0.182 vs 2024 overall means weather 0.287, fire_history "
                "0.536, terrain 0.141). Across 2024 context-slice means movement is modest (fire_history "
                "0.510-0.536; mean L1 distance from prior 0.069; entropy ~1.11 vs max 1.95); "
                "fire_history remains the argmax expert in ~99.9% of rows, so this is continuous "
                "re-weighting, not regime switching. What-if presets move weights visibly (near_city "
                "on that cell: weather 0.405->0.447, fire_history 0.366->0.296). Temporal accuracy is "
                "essentially flat vs fixed meta (PR-AUC 0.223 vs 0.222; gate-only 0.220). BridgeNet "
                "spatial-block holdout is NOT evaluated under a true unseen-block protocol because its "
                "frozen base experts saw the holdout cells; the valid phase-1 block reference is fixed "
                "0.108 / single 0.156. Pooled logistic is stronger temporally (0.233). Treat what-if "
                "as a sensitivity/coupling illustration, not a strong causal response."
            ),
        }

    def _compute_failure_case(self) -> None:
        risk = self.p_bridge if self.bridge_mode == "real" else self.p_fixed
        basis = "p_bridge_full" if self.bridge_mode == "real" else "p_fixed (mock fallback)"
        observed_count = self.label.sum(axis=1)
        top10_mean = np.sort(risk, axis=1)[:, -10:].mean(axis=1)
        peak_idx = int(np.argmax(top10_mean))
        peak_date = self.dates[peak_idx]
        peak_order = np.argsort(-risk[peak_idx], kind="stable")
        demo_idx = self.date_to_day.get(self.default_date, int(np.argmax(observed_count)))
        demo_date = self.dates[demo_idx]
        demo_order = np.argsort(-risk[demo_idx], kind="stable")
        ranks = np.empty(self.n_cells, dtype=int)
        ranks[demo_order] = np.arange(1, self.n_cells + 1)
        obs_idx = np.flatnonzero(self.label[demo_idx] > 0)

        def _cell_info(day: int, idx: int, rank: int | None = None) -> dict[str, Any]:
            info = {
                "h3": self.h3_list[idx],
                "lat": self.cells[idx]["lat"],
                "lon": self.cells[idx]["lon"],
                "p_bridge": _r(self.p_bridge[day, idx], 4),
                "p_fixed": _r(self.p_fixed[day, idx], 4),
                "p_new_ignition": _r(self.p_new_ignition[day, idx], 4) if self.p_new_ignition is not None else None,
                "observed": int(self.label[day, idx]),
                "burned_recent": int(self.burned_recent[day, idx]),
                "prior_30d": _r(self.context_arrays["fh_cell_fire_30d"][day, idx], 1),
                "days_since_fire": _r(self.context_arrays["fh_days_since_fire"][day, idx], 0),
            }
            if rank is not None:
                info["rank"] = int(rank)
            return info

        peak_top10 = [_cell_info(peak_idx, int(i), r + 1) for r, i in enumerate(peak_order[:10])]
        demo_top10 = [_cell_info(demo_idx, int(i), r + 1) for r, i in enumerate(demo_order[:10])]
        top10_burned = int(self.burned_recent[demo_idx, demo_order[:10]].sum())
        top10_obs = int(self.label[demo_idx, demo_order[:10]].sum())
        worst = None
        if obs_idx.size:
            worst_idx = int(obs_idx[np.argmax(ranks[obs_idx])])
            worst = _cell_info(demo_idx, worst_idx, int(ranks[worst_idx]))
        obs_in_top10 = int((ranks[obs_idx] <= 10).sum()) if obs_idx.size else 0
        obs_in_top50 = int((ranks[obs_idx] <= 50).sum()) if obs_idx.size else 0
        obs_in_top100 = int((ranks[obs_idx] <= 100).sum()) if obs_idx.size else 0
        peak_top10_burned = int(self.burned_recent[peak_idx, peak_order[:10]].sum())

        self.failure_case = {
            "basis": basis,
            "peak_day": {
                "date": peak_date,
                "top10_mean": _r(top10_mean[peak_idx], 4),
                "observed_count": int(observed_count[peak_idx]),
                "top10_burned_recent": peak_top10_burned,
                "top10_cells": peak_top10[:5],
            },
            "demo_day": {
                "date": demo_date,
                "observed_count": int(observed_count[demo_idx]),
                "top10_mean": _r(top10_mean[demo_idx], 4),
                "top10_observed": top10_obs,
                "top10_burned_recent": top10_burned,
                "observed_in_top10": obs_in_top10,
                "observed_in_top50": obs_in_top50,
                "observed_in_top100": obs_in_top100,
                "worst_observed": worst,
                "top10_cells": demo_top10[:5],
            },
            "persistence_note": (
                "On 2024-09-12 the highest detection-likelihood cells are recently burned/active "
                "(prior 30-day AQUA_M-T detections, 1-2 days since fire). The score there reflects "
                "persistence/ongoing fire detection, not the chance that an unburned cell ignites. "
                "Use the new-ignition heuristic view and the burn-scar overlay to see the difference; "
                "the heuristic is not validated."
            ),
            "holdout_gap": {
                "temporal_pr_auc_fixed_meta": self.disclosure.get("temporal_pr_auc_fixed_meta"),
                "spatial_holdout_pr_auc_fixed_meta": self.disclosure.get("spatial_holdout_pr_auc_fixed_meta"),
                "spatial_holdout_pr_auc_single_model": self.disclosure.get("spatial_holdout_pr_auc_single_model"),
                "seen_pr_auc_fixed_meta": self.disclosure.get("seen_pr_auc_fixed_meta"),
            },
        }

    # -- suggestions / examples -------------------------------------------
    def _cell_summary_for_day(self, day: int, idx: int) -> dict[str, Any]:
        info = {
            "h3": self.h3_list[idx],
            "lat": self.cells[idx]["lat"],
            "lon": self.cells[idx]["lon"],
            "p_bridge": _r(self.p_bridge[day, idx], 5),
            "p_fixed": _r(self.p_fixed[day, idx], 5),
            "p_new_ignition": _r(self.p_new_ignition[day, idx], 5) if self.p_new_ignition is not None else None,
            "observed": int(self.label[day, idx]),
            "burned_recent": int(self.burned_recent[day, idx]),
            "burn_scar_30d": int(self.burned_recent[day, idx]),
            "prior_30d": _r(self.context_arrays["fh_cell_fire_30d"][day, idx], 1),
            "neighbor_30d": _r(self.context_arrays["fh_neighbor_fire_30d"][day, idx], 1),
            "days_since_fire": _r(self.context_arrays["fh_days_since_fire"][day, idx], 0),
            "dist_builtup_km": _r(self.context_arrays["dist_nearest_builtup_m"][day, idx] / 1000.0, 2),
            "road_density": _r(self.context_arrays["road_density_km_per_km2"][day, idx], 3),
            "dist_road_m": _r(self.context_arrays["dist_nearest_road_m"][day, idx], 0),
        }
        return info

    def suggested_ignition(self, date: str) -> dict[str, Any]:
        """Pick a clean unburned example for the ignition demo (never a burned cell by default)."""
        cached = self._suggestion_cache.get(date)
        if cached is not None:
            return cached
        day = self.date_to_day[date]
        burn = self.burned_recent[day]
        fh30 = self.context_arrays["fh_cell_fire_30d"][day]
        fh7 = self.context_arrays["fh_cell_fire_7d"][day]
        neigh = self.context_arrays["fh_neighbor_fire_30d"][day]
        burnable = self.context_arrays["lc_burnable_frac"][day]
        water = self.context_arrays["lc_water_frac"][day]
        road = self.context_arrays["road_density_km_per_km2"][day]
        road_dist = self.context_arrays["dist_nearest_road_m"][day]
        built = self.context_arrays["dist_nearest_builtup_m"][day]
        p = self.p_bridge[day]

        if date == self.default_date and DEFAULT_IGNITION_H3 in self.h3_to_idx:
            idx = self.h3_to_idx[DEFAULT_IGNITION_H3]
            if burn[idx] == 0 and fh30[idx] <= 0:
                info = self._cell_summary_for_day(day, idx)
                info.update(
                    {
                        "reason": (
                            "Curated clean unburned example: no prior 30-day AQUA_M-T detection in "
                            "this cell; observed positive on the day; remote from built-up. "
                            "Ignition here is illustrative for spread, not a new-ignition forecast."
                        ),
                        "tag": "suggested ignition (curated unburned)",
                        "is_default_example": True,
                    }
                )
                self._suggestion_cache[date] = info
                return info

        candidates = np.flatnonzero(
            (burn == 0)
            & (fh30 <= 0)
            & (fh7 <= 0)
            & (neigh <= 0)
            & (burnable >= 0.6)
            & (water <= 0.1)
            & (p >= 0.005)
            & (p <= 0.6)
        )
        chosen: int | None = None
        if candidates.size:
            dd = built[candidates]
            rd = road[candidates]
            dr = road_dist[candidates]
            pp = p[candidates]
            # Moderate risk, near infrastructure, close to a road, some distance from built-up.
            score = (
                -np.abs(np.log10(np.clip(pp, 1e-4, 1.0)) - math.log10(0.04))
                + 0.35 * np.log1p(np.clip(rd, 0, 5) * 5.0)
                + 0.25 * np.clip(1.0 - dr / 2500.0, 0.0, 1.0)
                + 0.15 * np.clip(1.0 - np.abs(dd - 2000.0) / 5000.0, 0.0, 1.0)
            )
            chosen = int(candidates[int(np.argmax(score))])
        if chosen is None:
            unburned = np.flatnonzero(burn == 0)
            chosen = int(unburned[np.argmax(p[unburned])]) if unburned.size else int(np.argmax(p))
        info = self._cell_summary_for_day(day, chosen)
        info.update(
            {
                "reason": (
                    "Unburned in the prior 30 days (no prior AQUA_M-T detection), burnable fuel, "
                    "moderate score near roads/infrastructure. Illustrative ignition point."
                ),
                "tag": "suggested ignition (computed unburned)",
                "is_default_example": False,
            }
        )
        self._suggestion_cache[date] = info
        return info

    def examples_payload(self) -> list[dict[str, Any]]:
        day = self.date_to_day[self.default_date]
        out = []
        for item in DEMO_EXAMPLES:
            h = item["h3"]
            if h not in self.h3_to_idx:
                continue
            idx = self.h3_to_idx[h]
            info = self._cell_summary_for_day(day, idx)
            info.update({"label": item["label"], "role": item["role"], "note": item["note"], "date": self.default_date})
            out.append(info)
        return out

    # -- payload builders --------------------------------------------------
    def _risk_mode_meta(self) -> list[dict[str, Any]]:
        modes = [
            {
                "id": "bridge",
                "label": "BridgeNet active-fire detection",
                "short": "BridgeNet detection",
                "field": "p_bridge",
                "description": "Dynamic-gate + cross-domain bridge on top of the 7 frozen specialists; includes persistence on recently burned cells.",
                "available": True,
                "burn_scar_suppressed": False,
            },
            {
                "id": "fixed",
                "label": "Fixed-meta active-fire detection",
                "short": "Fixed meta detection",
                "field": "p_fixed",
                "description": "Frozen 2023-fit meta combiner baseline (p_fixed); no dynamic gate or bridge.",
                "available": True,
                "burn_scar_suppressed": False,
            },
        ]
        if self.new_ignition_available:
            modes.append(
                {
                    "id": "new_ignition",
                    "label": "New-ignition heuristic (burn-scar suppressed)",
                    "short": "New-ignition heur.",
                    "field": "p_new_ignition",
                    "description": self.new_ignition_formula,
                    "available": True,
                    "burn_scar_suppressed": True,
                }
            )
        return modes

    def _weights_for_cell(self, day: int, idx: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if self.gate_dynamic:
            weights = []
            for name in self.gate_names:
                col = f"g_{name}"
                value = _finite(self.gate_arrays.get(col, np.full((1, 1), np.nan))[day, idx])
                if value is None:
                    value = 0.0
                weights.append(
                    {
                        "key": name,
                        "label": EXPERT_LABELS.get(name, _prettify(name)),
                        "color": EXPERT_COLORS.get(name, "#64748b"),
                        "weight": round(float(value), 5),
                        "p": _r(self.expert_probs.get(name, np.full((1, 1), np.nan))[day, idx], 5)
                        if name in self.expert_probs
                        else None,
                    }
                )
            meta = {
                "dynamic": True,
                "source": "bridge_predictions g_* columns (full BridgeNet dynamic gate)",
                "note": "Gate weights are dynamic per cell-day; they sum to 1 over the gate contexts.",
            }
            return weights, meta
        # Mock / fallback fixed meta weights.
        weights = []
        for key in self.gate_names:
            value = self._mock_gate.get(key, 0.0)
            weights.append(
                {
                    "key": key,
                    "label": EXPERT_LABELS.get(key, _prettify(key)),
                    "color": EXPERT_COLORS.get(key, "#64748b"),
                    "weight": round(float(value), 5),
                    "p": _r(self.expert_probs.get(key, np.full((1, 1), np.nan))[day, idx], 5),
                }
            )
        meta = {
            "dynamic": False,
            "source": "artifacts/meta.json normalised fixed weights (mock: bridge predictions missing)",
            "note": "Fixed meta weights are shown because dynamic gate outputs are not available.",
        }
        return weights, meta

    def risk_payload(self, date: str) -> dict[str, Any]:
        if date not in self.date_to_day:
            raise ApiError(
                404,
                f"Date {date} is not available; range {self.dates[0]} .. {self.dates[-1]}",
                "unknown_date",
            )
        with self._cache_lock:
            cached = self._risk_cache.get(date)
            if cached is not None:
                self._risk_cache.move_to_end(date)
                return cached
        day = self.date_to_day[date]
        p_fixed = self.p_fixed[day]
        p_gate = self.p_gate[day]
        p_bridge = self.p_bridge[day]
        p_new = self.p_new_ignition[day] if self.p_new_ignition is not None else None
        observed = self.label[day]
        burned = self.burned_recent[day]
        cells = []
        for i, cell in enumerate(self.cells):
            item = {
                "h3": cell["h3"],
                "lat": cell["lat"],
                "lon": cell["lon"],
                "ring": cell["ring"],
                "p_fixed": _r(p_fixed[i], 6),
                "p_gate": _r(p_gate[i], 6),
                "p_bridge": _r(p_bridge[i], 6),
                "p_new": _r(p_new[i], 6) if p_new is not None else None,
                "observed": int(observed[i]),
                "burned_recent": int(burned[i]),
            }
            cells.append(item)

        def _top(field: str) -> list[dict[str, Any]]:
            arr = {"p_bridge": p_bridge, "p_fixed": p_fixed, "p_new_ignition": p_new}[field]
            if arr is None:
                return []
            order = np.argsort(-np.nan_to_num(arr, nan=-1.0), kind="stable")[:10]
            out = []
            for rank, idx in enumerate(order, start=1):
                i = int(idx)
                if not np.isfinite(arr[i]):
                    continue
                out.append(
                    {
                        "rank": rank,
                        "h3": self.h3_list[i],
                        "lat": self.cells[i]["lat"],
                        "lon": self.cells[i]["lon"],
                        "p_bridge": _r(p_bridge[i], 5),
                        "p_fixed": _r(p_fixed[i], 5),
                        "p_new": _r(p_new[i], 5) if p_new is not None else None,
                        "observed": int(observed[i]),
                        "burned_recent": int(burned[i]),
                        "prior_30d": _r(self.context_arrays["fh_cell_fire_30d"][day, i], 1),
                        "days_since_fire": _r(self.context_arrays["fh_days_since_fire"][day, i], 0),
                    }
                )
            return out

        top = {
            "bridge": _top("p_bridge"),
            "fixed": _top("p_fixed"),
        }
        if p_new is not None:
            top["new_ignition"] = _top("p_new_ignition")

        holdout_indices = [int(i) for i in np.flatnonzero(self.holdout_cell)]
        payload = {
            "date": date,
            "generated_utc": _now_utc(),
            "mode": self.mode_summary(),
            "n_cells": self.n_cells,
            "cells": cells,
            "holdout_indices": holdout_indices,
            "suggested_ignition": self.suggested_ignition(date),
            "top": top,
            "counts": {
                "observed": int(observed.sum()),
                "burned_recent": int(burned.sum()),
                "holdout_cells": self.holdout_cell_count,
                "mean_p_bridge": _r(np.nanmean(p_bridge), 6),
                "max_p_bridge": _r(np.nanmax(p_bridge), 6),
                "mean_p_fixed": _r(np.nanmean(p_fixed), 6),
                "mean_p_new": _r(np.nanmean(p_new), 6) if p_new is not None else None,
                "top10_mean_p_bridge": _r(np.sort(p_bridge)[-10:].mean(), 5),
            },
        }
        with self._cache_lock:
            self._risk_cache[date] = payload
            while len(self._risk_cache) > 8:
                self._risk_cache.popitem(last=False)
        return payload

    def cell_payload(self, date: str, h3_cell: str) -> dict[str, Any]:
        if date not in self.date_to_day:
            raise ApiError(404, f"Date {date} is not available", "unknown_date")
        if h3_cell not in self.h3_to_idx:
            raise ApiError(404, f"Unknown h3 cell {h3_cell}", "unknown_cell")
        key = f"{date}|{h3_cell}"
        with self._cache_lock:
            cached = self._cell_cache.get(key)
            if cached is not None:
                self._cell_cache.move_to_end(key)
                return cached
        day = self.date_to_day[date]
        i = self.h3_to_idx[h3_cell]
        cell = self.cells[i]

        def ctx(name: str) -> float | None:
            arr = self.context_arrays.get(name)
            return _finite(arr[day, i]) if arr is not None else None

        u = ctx("wx_wind_u_mean")
        v = ctx("wx_wind_v_mean")
        wind_from = None
        if u is not None and v is not None:
            wind_from = (math.degrees(math.atan2(-u, -v)) + 360.0) % 360.0
        month = int(date[5:7])
        dry_season = 7 <= month <= 11
        burned = bool(self.burned_recent[day, i] > 0)
        prior30 = ctx("fh_cell_fire_30d")
        days_since = ctx("fh_days_since_fire")
        observed = bool(self.label[day, i] > 0)

        weights, weight_meta = self._weights_for_cell(day, i)
        expert_list = [
            {
                "key": key,
                "label": EXPERT_LABELS.get(key, _prettify(key)),
                "color": EXPERT_COLORS.get(key, "#64748b"),
                "p": _r(self.expert_probs.get(key, np.full((1, 1), np.nan))[day, i], 5),
            }
            for key in EXPERT_KEYS
        ]
        if self.gate_dynamic:
            # Attach weights to the matching expert entries by key when available.
            weight_by_key = {w["key"]: w["weight"] for w in weights}
            for e in expert_list:
                e["weight"] = weight_by_key.get(e["key"])

        cross = None
        if self.cross_arrays:
            terms = []
            for col, arr in self.cross_arrays.items():
                val = _finite(arr[day, i])
                if val is None:
                    continue
                terms.append(
                    {
                        "key": col,
                        "label": _CROSS_LABELS.get(col, col.replace("cross_", "").replace("_", " ").title()),
                        "value": round(float(val), 5),
                    }
                )
            cross = {
                "contrib": _r(self.cross_arrays.get("cross_contrib", np.full((1, 1), np.nan))[day, i], 5)
                if "cross_contrib" in self.cross_arrays
                else None,
                "terms": terms,
            }

        p_fixed = _r(self.p_fixed[day, i], 6)
        p_gate = _r(self.p_gate[day, i], 6)
        p_bridge = _r(self.p_bridge[day, i], 6)
        p_new = _r(self.p_new_ignition[day, i], 6) if self.p_new_ignition is not None else None
        p_new_fixed = (
            _r(self.p_new_ignition_fixed[day, i], 6) if self.p_new_ignition_fixed is not None else None
        )

        context = {
            "observed": int(observed),
            "burned_recent": int(burned),
            "burn_scar_30d": int(burned),
            "prior_30d_detections": prior30,
            "prior_7d_detections": ctx("fh_cell_fire_7d"),
            "neighbor_30d_detections": ctx("fh_neighbor_fire_30d"),
            "days_since_fire": days_since,
            "dist_builtup_km": _r((ctx("dist_nearest_builtup_m") or 0.0) / 1000.0, 2)
            if ctx("dist_nearest_builtup_m") is not None
            else None,
            "dist_builtup_m": _r(ctx("dist_nearest_builtup_m"), 0),
            "dist_settlement_km": _r((ctx("dist_nearest_settlement_m") or 0.0) / 1000.0, 2)
            if ctx("dist_nearest_settlement_m") is not None
            else None,
            "dist_road_m": _r(ctx("dist_nearest_road_m"), 0),
            "builtup_frac": _r(ctx("lc_builtup_frac"), 4),
            "road_density_km_per_km2": _r(ctx("road_density_km_per_km2"), 3),
            "osm_place_count": _r(ctx("osm_place_count"), 0),
            "rain_30d_mm": _r(ctx("wx_rain_30d_sum"), 1),
            "rain_7d_mm": _r(ctx("wx_rain_7d_sum"), 1),
            "rain_day_mm": _r(ctx("wx_rain_sum"), 1),
            "rh_pct": _r(ctx("wx_rh_mean"), 1),
            "rh_min_pct": _r(ctx("wx_rh_min"), 1),
            "temp_c": _r(ctx("wx_temp_mean"), 1),
            "temp_max_c": _r(ctx("wx_temp_max"), 1),
            "dry_spell_days": _r(ctx("wx_dry_spell_days"), 0),
            "wind_speed_kmh": _r(ctx("wx_wind_speed_mean"), 1),
            "wind_gust_kmh": _r(ctx("wx_wind_gust_max"), 1),
            "wind_from_deg": _r(wind_from, 0),
            "wind_toward_deg": _r((wind_from + 180.0) % 360.0, 0) if wind_from is not None else None,
            "wind_from_compass": compass(wind_from),
            "wind_toward_compass": compass((wind_from + 180.0) % 360.0) if wind_from is not None else "n/a",
            "season": "dry/fire season (Jul-Nov)" if dry_season else "wet season (Dec-Jun)",
            "season_phase": "dry" if dry_season else "wet",
            "elev_m": _r(ctx("elev_mean_m"), 1),
            "slope_deg": _r(ctx("slope_mean_deg"), 2),
            "fuel_dominant": cell.get("lc_dominant") or ("water" if (ctx("lc_water_frac") or 0) > 0.5 else "mixed"),
            "fuel_dominant_frac": _r(cell.get("lc_dominant_frac"), 3),
            "fuel_burnable_frac": _r(ctx("lc_burnable_frac"), 3),
            "fuel_water_frac": _r(ctx("lc_water_frac"), 3),
            "fuel_builtup_frac": _r(ctx("lc_builtup_frac"), 3),
            "fuel_tree_frac": _r(ctx("lc_tree_frac"), 3),
            "fuel_grass_frac": _r(ctx("lc_grass_frac"), 3),
            "fuel_wetland_frac": _r(ctx("lc_wetland_frac"), 3),
            "is_holdout": bool(self.holdout_cell[i]),
        }

        burn_warning = None
        if burned:
            burn_warning = (
                "Recently burned / active: prior 30-day AQUA_M-T detections"
                + (f" ({prior30:.0f} detections, {days_since:.0f} days since last fire)" if prior30 is not None and days_since is not None else "")
                + ". A high score here usually reflects ongoing/recent fire persistence, not a new ignition. "
                "Spread from this cell runs on low residual fuel (expect a strongly reduced footprint)."
            )
        elif observed:
            burn_warning = (
                "Observed AQUA_M-T positive on this date but no prior 30-day fire in the cell; "
                "treat as an observed new detection, not a burn-scar persistence case."
            )

        payload = {
            "date": date,
            "h3": h3_cell,
            "lat": cell["lat"],
            "lon": cell["lon"],
            "ring": cell["ring"],
            "mode": self.mode_summary(),
            "risk": {
                "p_fixed": p_fixed,
                "p_bridge_gate": p_gate,
                "p_bridge_full": p_bridge,
                "p_bridge": p_bridge,
                "p_new_ignition": p_new,
                "p_new_ignition_fixed": p_new_fixed,
                "delta_bridge_vs_fixed": _r((p_bridge or 0.0) - (p_fixed or 0.0), 6)
                if p_bridge is not None and p_fixed is not None
                else None,
                "delta_new_vs_detection": _r(p_new - p_bridge, 6)
                if p_new is not None and p_bridge is not None
                else None,
                "gate_entropy": _r(self.gate_entropy[day, i], 4) if self.gate_entropy is not None else None,
            },
            "risk_modes": self._risk_mode_meta(),
            "new_ignition": {
                "available": bool(self.new_ignition_available),
                "formula": self.new_ignition_formula,
                "p_new_ignition": p_new,
                "p_new_ignition_fixed": p_new_fixed,
                "caveat": (
                    "Heuristic = p_bridge_full * (1 - 0.9 * burn_scar_30d); NOT a trained or validated "
                    "new-ignition model. Labels are AQUA_M-T detection (including continuation), so "
                    "this view deliberately demotes recently burned cells."
                )
                if self.new_ignition_available
                else "No burn-scar-suppressed new-ignition score was provided by the bridge outputs; showing burn-scar warnings instead.",
            },
            "weights": weights,
            "weights_meta": weight_meta,
            "experts": expert_list,
            "cross": cross,
            "burn": {
                "burned_recent": int(burned),
                "burn_scar_30d": int(burned),
                "prior_30d_detections": prior30,
                "days_since_fire": days_since,
                "neighbor_30d_detections": ctx("fh_neighbor_fire_30d"),
                "observed_on_date": int(observed),
                "warning": burn_warning,
                "burn_source": self.burn_source,
            },
            "context": context,
            "observed": int(observed),
            "is_holdout": bool(self.holdout_cell[i]),
            "whatif": {
                "available": bool(self.bridge_backend.available and self.bridge_context_df is not None),
                "presets": WHATIF_PRESETS,
                "reason": None
                if (self.bridge_backend.available and self.bridge_context_df is not None)
                else (
                    f"bridge what-if unavailable: {self.bridge_backend.reason}"
                    if not self.bridge_backend.available
                    else "bridge context_2024.parquet not available"
                ),
            },
        }
        with self._cache_lock:
            self._cell_cache[key] = payload
            while len(self._cell_cache) > 64:
                self._cell_cache.popitem(last=False)
        return payload

    def whatif_payload(self, body: dict[str, Any]) -> dict[str, Any]:
        date = str(body.get("date") or self.default_date)
        h3_cell = str(body.get("h3") or "")
        preset = str(body.get("preset") or "")
        if date not in self.date_to_day:
            raise ApiError(404, f"Date {date} is not available", "unknown_date")
        if h3_cell not in self.h3_to_idx:
            raise ApiError(404, f"Unknown h3 cell {h3_cell}", "unknown_cell")
        if preset not in WHATIF_PRESET_MAP:
            raise ApiError(
                400,
                f"Unknown preset {preset!r}; choose one of {list(WHATIF_PRESET_MAP)}",
                "unknown_preset",
            )
        if not self.bridge_backend.available:
            raise ApiError(
                503,
                f"What-if is unavailable: {self.bridge_backend.reason}",
                "whatif_unavailable",
            )
        day = self.date_to_day[date]
        i = self.h3_to_idx[h3_cell]
        # Prefer the bridge context table (exact raw gate/cross inputs); fall back to a
        # row built from feature-store context columns.
        if self.bridge_context_df is not None:
            try:
                row = self.bridge_context_df.loc[(date, h3_cell)]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                context_row = row.copy()
            except KeyError:
                raise ApiError(404, f"No bridge context row for {date} / {h3_cell}", "no_context")
        else:
            gate_names = {c[2:] for c in self.gate_columns}
            names = {
                "dist_nearest_builtup_m",
                "dist_nearest_place_m",
                "lc_builtup_frac",
                "wx_rain_7d_sum",
                "wx_rain_30d_sum",
                "wx_rain_90d_sum",
                "wx_rh_mean",
                "wx_dry_spell_days",
                "wx_wind_speed_mean",
                "road_density_km_per_km2",
                "slope_mean_deg",
                "fh_days_since_fire",
                "fh_cell_fire_30d",
                "fh_neighbor_fire_30d",
                "wx_season_sin",
                "wx_season_cos",
                "burned_recent",
            }
            data: dict[str, Any] = {}
            for name in names:
                if name == "burned_recent":
                    data[name] = int(self.burned_recent[day, i])
                elif name in self.context_arrays:
                    data[name] = float(self.context_arrays[name][day, i])
                elif name == "dist_nearest_place_m":
                    data[name] = float(self.context_arrays["dist_nearest_settlement_m"][day, i])
                else:
                    data[name] = np.nan
            context_row = pd.Series(data, dtype=float)
        expert_row = {
            f"p_{key}": float(self.expert_probs[key][day, i])
            for key in EXPERT_KEYS
            if np.isfinite(self.expert_probs[key][day, i])
        }
        with self._whatif_lock:
            out = self.bridge_backend.whatif(context_row, expert_row, preset)
        # Normalise weight dicts into ordered lists for the UI.
        for side in ("base", "scenario"):
            block = out.get(side)
            if not isinstance(block, dict):
                continue
            g = block.get("g") or {}
            if isinstance(g, dict) and g:
                block["weights"] = [
                    {
                        "key": k,
                        "label": EXPERT_LABELS.get(k, _prettify(k)),
                        "color": EXPERT_COLORS.get(k, "#64748b"),
                        "weight": _r(v, 5),
                    }
                    for k, v in g.items()
                ]
        out["ok"] = True
        out["date"] = date
        out["h3"] = h3_cell
        out["preset"] = preset
        out["expert_logits_frozen"] = True
        out["scenario_only"] = True
        out["caveat"] = (
            "Bridge-only scenario: curated gate/cross context lever; expert logits are frozen. "
            "Not a forecast and not a causal claim; scenario inputs may lie outside the training support."
        )
        out["burn_context_baseline"] = int(self.burned_recent[day, i])
        return out

    # -- spread ------------------------------------------------------------
    def _nearest_cell_idx(self, lat: float, lon: float) -> int:
        d = (self.lat - lat) ** 2 + ((self.lon - lon) * math.cos(math.radians(lat))) ** 2
        return int(np.argmin(d))

    def _mock_context_provider(self, lat: float, lon: float, date: str | None = None) -> dict[str, Any]:
        i = self._nearest_cell_idx(lat, lon)
        day = self.date_to_day[date if date in self.date_to_day else self.default_date]
        c = self.context_arrays

        def val(name: str, default: float = 0.0) -> float:
            f = _finite(c[name][day, i]) if name in c else None
            return default if f is None else f

        u, v = val("wx_wind_u_mean", 0.0), val("wx_wind_v_mean", 0.0)
        wind_from = (math.degrees(math.atan2(-u, -v)) + 360.0) % 360.0 if (u or v) else 0.0
        return {
            "wind_from_deg": wind_from,
            "wind_speed_kmh": val("wx_wind_speed_mean", 8.0),
            "wind_gust_kmh": val("wx_wind_gust_max", 12.0),
            "rh_pct": val("wx_rh_mean", 35.0),
            "temp_c": val("wx_temp_mean", 30.0),
            "rain_mm": val("wx_rain_sum", 0.0),
            "rain30d_mm": val("wx_rain_30d_sum", 0.0),
            "dry_spell_days": val("wx_dry_spell_days", 0.0),
            "fuel_burnable_frac": val("lc_burnable_frac", 0.8),
            "burned_recent": bool(self.burned_recent[day, i] > 0),
        }

    def spread_payload(self, params: dict[str, Any]) -> dict[str, Any]:
        try:
            lat = float(params.get("lat"))
            lon = float(params.get("lon"))
            date = str(params.get("date") or self.default_date)
            hour = int(params.get("hour", DEFAULT_HOUR))
            horizon = float(params.get("horizon", DEFAULT_HORIZON))
        except (TypeError, ValueError):
            raise ApiError(400, "lat, lon, hour and horizon must be numeric", "bad_request")
        if not (math.isfinite(lat) and math.isfinite(lon)):
            raise ApiError(400, "lat/lon must be finite", "bad_request")
        bbox = AOI_BBOX_LONLAT
        if not (bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]):
            raise ApiError(
                400,
                f"Ignition must be inside the AOI bbox (lon {bbox[0]}..{bbox[2]}, lat {bbox[1]}..{bbox[3]}); "
                f"got lat {lat:.4f}, lon {lon:.4f}.",
                "outside_aoi",
            )
        if date not in self.date_to_day:
            raise ApiError(404, f"Date {date} is not available", "unknown_date")
        if hour < 0 or hour > 23:
            raise ApiError(400, "hour must be an integer in 0..23", "bad_hour")
        if horizon < 1 or horizon > 24:
            raise ApiError(400, "horizon must be between 1 and 24 hours", "bad_horizon")
        if abs(horizon - round(horizon)) < 1e-9:
            horizon = int(round(horizon))
        key = (round(lat, 5), round(lon, 5), date, int(hour), float(horizon))
        with self._cache_lock:
            cached = self._spread_cache.get(key)
            if cached is not None:
                self._spread_cache.move_to_end(key)
                out = dict(cached)
                out["cached"] = True
                out["server_elapsed_ms"] = 0.0
                return out
        t0 = time.perf_counter()
        with self._spread_lock:
            try:
                result = self.spread_backend.simulate(
                    lat,
                    lon,
                    date,
                    int(hour),
                    horizon,
                    context_provider=lambda la, lo: self._mock_context_provider(la, lo, date),
                )
            except ValueError as exc:
                raise ApiError(400, str(exc), "spread_validation")
            except Exception as exc:  # noqa: BLE001 - report readable error
                self.log(f"spread error: {type(exc).__name__}: {exc}")
                traceback.print_exc()
                raise ApiError(500, f"Spread engine error: {type(exc).__name__}: {exc}", "spread_error")
        result = dict(result)
        result["cached"] = False
        result["server_elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        result["request"] = {
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "local_date": date,
            "start_hour": int(hour),
            "horizon_hours": horizon,
        }
        with self._cache_lock:
            self._spread_cache[key] = result
            while len(self._spread_cache) > 16:
                self._spread_cache.popitem(last=False)
        return result

    # -- status / metadata ------------------------------------------------
    def mode_summary(self) -> dict[str, Any]:
        return {
            "bridge": self.bridge_mode,
            "spread": "real" if self.spread_backend.real else "mock",
            "whatif": bool(self.bridge_backend.available and self.bridge_context_df is not None),
            "new_ignition_available": bool(self.new_ignition_available),
            "hourly_weather": bool(self.spread_backend.hourly_weather_available),
            "mock_fallback": bool(self.bridge_mode == "mock" or not self.spread_backend.real),
        }

    def health_payload(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "demo_version": DEMO_VERSION,
            "time_utc": _now_utc(),
            "uptime_s": round(time.time() - self.started_wall, 1),
            "startup_sec": self.startup_sec,
            "project_root": str(self.root),
            "mode": self.mode_summary(),
            "date_range": [self.dates[0], self.dates[-1]],
            "default_date": self.default_date,
            "n_dates": self.n_dates,
            "n_cells": self.n_cells,
            "bridge": {
                "mode": self.bridge_mode,
                "predictions_path": str(self.bridge_path.relative_to(self.root))
                if self.bridge_path.exists()
                else None,
                "gate_dynamic": bool(self.gate_dynamic),
                "gate_columns": self.gate_columns,
                "new_ignition_available": bool(self.new_ignition_available),
                "new_ignition_columns": self.new_ignition_columns,
                "burn_source": self.burn_source,
                "whatif_available": bool(self.bridge_backend.available and self.bridge_context_df is not None),
                "whatif_reason": None
                if (self.bridge_backend.available and self.bridge_context_df is not None)
                else (
                    self.bridge_backend.reason
                    if not self.bridge_backend.available
                    else "bridge context_2024.parquet not available"
                ),
                "columns": self.bridge_columns_meta,
                "warnings": self.bridge_warnings,
            },
            "spread": {
                "mode": "real" if self.spread_backend.real else "mock",
                "module": "src/h3wildfire/spread.py" if self.spread_backend.real else None,
                "reason": None if self.spread_backend.real else self.spread_backend.reason,
                "hourly_weather": bool(self.spread_backend.hourly_weather_available),
                "warmup_sec": self.spread_backend.warmup_sec,
                "horizons": HORIZONS,
                "default_hour": DEFAULT_HOUR,
                "default_horizon": DEFAULT_HORIZON,
            },
            "warnings": self.warnings,
        }

    def dates_payload(self) -> dict[str, Any]:
        risk = self.p_bridge if self.bridge_mode == "real" else self.p_fixed
        mean_risk = np.nanmean(risk, axis=1)
        top10 = np.sort(risk, axis=1)[:, -10:].mean(axis=1)
        observed = self.label.sum(axis=1)
        peak_mean = self.dates[int(np.argmax(mean_risk))]
        peak_top10 = self.dates[int(np.argmax(top10))]
        most_obs = self.dates[int(np.argmax(observed))]
        suggested = [
            {"date": self.default_date, "label": "Demo day", "reason": "default 2024-09-12: high scores are mostly recently burned/active fire (persistence)"},
            {"date": peak_top10, "label": "Peak top-10 mean", "reason": "highest top-10 mean detection-likelihood score in 2024 (check observed count; failure case)"},
            {"date": most_obs, "label": "Most observed fires", "reason": f"most AQUA_M-T positive cell-days in 2024 ({int(observed.max())})"},
        ]
        seen = set()
        unique = []
        for item in suggested:
            if item["date"] in self.date_to_day and item["date"] not in seen:
                seen.add(item["date"])
                unique.append(item)
        return {
            "default": self.default_date,
            "dates": self.dates,
            "date_min": self.dates[0],
            "date_max": self.dates[-1],
            "n_dates": len(self.dates),
            "suggested": unique,
            "summary": {
                "peak_mean_risk_date": peak_mean,
                "peak_top10_mean_date": peak_top10,
                "most_observed_date": most_obs,
                "max_observed_in_a_day": int(observed.max()),
            },
        }

    def meta_payload(self) -> dict[str, Any]:
        gate_meta = [
            {
                "key": name,
                "label": EXPERT_LABELS.get(name, _prettify(name)),
                "color": EXPERT_COLORS.get(name, "#64748b"),
            }
            for name in (self.gate_names if self.gate_dynamic else self.gate_names)
        ]
        return {
            "demo_version": DEMO_VERSION,
            "title": "Pantanal FireBridge",
            "subtitle": "BridgeNet detection likelihood x res-8 local spread - feasibility prototype",
            "aoi_name": AOI_NAME,
            "aoi_bbox_lonlat": list(AOI_BBOX_LONLAT),
            "aoi_bounds_latlon": [
                [self.aoi_bounds[0], self.aoi_bounds[1]],
                [self.aoi_bounds[2], self.aoi_bounds[3]],
            ],
            "default_date": self.default_date,
            "default_hour": DEFAULT_HOUR,
            "default_horizon": DEFAULT_HORIZON,
            "horizons": HORIZONS,
            "mode": self.mode_summary(),
            "risk_bins": {
                "thresholds": RISK_BIN_THRESHOLDS,
                "labels": RISK_BIN_LABELS,
                "colors": RISK_BIN_COLORS,
                "missing_color": MISSING_RISK_COLOR,
                "title": "AQUA_M-T detection likelihood (model score)",
                "note": (
                    "Fixed 2024 probability bins shared by the BridgeNet, fixed-meta and new-ignition "
                    "views. These are model scores, not calibrated operational probabilities."
                ),
            },
            "risk_modes": self._risk_mode_meta(),
            "gate": {
                "dynamic": bool(self.gate_dynamic),
                "source": "bridge_predictions g_* columns"
                if self.gate_dynamic
                else "artifacts/meta.json fixed normalised weights (mock)",
                "names": gate_meta,
                "fixed_weights": self.fixed_weights,
                "variation": self.gate_variation,
                "weights_sum_to_one": True,
                "explanation": (
                    "BridgeNet computes a per-cell-day softmax gate over the specialist experts from "
                    "five context drivers (city proximity, heavy rain, road density, wind, recent burn), "
                    "plus a pooled cross-domain residual. Weights therefore move with context in "
                    "principle; on this pilot they vary only modestly and BridgeNet is close to the "
                    "fixed meta prior (see the variation ranges and ablations)."
                ),
            },
            "bridge_ablations": self.bridge_ablations,
            "new_ignition": {
                "available": bool(self.new_ignition_available),
                "formula": self.new_ignition_formula,
                "columns": self.new_ignition_columns,
                "note": (
                    "The primary score is active-fire detection likelihood and includes persistence on "
                    "recently burned cells. The new-ignition view is a clearly-labelled burn-scar "
                    "suppression heuristic (p_bridge_full * (1 - 0.9 * burn_scar_30d)); it is not a "
                    "trained or validated new-ignition model."
                ),
            },
            "experts": [
                {"key": key, "label": EXPERT_LABELS[key], "color": EXPERT_COLORS[key]} for key in EXPERT_KEYS
            ],
            "whatif": {
                "available": bool(self.bridge_backend.available and self.bridge_context_df is not None),
                "presets": WHATIF_PRESETS,
                "reason": None
                if (self.bridge_backend.available and self.bridge_context_df is not None)
                else (
                    f"bridge what-if unavailable: {self.bridge_backend.reason}"
                    if not self.bridge_backend.available
                    else "bridge context_2024.parquet not available"
                ),
                "note": (
                    "Curated, physically consistent coupled presets only (no independent arbitrary "
                    "sliders). Expert logits stay frozen; gate/cross inputs are modified. Scenario "
                    "outputs are illustrative, not forecasts or causal claims."
                ),
            },
            "spread": {
                "engine": "real" if self.spread_backend.real else "mock",
                "horizons": HORIZONS,
                "default_hour": DEFAULT_HOUR,
                "default_horizon": DEFAULT_HORIZON,
                "watermark": "UNVALIDATED KINEMATIC SPREAD HEURISTIC - NOT A FORECAST",
                "weather_note": "Archived 2024 reanalysis (hindsight), not forecast weather.",
                "factors_note": "Fuel/moisture/wind/road/burn factors are illustrative and uncalibrated.",
                "arrival_stops": [
                    {"t": 0.0, "color": "#67e8f9"},
                    {"t": 0.25, "color": "#22d3ee"},
                    {"t": 0.5, "color": "#38bdf8"},
                    {"t": 0.75, "color": "#6366f1"},
                    {"t": 1.0, "color": "#4c1d95"},
                ],
                "ignition_burned_note": (
                    "Igniting inside a recently burned parent uses low residual fuel (ROS x0.12); "
                    "the engine returns status 'spread_limited_recently_burned'. Hard-masked "
                    "water/built-up/low-fuel cells block ignition."
                ),
            },
            "disclosure": self.disclosure,
            "failure_case": self.failure_case,
            "examples": self.examples_payload(),
            "bridge_metrics": self.bridge_metrics_summary,
            "bridge_model_version": self.bridge_model_version,
            "sources": {
                "labels": "INPE BDQueimadas, AQUA_M-T reference-like active-fire detections",
                "weather": "Open-Meteo ERA5 archive (hindsight); hourly spread table 2024",
                "static": "ESA WorldCover 2021, Copernicus DEM GLO-30, OpenStreetMap",
                "predictions": "artifacts/test_predictions.parquet (fixed meta / single baseline); artifacts/bridge_predictions.parquet (BridgeNet)",
            },
            "limitations": [
                "Feasibility prototype; not operational and not a forecast product.",
                "Risk = AQUA_M-T active-fire detection likelihood (model score). It includes persistence/ongoing fire on recently burned cells and is not a new-ignition probability.",
                "The new-ignition view is a burn-scar suppression heuristic, not a trained/validated model.",
                "Spatial-block holdout performance is much worse than temporal performance; see the disclosure and failure case.",
                "Spread is an unvalidated kinematic heuristic driven by archived (hindsight) weather; factors are illustrative; no spotting, suppression, vortices or calibrated fuel moisture.",
                "What-if scenarios are bridge-only context levers with frozen expert logits; they are illustrative and not causal or out-of-sample validated.",
                "OSM basemap tiles are optional and loaded from tile.openstreetmap.org; if blocked, the overlays still work.",
            ],
        }


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------


class DemoHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(self, server_address: tuple[str, int], handler: type[BaseHTTPRequestHandler], state: DemoStore) -> None:
        self.state = state
        super().__init__(server_address, handler)


class DemoHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"FireBridgeDemo/{DEMO_VERSION}"

    @property
    def state(self) -> DemoStore:
        return self.server.state  # type: ignore[attr-defined]

    def handle_one_request(self) -> None:
        # Browsers routinely close keep-alive sockets; don't print a traceback for that.
        try:
            super().handle_one_request()
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            self.close_connection = True

    # -- low-level responses ----------------------------------------------
    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        cache_control: str = "no-store",
        compress: bool = True,
    ) -> None:
        headers = {}
        out = body
        if compress and len(body) > 1200 and "gzip" in (self.headers.get("Accept-Encoding") or "").lower():
            out = gzip.compress(body, compresslevel=5)
            headers["Content-Encoding"] = "gzip"
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(out)))
        self.send_header("Cache-Control", cache_control)
        self.send_header("Vary", "Accept-Encoding")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in headers.items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(out)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8", compress=True)

    def _send_error_json(self, status: int, message: str, code: str = "error") -> None:
        self._send_json({"ok": False, "error": {"code": code, "message": message}}, status=status)

    def _api_route(self, path: str, query: dict[str, list[str]]) -> Any:
        state = self.state
        if path == "/api/health":
            return state.health_payload()
        if path == "/api/meta":
            return state.meta_payload()
        if path == "/api/dates":
            return state.dates_payload()
        if path == "/api/risk":
            date = (query.get("date") or [state.default_date])[0]
            return state.risk_payload(date)
        if path == "/api/cell":
            date = (query.get("date") or [state.default_date])[0]
            h3_cell = (query.get("h3") or query.get("cell") or [""])[0]
            if not h3_cell:
                raise ApiError(400, "query parameter h3 is required", "bad_request")
            return state.cell_payload(date, h3_cell)
        if path == "/api/spread":
            q = {k: v[0] for k, v in query.items()}
            return state.spread_payload(q)
        raise ApiError(404, f"Unknown API endpoint {path}", "not_found")

    # -- GET ---------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        if path.startswith("/api/"):
            try:
                payload = self._api_route(path, query)
                self._send_json(payload)
            except ApiError as exc:
                self._send_error_json(exc.status, exc.message, exc.code)
            except Exception as exc:  # noqa: BLE001
                self.log_error("GET %s failed: %s", self.path, exc)
                traceback.print_exc()
                self._send_error_json(500, f"Internal server error: {type(exc).__name__}: {exc}", "internal")
            return
        self._serve_static(path)

    def do_HEAD(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path.startswith("/api/"):
            self.do_GET()
            return
        self._serve_static(parsed.path)

    # -- POST --------------------------------------------------------------
    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/whatif":
            self._send_error_json(404, f"Unknown API endpoint {parsed.path}", "not_found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
        except ValueError:
            length = 0
        if length <= 0 or length > 64000:
            self._send_error_json(400, "POST body must be JSON (<= 64 KB)", "bad_request")
            return
        try:
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("JSON object expected")
        except Exception as exc:  # noqa: BLE001
            self._send_error_json(400, f"Invalid JSON body: {exc}", "bad_request")
            return
        try:
            payload = self.state.whatif_payload(body)
            self._send_json(payload)
        except ApiError as exc:
            self._send_error_json(exc.status, exc.message, exc.code)
        except Exception as exc:  # noqa: BLE001
            self.log_error("POST /api/whatif failed: %s", exc)
            traceback.print_exc()
            self._send_error_json(500, f"Internal server error: {type(exc).__name__}: {exc}", "internal")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", "0")
        self.end_headers()

    # -- static ------------------------------------------------------------
    def _serve_static(self, path: str) -> None:
        static_root = (DEMO_DIR / "static").resolve()
        rel = path.lstrip("/")
        if rel in ("", "index.html"):
            rel = "index.html"
        if rel == "favicon.ico":
            self._send_bytes(204, b"", "image/x-icon", compress=False)
            return
        target = (static_root / rel).resolve()
        try:
            target.relative_to(static_root)
        except ValueError:
            self._send_error_json(403, "Forbidden", "forbidden")
            return
        if not target.exists() or not target.is_file():
            self._send_error_json(404, f"Not found: {path}", "not_found")
            return
        try:
            body = target.read_bytes()
        except Exception as exc:  # noqa: BLE001
            self._send_error_json(500, f"Could not read static file: {exc}", "internal")
            return
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        if target.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif target.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        elif target.suffix == ".json":
            ctype = "application/json; charset=utf-8"
        cache = "no-store" if target.name in ("index.html", "app.js", "style.css") else "public, max-age=3600"
        self._send_bytes(200, body, ctype, cache_control=cache, compress=True)

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        # Keep console output concise: log API calls and errors only.
        message = fmt % args
        if "/api/" in message or " 4" in message or " 5" in message:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {self.address_string()} {message}", flush=True)

    def log_error(self, fmt: str, *args: Any) -> None:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] ERROR {fmt % args}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local FireBridge demo server (stdlib HTTP, BridgeNet risk + res-8 spread)."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Port (default 8765).")
    parser.add_argument("--root", default=None, help="Project root (default: parent of demo/).")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Refuse to start unless real bridge + spread backends are available (no mock fallback).",
    )
    parser.add_argument("--version", action="store_true", help="Print demo version and exit.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.version:
        print(f"FireBridge demo {DEMO_VERSION}")
        return 0
    root = Path(args.root).resolve() if args.root else PROJECT_ROOT
    print("=== Pantanal FireBridge demo server ===", flush=True)
    print(f"project root: {root}", flush=True)
    try:
        state = DemoStore(root, log=lambda m: print(m, flush=True), strict=args.strict)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: could not initialise demo store: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 2
    mode = state.mode_summary()
    print(
        f"mode: bridge={mode['bridge']} spread={mode['spread']} whatif={mode['whatif']} "
        f"new_ignition={mode['new_ignition_available']} hourly_weather={mode['hourly_weather']}",
        flush=True,
    )
    for warning in state.warnings:
        print(f"WARNING: {warning}", flush=True)
    try:
        server = DemoHTTPServer((args.host, args.port), DemoHandler, state)
    except OSError as exc:
        print(f"ERROR: cannot bind {args.host}:{args.port}: {exc}", file=sys.stderr)
        return 2
    url = f"http://{args.host}:{args.port}/"
    print(f"Demo ready at {url}", flush=True)
    print(f"  health: {url}api/health", flush=True)
    print(f"  API:    {url}api/meta  {url}api/dates  {url}api/risk?date={state.default_date}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nShutting down...", flush=True)
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
