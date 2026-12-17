"""Backend adapters for the local FireBridge demo server.

Keeps the integration with the BridgeNet inference API (``src/h3wildfire/bridge.py``)
and the ignition/spread engine (``src/h3wildfire/spread.py``) in one place.  Both
backends are optional: while the parallel agents' files are still being written the
demo falls back to clearly-labelled mocks (or disables what-if when the bridge is
missing) so the UI and server can be exercised.  Nothing outside ``demo/**`` is
modified here.
"""

from __future__ import annotations

import importlib
import inspect
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import h3
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Shared constants / helpers
# ---------------------------------------------------------------------------

EXPERT_KEYS = ["weather", "wind", "fire_history", "road", "terrain", "settlement", "fuel"]
EXPERT_LABELS = {
    "weather": "Weather",
    "wind": "Wind",
    "fire_history": "Fire history",
    "road": "Roads",
    "terrain": "Terrain",
    "settlement": "Settlement",
    "fuel": "Fuel",
}
EXPERT_COLORS = {
    "weather": "#3b82f6",
    "wind": "#0ea5e9",
    "fire_history": "#e8590c",
    "road": "#a16207",
    "terrain": "#64748b",
    "settlement": "#c026d3",
    "fuel": "#15803d",
}

# Curated, physically consistent what-if presets.  The actual context transformations
# are defined by BridgeNet (``bridge_model.json`` / ``predict_whatif``); these labels
# and descriptions are only for the UI.  No arbitrary independent sliders are exposed.
WHATIF_PRESETS: list[dict[str, str]] = [
    {
        "id": "dry_windy",
        "label": "Dry & windy",
        "tag": "coupled weather",
        "description": (
            "A drier, windier day: 30-day rain x0.25, wind speed x1.5, dry-spell x1.5, "
            "RH x0.9. All weather terms move together; expert logits stay frozen."
        ),
        "color": "#ef4444",
    },
    {
        "id": "post_rain",
        "label": "Post-rain",
        "tag": "coupled weather",
        "description": (
            "A wetter, calmer day: 30-day rain x2.0, RH x1.05, wind x0.8, dry-spell x0.3. "
            "Archived 30-day rain is 0 mm on 2024-09-12, so rain terms stay at 0."
        ),
        "color": "#3b82f6",
    },
    {
        "id": "near_city",
        "label": "Near city",
        "tag": "coupled human pressure",
        "description": (
            "Closer to built-up/roads: built-up distance /4 (floor 50 m), road distance "
            "x0.7, road density x1.25. Human-pressure proxies move together."
        ),
        "color": "#a855f7",
    },
    {
        "id": "recently_burned",
        "label": "Recently burned",
        "tag": "coupled fire history",
        "description": (
            "Burn-scar context: days-since-fire set to 5, burn flags set, prior 30-day "
            "cell and neighbour fire counts >= 1. This is a persistence context, not a "
            "new-ignition claim."
        ),
        "color": "#b45309",
    },
]
WHATIF_PRESET_MAP = {p["id"]: p for p in WHATIF_PRESETS}


def compass(bearing_deg: float | None) -> str:
    """Convert a bearing clockwise from north to a 16-point compass label."""
    if bearing_deg is None or not math.isfinite(float(bearing_deg)):
        return "n/a"
    names = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    idx = int(((float(bearing_deg) % 360.0) + 11.25) // 22.5) % 16
    return names[idx]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * radius * math.asin(min(1.0, math.sqrt(a)))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _first_present(d: dict[str, Any], names: list[str], default: Any = None) -> Any:
    for name in names:
        if name in d and d[name] is not None:
            return d[name]
    return default


def _as_float(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _safe_ring(raw_ring: Any, fallback_lat: float, fallback_lon: float) -> list[list[float]]:
    """Normalise an H3 res-8 ring to Leaflet [lat, lon] order, rounded to 5 dp."""
    if isinstance(raw_ring, dict) and raw_ring.get("type") == "Polygon":
        raw_ring = (raw_ring.get("coordinates") or [[]])[0]
    if not raw_ring:
        return [[round(fallback_lat, 5), round(fallback_lon, 5)]]
    coords: list[list[float]] = []
    for pair in raw_ring:
        if isinstance(pair, dict):
            a, b = pair.get("lat"), pair.get("lon")
        elif isinstance(pair, (list, tuple)) and len(pair) >= 2:
            a, b = pair[0], pair[1]
        else:
            continue
        a, b = _as_float(a), _as_float(b)
        if a is None or b is None:
            continue
        # Detect GeoJSON lon/lat order for this AOI (lat roughly -18..-16, lon -57..-55).
        if (-58.0 <= a <= -54.0) and (-19.0 <= b <= -15.0) and not (-19.0 <= a <= -15.0):
            a, b = b, a
        coords.append([round(a, 5), round(b, 5)])
    if len(coords) < 3:
        return [[round(fallback_lat, 5), round(fallback_lon, 5)]]
    if coords[0] == coords[-1]:
        coords = coords[:-1]
    return coords


# ---------------------------------------------------------------------------
# BridgeNet what-if backend
# ---------------------------------------------------------------------------


class BridgeBackend:
    """Adapter around ``src/h3wildfire/bridge.py`` for curated what-if presets.

    The bridge module is loaded lazily at server start-up.  If it (or its model
    artefact) is missing, ``available`` is False and the server disables what-if
    with a readable reason instead of inventing scenario numbers.
    """

    def __init__(self, root: Path, log: Callable[[str], None] = print) -> None:
        self.root = root
        self.log = log
        self.available = False
        self.reason = "bridge module/artefacts not loaded"
        self.bridge = None
        self.model = None
        self.functions: list[str] = []
        self.model_info: dict[str, Any] = {}
        src = str(root / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        model_path = root / "artifacts" / "bridge" / "bridge_model.json"
        if not model_path.exists():
            self.reason = f"missing {model_path.relative_to(root).as_posix()}"
            return
        try:
            bridge = importlib.import_module("h3wildfire.bridge")
            self.bridge = bridge
            self.functions = sorted(
                name
                for name in dir(bridge)
                if callable(getattr(bridge, name)) and not name.startswith("_")
            )
            for fn_name in ("load_bridge_model", "predict_whatif", "predict_bridge", "compute_gate"):
                if not hasattr(bridge, fn_name):
                    raise AttributeError(f"bridge.py does not expose {fn_name}()")
            self.model = bridge.load_bridge_model()
            # Keep a JSON-friendly summary of the model artefact's metadata.
            if isinstance(self.model, dict):
                for key in ("version", "name", "features", "context_features", "gate_features",
                            "whatif_presets", "suppression", "new_ignition_suppression",
                            "trained_on", "notes"):
                    if key in self.model:
                        self.model_info[key] = self.model[key]
            self.available = True
            self.reason = "bridge module + model loaded"
            self.log(
                f"Bridge what-if backend: real ({len(self.functions)} public callables, "
                f"model keys: {list(self.model_info)[:8]})"
            )
        except Exception as exc:  # noqa: BLE001 - degrade gracefully
            self.available = False
            self.reason = f"{type(exc).__name__}: {str(exc)[:240]}"
            self.log(f"Bridge what-if backend unavailable: {self.reason}")

    def whatif(self, context_row: pd.Series, expert_row: dict[str, float], preset: str) -> dict[str, Any]:
        """Run a curated preset through BridgeNet with frozen expert logits.

        ``context_row`` must contain the raw bridge context columns from
        ``artifacts/bridge/context_2024.parquet``; ``expert_row`` holds
        ``p_weather..p_fuel`` from the bridge predictions.
        """
        if not self.available or self.bridge is None:
            raise RuntimeError(self.reason)
        if preset not in WHATIF_PRESET_MAP:
            raise ValueError(f"Unknown what-if preset {preset!r}")
        started = time.perf_counter()
        out = self.bridge.predict_whatif(
            context_row, expert_row, preset=preset, model=self.model
        )
        if not isinstance(out, dict):
            raise RuntimeError(
                f"predict_whatif returned {type(out).__name__}, expected dict"
            )
        out = dict(out)
        out["preset"] = preset
        out["preset_label"] = WHATIF_PRESET_MAP[preset]["label"]
        out["preset_tag"] = WHATIF_PRESET_MAP[preset]["tag"]
        out["preset_description"] = WHATIF_PRESET_MAP[preset]["description"]
        out["expert_logits_frozen"] = True
        out["scenario_only"] = True
        out["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
        return out


# ---------------------------------------------------------------------------
# Spread backend
# ---------------------------------------------------------------------------


class SpreadBackend:
    """Adapter around ``src/h3wildfire/spread.py`` with a clearly-labelled mock fallback.

    The real engine is used whenever the module exposes ``simulate_spread``.  The mock
    is only for pre-integration UI development and is always flagged ``engine="mock"``
    in API responses, the UI banner and the docs.
    """

    def __init__(self, root: Path, log: Callable[[str], None] = print) -> None:
        self.root = root
        self.log = log
        self.real = False
        self.reason = "spread module not loaded"
        self.module = None
        self.signature: inspect.Signature | None = None
        self.warmup_sec: float | None = None
        self.hourly_weather_path = root / "data" / "processed" / "weather_hourly_2024.parquet"
        self.hourly_weather_available = self.hourly_weather_path.exists()
        src = str(root / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        spread_path = root / "src" / "h3wildfire" / "spread.py"
        if not spread_path.exists():
            self.reason = "missing src/h3wildfire/spread.py (using mock spread)"
            self.log(f"Spread backend: {self.reason}")
            return
        try:
            module = importlib.import_module("h3wildfire.spread")
            fn = getattr(module, "simulate_spread", None)
            if not callable(fn):
                raise AttributeError("spread.py does not expose simulate_spread()")
            self.module = module
            self.signature = inspect.signature(fn)
            self.real = True
            self.reason = "spread module loaded"
            warm = getattr(module, "warm_up", None)
            if callable(warm):
                t0 = time.perf_counter()
                warm()
                self.warmup_sec = round(time.perf_counter() - t0, 2)
            self.log(
                "Spread backend: real simulate_spread"
                f"{self.signature}; hourly weather table present="
                f"{self.hourly_weather_available}; warm_up="
                f"{getattr(self, 'warmup_sec', None)}s"
            )
        except Exception as exc:  # noqa: BLE001 - fall back to mock
            self.real = False
            self.reason = f"{type(exc).__name__}: {str(exc)[:240]}"
            self.log(f"Spread backend unavailable: {self.reason} (using mock spread)")

    # -- mock fallback -----------------------------------------------------
    def _mock_spread(
        self,
        lat: float,
        lon: float,
        date: str,
        hour: int,
        horizon: float,
        context_provider: Callable[[float, float], dict[str, Any]] | None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        ctx = context_provider(lat, lon) if context_provider else {}
        wind_from = float(ctx.get("wind_from_deg", 0.0) or 0.0)
        wind_toward = (wind_from + 180.0) % 360.0
        wind_speed = float(ctx.get("wind_speed_kmh", 8.0) or 8.0)
        rh = float(ctx.get("rh_pct", 35.0) or 35.0)
        temp = float(ctx.get("temp_c", 30.0) or 30.0)
        rain = float(ctx.get("rain_mm", 0.0) or 0.0)
        burnable_frac = float(ctx.get("fuel_burnable_frac", 0.8) or 0.8)
        ignition_burned = bool(ctx.get("burned_recent", False))
        wind_toward_rad = math.radians(wind_toward)

        center8 = h3.latlng_to_cell(lat, lon, 8)
        parent6 = h3.latlng_to_cell(lat, lon, 6)
        k = 24  # res-8 disk radius ~11 km, compact mock
        disk = h3.grid_disk(center8, k)
        avg_area = float(h3.average_hexagon_area(8, unit="km^2"))
        burn_mask = {center8} if ignition_burned else set()

        # Simple illustrative ROS: moisture / wind / fuel / direction factors.
        moist_factor = float(np.clip(1.15 - rh / 100.0, 0.15, 1.0))
        wind_factor = float(np.clip(0.45 + wind_speed / 22.0, 0.45, 1.7))
        fuel_factor_base = float(np.clip(0.35 + 0.75 * burnable_frac, 0.3, 1.1))
        base_ros = 0.9 * moist_factor * wind_factor * fuel_factor_base

        cells: list[dict[str, Any]] = []
        for cell in disk:
            clat, clon = h3.cell_to_latlng(cell)
            distance = haversine_km(lat, lon, clat, clon)
            brg = bearing_deg(lat, lon, clat, clon)
            alignment = math.cos(math.radians(brg) - wind_toward_rad)
            direction_factor = 0.55 + 0.9 * (0.5 + 0.5 * alignment)  # 0.55 .. 1.45
            fuel_factor = fuel_factor_base * 0.15 if cell in burn_mask else fuel_factor_base
            ros = max(base_ros * direction_factor * (0.2 if cell in burn_mask else 1.0), 0.05)
            arrival = 0.0 if cell == center8 else distance / ros
            if arrival > horizon:
                continue
            ring = _safe_ring(h3.cell_to_boundary(cell), clat, clon)
            cells.append(
                {
                    "h3_cell": cell,
                    "parent_h3": h3.cell_to_parent(cell, 6),
                    "lat": round(clat, 5),
                    "lon": round(clon, 5),
                    "ring": ring,
                    "arrival_h": round(float(arrival), 2),
                    "distance_km": round(float(distance), 2),
                    "bearing_deg": round(float(brg), 0),
                    "fuel_factor": round(float(fuel_factor), 3),
                    "burnable": bool(cell not in burn_mask),
                    "burned_recent": bool(cell in burn_mask),
                    "low_fuel": bool(cell in burn_mask),
                    "blocked_reason": None,
                    "is_ignition": bool(cell == center8),
                    "ros_head_kph": round(float(ros), 2),
                    "area_km2": round(avg_area, 4),
                }
            )
        cells.sort(key=lambda c: (c["arrival_h"], c["distance_km"]))
        burned = [c for c in cells if c["arrival_h"] <= horizon]
        max_dist = max((c["distance_km"] for c in burned), default=0.0)
        head_bearing = wind_toward
        isochrones = []
        for t in (1, 3, 6, 12, 24):
            if t > horizon:
                continue
            sub = [c for c in burned if c["arrival_h"] <= t]
            isochrones.append(
                {
                    "hour": t,
                    "cells": len(sub),
                    "area_km2": round(len(sub) * avg_area, 3),
                    "max_distance_km": round(max((c["distance_km"] for c in sub), default=0.0), 2),
                }
            )
        comp = compass(head_bearing)
        caveats = [
            "MOCK spread (real spread.py not loaded): illustrative kinematic heuristic only.",
            "Weather snapshot uses archived daily context, not hourly reanalysis.",
            "Not a forecast; no spotting, suppression, vortices or fuel-moisture calibration.",
        ]
        status = "spread_limited_recently_burned" if ignition_burned else "spread"
        ignition_status = "recently_burned" if ignition_burned else "unburned"
        recent_cells = sum(1 for c in cells if c["burned_recent"])
        return {
            "engine": "mock",
            "engine_mock": True,
            "model_version": "mock_v0",
            "ignition": {
                "lat": round(lat, 5),
                "lon": round(lon, 5),
                "h3_cell": center8,
                "parent_h3": parent6,
                "burned_recent": ignition_burned,
                "ignition_burned": ignition_burned,
                "ignition_status": ignition_status,
                "status": status,
                "burnable": True,
                "low_fuel": ignition_burned,
                "blocked_reason": None,
                "fuel_class": None,
            },
            "date": date,
            "start_hour": int(hour),
            "horizon_hours": float(horizon),
            "weather": {
                "temp_c": round(temp, 1),
                "rh_pct": round(rh, 1),
                "wind_speed_kmh": round(wind_speed, 1),
                "wind_gust_kmh": round(float(ctx.get("wind_gust_kmh", wind_speed) or wind_speed), 1),
                "wind_speed_ms": round(wind_speed / 3.6, 2),
                "wind_gust_ms": round(float(ctx.get("wind_gust_kmh", wind_speed) or wind_speed) / 3.6, 2),
                "wind_from_deg": round(wind_from, 0),
                "wind_toward_deg": round(wind_toward, 0),
                "wind_from_compass": compass(wind_from),
                "wind_toward_compass": compass(wind_toward),
                "rain_mm": round(rain, 2),
                "rain_day_mm": round(rain, 2),
                "rain_30d_mm": round(float(ctx.get("rain30d_mm", rain) or rain), 1),
                "dry_spell_days": int(ctx.get("dry_spell_days", 0) or 0),
                "time_local": f"{date}T{int(hour):02d}:00",
                "time_mode": "mock: archived daily context",
                "source": "mock: archived daily context",
            },
            "burn_mask": {
                "rule": "mock: fh_cell_fire_30d>0 at ignition parent (no mesh-level mask)",
                "window_days": 30,
                "ignition_burned": ignition_burned,
                "n_burned_parents": 1 if ignition_burned else 0,
            },
            "times_h": [t for t in (1, 3, 6, 12, 24) if t <= horizon],
            "cells": cells,
            "summary": {
                "status": status,
                "ignition_status": ignition_status,
                "head_bearing_deg": round(head_bearing, 0),
                "head_compass": comp,
                "wind_toward_deg": round(wind_toward, 0),
                "wind_toward_compass": compass(wind_toward),
                "max_distance_km": round(max_dist, 2),
                "burned_cells": len(burned),
                "burned_area_km2": round(len(burned) * avg_area, 2),
                "total_cells": len(cells),
                "n_cells_in_mesh": len(cells),
                "n_cells_reached": len(burned),
                "n_cells_spread": max(0, len(burned) - 1),
                "n_cells_burned": len(burned),
                "n_cells_burned_recent": recent_cells,
                "n_burned_parents": 1 if ignition_burned else 0,
                "mean_arrival_h": round(float(np.mean([c["arrival_h"] for c in burned])), 2) if burned else 0.0,
                "avg_ros_kmh": round(float(base_ros), 2),
                "isochrones": isochrones,
                "ignition_burned_recent": ignition_burned,
            },
            "caveats": caveats,
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 1),
        }

    # -- real engine -------------------------------------------------------
    def _call_real(
        self,
        lat: float,
        lon: float,
        date: str,
        hour: int,
        horizon: float,
        radius_km: float = 25.0,
    ) -> dict[str, Any]:
        assert self.module is not None
        fn = self.module.simulate_spread
        kwargs: dict[str, Any] = {
            "lat": lat,
            "lon": lon,
            "local_date": date,
            "start_hour": int(hour),
            "horizon_hours": float(horizon),
            "radius_km": float(radius_km),
        }
        accepted = self.signature.parameters if self.signature else {}
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in accepted.values())
        if not has_var_kw:
            kwargs = {k: v for k, v in kwargs.items() if k in accepted}
        return fn(**kwargs)

    def simulate(
        self,
        lat: float,
        lon: float,
        date: str,
        hour: int,
        horizon: float,
        *,
        radius_km: float = 25.0,
        context_provider: Callable[[float, float], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run the real engine when available, else the mock; return normalised JSON."""
        if not self.real:
            return self._mock_spread(lat, lon, date, hour, horizon, context_provider)
        started = time.perf_counter()
        raw = self._call_real(lat, lon, date, hour, horizon, radius_km=radius_km)
        if not isinstance(raw, dict):
            raise RuntimeError(f"simulate_spread returned {type(raw).__name__}, expected dict")
        out = self._normalise_real(raw, lat, lon, date, hour, horizon)
        out["request"] = {
            "lat": round(float(lat), 5),
            "lon": round(float(lon), 5),
            "local_date": date,
            "start_hour": int(hour),
            "horizon_hours": float(horizon),
            "radius_km": float(radius_km),
        }
        out["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
        return out

    def _normalise_real(
        self,
        raw: dict[str, Any],
        lat: float,
        lon: float,
        date: str,
        hour: int,
        horizon: float,
    ) -> dict[str, Any]:
        """Normalise the spread engine's dict into the stable demo response schema.

        The normaliser is deliberately tolerant of key aliases because the spread
        engine is being built in parallel; the exact keys observed on integration are
        recorded in docs/demo_notes.md.
        """
        weather_raw = raw.get("weather") or raw.get("weather_snapshot") or {}
        if not isinstance(weather_raw, dict):
            weather_raw = {}
        summary_raw = raw.get("summary") or raw.get("front_summary") or {}
        if not isinstance(summary_raw, dict):
            summary_raw = {}
        ignition_raw = raw.get("ignition") or {}
        if not isinstance(ignition_raw, dict):
            ignition_raw = {}

        center8 = h3.latlng_to_cell(lat, lon, 8)
        parent6 = h3.latlng_to_cell(lat, lon, 6)
        ignition_burned = bool(
            _first_present(
                ignition_raw,
                ["burned_recent", "burned_recent_30d", "recently_burned", "burned", "ignition_burned"],
                raw.get("ignition_burned_recent", raw.get("ignition_burned_recent_30d", False)),
            )
        )
        ignition = {
            "lat": round(float(_first_present(ignition_raw, ["lat", "latitude"], lat) or lat), 5),
            "lon": round(float(_first_present(ignition_raw, ["lon", "longitude"], lon) or lon), 5),
            "h3_cell": _first_present(ignition_raw, ["h3_cell_res8", "h3_cell", "h3", "cell"], center8),
            "parent_h3": _first_present(ignition_raw, ["parent_h3", "parent_h3_cell", "parent"], parent6),
            "parent_lat": _as_float(ignition_raw.get("parent_lat")),
            "parent_lon": _as_float(ignition_raw.get("parent_lon")),
            "burned_recent": ignition_burned,
            "ignition_burned": ignition_burned,
            "ignition_status": _first_present(
                ignition_raw,
                ["ignition_status", "status"],
                summary_raw.get("ignition_status", "recently_burned" if ignition_burned else "unburned"),
            ),
            "status": _first_present(
                ignition_raw,
                ["status"],
                summary_raw.get("status", "spread_limited_recently_burned" if ignition_burned else "spread"),
            ),
            "burnable": bool(_first_present(ignition_raw, ["burnable", "is_burnable"], True)),
            "low_fuel": bool(_first_present(ignition_raw, ["low_fuel"], ignition_burned)),
            "fuel_class": _first_present(ignition_raw, ["fuel_class", "dominant_landcover"]),
            "blocked_reason": _first_present(ignition_raw, ["blocked_reason", "block_reason"]),
            "dry_spell_days": _as_float(ignition_raw.get("dry_spell_days")),
            "rain_30d_mm": _as_float(ignition_raw.get("rain_30d_mm")),
        }

        speed_raw = _first_present(
            weather_raw, ["wind_speed_kmh", "wind_speed", "wind_speed_10m", "speed_kmh", "speed"]
        )
        gust_raw = _first_present(
            weather_raw, ["wind_gust_kmh", "wind_gust", "wind_gusts_10m", "gust_kmh", "gust"]
        )
        speed_ms = _as_float(_first_present(weather_raw, ["wind_speed_ms", "wind_speed_m_s", "wind_speed_ms_10m"]))
        gust_ms = _as_float(_first_present(weather_raw, ["wind_gust_ms", "wind_gust_m_s", "wind_gusts_ms"]))
        speed_kmh = _as_float(speed_raw)
        gust_kmh = _as_float(gust_raw)
        if speed_kmh is None and speed_ms is not None:
            speed_kmh = speed_ms * 3.6
        if gust_kmh is None and gust_ms is not None:
            gust_kmh = gust_ms * 3.6
        if speed_kmh is None and gust_kmh is not None:
            speed_kmh = gust_kmh
        if gust_kmh is None and speed_kmh is not None:
            gust_kmh = speed_kmh
        wind_from = _first_present(weather_raw, ["wind_from_deg", "wind_from", "wind_direction_deg", "wind_direction"])
        wind_toward = _first_present(weather_raw, ["wind_toward_deg", "wind_toward"])
        if wind_toward is None and wind_from is not None:
            wind_toward = (float(wind_from) + 180.0) % 360.0
        if wind_from is None and wind_toward is not None:
            wind_from = (float(wind_toward) + 180.0) % 360.0
        weather = {
            "temp_c": _as_float(_first_present(weather_raw, ["temp_c", "temperature_c", "temp", "temperature_2m", "temp_mean_c"])),
            "rh_pct": _as_float(_first_present(weather_raw, ["rh_pct", "rh", "relative_humidity", "relative_humidity_2m", "rh_mean"])),
            "wind_speed_kmh": round(speed_kmh, 1) if speed_kmh is not None else None,
            "wind_gust_kmh": round(gust_kmh, 1) if gust_kmh is not None else None,
            "wind_speed_ms": round(speed_ms, 2) if speed_ms is not None else (round(speed_kmh / 3.6, 2) if speed_kmh is not None else None),
            "wind_gust_ms": round(gust_ms, 2) if gust_ms is not None else (round(gust_kmh / 3.6, 2) if gust_kmh is not None else None),
            "wind_from_deg": _as_float(wind_from),
            "wind_toward_deg": _as_float(wind_toward),
            "wind_from_compass": _first_present(weather_raw, ["wind_from_compass"]) or compass(_as_float(wind_from)),
            "wind_toward_compass": _first_present(weather_raw, ["wind_toward_compass"]) or compass(_as_float(wind_toward)),
            "rain_mm": _as_float(_first_present(weather_raw, ["rain_mm", "precip_mm", "precipitation", "precipitation_2m", "rain"])),
            "rain_day_mm": _as_float(_first_present(weather_raw, ["rain_day_mm", "rain_day"])),
            "rain_30d_mm": _as_float(_first_present(weather_raw, ["rain_30d_mm", "rain_30d"])),
            "dry_spell_days": _as_float(_first_present(weather_raw, ["dry_spell_days", "dry_spell"])),
            "time_local": _first_present(weather_raw, ["time_local", "time"]),
            "time_mode": _first_present(weather_raw, ["time_mode"]),
            "grid_lat": _as_float(weather_raw.get("grid_lat")),
            "grid_lon": _as_float(weather_raw.get("grid_lon")),
            "source": _first_present(weather_raw, ["source", "note"], "archived hourly reanalysis (hindsight)"),
        }

        cells_raw = raw.get("cells") or raw.get("spread_cells") or []
        cells: list[dict[str, Any]] = []
        avg_area = float(h3.average_hexagon_area(8, unit="km^2"))
        for item in cells_raw:
            if not isinstance(item, dict):
                continue
            cell = _first_present(item, ["h3_cell", "h3", "cell"])
            clat = _as_float(_first_present(item, ["lat", "latitude"]))
            clon = _as_float(_first_present(item, ["lon", "longitude"]))
            if cell is not None and (clat is None or clon is None):
                try:
                    clat, clon = h3.cell_to_latlng(str(cell))
                except Exception:  # noqa: BLE001
                    continue
            if clat is None or clon is None:
                continue
            ring = _safe_ring(
                _first_present(item, ["ring", "boundary", "geometry", "polygon"]),
                float(clat),
                float(clon),
            )
            arrival = _first_present(item, ["arrival_h", "arrival", "arrival_hours", "time_h"])
            distance = _first_present(item, ["distance_km", "dist_km", "distance"])
            parent = _first_present(item, ["parent_h3", "parent_h3_cell", "parent"])
            if parent is None and cell is not None:
                try:
                    parent = h3.cell_to_parent(str(cell), 6)
                except Exception:  # noqa: BLE001
                    parent = None
            cells.append(
                {
                    "h3_cell": cell,
                    "parent_h3": parent,
                    "lat": round(float(clat), 5),
                    "lon": round(float(clon), 5),
                    "ring": ring,
                    "arrival_h": round(float(arrival), 2) if arrival is not None else None,
                    "distance_km": round(float(distance), 2) if distance is not None else None,
                    "bearing_deg": _as_float(_first_present(item, ["bearing_deg", "bearing"])),
                    "fuel_factor": _as_float(_first_present(item, ["fuel_factor", "fuel"])),
                    "dominant_landcover": _first_present(item, ["dominant_landcover", "fuel_class", "landcover"]),
                    "burnable": bool(_first_present(item, ["burnable", "is_burnable"], True)),
                    "hard_masked": bool(_first_present(item, ["hard_masked"], False)),
                    "burned_recent": bool(
                        _first_present(item, ["burned_recent", "burned_recent_30d", "recently_burned", "burned"], False)
                    ),
                    "low_fuel": bool(_first_present(item, ["low_fuel"], False)),
                    "fuel_effective": _as_float(_first_present(item, ["fuel_effective", "fuel"])),
                    "burn_factor": _as_float(_first_present(item, ["burn_factor"])),
                    "blocked_reason": _first_present(item, ["blocked_reason", "block_reason"]),
                    "is_ignition": bool(_first_present(item, ["is_ignition"], False)),
                    "ros_head_kph": _as_float(_first_present(item, ["ros_head_kph", "ros_kph", "ros"])),
                    "area_km2": _as_float(_first_present(item, ["area_km2", "cell_area_km2"], avg_area)),
                }
            )
        # Reached cells first (arrival ascending); unreached mesh cells last by distance.
        reached = [c for c in cells if c["arrival_h"] is not None]
        unreached = [c for c in cells if c["arrival_h"] is None]
        reached.sort(key=lambda c: (c["arrival_h"], c["distance_km"] if c["distance_km"] is not None else 0.0))
        unreached.sort(key=lambda c: (c["distance_km"] if c["distance_km"] is not None else 0.0))
        cells = reached + unreached

        # Head-fire bearing: preserve an explicit null from the engine for blocked/fuel-limited
        # ignitions; only synthesise a fallback when the field is absent entirely.
        if "head_fire_bearing_deg" in summary_raw:
            head_bearing = summary_raw.get("head_fire_bearing_deg")
        elif "head_bearing_deg" in summary_raw or "head_bearing" in summary_raw:
            head_bearing = _first_present(summary_raw, ["head_bearing_deg", "head_bearing"])
        elif "head_fire_bearing_deg" in raw or "head_bearing_deg" in raw:
            head_bearing = raw.get("head_fire_bearing_deg", raw.get("head_bearing_deg"))
        else:
            head_bearing = None
            burned = [c for c in cells if c["arrival_h"] is not None and c["arrival_h"] <= float(horizon)]
            beyond = [c for c in burned if (c["distance_km"] or 0) > 0.05]
            if beyond:
                farthest = max(beyond, key=lambda c: c["distance_km"] or 0.0)
                head_bearing = bearing_deg(lat, lon, farthest["lat"], farthest["lon"])
        if "head_fire_compass" in summary_raw:
            head_compass = summary_raw.get("head_fire_compass")
        elif "head_compass" in summary_raw:
            head_compass = summary_raw.get("head_compass")
        else:
            head_compass = raw.get("head_compass") or raw.get("head_fire_compass") or compass(head_bearing)
        if head_compass is None and head_bearing is not None:
            head_compass = compass(head_bearing)
        max_dist = _first_present(
            summary_raw, ["max_distance_km", "max_dist_km", "max_distance"]
        )
        if max_dist is None:
            max_dist = raw.get("max_distance_km")
        if max_dist is None:
            max_dist = max((c["distance_km"] or 0.0 for c in cells), default=0.0)
        burned_cells = _first_present(
            summary_raw, ["n_cells_burned", "burned_cells", "n_cells", "cell_count", "cells_burned"]
        )
        if burned_cells is None:
            burned_cells = raw.get("burned_cells", len([c for c in cells if c["arrival_h"] is not None]))
        area = _first_present(
            summary_raw, ["burned_area_km2", "area_burned_km2", "area_km2", "burned_area"]
        )
        if area is None:
            area = raw.get("burned_area_km2")
        if area is None:
            area = sum((c["area_km2"] or avg_area) for c in cells)
        isochrones_raw = _first_present(
            summary_raw, ["isochrones", "front", "arrival_bands"], raw.get("isochrones")
        )
        isochrones: list[dict[str, Any]] = []
        reached_cells = [c for c in cells if c["arrival_h"] is not None]
        if isinstance(isochrones_raw, dict):
            for key, val in isochrones_raw.items():
                if not isinstance(val, dict):
                    continue
                try:
                    iso_hour = int(float(key))
                except (TypeError, ValueError):
                    continue
                if iso_hour > float(horizon):
                    continue
                isochrones.append(
                    {
                        "hour": iso_hour,
                        "cells": int(_first_present(val, ["n_cells", "cells", "count"], 0) or 0),
                        "area_km2": round(float(_first_present(val, ["area_km2", "area"], 0.0) or 0.0), 3),
                        "max_distance_km": round(
                            float(_first_present(val, ["max_distance_km", "max_dist_km"], 0.0) or 0.0), 2
                        ),
                        "head_bearing_deg": _as_float(val.get("head_bearing_deg")),
                        "head_compass": val.get("head_compass"),
                        "n_front": len(val.get("front") or []),
                    }
                )
            isochrones.sort(key=lambda x: x["hour"])
        elif isinstance(isochrones_raw, list):
            for val in isochrones_raw:
                if not isinstance(val, dict):
                    continue
                iso_hour = _as_float(_first_present(val, ["hour", "h", "t"]))
                if iso_hour is None or iso_hour > float(horizon):
                    continue
                isochrones.append(
                    {
                        "hour": int(iso_hour),
                        "cells": int(_first_present(val, ["n_cells", "cells", "count"], 0) or 0),
                        "area_km2": round(float(_first_present(val, ["area_km2", "area"], 0.0) or 0.0), 3),
                        "max_distance_km": round(
                            float(_first_present(val, ["max_distance_km", "max_dist_km"], 0.0) or 0.0), 2
                        ),
                        "head_bearing_deg": _as_float(val.get("head_bearing_deg")),
                        "head_compass": val.get("head_compass"),
                        "n_front": len(val.get("front") or []),
                    }
                )
            isochrones.sort(key=lambda x: x["hour"])
        if not isochrones:
            for t in (1, 3, 6, 12, 24):
                if t > float(horizon):
                    continue
                sub = [c for c in reached_cells if (c["arrival_h"] or 0) <= t]
                isochrones.append(
                    {
                        "hour": t,
                        "cells": len(sub),
                        "area_km2": round(sum((c["area_km2"] or avg_area) for c in sub), 3),
                        "max_distance_km": round(max((c["distance_km"] or 0.0 for c in sub), default=0.0), 2),
                    }
                )

        burn_mask_raw = raw.get("burn_mask") or {}
        if not isinstance(burn_mask_raw, dict):
            burn_mask_raw = {}
        burn_mask = {
            "rule": _first_present(burn_mask_raw, ["rule"], "parent res-6 cells with prior 30-day fire are low-fuel"),
            "window_days": int(_first_present(burn_mask_raw, ["window_days"], 30) or 30),
            "source": _first_present(burn_mask_raw, ["source"]),
            "ignition_burned": bool(_first_present(burn_mask_raw, ["ignition_burned"], ignition["burned_recent"])),
            "n_burned_parents": int(
                _first_present(burn_mask_raw, ["n_burned_parents"], summary_raw.get("n_burned_parents", 0)) or 0
            ),
            "n_burned_parents_in_mesh": len(burn_mask_raw.get("burned_parents_in_mesh") or []),
            "n_mesh_cells_burned_recent": int(burn_mask_raw.get("n_mesh_cells_burned_recent") or 0),
            "n_mesh_cells_burnable": int(burn_mask_raw.get("n_mesh_cells_burnable") or 0),
            "n_mesh_cells_hard_masked": int(burn_mask_raw.get("n_mesh_cells_hard_masked") or 0),
            "effect": _first_present(burn_mask_raw, ["effect"]),
            "hard_mask_rule": _first_present(burn_mask_raw, ["hard_mask_rule"]),
        }

        head_fire_raw = raw.get("head_fire") or {}
        if not isinstance(head_fire_raw, dict):
            head_fire_raw = {}
        head_fire = {
            "h3_cell": _first_present(head_fire_raw, ["h3_cell", "h3"]),
            "lat": _as_float(head_fire_raw.get("lat")),
            "lon": _as_float(head_fire_raw.get("lon")),
            "distance_km": _as_float(head_fire_raw.get("distance_km")),
            "arrival_h": _as_float(head_fire_raw.get("arrival_h")),
            "bearing_deg": _as_float(_first_present(head_fire_raw, ["bearing_deg", "bearing"])),
            "compass": _first_present(head_fire_raw, ["compass", "head_compass"]),
            "farthest_cell_bearing_deg": _as_float(head_fire_raw.get("farthest_cell_bearing_deg")),
            "farthest_cell_compass": _first_present(head_fire_raw, ["farthest_cell_compass"]),
            "path_length": len(head_fire_raw.get("path") or []),
        }

        status_value = _first_present(
            summary_raw, ["status"], raw.get("status", ignition["status"])
        )
        ignition_status = _first_present(
            summary_raw,
            ["ignition_status"],
            raw.get("ignition_status", ignition["ignition_status"]),
        )
        wind_toward_summary = _first_present(
            summary_raw, ["wind_toward_deg", "wind_toward"], weather["wind_toward_deg"]
        )
        n_burned_recent = _first_present(
            summary_raw,
            ["n_cells_burned_recent"],
            sum(1 for c in reached_cells if c["burned_recent"]),
        )
        n_reached = _first_present(
            summary_raw, ["n_cells_reached", "n_cells_spread"], len(reached_cells)
        )

        summary = {
            "status": status_value,
            "ignition_status": ignition_status,
            "head_bearing_deg": round(float(head_bearing), 0) if head_bearing is not None else None,
            "head_compass": head_compass,
            "wind_toward_deg": _as_float(wind_toward_summary),
            "wind_toward_compass": _first_present(
                summary_raw, ["wind_toward_compass"], compass(_as_float(wind_toward_summary))
            ),
            "max_distance_km": round(float(max_dist), 2) if max_dist is not None else None,
            "burned_cells": int(burned_cells) if burned_cells is not None else None,
            "burned_area_km2": round(float(area), 2) if area is not None else None,
            "total_cells": len(cells),
            "n_cells_in_mesh": int(
                _first_present(summary_raw, ["n_cells_in_mesh"], len(cells)) or len(cells)
            ),
            "n_cells_reached": int(n_reached) if n_reached is not None else len(reached_cells),
            "n_cells_spread": int(
                _first_present(summary_raw, ["n_cells_spread"], max(0, len(reached_cells) - 1)) or 0
            ),
            "n_cells_burned": int(burned_cells) if burned_cells is not None else None,
            "n_cells_burned_recent": int(n_burned_recent) if n_burned_recent is not None else 0,
            "n_burned_parents": int(
                _first_present(summary_raw, ["n_burned_parents"], burn_mask["n_burned_parents"]) or 0
            ),
            "mean_arrival_h": _as_float(summary_raw.get("mean_arrival_h")),
            "head_fire_bearing_method": _first_present(
                summary_raw,
                ["head_fire_bearing_method", "bearing_method"],
                "leading-edge distance-weighted mean bearing",
            ),
            "farthest_cell_bearing_deg": _as_float(
                _first_present(
                    summary_raw,
                    ["farthest_cell_bearing_deg", "farthest_bearing_deg"],
                    raw.get("farthest_cell_bearing_deg", head_fire_raw.get("farthest_cell_bearing_deg")),
                )
            ),
            "horizon_hours": float(horizon),
            "isochrones": isochrones,
            "ignition_burned_recent": ignition["burned_recent"],
        }
        caveats = raw.get("caveats") or raw.get("caveat") or []
        if isinstance(caveats, str):
            caveats = [caveats]
        caveats = list(caveats)
        for extra in (
            "Archived reanalysis weather (hindsight), not a forecast.",
            "Unvalidated kinematic spread heuristic; illustrative factors; no suppression/spotting.",
        ):
            if not any(extra.split(";")[0].lower() in str(c).lower() for c in caveats):
                caveats.append(extra)
        return {
            "engine": "real",
            "engine_mock": False,
            "model_version": raw.get("model_version", "h3wildfire.spread"),
            "ignition": ignition,
            "date": date,
            "start_hour": int(hour),
            "horizon_hours": float(horizon),
            "weather": weather,
            "burn_mask": burn_mask,
            "times_h": raw.get("times_h") or [i["hour"] for i in isochrones],
            "summary": summary,
            "head_fire": head_fire,
            "cells": cells,
            "isochrones": isochrones,
            "caveats": caveats,
            "raw_keys": sorted(raw.keys()),
        }
