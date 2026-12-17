"""Hourly 2024 weather loader for the local ignition-to-spread engine.

The raw Open-Meteo ERA5 archive cache already lives under ``data/raw/weather``
(``hourly_2024-*.json``; 81 points on a regular 0.25-degree grid, 8784 hourly
steps in America/Cuiaba local wall time).  This module only reads that cache:
it does **not** call the network.

It provides:
  * ``build_hourly_table``  flatten the raw cache to
    ``data/processed/weather_hourly_2024.parquet`` (compact long table);
  * ``load_hourly_weather`` cached in-memory store with ``(grid, time)`` numpy
    arrays for fast per-cell/per-hour lookups;
  * ``nearest_grid_point``  nearest 0.25-degree grid point;
  * ``weather_at`` / ``weather_series``  dict snapshots for a point/date/hour;
  * ``compass_16`` / ``wind_from_toward``  wind-direction conventions.

Conventions
-----------
* ``time`` is local wall time (America/Cuiaba, UTC-4, no DST) exactly as the
  Open-Meteo payloads encode it (``"2024-09-12T12:00"`` means local noon).
* ``wind_from_deg`` is the meteorological direction the wind blows *from*
  (0 = north, 90 = east).  ``wind_toward_deg = (wind_from_deg + 180) % 360``
  is the direction the wind blows *toward* and the direction a wind-driven
  fire head spreads.
* ``wind_u_ms = -speed * sin(from)`` and ``wind_v_ms = -speed * cos(from)``
  are the eastward/northward wind components (same sign convention as
  ``h3wildfire.weather``).
"""

from __future__ import annotations

import glob
import json
import math
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
YEAR = 2024
TABLE_NAME = f"weather_hourly_{YEAR}.parquet"
EXPECTED_HOURS = 8784  # 2024 is a leap year: 366 days * 24 h
EXPECTED_GRID_POINTS = 81  # 9 x 9 regular grid at 0.25 degrees
GRID_SPACING_DEG = 0.25

#: Open-Meteo hourly variable name -> compact column name.
RAW_TO_COLUMN: dict[str, str] = {
    "temperature_2m": "temperature_c",
    "relative_humidity_2m": "rh_pct",
    "precipitation": "precip_mm",
    "wind_speed_10m": "wind_speed_ms",
    "wind_direction_10m": "wind_from_deg",
    "wind_gusts_10m": "wind_gust_ms",
}
BASE_VARIABLES = ["temperature_c", "rh_pct", "precip_mm", "wind_speed_ms", "wind_from_deg", "wind_gust_ms"]
DERIVED_VARIABLES = ["wind_toward_deg", "wind_u_ms", "wind_v_ms"]
ALL_VARIABLES = BASE_VARIABLES + DERIVED_VARIABLES

#: Column order of the compact parquet table (``wind_u_ms``/``wind_v_ms`` are
#: derived on load to keep the on-disk table smaller).
TABLE_COLUMNS = [
    "time",
    "grid_lat",
    "grid_lon",
    "temperature_c",
    "rh_pct",
    "precip_mm",
    "wind_speed_ms",
    "wind_from_deg",
    "wind_toward_deg",
    "wind_gust_ms",
]

_COMPASS_16 = [
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
]

_EARTH_RADIUS_KM = 6371.0088


# ---------------------------------------------------------------------------
# Small geometry / wind helpers
# ---------------------------------------------------------------------------
def compass_16(deg: float) -> str:
    """Return a 16-point compass label for a bearing in degrees clockwise N."""
    if deg is None or not np.isfinite(deg):
        return ""
    return _COMPASS_16[int(((float(deg) % 360.0) + 11.25) // 22.5) % 16]


def wind_from_toward(from_deg: float) -> tuple[float, float]:
    """Convert a meteorological wind ``from`` direction to ``(from, toward)``.

    Open-Meteo reports the direction the wind blows *from*; a wind-driven fire
    head spreads *toward* ``from + 180`` degrees.
    """
    frm = float(from_deg) % 360.0
    return frm, (frm + 180.0) % 360.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two WGS84 points."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * _EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def _haversine_matrix(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Vectorised haversine distances (km), shape ``(len(lat1), len(lat2))``."""
    p1 = np.deg2rad(lat1)[:, None]
    p2 = np.deg2rad(lat2)[None, :]
    dphi = p2 - p1
    dlam = np.deg2rad(lon2)[None, :] - np.deg2rad(lon1)[:, None]
    a = np.sin(dphi / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * _EARTH_RADIUS_KM * np.arcsin(np.minimum(1.0, np.sqrt(a)))


# ---------------------------------------------------------------------------
# Paths and expected grid
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def default_paths() -> tuple[Path, Path]:
    """Return ``(hourly_parquet_path, raw_weather_dir)`` from the project config.

    Cached: the project config is static, and re-parsing YAML on every lookup
    would add tens of milliseconds to each simulation call.
    """
    from .config import load_config

    cfg = load_config()
    processed = Path(cfg["paths"]["processed"])
    raw_weather = Path(cfg["paths"]["raw_weather"])
    return processed / TABLE_NAME, raw_weather


def expected_grid() -> list[tuple[float, float]]:
    """Expected 0.25-degree weather grid derived from the project config.

    Mirrors ``h3wildfire.weather.weather_grid``: the grid spans the AOI bbox
    snapped outwards to 0.25 degrees.  Used only to detect/reconstruct a
    missing raw chunk; the payload coordinates are authoritative otherwise.
    """
    from .config import load_config

    cfg = load_config()
    min_lon, min_lat, max_lon, max_lat = (float(v) for v in cfg["aoi"]["bbox_wgs84"])
    step = float(cfg["weather"]["grid_resolution_deg"])
    lats = np.round(
        np.arange(np.floor(min_lat / step) * step, np.ceil(max_lat / step) * step + step / 2, step), 4
    )
    lons = np.round(
        np.arange(np.floor(min_lon / step) * step, np.ceil(max_lon / step) * step + step / 2, step), 4
    )
    return [(float(lat), float(lon)) for lat in lats for lon in lons]


# ---------------------------------------------------------------------------
# Build the compact hourly table from the raw Open-Meteo cache
# ---------------------------------------------------------------------------
def _expected_times() -> pd.DatetimeIndex:
    return pd.date_range(f"{YEAR}-01-01 00:00", periods=EXPECTED_HOURS, freq="h")


def _read_raw_cache(raw_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read every 2024 hourly payload and return a long DataFrame + diagnostics."""
    files = sorted(glob.glob(str(raw_dir / f"hourly_{YEAR}-*.json")))
    if not files:
        raise FileNotFoundError(
            f"No {YEAR} hourly weather cache files found in {raw_dir}. "
            "Run scripts/02_download_weather.py (or restore the cache) first."
        )
    expected = _expected_times()
    expected_start = expected[0]
    frames: list[pd.DataFrame] = []
    payload_points = 0
    files_bad: list[str] = []
    for path_str in files:
        path = Path(path_str)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):  # defensive: single-point payload
            payload = [payload]
        if not isinstance(payload, list):
            files_bad.append(path.name)
            continue
        for point in payload:
            hourly = point.get("hourly") or {}
            if "time" not in hourly:
                files_bad.append(path.name)
                continue
            n = len(hourly["time"])
            data: dict[str, Any] = {"time": pd.to_datetime(hourly["time"])}
            for raw_name, col in RAW_TO_COLUMN.items():
                values = hourly.get(raw_name)
                if values is None:
                    values = [np.nan] * n
                data[col] = pd.array(values, dtype="Float64").to_numpy(dtype=float, na_value=np.nan)
            frame = pd.DataFrame(data)
            frame["grid_lat"] = round(float(point["latitude"]), 4)
            frame["grid_lon"] = round(float(point["longitude"]), 4)
            frame = frame.drop_duplicates(subset="time", keep="first")
            frame = frame.set_index("time").reindex(expected)
            frame["grid_lat"] = round(float(point["latitude"]), 4)
            frame["grid_lon"] = round(float(point["longitude"]), 4)
            frames.append(frame.reset_index().rename(columns={"index": "time"}))
            payload_points += 1
    if not frames:
        raise RuntimeError(f"Could not parse any hourly weather data from {raw_dir}")
    raw = pd.concat(frames, ignore_index=True)
    raw = raw.rename(columns={"index": "time"}) if "time" not in raw.columns else raw
    # Reindex above guarantees every point covers the full local year; missing
    # raw chunks simply never produced a frame and are reconstructed below.
    present = set(zip(raw["grid_lat"].round(4), raw["grid_lon"].round(4)))
    expected_pts = expected_grid()
    missing_points = [key for key in expected_pts if (round(key[0], 4), round(key[1], 4)) not in present]
    extra_points = sorted(present - {(round(a, 4), round(b, 4)) for a, b in expected_pts})
    info = {
        "raw_files": len(files),
        "payload_points": payload_points,
        "bad_files": files_bad,
        "missing_grid_points": missing_points,
        "extra_grid_points": extra_points,
        "expected_time_start": expected_start.strftime("%Y-%m-%dT%H:%M"),
        "expected_time_end": expected[-1].strftime("%Y-%m-%dT%H:%M"),
    }
    return raw, info


def _nearest_fill_from_grid(raw: pd.DataFrame, expected_pts: list[tuple[float, float]]) -> pd.DataFrame:
    """Reconstruct entirely missing grid points from the nearest present point."""
    present = raw[["grid_lat", "grid_lon"]].drop_duplicates().to_numpy(dtype=float)
    if present.size == 0:
        return raw
    have = {(round(float(a), 4), round(float(b), 4)) for a, b in present}
    additions: list[pd.DataFrame] = []
    for lat, lon in expected_pts:
        if (round(lat, 4), round(lon, 4)) in have:
            continue
        d = np.hypot((present[:, 0] - lat) * 111.195, (present[:, 1] - lon) * 111.195 * math.cos(math.radians(lat)))
        j = int(np.argmin(d))
        src = raw[(raw["grid_lat"].round(4) == round(float(present[j, 0]), 4)) & (raw["grid_lon"].round(4) == round(float(present[j, 1]), 4))]
        if src.empty:
            continue
        fill = src.copy()
        fill["grid_lat"] = lat
        fill["grid_lon"] = lon
        additions.append(fill)
    if additions:
        raw = pd.concat([raw, *additions], ignore_index=True)
    return raw


def _repair_long(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Repair missing values in the long table (interpolate in time, then NN).

    The current cached ERA5 payloads have no gaps; this is defensive handling
    so that a partially missing cache degrades gracefully instead of producing
    NaN wind or RH in the simulation.
    """
    report: dict[str, int] = {}
    raw = raw.sort_values(["grid_lat", "grid_lon", "time"]).reset_index(drop=True)
    for col in BASE_VARIABLES:
        if col not in raw.columns:
            raw[col] = np.nan
        missing = raw[col].isna()
        n_missing = int(missing.sum())
        if n_missing == 0:
            continue
        report[col] = n_missing
        # 1) temporal interpolation within each grid point
        raw[col] = raw.groupby(["grid_lat", "grid_lon"], sort=False)[col].transform(
            lambda s: s.interpolate(method="linear", limit_direction="both")
        )
        # 2) if a whole point is still NaN, borrow the nearest point with data
        still = raw[col].isna()
        if still.any():
            present_keys = (
                raw.loc[~still, ["grid_lat", "grid_lon"]].drop_duplicates().to_numpy(dtype=float)
            )
            for key in raw.loc[still, ["grid_lat", "grid_lon"]].drop_duplicates().to_numpy(dtype=float):
                if present_keys.size == 0:
                    break
                d = np.hypot(
                    (present_keys[:, 0] - key[0]) * 111.195,
                    (present_keys[:, 1] - key[1]) * 111.195 * math.cos(math.radians(key[0])),
                )
                j = int(np.argmin(d))
                mask = (raw["grid_lat"].round(4) == round(float(key[0]), 4)) & (
                    raw["grid_lon"].round(4) == round(float(key[1]), 4)
                )
                src = raw[
                    (raw["grid_lat"].round(4) == round(float(present_keys[j, 0]), 4))
                    & (raw["grid_lon"].round(4) == round(float(present_keys[j, 1]), 4))
                ]
                if src.empty:
                    continue
                raw.loc[mask, col] = src[col].to_numpy()
        # 3) last resort: global median
        if raw[col].isna().any():
            raw[col] = raw[col].fillna(float(raw[col].median()))
    return raw, report


def _add_wind_derivations(df: pd.DataFrame) -> pd.DataFrame:
    """Add wind-toward, -u and -v columns from speed and from-direction."""
    frm = df["wind_from_deg"].to_numpy(dtype=float)
    speed = df["wind_speed_ms"].to_numpy(dtype=float)
    df["wind_toward_deg"] = (frm + 180.0) % 360.0
    theta = np.deg2rad(frm)
    df["wind_u_ms"] = -speed * np.sin(theta)
    df["wind_v_ms"] = -speed * np.cos(theta)
    return df


def build_hourly_table(
    raw_dir: str | Path | None = None,
    out_path: str | Path | None = None,
    force: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """Build (and save) the compact 2024 hourly weather table from raw cache.

    Parameters
    ----------
    raw_dir:
        Directory with ``hourly_2024-*.json`` payloads; defaults to the project
        config's raw weather directory.
    out_path:
        Destination parquet; defaults to
        ``data/processed/weather_hourly_2024.parquet``.
    force:
        Rebuild even when the parquet already exists.
    """
    default_out, default_raw = default_paths()
    raw_dir = Path(raw_dir) if raw_dir is not None else default_raw
    out_path = Path(out_path) if out_path is not None else default_out
    if out_path.exists() and not force:
        df = pd.read_parquet(out_path)
        if verbose:
            print(f"Hourly weather table already exists: {out_path} ({len(df):,} rows)")
        return df

    raw, info = _read_raw_cache(raw_dir)
    raw = _nearest_fill_from_grid(raw, expected_grid())
    raw, repair_report = _repair_long(raw)
    raw = _add_wind_derivations(raw)

    # Round and dtype for a compact, deterministic table.
    raw["time"] = pd.to_datetime(raw["time"])
    raw["grid_lat"] = raw["grid_lat"].astype("float32")
    raw["grid_lon"] = raw["grid_lon"].astype("float32")
    raw["temperature_c"] = raw["temperature_c"].astype("float32")
    raw["rh_pct"] = np.clip(np.rint(raw["rh_pct"].to_numpy(dtype=float)), 0, 100).astype("int16")
    raw["precip_mm"] = np.clip(raw["precip_mm"].to_numpy(dtype=float), 0.0, None).astype("float32")
    raw["wind_speed_ms"] = raw["wind_speed_ms"].astype("float32")
    raw["wind_from_deg"] = raw["wind_from_deg"].astype("float32") % 360.0
    raw["wind_toward_deg"] = raw["wind_toward_deg"].astype("float32") % 360.0
    raw["wind_gust_ms"] = raw["wind_gust_ms"].astype("float32")

    table = raw[TABLE_COLUMNS].sort_values(["grid_lat", "grid_lon", "time"]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_path, index=False)

    n_points = table[["grid_lat", "grid_lon"]].drop_duplicates().shape[0]
    n_hours = table["time"].nunique()
    if verbose:
        print(f"Wrote {len(table):,} hourly rows to {out_path}")
        print(
            f"  grid points={n_points} (expected {EXPECTED_GRID_POINTS}), "
            f"hours={n_hours} (expected {EXPECTED_HOURS}), "
            f"time={table['time'].min():%Y-%m-%dT%H:%M} .. {table['time'].max():%Y-%m-%dT%H:%M}"
        )
        print(f"  raw files={info['raw_files']}, payload points={info['payload_points']}")
        if info["missing_grid_points"]:
            print(f"  reconstructed missing grid points: {info['missing_grid_points']}")
        if info["extra_grid_points"]:
            print(f"  extra grid points kept: {info['extra_grid_points']}")
        if repair_report:
            print(f"  repaired missing values: {repair_report}")
        else:
            print("  repaired missing values: none")
        print(f"  file size: {out_path.stat().st_size / 1e6:.2f} MB")
    return table


# ---------------------------------------------------------------------------
# In-memory store
# ---------------------------------------------------------------------------
@dataclass
class HourlyWeatherStore:
    """Read-only in-memory view of the 2024 hourly weather table.

    Arrays are shaped ``(n_grid, n_hours)`` and indexed by the sorted grid
    point order (``grid_lats``, ``grid_lons``) and the local wall-clock hour
    index (``times``).
    """

    path: Path
    times: pd.DatetimeIndex
    grid_lats: np.ndarray
    grid_lons: np.ndarray
    variables: dict[str, np.ndarray] = field(default_factory=dict)
    n_repaired: int = 0
    n_missing_points: int = 0

    # -- grid lookup -------------------------------------------------------
    def nearest_grid_index(self, lat: float, lon: float) -> int:
        """Index of the nearest 0.25-degree grid point (equirectangular)."""
        lat = float(lat)
        lon = float(lon)
        dlat = (self.grid_lats.astype(float) - lat) * 111.195
        dlon = (self.grid_lons.astype(float) - lon) * 111.195 * math.cos(math.radians(lat))
        return int(np.argmin(dlat * dlat + dlon * dlon))

    def nearest_grid_indices(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Vectorised nearest-grid lookup for arrays of points."""
        lat_a = np.asarray(lat, dtype=float)
        lon_a = np.asarray(lon, dtype=float)
        gl = self.grid_lats.astype(float)[None, :]
        gn = self.grid_lons.astype(float)[None, :]
        dlat = (gl - lat_a[:, None]) * 111.195
        dlon = (gn - lon_a[:, None]) * 111.195 * np.cos(np.deg2rad(lat_a))[:, None]
        return np.argmin(dlat * dlat + dlon * dlon, axis=1)

    def nearest_grid_point(self, lat: float, lon: float) -> dict[str, float]:
        """Nearest grid point coordinates and great-circle distance (km)."""
        idx = self.nearest_grid_index(lat, lon)
        glat = float(self.grid_lats[idx])
        glon = float(self.grid_lons[idx])
        return {
            "grid_lat": round(glat, 4),
            "grid_lon": round(glon, 4),
            "grid_index": idx,
            "distance_km": round(haversine_km(float(lat), float(lon), glat, glon), 2),
        }

    # -- time lookup -------------------------------------------------------
    def _t0(self) -> pd.Timestamp:
        return self.times[0]

    def time_index(self, local_date: str | pd.Timestamp, hour: int) -> int:
        """Row index for a local date + hour; raises ValueError when out of range."""
        hour = int(hour)
        if not 0 <= hour <= 23:
            raise ValueError(f"hour must be in 0..23, got {hour}")
        day = pd.Timestamp(local_date).normalize()
        days = int((day - self._t0()).days)
        n_days = len(self.times) // 24
        if days < 0 or days >= n_days:
            raise ValueError(
                f"local_date {day:%Y-%m-%d} is outside the hourly weather table "
                f"({self._t0():%Y-%m-%d} .. {self.times[-1]:%Y-%m-%d}); only {YEAR} is available"
            )
        return days * 24 + hour

    def daily_rain_by_grid(self, local_date: str | pd.Timestamp) -> np.ndarray:
        """Total precipitation (mm) on a local date for every grid point."""
        day = pd.Timestamp(local_date).normalize()
        base = self.time_index(day, 0)
        end = min(base + 24, self.n_hours)
        return self.variables["precip_mm"][:, base:end].sum(axis=1)

    # -- extraction --------------------------------------------------------
    def _scalar(self, var: str, grid_idx: int, time_idx: int) -> float:
        return float(self.variables[var][grid_idx, time_idx])

    def snapshot(self, lat: float, lon: float, local_date: str, hour: int) -> dict[str, Any]:
        """Weather snapshot for one point, local date and hour."""
        hour = int(hour)
        t_idx = self.time_index(local_date, hour)
        grid = self.nearest_grid_point(lat, lon)
        g = int(grid["grid_index"])
        rain_day = float(
            self.variables["precip_mm"][g, self.time_index(local_date, 0) : self.time_index(local_date, 0) + 24].sum()
        )
        wind_from = self._scalar("wind_from_deg", g, t_idx)
        wind_toward = self._scalar("wind_toward_deg", g, t_idx)
        return {
            "time_local": self.times[t_idx].strftime("%Y-%m-%dT%H:%M"),
            "local_date": pd.Timestamp(local_date).strftime("%Y-%m-%d"),
            "hour": hour,
            "grid_lat": grid["grid_lat"],
            "grid_lon": grid["grid_lon"],
            "grid_distance_km": grid["distance_km"],
            "temperature_c": round(self._scalar("temperature_c", g, t_idx), 1),
            "rh_pct": round(self._scalar("rh_pct", g, t_idx), 1),
            "rain_mm": round(self._scalar("precip_mm", g, t_idx), 2),
            "rain_day_mm": round(rain_day, 2),
            "wind_speed_ms": round(self._scalar("wind_speed_ms", g, t_idx), 2),
            "wind_gust_ms": round(self._scalar("wind_gust_ms", g, t_idx), 2),
            "wind_from_deg": round(wind_from, 1),
            "wind_toward_deg": round(wind_toward, 1),
            "wind_from_compass": compass_16(wind_from),
            "wind_toward_compass": compass_16(wind_toward),
        }

    def series(
        self,
        lat: float,
        lon: float,
        local_date: str,
        start_hour: int,
        n_hours: int = 25,
    ) -> list[dict[str, Any]]:
        """Hourly weather series starting at ``local_date``/``start_hour``.

        Returns ``n_hours`` entries (hour offsets ``0 .. n_hours-1``).  If the
        series runs past the end of the cached year the last cached hour is
        repeated and ``clamped`` is set to ``True`` on those entries.
        """
        base = self.time_index(local_date, start_hour)
        grid = self.nearest_grid_point(lat, lon)
        g = int(grid["grid_index"])
        rows: list[dict[str, Any]] = []
        n_time = len(self.times)
        for off in range(int(n_hours)):
            raw_idx = base + off
            t_idx = min(raw_idx, n_time - 1)
            wf = self._scalar("wind_from_deg", g, t_idx)
            wt = self._scalar("wind_toward_deg", g, t_idx)
            rows.append(
                {
                    "hour_offset": off,
                    "local_time": self.times[t_idx].strftime("%Y-%m-%dT%H:%M"),
                    "clamped": raw_idx > n_time - 1,
                    "temperature_c": round(self._scalar("temperature_c", g, t_idx), 1),
                    "rh_pct": round(self._scalar("rh_pct", g, t_idx), 1),
                    "rain_mm": round(self._scalar("precip_mm", g, t_idx), 2),
                    "wind_speed_ms": round(self._scalar("wind_speed_ms", g, t_idx), 2),
                    "wind_gust_ms": round(self._scalar("wind_gust_ms", g, t_idx), 2),
                    "wind_from_deg": round(wf, 1),
                    "wind_toward_deg": round(wt, 1),
                    "wind_from_compass": compass_16(wf),
                    "wind_toward_compass": compass_16(wt),
                }
            )
        return rows

    def matrix_for_cells(
        self,
        grid_indices: np.ndarray,
        local_date: str,
        start_hour: int,
        horizon_hours: int,
    ) -> tuple[dict[str, np.ndarray], np.ndarray, int]:
        """Extract hourly weather for many cells over ``0..horizon_hours``.

        Returns ``(arrays, time_indices, clamped_hours)`` where each array has
        shape ``(n_cells, horizon_hours + 1)`` and is indexed by hour offset.
        """
        g = np.asarray(grid_indices, dtype=int)
        base = self.time_index(local_date, start_hour)
        offsets = np.arange(int(horizon_hours) + 1)
        raw_idx = base + offsets
        n_time = len(self.times)
        t_idx = np.minimum(raw_idx, n_time - 1)
        clamped = int(np.sum(raw_idx > n_time - 1))
        wanted = ["temperature_c", "rh_pct", "precip_mm", "wind_speed_ms", "wind_gust_ms", "wind_from_deg", "wind_toward_deg"]
        arrays = {var: self.variables[var][np.ix_(g, t_idx)].astype(np.float64) for var in wanted}
        return arrays, t_idx, clamped

    @property
    def n_hours(self) -> int:
        return len(self.times)

    @property
    def n_grid(self) -> int:
        return len(self.grid_lats)


# ---------------------------------------------------------------------------
# Loading / caching
# ---------------------------------------------------------------------------
_STORE_LOCK = threading.Lock()
_STORE: HourlyWeatherStore | None = None
_STORE_PATH: Path | None = None


def _repair_matrix(arr: np.ndarray, grid_lats: np.ndarray, grid_lons: np.ndarray) -> tuple[np.ndarray, int]:
    """Repair NaNs in a ``(grid, time)`` array: time interpolate, then NN grid."""
    n_missing = int(np.isnan(arr).sum())
    if n_missing == 0:
        return arr.astype(np.float32), 0
    out = arr.astype(np.float64, copy=True)
    # Whole-row gaps: copy the nearest grid point that has data.
    row_has = ~np.isnan(out).all(axis=1)
    if not row_has.any():
        raise ValueError("hourly weather table has no finite values at all")
    for i in np.flatnonzero(~row_has):
        d = np.hypot(
            (grid_lats - grid_lats[i]) * 111.195,
            (grid_lons - grid_lons[i]) * 111.195 * math.cos(math.radians(float(grid_lats[i]))),
        )
        d[~row_has] = np.inf
        out[i] = out[int(np.argmin(d))]
    # Remaining sporadic gaps: interpolate along time (columns).
    frame = pd.DataFrame(out.T)  # time x grid
    frame = frame.interpolate(method="linear", limit_direction="both")
    out = frame.to_numpy(dtype=np.float64).T
    out = np.where(np.isnan(out), np.nanmedian(out), out)
    return out.astype(np.float32), n_missing


def _store_from_parquet(path: Path) -> HourlyWeatherStore:
    """Load the compact parquet into a fast ``(grid, time)`` array store."""
    df = pd.read_parquet(path)
    missing_cols = [c for c in TABLE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"hourly weather table {path} is missing columns: {missing_cols}")
    df["time"] = pd.to_datetime(df["time"])
    expected = _expected_times()
    if len(df["time"].unique()) != len(expected):
        # Tolerate a partially populated table: align on the expected year index.
        pass
    grids = (
        df[["grid_lat", "grid_lon"]]
        .round(4)
        .drop_duplicates()
        .sort_values(["grid_lat", "grid_lon"])
        .reset_index(drop=True)
    )
    grids["_gidx"] = np.arange(len(grids))
    merged = df.merge(grids, on=["grid_lat", "grid_lon"], how="left")
    gidx = merged["_gidx"].to_numpy(dtype=int)
    t0 = expected[0]
    tidx = ((merged["time"] - t0).dt.total_seconds() / 3600.0).round().astype(int).to_numpy()
    valid = (gidx >= 0) & (tidx >= 0) & (tidx < len(expected))
    n_grid, n_time = len(grids), len(expected)
    raw: dict[str, np.ndarray] = {}
    n_repaired = 0
    for col in BASE_VARIABLES:
        arr = np.full((n_grid, n_time), np.nan, dtype=np.float32)
        arr[gidx[valid], tidx[valid]] = merged[col].to_numpy(dtype=np.float32)[valid]
        raw[col], repaired = _repair_matrix(arr, grids["grid_lat"].to_numpy(), grids["grid_lon"].to_numpy())
        n_repaired += repaired
    # Derive wind-toward and components from repaired speed/from so that all
    # derived fields stay internally consistent even after gap filling.
    speed = raw["wind_speed_ms"].astype(np.float64)
    frm = raw["wind_from_deg"].astype(np.float64)
    theta = np.deg2rad(frm)
    variables = {
        "temperature_c": raw["temperature_c"],
        "rh_pct": raw["rh_pct"],
        "precip_mm": np.clip(raw["precip_mm"], 0.0, None),
        "wind_speed_ms": speed.astype(np.float32),
        "wind_gust_ms": raw["wind_gust_ms"],
        "wind_from_deg": (frm % 360.0).astype(np.float32),
        "wind_toward_deg": ((frm + 180.0) % 360.0).astype(np.float32),
        "wind_u_ms": (-speed * np.sin(theta)).astype(np.float32),
        "wind_v_ms": (-speed * np.cos(theta)).astype(np.float32),
    }
    return HourlyWeatherStore(
        path=path,
        times=expected,
        grid_lats=grids["grid_lat"].to_numpy(dtype=np.float32),
        grid_lons=grids["grid_lon"].to_numpy(dtype=np.float32),
        variables=variables,
        n_repaired=n_repaired,
        n_missing_points=0,
    )


def load_hourly_weather(
    path: str | Path | None = None,
    rebuild: bool = False,
) -> HourlyWeatherStore:
    """Load (and cache) the 2024 hourly weather store.

    Builds ``data/processed/weather_hourly_2024.parquet`` from the raw cache on
    first use if it is missing.  The returned store is read-only and safe to
    share across threads; ``simulate_spread`` only reads from it.
    """
    global _STORE, _STORE_PATH
    with _STORE_LOCK:
        # Fast path: the default cached store is already loaded (avoids the
        # config/path resolution on every weather lookup inside simulate_spread).
        if _STORE is not None and not rebuild and path is None:
            return _STORE
        target = Path(path) if path is not None else default_paths()[0]
        if _STORE is not None and not rebuild and _STORE_PATH == target:
            return _STORE
        if rebuild or not target.exists():
            build_hourly_table(out_path=target, force=rebuild, verbose=False)
        store = _store_from_parquet(target)
        _STORE = store
        _STORE_PATH = target
        return store


def warm_up() -> HourlyWeatherStore:
    """Preload the hourly weather store (call once from a long-running server)."""
    return load_hourly_weather()


# ---------------------------------------------------------------------------
# Module-level convenience API
# ---------------------------------------------------------------------------
def nearest_grid_point(lat: float, lon: float) -> dict[str, float]:
    """Nearest 0.25-degree grid point for a WGS84 coordinate."""
    return load_hourly_weather().nearest_grid_point(lat, lon)


def weather_at(lat: float, lon: float, local_date: str, hour: int) -> dict[str, Any]:
    """Weather snapshot (wind, gust, RH, temperature, rain) for a point/hour."""
    return load_hourly_weather().snapshot(lat, lon, local_date, hour)


def weather_series(
    lat: float,
    lon: float,
    local_date: str,
    start_hour: int,
    n_hours: int = 25,
) -> list[dict[str, Any]]:
    """Hourly weather series for a point from ``start_hour`` for ``n_hours``."""
    return load_hourly_weather().series(lat, lon, local_date, start_hour, n_hours=n_hours)


def main() -> None:
    """Build the table (if needed) and print a sample lookup."""
    import argparse

    parser = argparse.ArgumentParser(description="Build/load the 2024 hourly weather table.")
    parser.add_argument("--force", action="store_true", help="Rebuild the parquet from raw cache.")
    parser.add_argument("--lat", type=float, default=-16.000942)
    parser.add_argument("--lon", type=float, default=-55.958639)
    parser.add_argument("--date", default="2024-09-12")
    parser.add_argument("--hour", type=int, default=12)
    args = parser.parse_args()

    build_hourly_table(force=args.force)
    store = load_hourly_weather(rebuild=args.force)
    print(f"Loaded store: {store.n_grid} grid points x {store.n_hours} hours; repaired={store.n_repaired}")
    print(f"Nearest grid point: {store.nearest_grid_point(args.lat, args.lon)}")
    snap = weather_at(args.lat, args.lon, args.date, args.hour)
    print(f"Snapshot {args.date} {args.hour:02d}:00: {json.dumps(snap, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
