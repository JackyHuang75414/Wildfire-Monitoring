"""Fetch Open-Meteo weather and build daily cell-level weather features."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests


def weather_grid(cfg: dict[str, Any]) -> pd.DataFrame:
    """Regular lat/lon weather grid covering the AOI."""
    min_lon, min_lat, max_lon, max_lat = cfg["aoi"]["bbox_wgs84"]
    step = float(cfg["weather"]["grid_resolution_deg"])
    lats = np.arange(np.floor(min_lat / step) * step, np.ceil(max_lat / step) * step + step / 2, step)
    lons = np.arange(np.floor(min_lon / step) * step, np.ceil(max_lon / step) * step + step / 2, step)
    lats = np.round(lats, 4)
    lons = np.round(lons, 4)
    rows = []
    for lat in lats:
        for lon in lons:
            rows.append({"grid_id": f"{lat:.3f}_{lon:.3f}", "grid_lat": float(lat), "grid_lon": float(lon)})
    return pd.DataFrame(rows)


def _fetch_chunk(
    grid: pd.DataFrame,
    start_date: str,
    end_date: str,
    cfg: dict[str, Any],
    cache_dir: Path,
    force: bool = False,
) -> list[dict[str, Any]]:
    cache_path = cache_dir / f"hourly_{start_date}_{end_date}_{len(grid)}pts_{grid['grid_lat'].iloc[0]}_{grid['grid_lon'].iloc[0]}.json"
    if cache_path.exists() and not force:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    params = {
        "latitude": ",".join(f"{v:.4f}" for v in grid["grid_lat"]),
        "longitude": ",".join(f"{v:.4f}" for v in grid["grid_lon"]),
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(cfg["weather"]["hourly_variables"]),
        "timezone": cfg["time"]["timezone"],
        "models": "era5",
        "wind_speed_unit": "ms",
        "temperature_unit": "celsius",
        "precipitation_unit": "mm",
    }
    last_error = None
    for attempt in range(7):
        try:
            r = requests.get(cfg["weather"]["archive_url"], params=params, timeout=180)
            if r.status_code == 429:
                # Open-Meteo enforces per-minute limits. Honour Retry-After and
                # back off generously instead of burning through the quota.
                retry_after = r.headers.get("Retry-After")
                wait = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else 30 * (attempt + 1)
                print(f"429 for {start_date} {grid['grid_lat'].iloc[0]}: waiting {wait:.0f}s")
                time.sleep(min(wait, 180))
                last_error = RuntimeError("429 Too Many Requests")
                continue
            r.raise_for_status()
            payload = r.json()
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(payload), encoding="utf-8")
            time.sleep(10)  # pace successful requests
            return payload
        except Exception as exc:  # network / rate limit
            last_error = exc
            time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"Weather request failed after retries: {last_error}")


def download_hourly(cfg: dict[str, Any], force: bool = False) -> None:
    """Cache raw hourly JSON responses (one file per year/chunk)."""
    grid = weather_grid(cfg)
    raw_dir = Path(cfg["paths"]["raw_weather"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    years = range(int(cfg["time"]["history_start"][:4]), int(cfg["time"]["test_end"][:4]) + 1)
    # Nine points per request keeps each JSON response comfortably small.
    chunk_size = 9
    for year in years:
        for start in range(0, len(grid), chunk_size):
            chunk = grid.iloc[start : start + chunk_size]
            start_date = f"{year}-01-01"
            end_date = f"{year}-12-31"
            payload = _fetch_chunk(chunk, start_date, end_date, cfg, raw_dir, force=force)
            print(f"cached {year} {start:02d}-{start + len(chunk) - 1:02d} ({len(payload)} points)", flush=True)


def _hourly_to_daily(payload: list[dict[str, Any]]) -> pd.DataFrame:
    frames = []
    for point in payload:
        lat, lon = point["latitude"], point["longitude"]
        df = pd.DataFrame(point["hourly"])
        df["time"] = pd.to_datetime(df["time"])
        df["date"] = df["time"].dt.normalize()
        # Vector components of the meteorological wind (speed/direction).
        theta = np.deg2rad(df["wind_direction_10m"].astype(float))
        speed = df["wind_speed_10m"].astype(float)
        df["wind_u"] = -speed * np.sin(theta)  # positive toward east
        df["wind_v"] = -speed * np.cos(theta)  # positive toward north
        g = df.groupby("date", sort=True)
        daily = pd.DataFrame(
            {
                "weather_grid_lat": lat,
                "weather_grid_lon": lon,
                "wx_temp_mean": g["temperature_2m"].mean(),
                "wx_temp_max": g["temperature_2m"].max(),
                "wx_temp_min": g["temperature_2m"].min(),
                "wx_rh_mean": g["relative_humidity_2m"].mean(),
                "wx_rh_min": g["relative_humidity_2m"].min(),
                "wx_rain_sum": g["precipitation"].sum(),
                "wx_wind_speed_mean": g["wind_speed_10m"].mean(),
                "wx_wind_speed_max": g["wind_speed_10m"].max(),
                "wx_wind_gust_max": g["wind_gusts_10m"].max(),
                "wx_wind_u_mean": g["wind_u"].mean(),
                "wx_wind_v_mean": g["wind_v"].mean(),
            }
        ).reset_index()
        frames.append(daily)
    return pd.concat(frames, ignore_index=True)


def _add_sequence_features(out: pd.DataFrame) -> pd.DataFrame:
    """Add rainfall/dry-spell/seasonal features across the full time series.

    Rolling features must be computed after concatenating all cached years, not
    inside a single year, otherwise early-January values ignore late-December
    rainfall from the previous year.
    """
    out = out.sort_values(["weather_grid_lat", "weather_grid_lon", "date"]).reset_index(drop=True)
    grouped = out.groupby(["weather_grid_lat", "weather_grid_lon"], sort=False)["wx_rain_sum"]
    out["wx_rain_7d_sum"] = grouped.rolling(7, min_periods=1).sum().reset_index(level=[0, 1], drop=True).values
    out["wx_rain_30d_sum"] = grouped.rolling(30, min_periods=1).sum().reset_index(level=[0, 1], drop=True).values
    out["wx_rain_60d_sum"] = grouped.rolling(60, min_periods=1).sum().reset_index(level=[0, 1], drop=True).values
    out["wx_rain_90d_sum"] = grouped.rolling(90, min_periods=1).sum().reset_index(level=[0, 1], drop=True).values

    def _dry_spell(values: np.ndarray, threshold: float = 1.0) -> np.ndarray:
        result = np.zeros(len(values), dtype=np.int16)
        streak = 0
        for i, value in enumerate(values):
            streak = streak + 1 if value < threshold else 0
            result[i] = streak
        return result

    out["wx_dry_spell_days"] = out.groupby(
        ["weather_grid_lat", "weather_grid_lon"], sort=False
    )["wx_rain_sum"].transform(lambda s: _dry_spell(s.to_numpy())).astype("int16")
    doy = out["date"].dt.dayofyear.astype(float)
    out["wx_season_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["wx_season_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return out


def build_grid_daily(cfg: dict[str, Any], force: bool = False) -> pd.DataFrame:
    """Parse cached hourly weather into a grid-day feature table."""
    grid = weather_grid(cfg)
    raw_dir = Path(cfg["paths"]["raw_weather"])
    years = range(int(cfg["time"]["history_start"][:4]), int(cfg["time"]["test_end"][:4]) + 1)
    frames = []
    for year in years:
        for start in range(0, len(grid), 9):
            chunk = grid.iloc[start : start + 9]
            cache_path = raw_dir / f"hourly_{year}-01-01_{year}-12-31_{len(chunk)}pts_{chunk['grid_lat'].iloc[0]}_{chunk['grid_lon'].iloc[0]}.json"
            if not cache_path.exists():
                _fetch_chunk(chunk, f"{year}-01-01", f"{year}-12-31", cfg, raw_dir, force=force)
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            frames.append(_hourly_to_daily(payload))
    grid_daily = _add_sequence_features(pd.concat(frames, ignore_index=True))
    out_path = Path(cfg["paths"]["interim"]) / "weather_grid_daily.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid_daily.to_parquet(out_path, index=False)
    print(f"Wrote {len(grid_daily):,} grid-days to {out_path}")
    return grid_daily


def _nearest_weather_grid(cells: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    """Assign each H3 cell to the nearest regular weather grid point."""
    # Local tangent-plane approximation is adequate for choosing a 0.25-degree
    # weather cell inside a 2-degree study area.
    lat0 = float(cells["lat"].mean())
    cell_x = cells["lon"].to_numpy() * np.cos(np.deg2rad(lat0))
    cell_y = cells["lat"].to_numpy()
    grid_x = grid["grid_lon"].to_numpy() * np.cos(np.deg2rad(lat0))
    grid_y = grid["grid_lat"].to_numpy()
    dist = (cell_x[:, None] - grid_x[None, :]) ** 2 + (cell_y[:, None] - grid_y[None, :]) ** 2
    idx = dist.argmin(axis=1)
    assignment = cells[["h3_cell", "lat", "lon"]].copy()
    assignment["weather_grid_lat"] = grid["grid_lat"].to_numpy()[idx]
    assignment["weather_grid_lon"] = grid["grid_lon"].to_numpy()[idx]
    return assignment


def build_cell_daily(cfg: dict[str, Any], grid_daily: pd.DataFrame | None = None) -> pd.DataFrame:
    """Assign daily weather to H3 cells and save the target-period table."""
    from .grid import load_or_build_cells

    if grid_daily is None:
        grid_daily = pd.read_parquet(Path(cfg["paths"]["interim"]) / "weather_grid_daily.parquet")
    cells = load_or_build_cells(cfg)
    grid = weather_grid(cfg)
    assignment = _nearest_weather_grid(cells, grid)
    weather_cols = [c for c in grid_daily.columns if c.startswith("wx_")]
    target = grid_daily[["date", "weather_grid_lat", "weather_grid_lon", *weather_cols]]
    start = pd.Timestamp(cfg["time"]["train_start"])
    end = pd.Timestamp(cfg["time"]["test_end"])
    target = target[(target["date"] >= start) & (target["date"] <= end)]
    # Cross join assignment × dates then inner join weather; keeps only cells
    # and target dates required by the model.
    dates = pd.DataFrame({"date": pd.date_range(start, end, freq="D")})
    keys = assignment.merge(dates, how="cross")
    out = keys.merge(
        target,
        on=["date", "weather_grid_lat", "weather_grid_lon"],
        how="left",
        validate="many_to_one",
    )
    # Standardize date/variable types for parquet and downstream joins.
    out["local_date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out = out.drop(columns=["date"])
    out_path = Path(cfg["paths"]["processed"]) / "weather_cell_day.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    print(f"Wrote {len(out):,} cell-days to {out_path}")
    print("Missing weather values:", int(out[weather_cols].isna().sum().sum()))
    return out


def main(cfg: dict[str, Any], force: bool = False) -> None:
    download_hourly(cfg, force=force)
    grid_daily = build_grid_daily(cfg, force=force)
    build_cell_daily(cfg, grid_daily=grid_daily)
