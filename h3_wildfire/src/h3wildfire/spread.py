"""Local H3 res-8 ignition-to-spread simulation engine (feasibility prototype).

Given a user ignition point (lat/lon), local date and start hour, this module
grows a fire on a fine H3 resolution-8 local mesh (default 25 km radius around
the ignition cell) using hourly 2024 weather, parent res-6 static fuel /
terrain / road / built-up priors and a parent-level recent-burn mask, then
reports arrival times, isochrones, head-fire direction and a summary.

The model is a deliberately simple, **uncalibrated, process-inspired kinematic
heuristic** -- not a validated fire-spread model.  Its purpose is a physically
plausible, interactive demonstration of *direction* and *trend* (1/3/6/12/24 h)
and of the recently-burned fuel rule.  Accuracy is not the claim.

Public API
----------
``simulate_spread(lat, lon, local_date, start_hour, horizon_hours=24, ...)``
    Run a simulation and return a JSON-serialisable dict (see ``simulate_spread``).

``warm_up()``
    Preload/read-only caches (call once at demo-server start-up).

Model in brief (see ``docs/spread_notes.md`` for the full derivation)
---------------------------------------------------------------------
For each directed edge ``i -> j`` (res-8 neighbour cells, destination ``j``),
at the departure hour ``h`` (the integer hour of the fire's arrival at ``i``):

    ROS_ij(h) = ROS_REF * F_j * M_j(h) * W_j(h) * D_ij(h) * S_ij * R_j * B_j

    F_j  fuel suitability from parent WorldCover fractions
         (grass 1.0, shrub 0.85, crop 0.60, tree 0.55, wetland 0.30, ...)
    M_j  moisture damping = RH factor * daily-rain factor * dry-spell factor
         * 30-day-rain factor
    W_j  wind-speed factor from 0.8*speed + 0.2*gust
    D_ij wind-alignment factor = 1 + 0.8*cos(bearing(i->j) - wind_toward_j(h))
    S_ij upslope/downslope factor from the parent aspect (aspect_sin/cos are
         downslope bearing; upslope = +180 deg) and slope_mean_deg
    R_j  road-density attenuation (mild; association-informed, not causal)
    B_j  built-up attenuation / hard mask

Burned parent cells (``fh_cell_fire_30d > 0`` at the selected date, i.e. a
prior active-fire detection in the previous 30 days) are low-fuel residual:
``F_j`` is multiplied by ``BURNED_FUEL_FACTOR = 0.12`` and cells are flagged.
Water/built-up-dominant or very low-fuel parents are hard-masked (impassable).

Arrival times are computed with a time-dependent Dijkstra on the res-8
neighbour graph: the weather used for an edge is looked up at the departure
hour for the destination cell's nearest 0.25-degree grid point, and hourly
weather is refreshed at every hop.  Weather inside an hour is held constant.

Conventions
-----------
* Local time = America/Cuiaba (UTC-4), the same wall-clock time as the
  Open-Meteo cache and the feature store ``local_date``.
* Open-Meteo wind direction is the direction the wind blows *from*; spread
  *toward* = ``(from + 180) % 360``.
* ``ring`` coordinates are ``[[lat, lon], ...]`` (Leaflet order), 6 vertices,
  not explicitly closed.
* ``distance_km`` is the great-circle distance from the requested ignition
  point to the res-8 cell centroid; the mesh radius itself is measured from the
  ignition res-8 cell centroid.
"""

from __future__ import annotations

import heapq
import json
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h3
import numpy as np
import pandas as pd

from .config import load_config
from .hourly_weather import compass_16, load_hourly_weather

# ---------------------------------------------------------------------------
# Engine / model constants
# ---------------------------------------------------------------------------
ENGINE = "h3wildfire.spread"
MODEL_VERSION = "spread_v1_macro_kinematic_uncalibrated"
MODEL_NAME = "spread_v1_macro_kinematic"

H3_MESH_RES = 8
H3_PARENT_RES = 6
DEFAULT_RADIUS_KM = 25.0
MIN_RADIUS_KM = 1.0
MAX_RADIUS_KM = 25.0
DEFAULT_HORIZON_HOURS = 24
MAX_HORIZON_HOURS = 24
ISOCHRONE_HOURS: tuple[int, ...] = (1, 3, 6, 12, 24)

#: H3 res-8 ring ``r`` cells start at roughly ``0.79 * r`` km from the centre.
#: One extra ring is taken and the exact radius is enforced by haversine, so
#: all res-8 cells within ``radius_km`` of the ignition cell centroid are kept.
_RING_STEP_KM = 0.79

#: Relative spread-rate suitability of each WorldCover class (grass = 1).
FUEL_WEIGHTS: dict[str, float] = {
    "tree": 0.55,
    "shrub": 0.85,
    "grass": 1.00,
    "crop": 0.60,
    "builtup": 0.03,
    "bare": 0.04,
    "snow": 0.00,
    "water": 0.00,
    "wetland": 0.30,
    "mangrove": 0.15,
    "moss": 0.20,
}
#: static column -> weight (WorldCover 2021 fractions in static_features.parquet).
_FUEL_COLUMNS: dict[str, float] = {
    "lc_tree_frac": FUEL_WEIGHTS["tree"],
    "lc_shrub_frac": FUEL_WEIGHTS["shrub"],
    "lc_grass_frac": FUEL_WEIGHTS["grass"],
    "lc_crop_frac": FUEL_WEIGHTS["crop"],
    "lc_builtup_frac": FUEL_WEIGHTS["builtup"],
    "lc_bare_frac": FUEL_WEIGHTS["bare"],
    "lc_snow_frac": FUEL_WEIGHTS["snow"],
    "lc_water_frac": FUEL_WEIGHTS["water"],
    "lc_wetland_frac": FUEL_WEIGHTS["wetland"],
    "lc_mangrove_frac": FUEL_WEIGHTS["mangrove"],
    "lc_moss_frac": FUEL_WEIGHTS["moss"],
}

ROS_REF_KPH = 1.2  # head ROS at reference conditions: F=1, M=1, wind_eff=5 m/s, flat, no roads
BURNED_FUEL_FACTOR = 0.12  # residual/low-fuel multiplier inside the 30-day burn mask

WIND_ALIGN_GAIN = 0.80  # head = 1.8x, backing = 0.2x, flank = 1.0x of base ROS
WIND_SPEED_MIX = 0.80  # wind_eff = 0.8 * speed_10m + 0.2 * gust
WIND_GUST_MIX = 0.20
WIND_FACTOR_MIN = 0.35
WIND_FACTOR_REF_MS = 5.0
WIND_FACTOR_GAIN = 0.65
WIND_FACTOR_MAX = 1.65

SLOPE_GAIN = 0.60  # at 10 deg slope, full upslope alignment => +60% ROS
SLOPE_REF_DEG = 10.0
SLOPE_FACTOR_MIN = 0.40
SLOPE_FACTOR_MAX = 2.00

ROAD_SUPPRESSION = 0.25  # at road_density >= ROAD_DENSITY_FULL, ROS * 0.75 (mild firebreak)
ROAD_DENSITY_FULL = 2.0  # km / km2
BUILTUP_SUPPRESSION = 0.60  # at builtup_frac = 1, ROS * 0.40
BUILTUP_FACTOR_MIN = 0.40

#: Moisture damping: RH and daily rain are the primary terms; the 30-day rain
#: and dry-spell context from the feature store precondition fine-fuel dryness.
RH_SCALE = 70.0  # rh_factor = clip((100 - RH) / 70, 0.10, 1.0)
RH_FLOOR = 0.10
RAIN_DAY_SCALE_MM = 5.0  # rain_factor = exp(-rain_day_mm / 5)
DRY_SPELL_BASE = 0.70  # dry_factor = 0.70 + 0.30*(1 - exp(-dry_spell_days/14))
DRY_SPELL_GAIN = 0.30
DRY_SPELL_SCALE_DAYS = 14.0
RAIN30_SCALE_MM = 50.0  # rain30_factor = exp(-rain_30d_mm / 50)

ROS_MIN_KPH = 0.005  # 5 m/h floor; negligible creep rather than a hard stop
ROS_MAX_KPH = 8.0  # upper bound for numerical sanity

BURN_WINDOW_DAYS = 30
LOW_FUEL_FUEL_THRESHOLD = 0.15  # informational "low fuel" flag below this fuel factor
HARD_MASK_WATER_FRAC = 0.50  # water-dominant parent -> impassable
HARD_MASK_BUILTUP_FRAC = 0.50  # built-up-dominant parent -> impassable
HARD_MASK_FUEL_FACTOR = 0.05  # essentially non-burnable fuel -> impassable

_BLOCKED_CODES = {0: None, 1: "water", 2: "builtup", 3: "low_fuel"}
_HARD_MASK_CODES = {1: "water", 2: "builtup", 3: "low_fuel"}

CROSSING_HOURS = 1  # front cells = arrived in the last hour before an isochrone checkpoint

HEAD_BEARING_METHOD = (
    "distance^2-weighted circular mean bearing of the leading reached fire-carrying cells "
    "(cells at >=80% of the maximum reached distance; all reached cells when fewer than 3 lead); "
    "the single farthest cell's bearing is reported separately as farthest_cell_bearing_deg"
)

CAVEATS = [
    "Feasibility prototype: an uncalibrated, process-inspired kinematic heuristic, not a validated fire-spread model; not for operational, safety or suppression decisions.",
    "Fuel, terrain, road and built-up priors are sampled from the parent H3 res-6 cell (~36 km2) and broadcast to res-8 mesh cells. This is a macro-roughness/kinematic heuristic: sub-cell fuel breaks, streams, tracks and fine-scale terrain are not resolved; native res-8 static sampling is future work.",
    "Wind, RH and temperature are ERA5 reanalysis values from the nearest 0.25-degree grid point (~27 km spacing), evaluated at each hop's departure hour for the destination cell and held constant within the hour. They are archived 2024 hindsight conditions, not forecasts. Daily rain is the local start-date total and is held constant over the horizon.",
    "Time-dependent Dijkstra keeps earliest-arrival labels; because hourly weather can strengthen or weaken, FIFO is not guaranteed and a later departure could in principle arrive earlier than the stored label. Waiting/smouldering is not modelled.",
    "Horizons of 1-6 h are the least speculative; 12 h is low-confidence and 24 h is a speculative extrapolation. Cells outside the AOI parent grid are excluded, so a fire heading out of the AOI is truncated.",
    "Recent-burn mask is parent-level and conservative: any prior active-fire detection in the 30 days before the selected local date marks the whole ~36 km2 parent as low-fuel residual (ROS x0.12); the selected day itself is excluded. Re-ignition in a burned parent is flagged and spreads only at residual fuel. Burned area is not subtracted from the footprint estimate.",
    "No spotting/firebrands, plume or vortex dynamics, crown-fire transition, fuel-moisture dynamics, diurnal fuel curing, suppression or firefighting are modelled. Water/built-up-dominant parents (thresholds >= 0.5) or very low-fuel parents (< 0.05) are hard-masked; in this AOI only one parent is water-dominant and none built-up-dominant, so built-up mostly acts through the low fuel weight and a small attenuation factor.",
    "Road density and built-up fraction act as mild attenuating factors (associations, not causal firebreaks); road data are a coarse OSM snapshot.",
    "Burned area is the sum of H3 res-8 cell areas (~0.76 km2 here) for fire-carrying reached cells, not a perimeter-accurate burned-area map. Distances are from the requested ignition point to cell centroids; the mesh radius is measured from the ignition res-8 cell centroid.",
    "Hourly weather is only available for 2024 (the model's test year); other dates raise ValueError. If a run extends past 2024-12-31 23:00 local, weather is held at the last cached hour and the clamped count is reported.",
    "Head-fire bearing is a leading-edge circular mean; the single farthest cell's bearing is reported separately because hex-lattice geometry makes it noisy. Because hourly wind veers through the day, the 24 h net head can differ from the start-hour wind-toward; per-isochrone heads show the trend.",
]


def _model_block(time_dependent: bool) -> dict[str, Any]:
    """Constants embedded in every response for transparency / reproducibility."""
    return {
        "name": MODEL_NAME,
        "version": MODEL_VERSION,
        "engine": ENGINE,
        "uncalibrated": True,
        "time_dependent": bool(time_dependent),
        "ros_ref_kph": ROS_REF_KPH,
        "fuel_weights": dict(FUEL_WEIGHTS),
        "burned_fuel_factor": BURNED_FUEL_FACTOR,
        "wind_align_gain": WIND_ALIGN_GAIN,
        "wind_factor": {
            "min": WIND_FACTOR_MIN,
            "speed_mix": WIND_SPEED_MIX,
            "gust_mix": WIND_GUST_MIX,
            "ref_ms": WIND_FACTOR_REF_MS,
            "gain": WIND_FACTOR_GAIN,
            "max": WIND_FACTOR_MAX,
        },
        "slope_gain": SLOPE_GAIN,
        "slope_ref_deg": SLOPE_REF_DEG,
        "road_suppression": ROAD_SUPPRESSION,
        "road_density_full_km_per_km2": ROAD_DENSITY_FULL,
        "builtup_suppression": BUILTUP_SUPPRESSION,
        "moisture": {
            "rh_scale": RH_SCALE,
            "rh_floor": RH_FLOOR,
            "rain_day_scale_mm": RAIN_DAY_SCALE_MM,
            "dry_spell_base": DRY_SPELL_BASE,
            "dry_spell_gain": DRY_SPELL_GAIN,
            "dry_spell_scale_days": DRY_SPELL_SCALE_DAYS,
            "rain_30d_scale_mm": RAIN30_SCALE_MM,
        },
        "ros_min_kph": ROS_MIN_KPH,
        "ros_max_kph": ROS_MAX_KPH,
        "hard_mask": {
            "water_frac": HARD_MASK_WATER_FRAC,
            "builtup_frac": HARD_MASK_BUILTUP_FRAC,
            "fuel_factor": HARD_MASK_FUEL_FACTOR,
        },
        "low_fuel_flag_below": LOW_FUEL_FUEL_THRESHOLD,
        "burn_mask_window_days": BURN_WINDOW_DAYS,
    }


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _unit_arrays(lat1: float | np.ndarray, lon1: float | np.ndarray, lats2: np.ndarray, lons2: np.ndarray):
    """Vectorised haversine distance (km) and initial bearing (deg) from a point."""
    p1 = np.deg2rad(np.asarray(lat1, dtype=float))
    l1 = np.deg2rad(np.asarray(lon1, dtype=float))
    p2 = np.deg2rad(np.asarray(lats2, dtype=float))
    l2 = np.deg2rad(np.asarray(lons2, dtype=float))
    dphi = p2 - p1
    dlam = l2 - l1
    a = np.sin(dphi / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2.0) ** 2
    dist_km = 2.0 * 6371.0088 * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    y = np.sin(dlam) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dlam)
    bearing = (np.rad2deg(np.arctan2(y, x)) + 360.0) % 360.0
    return dist_km, bearing


# ---------------------------------------------------------------------------
# Fuel / burn-mask classification
# ---------------------------------------------------------------------------
def classify_fuel(
    fuel_factor: float,
    water_frac: float = 0.0,
    builtup_frac: float = 0.0,
    dominant: str = "unknown",
    burned_recent: bool = False,
) -> dict[str, Any]:
    """Apply the hard-mask and low-fuel rules to one (parent) fuel sample.

    Exposed for tests/documentation; the engine applies the identical rule
    vectorised over the mesh.

    * Water-dominant (``water_frac >= 0.5`` or ``dominant == "water"``),
      built-up-dominant (``builtup_frac >= 0.5`` or ``dominant == "builtup"``)
      or non-burnable fuel (``fuel_factor < 0.05``) parents are **hard-masked**:
      ``burnable=False`` and impassable.
    * Recently burned parents are **low-fuel residual**: ``burned_recent=True``,
      ``low_fuel=True``, ``burnable=False`` (not a normal fuel bed) but still
      traversable at ``BURNED_FUEL_FACTOR`` of the ROS.  They set
      ``blocked_reason=False``/None (not hard-masked).
    """
    water = bool(water_frac >= HARD_MASK_WATER_FRAC or dominant == "water")
    builtup = bool(builtup_frac >= HARD_MASK_BUILTUP_FRAC or dominant == "builtup")
    low_fuel_hard = bool(fuel_factor < HARD_MASK_FUEL_FACTOR)
    if water:
        blocked = "water"
    elif builtup:
        blocked = "builtup"
    elif low_fuel_hard:
        blocked = "low_fuel"
    else:
        blocked = None
    hard_masked = blocked is not None
    burn_factor = BURNED_FUEL_FACTOR if burned_recent else 1.0
    low_fuel = bool(burned_recent or fuel_factor < LOW_FUEL_FUEL_THRESHOLD)
    burnable = bool((not hard_masked) and (not burned_recent))
    return {
        "hard_masked": hard_masked,
        "blocked_reason": blocked,
        "burnable": burnable,
        "burned_recent": bool(burned_recent),
        "low_fuel": low_fuel,
        "burn_factor": float(burn_factor),
        "fuel_factor": float(fuel_factor),
        "fuel_effective": float(fuel_factor * burn_factor),
    }


# ---------------------------------------------------------------------------
# Engine data (parent static features, 2024 context, grid)
# ---------------------------------------------------------------------------
@dataclass
class EngineData:
    """Read-only parent-level tables used by the spread engine."""

    cfg: dict[str, Any]
    bbox: tuple[float, float, float, float]
    aoi_name: str
    parent_ids: list[str]
    parent_index: dict[str, int]
    parent_lats: np.ndarray
    parent_lons: np.ndarray
    static: dict[str, np.ndarray]
    static_str: dict[str, list[str]]
    dates: list[str]
    date_index: dict[str, int]
    ctx: dict[str, np.ndarray]
    n_ctx_missing_filled: int
    static_path: str
    feature_store_path: str
    grid_path: str

    def static_date_context(self, date_str: str) -> dict[str, Any]:
        """Parent-level context arrays for one local date."""
        if date_str not in self.date_index:
            raise ValueError(
                f"no 2024 fire-history context for local_date={date_str} "
                f"(available {self.dates[0]} .. {self.dates[-1]})"
            )
        di = self.date_index[date_str]
        return {
            "date_index": di,
            "fh_cell_fire_30d": self.ctx["fh_cell_fire_30d"][:, di],
            "fh_days_since_fire": self.ctx["fh_days_since_fire"][:, di],
            "fh_neighbor_fire_30d": self.ctx["fh_neighbor_fire_30d"][:, di],
            "wx_rain_30d_sum": self.ctx["wx_rain_30d_sum"][:, di],
            "wx_dry_spell_days": self.ctx["wx_dry_spell_days"][:, di],
        }


_STATIC_COLUMNS = [
    "h3_cell",
    "lc_tree_frac",
    "lc_shrub_frac",
    "lc_grass_frac",
    "lc_crop_frac",
    "lc_builtup_frac",
    "lc_bare_frac",
    "lc_snow_frac",
    "lc_water_frac",
    "lc_wetland_frac",
    "lc_mangrove_frac",
    "lc_moss_frac",
    "lc_dominant",
    "slope_mean_deg",
    "aspect_sin",
    "aspect_cos",
    "aspect_strength",
    "elev_mean_m",
    "road_density_km_per_km2",
    "dist_nearest_road_m",
    "dist_nearest_builtup_m",
]
_CTX_COLUMNS = [
    "h3_cell",
    "local_date",
    "fh_cell_fire_30d",
    "fh_days_since_fire",
    "fh_neighbor_fire_30d",
    "wx_rain_30d_sum",
    "wx_dry_spell_days",
]
_CTX_DEFAULTS = {
    "fh_cell_fire_30d": 0.0,
    "fh_days_since_fire": 9999.0,
    "fh_neighbor_fire_30d": 0.0,
    "wx_rain_30d_sum": 0.0,
    "wx_dry_spell_days": 0.0,
}


def _load_engine_data() -> EngineData:
    """Load parent static features, 2024 context and the AOI parent grid."""
    cfg = load_config()
    root = Path(cfg["paths"]["root"])
    grid_path = Path(cfg["paths"]["grid"]) / f"{cfg['aoi']['name']}_res{int(cfg['h3']['resolution'])}_cells.parquet"
    static_path = Path(cfg["paths"]["processed"]) / "static_features.parquet"
    feature_store_path = Path(cfg["paths"]["processed"]) / "feature_store.parquet"
    for path in (grid_path, static_path, feature_store_path):
        if not path.exists():
            raise FileNotFoundError(f"Required spread-engine input is missing: {path}")

    grid = pd.read_parquet(grid_path, columns=["h3_cell", "lat", "lon"])
    static_df = pd.read_parquet(static_path)
    missing_static = [c for c in _STATIC_COLUMNS if c not in static_df.columns]
    if missing_static:
        raise ValueError(f"static_features.parquet is missing columns: {missing_static}")
    merged = grid.merge(static_df[_STATIC_COLUMNS], on="h3_cell", how="left", validate="one_to_one")
    if len(merged) != len(grid):
        raise RuntimeError("static_features.parquet does not cover every AOI parent cell")
    missing_parents = merged.loc[merged["lc_grass_frac"].isna(), "h3_cell"].tolist()
    if missing_parents:
        raise RuntimeError(f"static features are missing for {len(missing_parents)} AOI parents, e.g. {missing_parents[:3]}")

    parent_ids = merged["h3_cell"].astype(str).tolist()
    parent_index = {c: i for i, c in enumerate(parent_ids)}
    parent_lats = merged["lat"].to_numpy(dtype=float)
    parent_lons = merged["lon"].to_numpy(dtype=float)

    # --- fuel suitability from WorldCover fractions -----------------------
    fuel = np.zeros(len(parent_ids), dtype=float)
    for col, weight in _FUEL_COLUMNS.items():
        values = pd.to_numeric(merged[col], errors="coerce").to_numpy(dtype=float)
        if np.isnan(values).any():
            raise RuntimeError(f"static column {col} has missing values; cannot build fuel factors")
        fuel += np.clip(values, 0.0, 1.0) * weight
    fuel = np.clip(fuel, 0.0, 1.0)

    water_frac = merged["lc_water_frac"].to_numpy(dtype=float)
    builtup_frac = merged["lc_builtup_frac"].to_numpy(dtype=float)
    dominant = merged["lc_dominant"].fillna("unknown").astype(str).tolist()

    # --- hard mask rules (vectorised; identical to classify_fuel) ---------
    water_flag = (water_frac >= HARD_MASK_WATER_FRAC) | (np.array(dominant) == "water")
    builtup_flag = (builtup_frac >= HARD_MASK_BUILTUP_FRAC) | (np.array(dominant) == "builtup")
    lowfuel_flag = fuel < HARD_MASK_FUEL_FACTOR
    blocked_code = np.zeros(len(parent_ids), dtype=np.int8)
    blocked_code[water_flag] = 1
    blocked_code[builtup_flag & ~water_flag] = 2
    blocked_code[lowfuel_flag & ~water_flag & ~builtup_flag] = 3

    # --- static attenuators ---------------------------------------------
    road_density = np.nan_to_num(
        pd.to_numeric(merged["road_density_km_per_km2"], errors="coerce").to_numpy(dtype=float), nan=0.0
    )
    road_factor = 1.0 - ROAD_SUPPRESSION * np.clip(road_density / ROAD_DENSITY_FULL, 0.0, 1.0)
    builtup_factor = np.clip(1.0 - BUILTUP_SUPPRESSION * np.clip(builtup_frac, 0.0, 1.0), BUILTUP_FACTOR_MIN, 1.0)

    slope_deg = np.nan_to_num(pd.to_numeric(merged["slope_mean_deg"], errors="coerce").to_numpy(dtype=float), nan=0.0)
    slope_deg = np.clip(slope_deg, 0.0, 90.0)
    aspect_sin = np.nan_to_num(pd.to_numeric(merged["aspect_sin"], errors="coerce").to_numpy(dtype=float), nan=0.0)
    aspect_cos = np.nan_to_num(pd.to_numeric(merged["aspect_cos"], errors="coerce").to_numpy(dtype=float), nan=0.0)
    aspect_strength = np.clip(
        np.nan_to_num(pd.to_numeric(merged["aspect_strength"], errors="coerce").to_numpy(dtype=float), nan=0.0),
        0.0,
        1.0,
    )
    # aspect_sin/cos encode the downslope bearing (clockwise from north);
    # upslope is therefore +180 degrees.
    downslope = (np.rad2deg(np.arctan2(aspect_sin, aspect_cos)) + 360.0) % 360.0
    upslope = (downslope + 180.0) % 360.0

    static_arrays: dict[str, np.ndarray] = {
        "fuel_factor": fuel,
        "water_frac": water_frac,
        "builtup_frac": builtup_frac,
        "blocked_code": blocked_code,
        "road_density_km_per_km2": road_density,
        "road_factor": road_factor,
        "builtup_factor": builtup_factor,
        "slope_deg": slope_deg,
        "aspect_strength": aspect_strength,
        "upslope_bearing_deg": upslope,
        "elev_mean_m": np.nan_to_num(
            pd.to_numeric(merged["elev_mean_m"], errors="coerce").to_numpy(dtype=float), nan=0.0
        ),
    }

    # --- 2024 fire-history / moisture context (strictly prior windows) ----
    fs = pd.read_parquet(feature_store_path, columns=_CTX_COLUMNS)
    fs = fs[fs["local_date"].astype(str).str.startswith("2024")].copy()
    fs["local_date"] = fs["local_date"].astype(str).str.slice(0, 10)
    dates = sorted(fs["local_date"].unique().tolist())
    if not dates:
        raise RuntimeError("feature_store.parquet contains no 2024 rows")
    date_index = {d: i for i, d in enumerate(dates)}
    pidx = fs["h3_cell"].map(parent_index)
    didx = fs["local_date"].map(date_index)
    valid = pidx.notna() & didx.notna()
    pidx_v = pidx[valid].to_numpy(dtype=int)
    didx_v = didx[valid].to_numpy(dtype=int)
    ctx: dict[str, np.ndarray] = {}
    n_filled = 0
    for col in _CTX_COLUMNS[2:]:
        arr = np.full((len(parent_ids), len(dates)), np.nan, dtype=np.float64)
        arr[pidx_v, didx_v] = pd.to_numeric(fs.loc[valid, col], errors="coerce").to_numpy(dtype=float)
        n_missing = int(np.isnan(arr).sum())
        if n_missing:
            n_filled += n_missing
            arr = np.where(np.isnan(arr), _CTX_DEFAULTS[col], arr)
        ctx[col] = arr

    return EngineData(
        cfg=cfg,
        bbox=tuple(float(v) for v in cfg["aoi"]["bbox_wgs84"]),
        aoi_name=str(cfg["aoi"]["name"]),
        parent_ids=parent_ids,
        parent_index=parent_index,
        parent_lats=parent_lats,
        parent_lons=parent_lons,
        static=static_arrays,
        static_str={"lc_dominant": dominant},
        dates=dates,
        date_index=date_index,
        ctx=ctx,
        n_ctx_missing_filled=n_filled,
        static_path=str(static_path),
        feature_store_path=str(feature_store_path),
        grid_path=str(grid_path),
    )


_ENGINE_LOCK = threading.Lock()
_ENGINE_DATA: EngineData | None = None


def _engine_data() -> EngineData:
    global _ENGINE_DATA
    if _ENGINE_DATA is not None:
        return _ENGINE_DATA
    with _ENGINE_LOCK:
        if _ENGINE_DATA is None:
            _ENGINE_DATA = _load_engine_data()
        return _ENGINE_DATA


# ---------------------------------------------------------------------------
# Local res-8 mesh
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LocalMesh:
    """Cached geometry/static edge table for a res-8 neighbourhood."""

    r8: str
    radius_km: float
    k: int
    cells: tuple[str, ...]
    parent_cells: tuple[str, ...]
    parent_idx: np.ndarray
    lats: np.ndarray
    lons: np.ndarray
    rings: tuple[tuple[tuple[float, float], ...], ...]
    area_km2: np.ndarray
    nbr_idx: np.ndarray  # (n, 6) int32, -1 where no mesh neighbour
    edge_km: np.ndarray  # (n, 6)
    edge_bearing_deg: np.ndarray  # (n, 6)
    edge_slope_factor: np.ndarray  # (n, 6) destination-parent terrain factor
    ignition_index: int
    n_disk_cells: int
    n_excluded_outside_aoi: int
    n_excluded_beyond_radius: int


_MESH_CACHE: "OrderedDict[tuple[str, float], LocalMesh]" = OrderedDict()
_MESH_CACHE_LOCK = threading.Lock()
_MESH_CACHE_MAX = 12


def _mesh_k(radius_km: float) -> int:
    """grid_disk k that safely covers every res-8 cell within ``radius_km``.

    Ring ``r`` cells start at roughly ``0.79 * r`` km from the centre, so
    ``k = ceil(radius / 0.79 - 1)`` guarantees that ring ``k + 1`` (the first
    ring not included) lies beyond ``radius_km``.  The exact radius is still
    enforced with haversine distances.
    """
    return max(1, int(math.ceil(float(radius_km) / _RING_STEP_KM - 1.0)))


#: Small cross-call caches: parent lookup and boundary/area geometry for res-8
#: cells recur heavily when a user clicks around the map.
_PARENT_CACHE: dict[str, str] = {}
_GEOM_CACHE: dict[str, tuple[tuple[tuple[float, float], ...], float]] = {}


def _cell_parent(cell: str) -> str:
    parent = _PARENT_CACHE.get(cell)
    if parent is None:
        parent = h3.cell_to_parent(cell, H3_PARENT_RES)
        _PARENT_CACHE[cell] = parent
    return parent


def _cell_geometry(cell: str) -> tuple[tuple[tuple[float, float], ...], float]:
    geom = _GEOM_CACHE.get(cell)
    if geom is None:
        ring = tuple((round(float(lat), 5), round(float(lon), 5)) for lat, lon in h3.cell_to_boundary(cell))
        area = float(h3.cell_area(cell, unit="km^2"))
        geom = (ring, area)
        _GEOM_CACHE[cell] = geom
    return geom


def _pairwise_arrays(
    lats1: np.ndarray, lons1: np.ndarray, lats2: np.ndarray, lons2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Element-wise haversine km and initial bearing (deg) between paired points."""
    p1 = np.deg2rad(np.asarray(lats1, dtype=float))
    p2 = np.deg2rad(np.asarray(lats2, dtype=float))
    l1 = np.deg2rad(np.asarray(lons1, dtype=float))
    l2 = np.deg2rad(np.asarray(lons2, dtype=float))
    dphi = p2 - p1
    dlam = l2 - l1
    a = np.sin(dphi / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2.0) ** 2
    dist = 2.0 * 6371.0088 * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    y = np.sin(dlam) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dlam)
    bearing = (np.rad2deg(np.arctan2(y, x)) + 360.0) % 360.0
    return dist, bearing


def _build_mesh(r8: str, radius_km: float, data: EngineData) -> LocalMesh:
    """Build the res-8 mesh around ``r8`` (AOI parents only, radius filtered)."""
    k = _mesh_k(radius_km)
    disk = h3.grid_disk(r8, k)
    center_lat, center_lon = h3.cell_to_latlng(r8)
    parent_index = data.parent_index

    # Keep only cells whose res-6 parent is in the AOI grid, then apply the
    # exact radius filter (measured from the ignition res-8 cell centroid).
    candidates: list[tuple[str, str, int]] = []
    excluded_outside = 0
    for cell in disk:
        parent = _cell_parent(cell)
        pi = parent_index.get(parent)
        if pi is None:
            excluded_outside += 1
            continue
        candidates.append((cell, parent, pi))
    if not candidates:
        raise RuntimeError(f"No AOI res-8 cells found within {radius_km} km of {r8}")
    coords = [h3.cell_to_latlng(c[0]) for c in candidates]
    cand_lats = np.fromiter((x[0] for x in coords), dtype=np.float64, count=len(coords))
    cand_lons = np.fromiter((x[1] for x in coords), dtype=np.float64, count=len(coords))
    cand_dist, _ = _unit_arrays(center_lat, center_lon, cand_lats, cand_lons)
    keep = np.flatnonzero(cand_dist <= radius_km + 1e-9)
    excluded_beyond = int(len(candidates) - keep.size)
    if keep.size == 0:
        raise RuntimeError(f"No AOI res-8 cells found within {radius_km} km of {r8}")

    # Sort by distance from the ignition cell centre so the ignition cell is
    # first (distance 0) and the ordering is deterministic.
    keep_list = sorted(
        (int(i) for i in keep), key=lambda i: (round(float(cand_dist[i]), 9), candidates[i][0])
    )
    cells = tuple(candidates[i][0] for i in keep_list)
    parent_cells = tuple(candidates[i][1] for i in keep_list)
    parent_idx = np.array([candidates[i][2] for i in keep_list], dtype=np.int32)
    lats = cand_lats[keep_list]
    lons = cand_lons[keep_list]
    n = len(cells)
    index = {c: i for i, c in enumerate(cells)}

    # --- boundaries / areas (cached per res-8 cell) ------------------------
    rings: list[tuple[tuple[float, float], ...]] = []
    area = np.empty(n, dtype=np.float64)
    for i, cell in enumerate(cells):
        ring, cell_area = _cell_geometry(cell)
        rings.append(ring)
        area[i] = cell_area

    # --- neighbour graph (directed edges with length + bearing) -----------
    nbr_idx = np.full((n, 6), -1, dtype=np.int32)
    pair_i: list[int] = []
    pair_j: list[int] = []
    pair_slot: list[int] = []
    for i, cell in enumerate(cells):
        slot = 0
        for nb in h3.grid_ring(cell, 1):
            j = index.get(nb)
            if j is None or j == i:
                continue
            if slot >= 6:  # defensive; a hexagon has at most 6 neighbours
                break
            nbr_idx[i, slot] = j
            pair_i.append(i)
            pair_j.append(j)
            pair_slot.append(slot)
            slot += 1

    edge_km = np.zeros((n, 6), dtype=np.float64)
    edge_bearing = np.zeros((n, 6), dtype=np.float64)
    if pair_i:
        pi_arr = np.asarray(pair_i, dtype=np.int32)
        pj_arr = np.asarray(pair_j, dtype=np.int32)
        slot_arr = np.asarray(pair_slot, dtype=np.int32)
        d, b = _pairwise_arrays(lats[pi_arr], lons[pi_arr], lats[pj_arr], lons[pj_arr])
        edge_km[pi_arr, slot_arr] = d
        edge_bearing[pi_arr, slot_arr] = b

    # --- terrain factor per directed edge (destination parent) ------------
    slope = data.static["slope_deg"]
    aspect_strength = data.static["aspect_strength"]
    upslope = data.static["upslope_bearing_deg"]
    slope_scale = SLOPE_GAIN * (slope / SLOPE_REF_DEG) * aspect_strength
    valid = nbr_idx >= 0
    dest = np.where(valid, nbr_idx, 0)
    dest_parent = parent_idx[dest]
    align = np.cos(np.deg2rad(edge_bearing - upslope[dest_parent]))
    edge_slope = np.clip(1.0 + slope_scale[dest_parent] * align, SLOPE_FACTOR_MIN, SLOPE_FACTOR_MAX)
    edge_slope[~valid] = 1.0

    ignition_index = index[r8]
    if ignition_index != 0:
        # r8 must be in the mesh (distance 0); this guards against future changes.
        raise RuntimeError("ignition cell missing from its own local mesh")

    return LocalMesh(
        r8=r8,
        radius_km=float(radius_km),
        k=k,
        cells=cells,
        parent_cells=parent_cells,
        parent_idx=parent_idx,
        lats=lats,
        lons=lons,
        rings=tuple(rings),
        area_km2=area,
        nbr_idx=nbr_idx,
        edge_km=edge_km,
        edge_bearing_deg=edge_bearing,
        edge_slope_factor=edge_slope,
        ignition_index=ignition_index,
        n_disk_cells=len(disk),
        n_excluded_outside_aoi=excluded_outside,
        n_excluded_beyond_radius=excluded_beyond,
    )


def _local_mesh(r8: str, radius_km: float, data: EngineData) -> LocalMesh:
    """Return a cached :class:`LocalMesh` for ``(r8, radius_km)``."""
    key = (r8, round(float(radius_km), 3))
    with _MESH_CACHE_LOCK:
        cached = _MESH_CACHE.get(key)
        if cached is not None:
            _MESH_CACHE.move_to_end(key)
            return cached
    mesh = _build_mesh(r8, radius_km, data)
    with _MESH_CACHE_LOCK:
        _MESH_CACHE[key] = mesh
        _MESH_CACHE.move_to_end(key)
        while len(_MESH_CACHE) > _MESH_CACHE_MAX:
            _MESH_CACHE.popitem(last=False)
    return mesh


# ---------------------------------------------------------------------------
# Validation / small helpers
# ---------------------------------------------------------------------------
def _as_int(value: Any, name: str, lo: int, hi: int) -> int:
    try:
        if isinstance(value, bool):
            raise ValueError
        if isinstance(value, float) and not value.is_integer():
            raise ValueError
        ivalue = int(value)
        if isinstance(value, float) and float(ivalue) != value:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer in {lo}..{hi}, got {value!r}") from None
    if not lo <= ivalue <= hi:
        raise ValueError(f"{name} must be in {lo}..{hi}, got {ivalue}")
    return ivalue


def _as_float(value: Any, name: str) -> float:
    try:
        fvalue = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite number, got {value!r}") from None
    if not math.isfinite(fvalue):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return fvalue


def _horizon_confidence(hours: int) -> str:
    if hours <= 3:
        return "moderate"
    if hours <= 6:
        return "low"
    if hours <= 12:
        return "very_low"
    return "speculative"


def _normalise_date(local_date: Any) -> str:
    try:
        day = pd.Timestamp(local_date)
    except (TypeError, ValueError):
        raise ValueError(f"local_date must be a YYYY-MM-DD date, got {local_date!r}") from None
    if pd.isna(day):
        raise ValueError(f"local_date must be a valid YYYY-MM-DD date, got {local_date!r}")
    day = day.normalize()
    if day.year != 2024:
        raise ValueError(
            f"local_date {day:%Y-%m-%d} is outside the supported period: hourly weather and "
            "spread simulation cover 2024 only (the model's test year)"
        )
    return day.strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Core simulation
# ---------------------------------------------------------------------------
def simulate_spread(
    lat: float,
    lon: float,
    local_date: str,
    start_hour: int,
    horizon_hours: int = DEFAULT_HORIZON_HOURS,
    radius_km: float = DEFAULT_RADIUS_KM,
    *,
    include_unreached: bool = True,
    include_rings: bool = True,
    time_dependent: bool = True,
) -> dict[str, Any]:
    """Simulate local fire spread from a point ignition on an H3 res-8 mesh.

    Parameters
    ----------
    lat, lon:
        WGS84 ignition point inside the pilot AOI bbox ``[-57,-18,-55,-16]`` and
        inside the AOI parent grid.  The point is snapped to its H3 res-8 cell.
    local_date:
        Local (America/Cuiaba) date ``YYYY-MM-DD``; only 2024 is available.
    start_hour:
        Local start hour, integer 0-23.
    horizon_hours:
        Simulation horizon in hours, integer 1-24 (default 24; cap 24).
    radius_km:
        Res-8 mesh radius around the ignition cell centroid, 1-25 km (default 25).
    include_unreached:
        If True (default) ``cells`` contains every mesh cell, with
        ``arrival_h=None`` for cells not reached within the horizon.  If False,
        only cells with a finite arrival time are included.
    include_rings:
        Include each cell's 6-vertex boundary ``ring`` (``[[lat, lon], ...]``).
    time_dependent:
        If True (default), hourly wind/RH at each hop's departure hour drive
        the edge ROS.  If False, start-hour weather is held for the whole run.

    Returns
    -------
    dict
        JSON-serialisable result (see ``docs/spread_notes.md`` for the full
        schema).  Key fields: ``ignition``, ``weather``, ``weather_timeline``,
        ``burn_mask``, ``cells``, ``isochrones``, ``head_fire``, ``summary``,
        ``caveats``.

    Raises
    ------
    ValueError
        For a point outside the AOI/parent grid, a date outside 2024, an
        invalid hour/horizon/radius, or a date without context data.
    """
    # -- validate request ---------------------------------------------------
    lat = _as_float(lat, "lat")
    lon = _as_float(lon, "lon")
    start_hour = _as_int(start_hour, "start_hour", 0, 23)
    horizon_hours = _as_int(horizon_hours, "horizon_hours", 1, MAX_HORIZON_HOURS)
    radius_km = _as_float(radius_km, "radius_km")
    if not MIN_RADIUS_KM <= radius_km <= MAX_RADIUS_KM:
        raise ValueError(f"radius_km must be in {MIN_RADIUS_KM:g}..{MAX_RADIUS_KM:g}, got {radius_km}")
    date_str = _normalise_date(local_date)

    data = _engine_data()
    weather = load_hourly_weather()
    weather.time_index(date_str, start_hour)  # validates the date/hour against the hourly table
    ctx_date = data.static_date_context(date_str)

    min_lon, min_lat, max_lon, max_lat = data.bbox
    if not (min_lon <= lon <= max_lon and min_lat <= lat <= max_lat):
        raise ValueError(
            f"point ({lat:.5f}, {lon:.5f}) is outside the pilot AOI bbox "
            f"[{min_lon}, {min_lat}, {max_lon}, {max_lat}]"
        )

    r8 = h3.latlng_to_cell(lat, lon, H3_MESH_RES)
    parent = h3.cell_to_parent(r8, H3_PARENT_RES)
    if parent not in data.parent_index:
        # A few cells along the AOI border are outside the (Brazil-filtered)
        # parent grid; give a helpful error instead of a KeyError.
        dists = np.hypot(
            (data.parent_lats - lat) * 111.195,
            (data.parent_lons - lon) * 111.195 * math.cos(math.radians(lat)),
        )
        nearest_i = int(np.argmin(dists))
        raise ValueError(
            f"point ({lat:.5f}, {lon:.5f}) is outside the pilot AOI H3 parent grid "
            f"(nearest AOI parent {data.parent_ids[nearest_i]} is ~{float(dists[nearest_i]):.1f} km away); "
            "choose a point inside the mapped AOI cells"
        )

    mesh = _local_mesh(r8, radius_km, data)
    src = mesh.ignition_index
    n = len(mesh.cells)

    # -- per-cell static + recent-burn context -----------------------------
    pidx = mesh.parent_idx
    fuel = data.static["fuel_factor"][pidx]
    water_frac = data.static["water_frac"][pidx]
    builtup_frac = data.static["builtup_frac"][pidx]
    blocked_code = data.static["blocked_code"][pidx]
    road_factor = data.static["road_factor"][pidx]
    builtup_factor = data.static["builtup_factor"][pidx]
    slope = data.static["slope_deg"][pidx]
    aspect_strength = data.static["aspect_strength"][pidx]
    upslope = data.static["upslope_bearing_deg"][pidx]
    dominant = [data.static_str["lc_dominant"][int(pi)] for pi in pidx]

    fh30 = ctx_date["fh_cell_fire_30d"][pidx]
    days_since = ctx_date["fh_days_since_fire"][pidx]
    neighbor30 = ctx_date["fh_neighbor_fire_30d"][pidx]
    rain30 = ctx_date["wx_rain_30d_sum"][pidx]
    dry_spell = ctx_date["wx_dry_spell_days"][pidx]

    burned_recent = fh30 > 0
    hard_masked = blocked_code > 0
    low_fuel = burned_recent | (fuel < LOW_FUEL_FUEL_THRESHOLD)
    burnable = (~hard_masked) & (~burned_recent)
    burned_factor = np.where(burned_recent, BURNED_FUEL_FACTOR, 1.0)
    fuel_effective = fuel * burned_factor
    base_ros = ROS_REF_KPH * fuel_effective * road_factor * builtup_factor
    base_ros = np.where(hard_masked, 0.0, base_ros)

    # -- weather matrices (n_cells x (horizon+1)) ---------------------------
    grid_indices = weather.nearest_grid_indices(mesh.lats, mesh.lons)
    rain_day_grid = weather.daily_rain_by_grid(date_str)
    rain_day_cell = rain_day_grid[grid_indices]
    wm, time_indices, clamped_hours = weather.matrix_for_cells(
        grid_indices, date_str, start_hour, horizon_hours
    )
    n_offsets = horizon_hours + 1
    if time_dependent:
        wind_toward_mat = wm["wind_toward_deg"]
        rh_mat = wm["rh_pct"]
        wind_speed_mat = wm["wind_speed_ms"]
        wind_gust_mat = wm["wind_gust_ms"]
    else:
        # Hold the start-hour weather at every cell for the whole horizon.
        wind_toward_mat = np.repeat(wm["wind_toward_deg"][:, :1], n_offsets, axis=1)
        rh_mat = np.repeat(wm["rh_pct"][:, :1], n_offsets, axis=1)
        wind_speed_mat = np.repeat(wm["wind_speed_ms"][:, :1], n_offsets, axis=1)
        wind_gust_mat = np.repeat(wm["wind_gust_ms"][:, :1], n_offsets, axis=1)

    # Moisture damping: RH + daily rain (primary) and dry-spell / 30d rain.
    rain_factor = np.exp(-np.clip(rain_day_cell, 0.0, None) / RAIN_DAY_SCALE_MM)
    dry_factor = DRY_SPELL_BASE + DRY_SPELL_GAIN * (
        1.0 - np.exp(-np.clip(dry_spell, 0.0, None) / DRY_SPELL_SCALE_DAYS)
    )
    rain30_factor = np.exp(-np.clip(rain30, 0.0, None) / RAIN30_SCALE_MM)
    season_factor = rain_factor * dry_factor * rain30_factor
    rh_factor = np.clip((100.0 - rh_mat) / RH_SCALE, RH_FLOOR, 1.0)
    moisture_mat = rh_factor * season_factor[:, None]

    # Wind-speed factor from 0.8*speed + 0.2*gust; capped at 1.65.
    wind_eff_mat = WIND_SPEED_MIX * wind_speed_mat + WIND_GUST_MIX * wind_gust_mat
    wind_factor_mat = WIND_FACTOR_MIN + WIND_FACTOR_GAIN * np.clip(
        wind_eff_mat / WIND_FACTOR_REF_MS, 0.0, 2.0
    )
    wind_factor_mat = np.clip(wind_factor_mat, WIND_FACTOR_MIN, WIND_FACTOR_MAX)

    # Combined per-cell/hour ROS scale before direction and terrain:
    #   ROS_ij(h) = speed_scale[j, h] * D_ij(h) * S_ij
    speed_scale = base_ros[:, None] * moisture_mat * wind_factor_mat

    # Start-hour potential head ROS (downwind) for per-cell display.
    wt0 = wind_toward_mat[:, 0]
    slope_head = np.clip(
        1.0 + (SLOPE_GAIN * (slope / SLOPE_REF_DEG) * aspect_strength) * np.cos(np.deg2rad(wt0 - upslope)),
        SLOPE_FACTOR_MIN,
        SLOPE_FACTOR_MAX,
    )
    ros_head = base_ros * moisture_mat[:, 0] * wind_factor_mat[:, 0] * (1.0 + WIND_ALIGN_GAIN) * slope_head
    ros_head = np.where(hard_masked, 0.0, ros_head)

    # -- ignition classification --------------------------------------------
    ignition_burned = bool(burned_recent[src])
    ignition_hard_masked = bool(hard_masked[src])
    ignition_burnable = bool(burnable[src])
    if ignition_hard_masked:
        ignition_status = str(_BLOCKED_CODES[int(blocked_code[src])])
        status = f"ignition_blocked_{ignition_status}"
    elif ignition_burned:
        ignition_status = "recently_burned"
        status = "spread_limited_recently_burned"
    else:
        ignition_status = "ok"
        status = "spread"

    # -- time-dependent Dijkstra on the res-8 neighbour graph ----------------
    arrival = np.full(n, np.inf, dtype=np.float64)
    prev = np.full(n, -1, dtype=np.int32)
    arrival[src] = 0.0
    if not ignition_hard_masked and n > 1:
        speed_scale_l = speed_scale.tolist()
        wind_toward_l = wind_toward_mat.tolist()
        nbr_l = mesh.nbr_idx.tolist()
        edge_km_l = mesh.edge_km.tolist()
        edge_bearing_l = mesh.edge_bearing_deg.tolist()
        edge_slope_l = mesh.edge_slope_factor.tolist()
        passable_l = (~hard_masked).tolist()
        arrival_l = arrival.tolist()
        heap: list[tuple[float, int]] = [(0.0, src)]
        heappop = heapq.heappop
        heappush = heapq.heappush
        H = horizon_hours
        rad = math.radians
        cos = math.cos
        ros_min = ROS_MIN_KPH
        ros_max = ROS_MAX_KPH
        gain = WIND_ALIGN_GAIN
        while heap:
            t, i = heappop(heap)
            if t > arrival_l[i] + 1e-12:
                continue
            h = int(t)
            if h > H:
                h = H
            nbrs = nbr_l[i]
            eks = edge_km_l[i]
            ebs = edge_bearing_l[i]
            sfs = edge_slope_l[i]
            for slot in range(6):
                j = nbrs[slot]
                if j < 0 or not passable_l[j]:
                    continue
                e = ebs[slot]
                # Wind alignment: edge bearing projected onto wind-toward.
                dir_wind = 1.0 + gain * cos(rad(e - wind_toward_l[j][h]))
                ros = speed_scale_l[j][h] * dir_wind * sfs[slot]
                if ros < ros_min:
                    ros = ros_min
                elif ros > ros_max:
                    ros = ros_max
                nt = t + eks[slot] / ros
                if nt < arrival_l[j] - 1e-12 and nt <= H + 1e-9:
                    arrival_l[j] = nt
                    prev[j] = i
                    heappush(heap, (nt, j))
        arrival = np.array(arrival_l, dtype=np.float64)

    finite = np.isfinite(arrival)
    # Arrival times are reported to 0.01 h; isochrones/fronts use the *same*
    # rounded values as the cell items so that `arrival_h <= t` in the JSON is
    # exactly consistent with the isochrone counts.
    arrival_out = np.where(finite, np.round(arrival, 2), np.inf)
    footprint = finite & (~hard_masked)  # cells that actually carry fire
    idx_all = np.arange(n)

    # Distances/bearings from the requested ignition point to cell centroids.
    dist_req, bearing_req = _unit_arrays(lat, lon, mesh.lats, mesh.lons)
    dist_req[src] = 0.0
    bearing_req[src] = 0.0

    # -- footprint metrics ---------------------------------------------------
    n_reached = int(finite.sum())
    n_burned = int(footprint.sum())
    n_spread = int((footprint & (idx_all != src)).sum())
    n_burned_recent_reached = int((footprint & burned_recent).sum())
    if n_burned:
        burned_area_km2 = float(mesh.area_km2[footprint].sum())
        max_distance_km = float(dist_req[footprint].max())
        mean_arrival_h: float | None = round(float(arrival_out[footprint].mean()), 2)
    else:
        burned_area_km2 = 0.0
        max_distance_km = 0.0
        mean_arrival_h = None

    def _farthest(mask: np.ndarray) -> int | None:
        cand = np.flatnonzero(mask)
        if cand.size == 0:
            return None
        # Primary: farthest distance; tie-break: earliest arrival, lowest index.
        order = np.lexsort((cand, arrival[cand], -dist_req[cand]))
        return int(cand[order[0]])

    def _head_fields(mask: np.ndarray) -> dict[str, Any]:
        """Head = farthest reached cell; bearing = robust leading-edge direction.

        A single farthest cell is a noisy direction estimate on a hex lattice
        (two branches can differ by a few dozen metres), so the reported head
        bearing is a distance^2-weighted circular mean over the leading reached
        cells (those at >= 80% of the maximum distance; all reached cells when
        fewer than 3 lead).  The single farthest cell is still returned for
        highlighting and path reconstruction.
        """
        best = _farthest(mask)
        if best is None:
            return {
                "head_index": None,
                "head_cell": None,
                "head_bearing_deg": None,
                "head_compass": None,
                "head_distance_km": 0.0,
                "head_arrival_h": None,
                "farthest_cell_bearing_deg": None,
                "farthest_cell_compass": None,
            }
        is_origin = best == src
        farthest_bearing = None if is_origin else round(float(bearing_req[best]), 1)
        # Robust direction from the leading edge of the footprint.
        cand = np.flatnonzero(mask & (idx_all != src))
        bearing: float | None = None
        if cand.size:
            d_cand = dist_req[cand]
            lead = cand[d_cand >= 0.80 * float(d_cand.max())] if cand.size >= 5 else cand
            if lead.size < 3:
                lead = cand
            w = dist_req[lead] ** 2
            ang = np.deg2rad(bearing_req[lead])
            x = float(np.sum(w * np.sin(ang)))
            y = float(np.sum(w * np.cos(ang)))
            if math.hypot(x, y) > 1e-12:
                bearing = round((math.degrees(math.atan2(x, y)) + 360.0) % 360.0, 1)
            elif farthest_bearing is not None:
                bearing = farthest_bearing
        return {
            "head_index": best,
            "head_cell": mesh.cells[best],
            "head_bearing_deg": bearing,
            "head_compass": None if bearing is None else compass_16(bearing),
            "head_distance_km": 0.0 if is_origin else round(float(dist_req[best]), 2),
            "head_arrival_h": round(float(arrival_out[best]), 2),
            "farthest_cell_bearing_deg": farthest_bearing,
            "farthest_cell_compass": None if farthest_bearing is None else compass_16(farthest_bearing),
        }

    head_fields = _head_fields(footprint)
    head_path: list[str] = []
    if head_fields["head_index"] is not None:
        cur = int(head_fields["head_index"])
        guard = 0
        while cur != -1 and guard <= n:
            head_path.append(mesh.cells[cur])
            if cur == src:
                break
            cur = int(prev[cur])
            guard += 1
        head_path.reverse()

    # -- isochrones ----------------------------------------------------------
    checkpoints = sorted({t for t in ISOCHRONE_HOURS if t <= horizon_hours} | {horizon_hours})
    isochrones: dict[str, dict[str, Any]] = {}
    for t in checkpoints:
        reached_t = footprint & (arrival_out <= t + 1e-9)
        n_t = int(reached_t.sum())
        area_t = float(mesh.area_km2[reached_t].sum()) if n_t else 0.0
        hf = _head_fields(reached_t)
        front_mask = footprint & (arrival_out > t - CROSSING_HOURS + 1e-9) & (arrival_out <= t + 1e-9)
        front_idx = np.flatnonzero(front_mask)
        if front_idx.size:
            front_idx = front_idx[np.lexsort((front_idx, arrival[front_idx], arrival_out[front_idx], -dist_req[front_idx]))]
        front = [
            {
                "h3_cell": mesh.cells[int(k)],
                "lat": round(float(mesh.lats[int(k)]), 5),
                "lon": round(float(mesh.lons[int(k)]), 5),
                "arrival_h": round(float(arrival_out[int(k)]), 2),
                "distance_km": round(float(dist_req[int(k)]), 2),
                "bearing_deg": round(float(bearing_req[int(k)]), 1),
            }
            for k in front_idx
        ]
        isochrones[str(t)] = {
            "hour": int(t),
            "n_cells": n_t,
            "area_km2": round(area_t, 2),
            "max_distance_km": hf["head_distance_km"],
            "head_cell": hf["head_cell"],
            "head_bearing_deg": hf["head_bearing_deg"],
            "head_compass": hf["head_compass"],
            "farthest_cell_bearing_deg": hf["farthest_cell_bearing_deg"],
            "farthest_cell_compass": hf["farthest_cell_compass"],
            "n_front": len(front),
            "front": front,
            "confidence": _horizon_confidence(t),
        }

    # -- weather snapshot + timeline (ignition point's nearest grid point) ---
    snapshot = weather.snapshot(lat, lon, date_str, start_hour)
    timeline = weather.series(lat, lon, date_str, start_hour, n_hours=n_offsets)
    wind_eff_start = WIND_SPEED_MIX * snapshot["wind_speed_ms"] + WIND_GUST_MIX * snapshot["wind_gust_ms"]
    weather_block = {
        **snapshot,
        "rain_30d_mm": round(float(rain30[src]), 2),
        "dry_spell_days": round(float(dry_spell[src]), 1),
        "wind_effective_ms": round(float(wind_eff_start), 2),
        "time_mode": "time_dependent_hourly" if time_dependent else "start_hour_hold",
        "source": "Open-Meteo ERA5 archive hourly cache (2024, local America/Cuiaba), nearest 0.25-degree grid point",
    }

    # -- diagnostics: burn mask / mesh --------------------------------------
    burned_parents_in_mesh = sorted({mesh.parent_cells[i] for i in np.flatnonzero(burned_recent)})
    parents_in_mesh = sorted(set(mesh.parent_cells))
    burn_mask_block = {
        "rule": (
            "parent H3 res-6 cell had at least one prior active-fire detection in the 30 days "
            "before local_date (feature_store.fh_cell_fire_30d > 0; selected day excluded)"
        ),
        "window_days": BURN_WINDOW_DAYS,
        "source": "data/processed/feature_store.parquet :: fh_cell_fire_30d (strictly prior window)",
        "effect": (
            f"low-fuel residual: effective ROS x{BURNED_FUEL_FACTOR:g}; cells flagged "
            "burned_recent=true and low_fuel=true; traversal is still allowed at residual fuel"
        ),
        "hard_mask_rule": (
            "water_frac>=0.5 or water-dominant, builtup_frac>=0.5 or built-up-dominant, or "
            "fuel_factor<0.05 => impassable (burnable=false, blocked_reason set)"
        ),
        "ignition_burned": ignition_burned,
        "burned_parents_in_mesh": burned_parents_in_mesh,
        "n_burned_parents": len(burned_parents_in_mesh),
        "n_mesh_cells_burned_recent": int(burned_recent.sum()),
        "n_mesh_cells_burnable": int(burnable.sum()),
        "n_mesh_cells_hard_masked": int(hard_masked.sum()),
    }

    mesh_summary = {
        "radius_km": radius_km,
        "grid_disk_k": mesh.k,
        "n_cells": n,
        "n_parents": len(parents_in_mesh),
        "n_disk_cells_before_aoi_filter": mesh.n_disk_cells,
        "n_excluded_outside_aoi": mesh.n_excluded_outside_aoi,
        "n_excluded_beyond_radius": mesh.n_excluded_beyond_radius,
    }

    # -- cells list ----------------------------------------------------------
    reached_idx = np.flatnonzero(finite)
    # Sort by the reported (rounded) arrival time, then raw arrival, then index.
    reached_order = reached_idx[
        np.lexsort((reached_idx, arrival[reached_idx], arrival_out[reached_idx]))
    ]
    if include_unreached:
        unreached_idx = np.flatnonzero(~finite)
        unreached_order = unreached_idx[np.lexsort((unreached_idx, dist_req[unreached_idx]))]
        cell_order = np.concatenate([reached_order, unreached_order])
    else:
        cell_order = reached_order

    cells_out: list[dict[str, Any]] = []
    for i in cell_order:
        i = int(i)
        is_ign = i == src
        reason = _BLOCKED_CODES[int(blocked_code[i])]
        item: dict[str, Any] = {
            "h3_cell": mesh.cells[i],
            "parent_h3": mesh.parent_cells[i],
            "lat": round(float(mesh.lats[i]), 5),
            "lon": round(float(mesh.lons[i]), 5),
        }
        if include_rings:
            item["ring"] = [[float(la), float(lo)] for la, lo in mesh.rings[i]]
        item.update(
            {
                "arrival_h": round(float(arrival_out[i]), 2) if finite[i] else None,
                "distance_km": round(float(dist_req[i]), 2),
                "bearing_deg": round(float(bearing_req[i]), 1),
                "area_km2": round(float(mesh.area_km2[i]), 3),
                "fuel_factor": round(float(fuel[i]), 3),
                "fuel_effective": round(float(fuel_effective[i]), 3),
                "dominant_landcover": dominant[i],
                "burn_factor": round(float(burned_factor[i]), 2),
                "burnable": bool(burnable[i]),
                "hard_masked": bool(hard_masked[i]),
                "burned_recent": bool(burned_recent[i]),
                "low_fuel": bool(low_fuel[i]),
                "blocked_reason": reason,
                "is_ignition": is_ign,
                "ros_head_kph": round(float(ros_head[i]), 2),
            }
        )
        cells_out.append(item)

    # -- ignition block ------------------------------------------------------
    src_lat, src_lon = mesh.lats[src], mesh.lons[src]
    parent_pi = int(pidx[src])
    parent_lat, parent_lon = h3.cell_to_latlng(parent)
    ignition_block = {
        "lat": round(lat, 6),
        "lon": round(lon, 6),
        "h3_cell_res8": r8,
        "cell_lat": round(float(src_lat), 5),
        "cell_lon": round(float(src_lon), 5),
        "parent_h3": parent,
        "parent_lat": round(float(parent_lat), 5),
        "parent_lon": round(float(parent_lon), 5),
        "in_aoi": True,
        "status": status,
        "ignition_status": ignition_status,
        "burned_recent": ignition_burned,
        "ignition_burned": ignition_burned,
        "burnable": ignition_burnable,
        "hard_masked": ignition_hard_masked,
        "low_fuel": bool(low_fuel[src]),
        "blocked_reason": _BLOCKED_CODES[int(blocked_code[src])],
        "burn_factor": round(float(burned_factor[src]), 2),
        "dominant_landcover": dominant[src],
        "fuel_class": dominant[src],
        "fuel_factor": round(float(fuel[src]), 3),
        "fuel_effective": round(float(fuel_effective[src]), 3),
        "ros_head_kph": round(float(ros_head[src]), 2),
        "fh_cell_fire_30d": round(float(fh30[src]), 1),
        "fh_days_since_fire": round(float(days_since[src]), 1),
        "fh_neighbor_fire_30d": round(float(neighbor30[src]), 1),
        "wx_rain_30d_sum_mm": round(float(rain30[src]), 2),
        "wx_dry_spell_days": round(float(dry_spell[src]), 1),
        "rain_30d_mm": round(float(rain30[src]), 2),
        "dry_spell_days": round(float(dry_spell[src]), 1),
        "parent_lat_lon_source": "grid/Pantanal_E_res6_cells.parquet parent centroid",
    }

    # -- head fire block -----------------------------------------------------
    if head_fields["head_index"] is None:
        head_fire: dict[str, Any] | None = None
    else:
        head_i = int(head_fields["head_index"])
        head_fire = {
            "h3_cell": head_fields["head_cell"],
            "lat": round(float(mesh.lats[head_i]), 5),
            "lon": round(float(mesh.lons[head_i]), 5),
            "distance_km": head_fields["head_distance_km"],
            "arrival_h": head_fields["head_arrival_h"],
            "bearing_deg": head_fields["head_bearing_deg"],
            "compass": head_fields["head_compass"],
            "farthest_cell_bearing_deg": head_fields["farthest_cell_bearing_deg"],
            "farthest_cell_compass": head_fields["farthest_cell_compass"],
            "bearing_method": HEAD_BEARING_METHOD,
            "path": head_path,
        }

    # -- summary -------------------------------------------------------------
    summary = {
        "status": status,
        "ignition_status": ignition_status,
        "ignition_burned": ignition_burned,
        "horizon_hours": horizon_hours,
        "horizon_confidence": _horizon_confidence(horizon_hours),
        "head_fire_bearing_deg": head_fields["head_bearing_deg"],
        "head_fire_compass": head_fields["head_compass"],
        "head_fire_cell": head_fields["head_cell"],
        "head_fire_distance_km": head_fields["head_distance_km"],
        "farthest_cell_bearing_deg": head_fields["farthest_cell_bearing_deg"],
        "head_fire_bearing_method": HEAD_BEARING_METHOD,
        "wind_from_deg": snapshot["wind_from_deg"],
        "wind_toward_deg": snapshot["wind_toward_deg"],
        "wind_toward_compass": snapshot["wind_toward_compass"],
        "max_distance_km": round(max_distance_km, 2),
        "burned_area_km2": round(burned_area_km2, 2),
        "n_cells_in_mesh": n,
        "n_cells_reached": n_reached,
        "n_cells_burned": n_burned,
        "n_cells_spread": n_spread,
        "n_cells_burned_recent_reached": n_burned_recent_reached,
        "n_cells_burned_recent": n_burned_recent_reached,
        "n_burned_parents": len(burned_parents_in_mesh),
        "n_mesh_cells_burned_recent": int(burned_recent.sum()),
        "n_mesh_cells_hard_masked": int(hard_masked.sum()),
        "n_mesh_cells_burnable": int(burnable.sum()),
        "mean_arrival_h": mean_arrival_h,
        "weather_hours_clamped": clamped_hours,
        "mesh": mesh_summary,
    }

    result: dict[str, Any] = {
        "engine": ENGINE,
        "model_version": MODEL_VERSION,
        "request": {
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "local_date": date_str,
            "start_hour": start_hour,
            "horizon_hours": horizon_hours,
            "radius_km": radius_km,
            "include_unreached": bool(include_unreached),
            "include_rings": bool(include_rings),
            "time_dependent": bool(time_dependent),
        },
        "aoi": {
            "name": data.aoi_name,
            "bbox_wgs84": [float(v) for v in data.bbox],
            "parent_resolution": H3_PARENT_RES,
            "mesh_resolution": H3_MESH_RES,
            "n_parent_cells": len(data.parent_ids),
        },
        "model": _model_block(time_dependent),
        "ignition": ignition_block,
        "weather": weather_block,
        "weather_timeline": timeline,
        "burn_mask": burn_mask_block,
        "times_h": [int(t) for t in checkpoints],
        "cells": cells_out,
        "isochrones": isochrones,
        "head_fire": head_fire,
        "summary": summary,
        "caveats": list(CAVEATS),
    }
    return result


def warm_up() -> dict[str, Any]:
    """Preload all read-only engine tables (parent features, weather store).

    Call once when a long-running server starts so that the first interactive
    ``simulate_spread`` call is fast (sub-second).  Safe to call repeatedly.
    """
    data = _engine_data()
    weather = load_hourly_weather()
    return {
        "n_parent_cells": len(data.parent_ids),
        "n_context_dates": len(data.dates),
        "n_weather_grid_points": weather.n_grid,
        "n_weather_hours": weather.n_hours,
        "weather_repaired_values": weather.n_repaired,
        "context_missing_filled": data.n_ctx_missing_filled,
        "parent_feature_columns": ["fuel/terrain/road/builtup from static_features.parquet", "30d fire/rain/dry-spell context from feature_store.parquet"],
    }


def main() -> None:
    """Quick CLI smoke run: ``python -m h3wildfire.spread``."""
    import argparse

    parser = argparse.ArgumentParser(description="Run a local H3 res-8 spread simulation.")
    parser.add_argument("--lat", type=float, default=-16.38109)
    parser.add_argument("--lon", type=float, default=-56.11480)
    parser.add_argument("--date", default="2024-09-12")
    parser.add_argument("--hour", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--radius", type=float, default=DEFAULT_RADIUS_KM)
    parser.add_argument("--no-unreached", action="store_true", help="Omit unreached mesh cells.")
    parser.add_argument("--no-rings", action="store_true", help="Omit cell boundary rings.")
    parser.add_argument("--static-weather", action="store_true", help="Hold start-hour weather instead of hourly updates.")
    parser.add_argument("--out", default=None, help="Optional path to write the result JSON.")
    args = parser.parse_args()

    result = simulate_spread(
        args.lat,
        args.lon,
        args.date,
        args.hour,
        horizon_hours=args.horizon,
        radius_km=args.radius,
        include_unreached=not args.no_unreached,
        include_rings=not args.no_rings,
        time_dependent=not args.static_weather,
    )
    s = result["summary"]
    print(f"status={s['status']}  head={s['head_fire_bearing_deg']} ({s['head_fire_compass']})  "
          f"max_dist={s['max_distance_km']} km  area={s['burned_area_km2']} km2  "
          f"cells={s['n_cells_burned']}/{s['n_cells_in_mesh']}  wind_toward={s['wind_toward_deg']} ({s['wind_toward_compass']})")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
