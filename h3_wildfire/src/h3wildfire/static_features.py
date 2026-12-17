"""Static per-cell features for the Pantanal_E pilot (H3 resolution 6).

The module builds one row per H3 cell with three static feature groups:

* ESA WorldCover 2021 v200 (10 m land cover): class-area fractions, dominant
  class, burnable fraction, built-up fraction and distance to built-up areas.
* Copernicus DEM GLO-30 (30 m DSM): elevation statistics, Horn slope, aspect
  (sin/cos), an elevation-derived oxygen partial-pressure proxy and coverage.
* OpenStreetMap via the Overpass API: road length/density (by road group and
  surface), nearest-road distances, OSM place/settlement counts and distances.

Metric processing uses EPSG:32721 (WGS 84 / UTM zone 21S), which covers the
AOI (lon -57..-55, lat -18..-16).  Raw downloads are cached under
``data/raw/static`` and per-group intermediates are written under
``data/interim/static``.  The merged table is written to
``data/processed/static_features.parquet``.

Design choices worth knowing:

* WorldCover class fractions are computed from the native 10 m pixels by
  masking each H3 cell polygon in the source tile window and counting classes.
  A 100 m modal grid was tested first but erased most small built-up patches
  (e.g. Poconé); native 10 m counts keep the class area balance while still
  taking only seconds for the 1,273 pilot cells.
* The DEM is mosaicked on its native 1 arcsecond WGS 84 grid, warped once to a
  30 m UTM 21S grid and differentiated with Horn's 3x3 operator so slope and
  aspect are computed in metres.  Tiles outside the AOI bbox are read from the
  public Copernicus COG URLs only for the small cell-border slivers (and those
  slivers are cached under ``data/raw/static/dem_slivers``).
* OSM is fetched over the cell bounds padded by 0.25 deg so that full edge
  cells and nearby context are available for distances.  The OSM snapshot is
  current (December 2026), not historical; see the memo.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.features import geometry_mask, rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, mapping
from shapely.strtree import STRtree

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

METRIC_CRS = "EPSG:32721"  # WGS 84 / UTM zone 21S
WGS84_CRS = "EPSG:4326"

USER_AGENT = "h3-wildfire-research/1.0 (static features; academic project)"

# OSM query buffer (degrees) around the union of cell bounds, and the buffer
# used when searching for the nearest WorldCover built-up pixel.
OSM_BUFFER_DEG = 0.25
BUILTUP_BUFFER_DEG = 0.25

# WorldCover native grid: 10 m at the equator, stored in a 3x3 degree tiling
# grid with 1/12000 degree pixels.
WC_NATIVE_RES_DEG = 1.0 / 12000.0
DEM_NATIVE_RES_DEG = 1.0 / 3600.0
TERRAIN_RES_M = 30.0

WORLDCOVER_CLASSES: dict[int, str] = {
    10: "tree",
    20: "shrub",
    30: "grass",
    40: "crop",
    50: "builtup",
    60: "bare",
    70: "snow",
    80: "water",
    90: "wetland",
    95: "mangrove",
    100: "moss",
}
WORLDCOVER_CLASS_CODES: list[int] = list(WORLDCOVER_CLASSES)
WORLDCOVER_CLASS_NAMES: dict[int, str] = dict(WORLDCOVER_CLASSES)
# Teaching proxy for "fuel that can burn": tree, shrub, grass, crop, wetland,
# mangrove.  Built-up, bare/sparse, water, snow and moss are non-burnable.
BURNABLE_CLASSES: tuple[int, ...] = (10, 20, 30, 40, 90, 95)

# OSM highway taxonomy.
OSM_DROPPED_HIGHWAYS: set[str] = {
    "proposed",
    "construction",
    "abandoned",
    "disused",
    "services",
    "rest_area",
    "platform",
    "bus_stop",
    "raceway",
    "bus_guideway",
    "escape",
}
OSM_ROAD_GROUPS: dict[str, set[str]] = {
    "major": {
        "motorway",
        "motorway_link",
        "trunk",
        "trunk_link",
        "primary",
        "primary_link",
        "secondary",
        "secondary_link",
        "tertiary",
        "tertiary_link",
    },
    "minor": {"unclassified", "residential", "service", "living_street", "road"},
    "track": {"track"},
    "path": {"path", "footway", "cycleway", "bridleway", "steps", "pedestrian"},
}
OSM_ROAD_GROUP_ORDER: list[str] = ["major", "minor", "track", "path", "other"]
OSM_PAVED_SURFACES: set[str] = {
    "asphalt",
    "concrete",
    "paved",
    "paving_stones",
    "paving_stone",
    "sett",
    "metal",
    "wood",
    "concrete:plates",
    "concrete:lanes",
}
OSM_UNPAVED_SURFACES: set[str] = {
    "unpaved",
    "ground",
    "dirt",
    "gravel",
    "fine_gravel",
    "pebblestone",
    "compacted",
    "earth",
    "mud",
    "sand",
    "grass",
    "clay",
    "rock",
    "salt",
    "snow",
    "ice",
    "woodchips",
}
# Populated places used for the settlement count / nearest-settlement distance.
# Suburb, neighbourhood and city_block are urban sub-units and are counted only
# in the broader osm_place_count.
OSM_SETTLEMENT_PLACES: set[str] = {
    "city",
    "town",
    "village",
    "hamlet",
    "isolated_dwelling",
    "locality",
    "farm",
}

OSM_LAYERS: list[dict[str, Any]] = [
    {
        "name": "highways",
        "element": "way",
        "filter": '["highway"]',
        "out": "out body geom;",
        "filename": "osm_highways_pantanal_e.json",
        "timeout": 300,
    },
    {
        "name": "places",
        "element": "node",
        "filter": '["place"]',
        "out": "out body;",
        "filename": "osm_places_pantanal_e.json",
        "timeout": 180,
    },
]
OSM_ENDPOINTS: list[str] = [
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

# Final feature column order (h3_cell is prepended).
WC_FRACTION_COLUMNS: list[str] = [f"lc_{WORLDCOVER_CLASSES[c]}_frac" for c in WORLDCOVER_CLASS_CODES]
WC_COLUMNS: list[str] = (
    WC_FRACTION_COLUMNS
    + [
        "lc_burnable_frac",
        "lc_dominant_code",
        "lc_dominant",
        "lc_dominant_frac",
        "lc_valid_frac",
    ]
)
BUILTUP_COLUMNS: list[str] = ["dist_nearest_builtup_m", "dist_nearest_builtup_cell_m"]
TERRAIN_COLUMNS: list[str] = [
    "elev_mean_m",
    "elev_min_m",
    "elev_max_m",
    "elev_std_m",
    "elev_range_m",
    "slope_mean_deg",
    "slope_max_deg",
    "slope_p90_deg",
    "slope_std_deg",
    "aspect_sin",
    "aspect_cos",
    "aspect_strength",
    "oxygen_proxy_hpa",
    "terrain_valid_frac",
]
ROAD_COLUMNS: list[str] = [
    "road_len_km",
    "road_density_km_per_km2",
    "road_len_major_km",
    "road_len_minor_km",
    "road_len_track_km",
    "road_len_path_km",
    "road_len_other_km",
    "road_len_unpaved_km",
    "road_len_paved_km",
    "dist_nearest_road_m",
    "dist_nearest_road_cell_m",
    "dist_nearest_major_road_m",
]
PLACE_COLUMNS: list[str] = [
    "osm_place_count",
    "osm_settlement_count",
    "dist_nearest_place_m",
    "dist_nearest_settlement_m",
]
OSM_COLUMNS: list[str] = ROAD_COLUMNS + PLACE_COLUMNS
ALL_FEATURE_COLUMNS: list[str] = WC_COLUMNS + BUILTUP_COLUMNS + TERRAIN_COLUMNS + OSM_COLUMNS

FEATURE_GROUPS: dict[str, list[str]] = {
    "worldcover": WC_COLUMNS,
    "settlement_builtup": BUILTUP_COLUMNS,
    "terrain": TERRAIN_COLUMNS,
    "roads": ROAD_COLUMNS,
    "osm_places": PLACE_COLUMNS,
}

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "lc_tree_frac": "Area fraction of WorldCover class 10 (tree cover).",
    "lc_shrub_frac": "Area fraction of WorldCover class 20 (shrubland).",
    "lc_grass_frac": "Area fraction of WorldCover class 30 (grassland).",
    "lc_crop_frac": "Area fraction of WorldCover class 40 (cropland).",
    "lc_builtup_frac": "Area fraction of WorldCover class 50 (built-up).",
    "lc_bare_frac": "Area fraction of WorldCover class 60 (bare / sparse vegetation).",
    "lc_snow_frac": "Area fraction of WorldCover class 70 (snow and ice; zero here).",
    "lc_water_frac": "Area fraction of WorldCover class 80 (permanent water bodies).",
    "lc_wetland_frac": "Area fraction of WorldCover class 90 (herbaceous wetland).",
    "lc_mangrove_frac": "Area fraction of WorldCover class 95 (mangroves; zero here).",
    "lc_moss_frac": "Area fraction of WorldCover class 100 (moss and lichen; zero here).",
    "lc_burnable_frac": "tree+shrub+grass+crop+wetland+mangrove fractions (teaching proxy for burnable fuel).",
    "lc_dominant_code": "WorldCover code (10-100) of the modal class in the cell.",
    "lc_dominant": "Name of the modal WorldCover class in the cell.",
    "lc_dominant_frac": "Area fraction of the modal WorldCover class.",
    "lc_valid_frac": "Share of expected 10 m WorldCover pixels assigned to the cell (coverage, capped at 1).",
    "dist_nearest_builtup_m": "Centroid distance (m, UTM 21S) to the nearest WorldCover built-up 10 m pixel centre (search buffer 0.25 deg).",
    "dist_nearest_builtup_cell_m": "Minimum distance (m) from the cell to the nearest built-up pixel; 0 if the cell contains built-up.",
    "elev_mean_m": "Mean Copernicus DEM GLO-30 elevation (m, EGM2008 orthometric) over 30 m UTM 21S pixels.",
    "elev_min_m": "Minimum DEM elevation (m).",
    "elev_max_m": "Maximum DEM elevation (m).",
    "elev_std_m": "Standard deviation of DEM elevation (m).",
    "elev_range_m": "elev_max_m - elev_min_m (m).",
    "slope_mean_deg": "Mean Horn (1981) 3x3 slope (degrees) from the 30 m UTM 21S DEM.",
    "slope_max_deg": "Maximum 30 m slope (degrees) in the cell.",
    "slope_p90_deg": "90th percentile of 30 m slope (degrees).",
    "slope_std_deg": "Standard deviation of 30 m slope (degrees).",
    "aspect_sin": "Sine of the slope-weighted circular mean downslope aspect (bearing clockwise from north); 0 when flat.",
    "aspect_cos": "Cosine of the slope-weighted circular mean downslope aspect; 0 when flat.",
    "aspect_strength": "Resultant length of the weighted aspect vector (0 = no preferred direction, 1 = consistent).",
    "oxygen_proxy_hpa": "Elevation-derived O2 partial-pressure proxy: 0.20946 * 1013.25 * (1 - 2.25577e-5 * elev_mean_m)^5.25588 (hPa).",
    "terrain_valid_frac": "Share of the cell's 30 m pixels with valid elevation and slope.",
    "road_len_km": "Total OSM highway length clipped to the cell (km); proposed/construction/services/etc. excluded.",
    "road_density_km_per_km2": "road_len_km divided by H3 cell area (km2, UTM 21S).",
    "road_len_major_km": "Length of motorway/trunk/primary/secondary/tertiary roads and their links (km).",
    "road_len_minor_km": "Length of unclassified/residential/service/living_street/road ways (km).",
    "road_len_track_km": "Length of highway=track ways (km).",
    "road_len_path_km": "Length of path/footway/cycleway/bridleway/steps/pedestrian ways (km).",
    "road_len_other_km": "Length of any other non-dropped highway type (km; zero in this dataset).",
    "road_len_unpaved_km": "Length with an explicitly unpaved surface tag; highway=track with no surface is counted as unpaved (km).",
    "road_len_paved_km": "Length with an explicitly paved surface tag (km).",
    "dist_nearest_road_m": "Centroid distance (m) to the nearest OSM road centreline (any non-dropped highway way).",
    "dist_nearest_road_cell_m": "Minimum distance (m) from the cell to the nearest OSM road; 0 if a road enters the cell.",
    "dist_nearest_major_road_m": "Centroid distance (m) to the nearest major road (motorway/trunk/primary/secondary/tertiary + links).",
    "osm_place_count": "Number of OSM place=* nodes inside the cell (any place value, including city_block/suburb/neighbourhood).",
    "osm_settlement_count": "Number of populated-place nodes inside the cell (city/town/village/hamlet/isolated_dwelling/locality/farm).",
    "dist_nearest_place_m": "Centroid distance (m) to the nearest OSM place=* node (any place value).",
    "dist_nearest_settlement_m": "Centroid distance (m) to the nearest populated-place node.",
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _log_default(message: str) -> None:
    print(message, flush=True)


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _expand_bounds(
    bounds: Iterable[float], buffer: float
) -> tuple[float, float, float, float]:
    """Expand (minx, miny, maxx, maxy) by ``buffer`` and round to 3 decimals."""
    minx, miny, maxx, maxy = (float(v) for v in bounds)
    return (
        round(minx - buffer, 3),
        round(miny - buffer, 3),
        round(maxx + buffer, 3),
        round(maxy + buffer, 3),
    )


def _snap_grid(
    bounds: Iterable[float], resolution: float
) -> tuple[tuple[float, float, float, float], tuple[int, int]]:
    """Return an outward-snapped grid bounds and (rows, cols) shape."""
    minx, miny, maxx, maxy = (float(v) for v in bounds)
    west = math.floor(minx / resolution) * resolution
    south = math.floor(miny / resolution) * resolution
    east = math.ceil(maxx / resolution) * resolution
    north = math.ceil(maxy / resolution) * resolution
    rows = int(round((north - south) / resolution))
    cols = int(round((east - west) / resolution))
    return (west, south, east, north), (rows, cols)


def _wc_tile_name(lat_origin: int, lon_origin: int) -> str:
    return (
        ("N" if lat_origin >= 0 else "S")
        + f"{abs(lat_origin):02d}"
        + ("E" if lon_origin >= 0 else "W")
        + f"{abs(lon_origin):03d}"
    )


def _wc_tile_filename(tile: str) -> str:
    return f"ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"


def _dem_tile_name(lat_origin: int, lon_origin: int) -> str:
    return (
        "Copernicus_DSM_COG_10_"
        + ("N" if lat_origin >= 0 else "S")
        + f"{abs(lat_origin):02d}_00_"
        + ("E" if lon_origin >= 0 else "W")
        + f"{abs(lon_origin):03d}_00_DEM"
    )


def _needed_wc_tiles(bounds: Iterable[float]) -> list[tuple[int, int]]:
    """WorldCover 3-degree tiles needed to cover (minx, miny, maxx, maxy)."""
    minx, miny, maxx, maxy = (float(v) for v in bounds)
    lat_origins = sorted({math.floor(miny / 3) * 3, math.floor(maxy / 3) * 3})
    lon_origins = sorted({math.floor(minx / 3) * 3, math.floor(maxx / 3) * 3})
    return [(lat, lon) for lat in lat_origins for lon in lon_origins]


def _needed_dem_tiles(bounds: Iterable[float]) -> list[tuple[int, int]]:
    """Copernicus DEM 1-degree tiles needed to cover (minx, miny, maxx, maxy)."""
    minx, miny, maxx, maxy = (float(v) for v in bounds)
    lat_rows = list(range(math.floor(miny), math.floor(maxy) + 1))
    lon_cols = list(range(math.floor(minx), math.floor(maxx) + 1))
    return [(lat, lon) for lat in lat_rows for lon in lon_cols]


def _aoi_dem_tiles(bbox_wgs84: Iterable[float]) -> list[tuple[int, int]]:
    """1-degree tiles covering a bbox (half-open on the max side)."""
    min_lon, min_lat, max_lon, max_lat = (float(v) for v in bbox_wgs84)
    lat_rows = list(range(math.floor(min_lat), math.ceil(max_lat)))
    lon_cols = list(range(math.floor(min_lon), math.ceil(max_lon)))
    return [(lat, lon) for lat in lat_rows for lon in lon_cols]


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_json_default)
        fh.write("\n")


# ---------------------------------------------------------------------------
# Generic download / HTTP helpers
# ---------------------------------------------------------------------------


def _download_file(
    url: str,
    dest: Path,
    *,
    force: bool = False,
    log: Callable[[str], None] = _log_default,
    retries: int = 2,
) -> Path:
    """Download ``url`` to ``dest`` with a cached-file shortcut and size check."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        log(f"  [cache] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            head = requests.head(url, headers={"User-Agent": USER_AGENT}, timeout=60)
            head.raise_for_status()
            expected = int(head.headers.get("Content-Length", "0") or 0)
            tmp = dest.with_suffix(dest.suffix + ".part")
            started = time.time()
            log(
                f"  [download] {dest.name}"
                + (f" ({expected / 1e6:.1f} MB)" if expected else "")
            )
            with requests.get(
                url, headers={"User-Agent": USER_AGENT}, stream=True, timeout=180
            ) as response:
                response.raise_for_status()
                with tmp.open("wb") as fh:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
            got = tmp.stat().st_size
            if expected and got != expected:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(
                    f"size mismatch for {dest.name}: got {got}, expected {expected}"
                )
            tmp.replace(dest)
            log(
                f"  [download] {dest.name} {got / 1e6:.1f} MB in {time.time() - started:.1f}s"
            )
            return dest
        except Exception as exc:  # noqa: BLE001 - network errors are retried
            last_error = exc
            log(f"  [download] {dest.name} attempt {attempt} failed: {type(exc).__name__}")
            if attempt < retries:
                time.sleep(3)
    raise RuntimeError(f"Could not download {url}: {last_error}")


# ---------------------------------------------------------------------------
# Cell table loading
# ---------------------------------------------------------------------------


def grid_path(cfg: dict[str, Any]) -> Path:
    name = f"{cfg['aoi']['name']}_res{cfg['h3']['resolution']}_cells.parquet"
    return Path(cfg["paths"]["grid"]) / name


def load_cells(cfg: dict[str, Any]) -> gpd.GeoDataFrame:
    """Load the pre-built H3 pilot grid, preserving its row order."""
    path = grid_path(cfg)
    if not path.exists():
        raise FileNotFoundError(
            f"H3 grid not found at {path}; run scripts/00_build_h3_grid.py first"
        )
    cells = gpd.read_parquet(path)
    if cells.crs is None:
        cells = cells.set_crs(WGS84_CRS)
    elif cells.crs.to_epsg() != 4326:
        cells = cells.to_crs(WGS84_CRS)
    if "h3_cell" not in cells.columns:
        raise ValueError(f"Grid table {path} has no h3_cell column")
    if cells["h3_cell"].duplicated().any():
        raise ValueError("Grid table contains duplicated h3_cell values")
    return cells


def _cells_utm(cells: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = cells[["h3_cell", "geometry"]].to_crs(METRIC_CRS).copy()
    out["cell_area_m2"] = out.geometry.area
    out["cell_area_km2"] = out["cell_area_m2"] / 1e6
    return out


def _centroids_utm(cells_utm: gpd.GeoDataFrame) -> tuple[np.ndarray, np.ndarray]:
    cent = cells_utm.geometry.centroid
    return cent.x.to_numpy(dtype=float), cent.y.to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# WorldCover 2021 v200
# ---------------------------------------------------------------------------


def download_worldcover_tiles(
    cfg: dict[str, Any],
    cells: gpd.GeoDataFrame,
    *,
    force: bool = False,
    log: Callable[[str], None] = _log_default,
) -> dict[str, Path]:
    """Ensure the WorldCover tiles covering the cell bounds are cached."""
    root = cfg["static"]["worldcover_url_root"].rstrip("/")
    wc_dir = Path(cfg["paths"]["raw_static"]) / "worldcover"
    wc_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for lat_origin, lon_origin in _needed_wc_tiles(cells.total_bounds):
        tile = _wc_tile_name(lat_origin, lon_origin)
        url = f"{root}/{_wc_tile_filename(tile)}"
        dest = wc_dir / _wc_tile_filename(tile)
        paths[tile] = _download_file(url, dest, force=force, log=log)
    return paths


def _open_wc_tiles(tile_paths: dict[str, Path]) -> dict[str, dict[str, Any]]:
    tiles: dict[str, dict[str, Any]] = {}
    for tile, path in sorted(tile_paths.items()):
        with rasterio.open(path) as ds:
            tiles[tile] = {
                "path": str(path),
                "left": float(ds.bounds.left),
                "bottom": float(ds.bounds.bottom),
                "right": float(ds.bounds.right),
                "top": float(ds.bounds.top),
                "width": int(ds.width),
                "height": int(ds.height),
            }
    return tiles


def _scan_worldcover_cell_counts(
    cells: gpd.GeoDataFrame,
    tiles: dict[str, dict[str, Any]],
    log: Callable[[str], None] = _log_default,
) -> tuple[np.ndarray, np.ndarray]:
    """Count WorldCover classes at native 10 m inside each H3 cell polygon.

    Returns (counts[n_cells, 256], assigned_pixels[n_cells]).  Each cell is
    intersected with the source tile windows it overlaps; pixels whose centre
    falls inside the cell polygon are counted exactly once.
    """
    n_cells = len(cells)
    counts = np.zeros((n_cells, 256), dtype=np.int64)
    assigned = np.zeros(n_cells, dtype=np.int64)
    sources = {tile: rasterio.open(info["path"]) for tile, info in tiles.items()}
    started = time.time()
    try:
        for idx, poly in enumerate(cells.geometry):
            minx, miny, maxx, maxy = poly.bounds
            for tile, info in tiles.items():
                ix0 = max(minx, info["left"])
                ix1 = min(maxx, info["right"])
                iy0 = max(miny, info["bottom"])
                iy1 = min(maxy, info["top"])
                if ix0 >= ix1 or iy0 >= iy1:
                    continue
                ds = sources[tile]
                c0 = max(0, int(math.floor((ix0 - info["left"]) / WC_NATIVE_RES_DEG)) - 1)
                c1 = min(
                    ds.width,
                    int(math.ceil((ix1 - info["left"]) / WC_NATIVE_RES_DEG)) + 1,
                )
                r0 = max(0, int(math.floor((info["top"] - iy1) / WC_NATIVE_RES_DEG)) - 1)
                r1 = min(
                    ds.height,
                    int(math.ceil((info["top"] - iy0) / WC_NATIVE_RES_DEG)) + 1,
                )
                if c1 <= c0 or r1 <= r0:
                    continue
                arr = ds.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
                win_transform = from_origin(
                    info["left"] + c0 * WC_NATIVE_RES_DEG,
                    info["top"] - r0 * WC_NATIVE_RES_DEG,
                    WC_NATIVE_RES_DEG,
                    WC_NATIVE_RES_DEG,
                )
                mask = geometry_mask(
                    [mapping(poly)],
                    out_shape=arr.shape,
                    transform=win_transform,
                    invert=True,
                    all_touched=False,
                )
                vals = arr[mask]
                if vals.size:
                    counts[idx] += np.bincount(vals, minlength=256)
                    assigned[idx] += int(vals.size)
            if idx == 0 or (idx + 1) % 250 == 0 or idx + 1 == n_cells:
                log(f"  WorldCover cells {idx + 1}/{n_cells} ({time.time() - started:.1f}s)")
    finally:
        for ds in sources.values():
            ds.close()
    return counts, assigned


def _scan_builtup_points(
    tiles: dict[str, dict[str, Any]],
    bounds: Iterable[float],
    buffer_deg: float,
    *,
    chunk_rows: int = 1500,
) -> tuple[np.ndarray, np.ndarray]:
    """Find WorldCover built-up (class 50) 10 m pixel centres near the cells.

    Search area = cell bounds expanded by ``buffer_deg``.  Returns projected
    UTM 21S point coordinates (x, y).  Tile reads are chunked to bound memory.
    """
    min_lon, min_lat, max_lon, max_lat = _expand_bounds(bounds, buffer_deg)
    lons: list[np.ndarray] = []
    lats: list[np.ndarray] = []
    for tile, info in tiles.items():
        ix0 = max(min_lon, info["left"])
        ix1 = min(max_lon, info["right"])
        iy0 = max(min_lat, info["bottom"])
        iy1 = min(max_lat, info["top"])
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        c0 = max(0, int(math.floor((ix0 - info["left"]) / WC_NATIVE_RES_DEG)))
        c1 = min(info["width"], int(math.ceil((ix1 - info["left"]) / WC_NATIVE_RES_DEG)))
        r0 = max(0, int(math.floor((info["top"] - iy1) / WC_NATIVE_RES_DEG)))
        r1 = min(info["height"], int(math.ceil((info["top"] - iy0) / WC_NATIVE_RES_DEG)))
        if c1 <= c0 or r1 <= r0:
            continue
        with rasterio.open(info["path"]) as ds:
            for row_start in range(r0, r1, chunk_rows):
                row_end = min(row_start + chunk_rows, r1)
                arr = ds.read(1, window=Window(c0, row_start, c1 - c0, row_end - row_start))
                rr, cc = np.where(arr == 50)
                if rr.size == 0:
                    continue
                lon = info["left"] + (c0 + cc + 0.5) * WC_NATIVE_RES_DEG
                lat = info["top"] - (row_start + rr + 0.5) * WC_NATIVE_RES_DEG
                keep = (
                    (lon >= min_lon)
                    & (lon <= max_lon)
                    & (lat >= min_lat)
                    & (lat <= max_lat)
                )
                if keep.any():
                    lons.append(lon[keep])
                    lats.append(lat[keep])
    if not lons:
        return np.array([], dtype=float), np.array([], dtype=float)
    lon_all = np.concatenate(lons)
    lat_all = np.concatenate(lats)
    from pyproj import Transformer

    transformer = Transformer.from_crs(WGS84_CRS, METRIC_CRS, always_xy=True)
    x, y = transformer.transform(lon_all, lat_all)
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


def _builtup_distances(
    cells: gpd.GeoDataFrame,
    cells_utm: gpd.GeoDataFrame,
    builtup_px_per_cell: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Centroid distance and cell-to-built-up distance from built-up points."""
    n = len(cells)
    if bx.size == 0:
        return np.full(n, np.nan), np.full(n, np.nan)
    cx, cy = _centroids_utm(cells_utm)
    tree = cKDTree(np.column_stack([bx, by]))
    dist_centroid = tree.query(np.column_stack([cx, cy]))[0]
    built_pts = np.asarray(gpd.points_from_xy(bx, by))
    strtree = STRtree(built_pts)
    cell_geoms = cells_utm.geometry.to_numpy()
    dist_cell = np.zeros(n, dtype=float)
    no_built = builtup_px_per_cell == 0
    for i in np.where(no_built)[0]:
        j = int(strtree.nearest(cell_geoms[i]))
        dist_cell[i] = float(cell_geoms[i].distance(built_pts[j]))
    return dist_centroid.astype(float), dist_cell


def build_worldcover_features(
    cells: gpd.GeoDataFrame,
    cfg: dict[str, Any],
    *,
    force_download: bool = False,
    log: Callable[[str], None] = _log_default,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build WorldCover land-cover fractions, dominance and built-up distances."""
    log("WorldCover 2021 v200: ensuring tiles and counting 10 m classes")
    tile_paths = download_worldcover_tiles(cfg, cells, force=force_download, log=log)
    tiles = _open_wc_tiles(tile_paths)
    counts, assigned = _scan_worldcover_cell_counts(cells, tiles, log=log)

    cells_utm = _cells_utm(cells)
    code_counts = counts[:, WORLDCOVER_CLASS_CODES]
    valid_px = code_counts.sum(axis=1)
    frac = np.full((len(cells), len(WORLDCOVER_CLASS_CODES)), np.nan, dtype=float)
    has_pixels = valid_px > 0
    frac[has_pixels] = code_counts[has_pixels] / valid_px[has_pixels, None]
    fraction_df = pd.DataFrame(frac, columns=WC_FRACTION_COLUMNS)

    # Expected number of 10 m pixels inside each cell, using the local WGS84
    # pixel area at the cell centroid.  The ratio is a coverage estimate; it is
    # slightly above/below 1 because of the polygon-vs-pixel grid and the UTM
    # cell area approximation.
    earth_radius = 6371008.8
    lat_rad = np.radians(cells["lat"].to_numpy(dtype=float))
    pix_lon_m = 2.0 * math.pi * earth_radius * np.cos(lat_rad) / 360.0 / 12000.0
    pix_lat_m = 2.0 * math.pi * earth_radius / 360.0 / 12000.0
    expected_px = cells_utm["cell_area_m2"].to_numpy(dtype=float) / (pix_lon_m * pix_lat_m)
    coverage_raw = np.where(expected_px > 0, assigned / expected_px, np.nan)
    coverage = np.clip(coverage_raw, 0.0, 1.0)

    dominant_idx = np.argmax(code_counts, axis=1)
    dominant_code = np.array(WORLDCOVER_CLASS_CODES, dtype=np.int16)[dominant_idx]
    dominant_name = np.array(
        [WORLDCOVER_CLASSES[int(c)] for c in dominant_code], dtype=object
    )
    dominant_frac = np.where(has_pixels, code_counts.max(axis=1) / np.maximum(valid_px, 1), np.nan)
    burnable_codes = [WORLDCOVER_CLASS_CODES.index(c) for c in BURNABLE_CLASSES]
    burnable_frac = (
        code_counts[:, burnable_codes].sum(axis=1) / np.maximum(valid_px, 1)
        if has_pixels.any()
        else np.full(len(cells), np.nan)
    )
    burnable_frac = np.where(has_pixels, burnable_frac, np.nan)

    df = pd.DataFrame(
        {
            "h3_cell": cells["h3_cell"].to_numpy(),
            **{col: frac[:, j] for j, col in enumerate(WC_FRACTION_COLUMNS)},
            "lc_burnable_frac": burnable_frac,
            "lc_dominant_code": dominant_code,
            "lc_dominant": dominant_name,
            "lc_dominant_frac": dominant_frac,
            "lc_valid_frac": coverage,
        }
    )

    # Built-up context: scan 10 m built-up pixels in cells + buffer.
    log(f"WorldCover built-up: scanning {BUILTUP_BUFFER_DEG} deg buffer at 10 m")
    started = time.time()
    bx, by = _scan_builtup_points(tiles, cells.total_bounds, BUILTUP_BUFFER_DEG)
    builtup_px = counts[:, 50]
    dist_centroid, dist_cell = _builtup_distances(cells, cells_utm, builtup_px, bx, by)
    df["dist_nearest_builtup_m"] = dist_centroid
    df["dist_nearest_builtup_cell_m"] = dist_cell
    log(
        f"WorldCover done: {int(valid_px.sum())} class pixels, "
        f"{len(bx)} built-up pixels in buffer, {int((builtup_px > 0).sum())} cells "
        f"with built-up ({time.time() - started:.1f}s scan)"
    )

    meta = {
        "source": "ESA WorldCover 2021 v200 (10 m land cover)",
        "url_root": cfg["static"]["worldcover_url_root"],
        "tiles": sorted(tiles.keys()),
        "tile_paths": {tile: info["path"] for tile, info in tiles.items()},
        "native_resolution_deg": WC_NATIVE_RES_DEG,
        "class_fraction_method": (
            "native 10 m pixel class counts inside each H3 cell polygon "
            "(pixel centre in polygon); class fractions = count / valid pixel count"
        ),
        "class_codes": {str(k): v for k, v in WORLDCOVER_CLASSES.items()},
        "burnable_classes": list(BURNABLE_CLASSES),
        "burnable_definition": "tree+shrub+grass+crop+wetland+mangrove (teaching proxy)",
        "coverage_definition": "assigned 10 m pixels / expected pixels from UTM cell area and local pixel area; capped at 1",
        "coverage_raw_min": float(np.nanmin(coverage_raw)),
        "coverage_raw_max": float(np.nanmax(coverage_raw)),
        "coverage_raw_mean": float(np.nanmean(coverage_raw)),
        "builtup_pixels_in_cells": int(builtup_px.sum()),
        "builtup_cells": int((builtup_px > 0).sum()),
        "builtup_buffer_deg": BUILTUP_BUFFER_DEG,
        "builtup_points_in_buffer": int(bx.size),
        "builtup_distance_method": (
            "distance from cell centroid to nearest built-up 10 m pixel centre; "
            "cell distance = 0 if built-up inside cell, else minimum distance from "
            "the cell polygon to the nearest built-up pixel in the buffered search area"
        ),
        "class_fraction_means": {
            col: float(np.nanmean(df[col])) for col in WC_FRACTION_COLUMNS
        },
    }
    return df, meta


# ---------------------------------------------------------------------------
# Copernicus DEM GLO-30
# ---------------------------------------------------------------------------


def _dem_url(cfg: dict[str, Any], name: str) -> str:
    root = cfg["static"]["dem_url_root"].rstrip("/")
    return f"{root}/{name}/{name}.tif"


def download_dem_aoi_tiles(
    cfg: dict[str, Any],
    *,
    force: bool = False,
    log: Callable[[str], None] = _log_default,
) -> dict[str, Path]:
    """Cache the four 1-degree DEM tiles covering the configured AOI bbox."""
    dem_dir = Path(cfg["paths"]["raw_static"]) / "dem"
    dem_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for lat, lon in _aoi_dem_tiles(cfg["aoi"]["bbox_wgs84"]):
        name = _dem_tile_name(lat, lon)
        dest = dem_dir / name / f"{name}.tif"
        paths[name] = _download_file(_dem_url(cfg, name), dest, force=force, log=log)
    return paths


def _read_dem_window(
    name: str,
    window: Window,
    *,
    local_path: Path | None,
    remote_url: str,
    sliver_dir: Path,
    force_remote: bool = False,
) -> tuple[np.ndarray, str]:
    """Read a DEM tile window from local cache, cached sliver, or remote COG."""
    if local_path is not None and local_path.exists():
        with rasterio.open(local_path) as ds:
            return ds.read(1, window=window), "local_cache"

    sliver_dir.mkdir(parents=True, exist_ok=True)
    sliver_path = sliver_dir / (
        f"{name}__r{int(window.row_off)}_c{int(window.col_off)}_"
        f"{int(window.height)}x{int(window.width)}.tif"
    )
    if sliver_path.exists() and not force_remote:
        with rasterio.open(sliver_path) as ds:
            return ds.read(1), "sliver_cache"

    with rasterio.open(remote_url) as ds:
        arr = ds.read(1, window=window)
        transform = ds.window_transform(window)
        profile = {
            "driver": "GTiff",
            "height": int(window.height),
            "width": int(window.width),
            "count": 1,
            "dtype": "float32",
            "crs": WGS84_CRS,
            "transform": transform,
            "compress": "deflate",
        }
        with rasterio.open(sliver_path, "w", **profile) as out:
            out.write(arr, 1)
    return arr, "remote_sliver"


def _build_dem_mosaic(
    cells_bounds: Iterable[float],
    cfg: dict[str, Any],
    local_tiles: dict[str, Path],
    sliver_dir: Path,
    *,
    force_remote: bool = False,
    log: Callable[[str], None] = _log_default,
) -> tuple[np.ndarray, Any, list[dict[str, Any]]]:
    """Mosaic DEM tiles on the native 1-arcsecond WGS 84 pixel-centre grid."""
    min_lon, min_lat, max_lon, max_lat = (float(v) for v in cells_bounds)
    k = 3600
    k_lat_min = math.floor(min_lat * k)
    k_lat_max = math.ceil(max_lat * k)
    k_lon_min = math.floor(min_lon * k)
    k_lon_max = math.ceil(max_lon * k)
    ny = k_lat_max - k_lat_min + 1
    nx = k_lon_max - k_lon_min + 1
    mosaic = np.full((ny, nx), np.nan, dtype=np.float32)
    mosaic_transform = from_origin(
        (k_lon_min - 0.5) / k, (k_lat_max + 0.5) / k, 1.0 / k, 1.0 / k
    )

    records: list[dict[str, Any]] = []
    for lat_origin, lon_origin in _needed_dem_tiles(cells_bounds):
        name = _dem_tile_name(lat_origin, lon_origin)
        # Centre-index ranges for this 1-degree tile (AREA_OR_POINT=Point).
        tile_k_lat_min = lat_origin * k + 1
        tile_k_lat_max = (lat_origin + 1) * k
        tile_k_lon_min = lon_origin * k
        tile_k_lon_max = (lon_origin + 1) * k - 1
        k_la_lo = max(k_lat_min, tile_k_lat_min)
        k_la_hi = min(k_lat_max, tile_k_lat_max)
        k_lo_lo = max(k_lon_min, tile_k_lon_min)
        k_lo_hi = min(k_lon_max, tile_k_lon_max)
        if k_la_lo > k_la_hi or k_lo_lo > k_lo_hi:
            continue
        r0 = tile_k_lat_max - k_la_hi
        c0 = k_lo_lo - tile_k_lon_min
        height = k_la_hi - k_la_lo + 1
        width = k_lo_hi - k_lo_lo + 1
        mosaic_r = k_lat_max - k_la_hi
        mosaic_c = k_lo_lo - k_lon_min
        window = Window(c0, r0, width, height)
        started = time.time()
        try:
            arr, source = _read_dem_window(
                name,
                window,
                local_path=local_tiles.get(name),
                remote_url=_dem_url(cfg, name),
                sliver_dir=sliver_dir,
                force_remote=force_remote,
            )
            mosaic[mosaic_r : mosaic_r + height, mosaic_c : mosaic_c + width] = arr
            records.append(
                {
                    "tile": name,
                    "source": source,
                    "window": {
                        "col_off": c0,
                        "row_off": r0,
                        "width": width,
                        "height": height,
                    },
                    "sec": round(time.time() - started, 1),
                }
            )
            log(f"  [DEM] {name} ({source}) {time.time() - started:.1f}s")
        except Exception as exc:  # noqa: BLE001 - keep the remaining coverage
            records.append(
                {
                    "tile": name,
                    "source": "failed",
                    "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                    "sec": round(time.time() - started, 1),
                }
            )
            log(f"  [DEM] WARNING {name} failed: {type(exc).__name__}: {str(exc)[:120]}")
    return mosaic, mosaic_transform, records


def _horn_slope_aspect(
    elev: np.ndarray, resolution_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Horn (1981) 3x3 slope and downslope bearing on a metric grid.

    Args:
        elev: elevation array (float32/float64), rows increasing southwards.
        resolution_m: pixel size in metres (square pixels).

    Returns:
        slope_deg (NaN where the 3x3 window has missing data),
        bearing_rad (downslope direction clockwise from north, NaN likewise),
        valid (bool mask).
    """
    finite = np.isfinite(elev)
    valid_core = ~ndimage.binary_dilation(~finite, structure=np.ones((3, 3), dtype=bool))
    z = np.where(finite, elev, 0.0).astype(np.float32)
    zp = np.pad(z, 1, mode="constant", constant_values=0.0)
    z_nw, z_n, z_ne = zp[:-2, :-2], zp[:-2, 1:-1], zp[:-2, 2:]
    z_w, z_e = zp[1:-1, :-2], zp[1:-1, 2:]
    z_sw, z_s, z_se = zp[2:, :-2], zp[2:, 1:-1], zp[2:, 2:]
    d = 8.0 * resolution_m
    # East-west derivative; row index increases southwards.
    dzdx = ((z_ne + 2.0 * z_e + z_se) - (z_nw + 2.0 * z_w + z_sw)) / d
    dzds = ((z_sw + 2.0 * z_s + z_se) - (z_nw + 2.0 * z_n + z_ne)) / d
    slope_rad = np.arctan(np.hypot(dzdx, dzds))
    slope_deg = np.degrees(slope_rad).astype(np.float32)
    # Downslope = -gradient.  East component = -dz/dx; north component = +dz/ds
    # because rows increase southwards.  Bearing is clockwise from north.
    bearing = np.arctan2(-dzdx, dzds).astype(np.float32)
    slope_deg[~valid_core] = np.nan
    bearing[~valid_core] = np.nan
    return slope_deg, bearing, valid_core


def _oxygen_proxy_hpa(elev_mean_m: np.ndarray) -> np.ndarray:
    """Elevation-derived O2 partial pressure proxy (hPa); nearly constant."""
    h = np.maximum(np.asarray(elev_mean_m, dtype=float), -500.0)
    p_hpa = 1013.25 * np.power(1.0 - 2.25577e-5 * h, 5.25588)
    return 0.20946 * p_hpa


def build_terrain_features(
    cells: gpd.GeoDataFrame,
    cfg: dict[str, Any],
    *,
    force_download: bool = False,
    log: Callable[[str], None] = _log_default,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build elevation, slope and aspect statistics from Copernicus DEM GLO-30."""
    log("Copernicus DEM GLO-30: ensuring AOI tiles")
    local_tiles = download_dem_aoi_tiles(cfg, force=force_download, log=log)
    sliver_dir = Path(cfg["paths"]["raw_static"]) / "dem_slivers"

    log("Copernicus DEM GLO-30: building 1 arcsecond mosaic and warping to 30 m UTM 21S")
    mosaic, mosaic_transform, tile_records = _build_dem_mosaic(
        cells.total_bounds,
        cfg,
        local_tiles,
        sliver_dir,
        force_remote=force_download,
        log=log,
    )
    cells_utm = _cells_utm(cells)
    target_bounds, target_shape = _snap_grid(cells_utm.total_bounds, TERRAIN_RES_M)
    west, south, east, north = target_bounds
    rows, cols = target_shape
    transform = from_origin(west, north, TERRAIN_RES_M, TERRAIN_RES_M)
    elev = np.full((rows, cols), np.nan, dtype=np.float32)
    mosaic_shape = [int(mosaic.shape[0]), int(mosaic.shape[1])]
    started = time.time()
    reproject(
        source=mosaic,
        destination=elev,
        src_transform=mosaic_transform,
        src_crs=WGS84_CRS,
        dst_transform=transform,
        dst_crs=METRIC_CRS,
        resampling=Resampling.bilinear,
        src_nodata=np.nan,
        dst_nodata=np.nan,
        num_threads=4,
    )
    del mosaic
    log(
        f"  DEM warped to {rows}x{cols} 30 m grid in {time.time() - started:.1f}s; "
        f"finite pixels {int(np.isfinite(elev).sum())}/{elev.size}"
    )

    log("Copernicus DEM GLO-30: Horn slope/aspect and per-cell aggregation")
    started = time.time()
    slope_deg, bearing_rad, valid = _horn_slope_aspect(elev, TERRAIN_RES_M)
    log(
        f"  slope/aspect computed in {time.time() - started:.1f}s; "
        f"slope mean {float(np.nanmean(slope_deg)):.2f} deg, max {float(np.nanmax(slope_deg)):.2f} deg"
    )

    cell_ids = rasterize(
        [(mapping(geom), i + 1) for i, geom in enumerate(cells_utm.geometry)],
        out_shape=(rows, cols),
        transform=transform,
        fill=0,
        dtype="int16",
        all_touched=False,
    )
    n_cells = len(cells_utm)
    out: dict[str, np.ndarray] = {
        col: np.full(n_cells, np.nan, dtype=float) for col in TERRAIN_COLUMNS
    }
    assigned_px = np.zeros(n_cells, dtype=np.int64)
    valid_px = np.zeros(n_cells, dtype=np.int64)

    started = time.time()
    for idx in range(n_cells):
        geom = cells_utm.geometry.iloc[idx]
        minx, miny, maxx, maxy = geom.bounds
        c0 = max(0, int(math.floor((minx - west) / TERRAIN_RES_M)) - 1)
        c1 = min(cols, int(math.ceil((maxx - west) / TERRAIN_RES_M)) + 1)
        r0 = max(0, int(math.floor((north - maxy) / TERRAIN_RES_M)) - 1)
        r1 = min(rows, int(math.ceil((north - miny) / TERRAIN_RES_M)) + 1)
        if c1 <= c0 or r1 <= r0:
            continue
        ids = cell_ids[r0:r1, c0:c1]
        mask = ids == (idx + 1)
        assigned_px[idx] = int(mask.sum())
        if assigned_px[idx] == 0:
            continue
        el = elev[r0:r1, c0:c1][mask]
        sl = slope_deg[r0:r1, c0:c1][mask]
        good = np.isfinite(el) & np.isfinite(sl)
        n_good = int(good.sum())
        valid_px[idx] = n_good
        if n_good == 0:
            continue
        el = el[good].astype(np.float64)
        sl = sl[good].astype(np.float64)
        br = bearing_rad[r0:r1, c0:c1][mask][good].astype(np.float64)
        weights = sl
        w_sum = float(weights.sum())
        if w_sum > 1e-9:
            a_sin = float((weights * np.sin(br)).sum() / w_sum)
            a_cos = float((weights * np.cos(br)).sum() / w_sum)
        else:
            a_sin, a_cos = 0.0, 0.0
        out["elev_mean_m"][idx] = float(el.mean())
        out["elev_min_m"][idx] = float(el.min())
        out["elev_max_m"][idx] = float(el.max())
        out["elev_std_m"][idx] = float(el.std())
        out["elev_range_m"][idx] = float(el.max() - el.min())
        out["slope_mean_deg"][idx] = float(sl.mean())
        out["slope_max_deg"][idx] = float(sl.max())
        out["slope_p90_deg"][idx] = float(np.percentile(sl, 90))
        out["slope_std_deg"][idx] = float(sl.std())
        out["aspect_sin"][idx] = a_sin
        out["aspect_cos"][idx] = a_cos
        out["aspect_strength"][idx] = float(math.hypot(a_sin, a_cos))
        out["terrain_valid_frac"][idx] = n_good / assigned_px[idx] if assigned_px[idx] else np.nan
    out["oxygen_proxy_hpa"] = _oxygen_proxy_hpa(out["elev_mean_m"])
    log(f"  terrain aggregation done in {time.time() - started:.1f}s")

    df = pd.DataFrame({"h3_cell": cells_utm["h3_cell"].to_numpy(), **out})
    df["terrain_px"] = assigned_px
    df["terrain_valid_px"] = valid_px
    meta = {
        "source": "Copernicus DEM GLO-30 (30 m DSM, EGM2008 orthometric heights)",
        "url_root": cfg["static"]["dem_url_root"],
        "local_tiles": sorted(local_tiles.keys()),
        "tiles_used": tile_records,
        "mosaic": "native 1-arcsecond WGS84 pixel-centre grid",
        "mosaic_shape": mosaic_shape,
        "target_grid": {
            "crs": METRIC_CRS,
            "resolution_m": TERRAIN_RES_M,
            "shape": [rows, cols],
            "bounds_utm": [west, south, east, north],
        },
        "warp": "bilinear resampling to 30 m UTM 21S",
        "slope_aspect_method": (
            "Horn (1981) 3x3 operator on the 30 m UTM 21S DEM; "
            "slope = atan(sqrt(dzdx^2 + dzds^2)) in degrees; "
            "downslope bearing = atan2(-dzdx, dzds), clockwise from north"
        ),
        "aspect_aggregation": (
            "slope-weighted circular mean per cell: mean of sin/cos of downslope bearing "
            "weighted by slope (deg); aspect_strength = resultant vector length; "
            "flat cells get sin=cos=strength=0"
        ),
        "elevation_aggregation": "mean/min/max/std/range over valid 30 m pixels; std is population std",
        "coverage_definition": "valid elevation+slope 30 m pixels / cell 30 m pixels",
        "coverage_min": float(np.nanmin(out["terrain_valid_frac"])),
        "coverage_max": float(np.nanmax(out["terrain_valid_frac"])),
        "slope_stats": {
            "mean": float(np.nanmean(out["slope_mean_deg"])),
            "max": float(np.nanmax(out["slope_max_deg"])),
        },
        "elevation_stats": {
            "mean": float(np.nanmean(out["elev_mean_m"])),
            "min": float(np.nanmin(out["elev_min_m"])),
            "max": float(np.nanmax(out["elev_max_m"])),
        },
        "oxygen_proxy_formula": "0.20946 * 1013.25 * (1 - 2.25577e-5 * elev_mean_m)^5.25588",
        "oxygen_proxy_range_hpa": [
            float(np.nanmin(out["oxygen_proxy_hpa"])),
            float(np.nanmax(out["oxygen_proxy_hpa"])),
        ],
    }
    return df, meta


# ---------------------------------------------------------------------------
# OpenStreetMap via Overpass
# ---------------------------------------------------------------------------


def osm_bbox(cells: gpd.GeoDataFrame, buffer_deg: float = OSM_BUFFER_DEG) -> tuple[float, float, float, float]:
    """WGS84 bbox (min_lon, min_lat, max_lon, max_lat) for the OSM query."""
    return _expand_bounds(cells.total_bounds, buffer_deg)


def _overpass_query(layer: dict[str, Any], bbox: tuple[float, float, float, float]) -> str:
    min_lon, min_lat, max_lon, max_lat = bbox
    return (
        f"[out:json][timeout:{layer['timeout']}];"
        f"{layer['element']}{layer['filter']}({min_lat},{min_lon},{max_lat},{max_lon});"
        f"{layer['out']}"
    )


def _raw_osm_info(path: Path) -> dict[str, Any]:
    """Read element count and OSM base timestamp from a cached Overpass JSON."""
    try:
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except Exception:  # noqa: BLE001 - metadata only
        return {}
    elements = payload.get("elements", [])
    counts: dict[str, int] = {}
    for el in elements:
        counts[el.get("type", "?")] = counts.get(el.get("type", "?"), 0) + 1
    return {
        "elements": len(elements),
        "element_types": counts,
        "osm_base": payload.get("osm3s", {}).get("timestamp_osm_base"),
        "bytes": path.stat().st_size,
    }


def _fetch_overpass_layer(
    layer: dict[str, Any],
    bbox: tuple[float, float, float, float],
    dest: Path,
    *,
    log: Callable[[str], None] = _log_default,
    max_attempts: int = 8,
) -> dict[str, Any]:
    """Fetch one Overpass layer with endpoint rotation and retries."""
    query = _overpass_query(layer, bbox)
    attempts: list[dict[str, Any]] = []
    for attempt in range(1, max_attempts + 1):
        endpoint = OSM_ENDPOINTS[(attempt - 1) % len(OSM_ENDPOINTS)]
        started = time.time()
        try:
            response = requests.post(
                endpoint,
                data={"data": query},
                headers={"User-Agent": USER_AGENT},
                timeout=layer["timeout"] + 40,
            )
            ok = response.status_code == 200 and response.text.lstrip().startswith("{")
            attempts.append(
                {
                    "endpoint": endpoint,
                    "status": response.status_code,
                    "sec": round(time.time() - started, 1),
                    "ok": ok,
                }
            )
            if ok:
                payload = response.json()
                elements = payload.get("elements", [])
                if elements:
                    tmp = dest.with_suffix(dest.suffix + ".part")
                    tmp.write_bytes(response.content)
                    tmp.replace(dest)
                    return {
                        "status": "fetched",
                        "endpoint": endpoint,
                        "fetched_utc": _utc_now(),
                        "osm_base": payload.get("osm3s", {}).get("timestamp_osm_base"),
                        "elements": len(elements),
                        "bytes": len(response.content),
                        "query": query,
                        "attempts": attempts,
                    }
                attempts[-1]["ok"] = False
                attempts[-1]["why"] = "empty response"
            log(
                f"  [OSM] {layer['name']} attempt {attempt} "
                f"{endpoint.split('/')[2]} status={response.status_code} "
                f"({time.time() - started:.1f}s)"
            )
        except Exception as exc:  # noqa: BLE001 - retry on any transport error
            attempts.append(
                {
                    "endpoint": endpoint,
                    "error": f"{type(exc).__name__}: {str(exc)[:160]}",
                    "sec": round(time.time() - started, 1),
                }
            )
            log(
                f"  [OSM] {layer['name']} attempt {attempt} "
                f"{endpoint.split('/')[2]} {type(exc).__name__}"
            )
        time.sleep(min(3 + 3 * attempt, 20))
    return {"status": "failed", "query": query, "attempts": attempts}


def _load_or_fetch_osm(
    cells: gpd.GeoDataFrame,
    cfg: dict[str, Any],
    *,
    refresh_osm: bool = False,
    skip_osm: bool = False,
    log: Callable[[str], None] = _log_default,
) -> tuple[dict[str, Path | None], dict[str, Any]]:
    """Load cached OSM layers or fetch them via Overpass.

    Returns a mapping layer name -> raw JSON path (None when unavailable) and
    an OSM metadata dictionary.  If Overpass fails, an existing cache is used
    as a fallback; without a cache the layer is marked unavailable and the
    caller emits NaN OSM features.
    """
    osm_dir = Path(cfg["paths"]["raw_static"]) / "osm"
    osm_dir.mkdir(parents=True, exist_ok=True)
    meta_path = osm_dir / "osm_fetch_metadata.json"
    bbox = osm_bbox(cells)
    min_lon, min_lat, max_lon, max_lat = bbox
    s_w_n_e = [min_lat, min_lon, max_lat, max_lon]
    existing: dict[str, Any] = {}
    if meta_path.exists():
        try:
            with meta_path.open("r", encoding="utf-8") as fh:
                existing = json.load(fh)
        except Exception:  # noqa: BLE001 - rebuild metadata from raw files
            existing = {}

    paths: dict[str, Path | None] = {}
    layer_meta: dict[str, Any] = {}
    for layer in OSM_LAYERS:
        name = layer["name"]
        dest = osm_dir / layer["filename"]
        cached = dest.exists() and dest.stat().st_size > 0
        prior = existing.get(name, {}) if isinstance(existing, dict) else {}
        if skip_osm:
            paths[name] = None
            layer_meta[name] = {"status": "skipped", "file": layer["filename"]}
            continue
        if cached and not refresh_osm:
            info = _raw_osm_info(dest)
            prior_bbox = prior.get("bbox_s_w_n_e")
            if prior_bbox and list(prior_bbox) != s_w_n_e:
                log(
                    f"  [OSM] WARNING cached {name} bbox {prior_bbox} differs from "
                    f"requested {s_w_n_e}; using cache (run --refresh-osm to refetch)"
                )
            paths[name] = dest
            layer_meta[name] = {
                "status": "cache",
                "file": layer["filename"],
                "query": prior.get("query") or _overpass_query(layer, bbox),
                "bbox_s_w_n_e": prior.get("bbox_s_w_n_e", s_w_n_e),
                "endpoint": (prior.get("result") or {}).get("endpoint", prior.get("endpoint")),
                "fetched_utc": prior.get("fetched_utc"),
                "osm_base": info.get("osm_base") or (prior.get("result") or {}).get("osm_base"),
                "elements": info.get("elements"),
                "element_types": info.get("element_types"),
                "bytes": info.get("bytes"),
                "attempts": prior.get("attempts", []),
            }
            log(
                f"  [OSM] {name}: cache {dest.name} "
                f"({layer_meta[name]['elements']} elements, base {layer_meta[name]['osm_base']})"
            )
            continue

        log(f"  [OSM] {name}: fetching via Overpass for bbox s/w/n/e = {s_w_n_e}")
        result = _fetch_overpass_layer(layer, bbox, dest, log=log)
        if result.get("status") == "fetched":
            paths[name] = dest
            info = _raw_osm_info(dest)
            layer_meta[name] = {
                "status": "fetched",
                "file": layer["filename"],
                "bbox_s_w_n_e": s_w_n_e,
                "query": result["query"],
                "endpoint": result["endpoint"],
                "fetched_utc": result["fetched_utc"],
                "osm_base": result["osm_base"],
                "elements": result["elements"],
                "element_types": info.get("element_types"),
                "bytes": result["bytes"],
                "attempts": result["attempts"],
            }
            log(f"  [OSM] {name}: fetched {result['elements']} elements from {result['endpoint']}")
            continue

        if cached:
            info = _raw_osm_info(dest)
            paths[name] = dest
            layer_meta[name] = {
                "status": "fallback_cache",
                "file": layer["filename"],
                "bbox_s_w_n_e": prior.get("bbox_s_w_n_e", s_w_n_e),
                "query": prior.get("query") or _overpass_query(layer, bbox),
                "endpoint": (prior.get("result") or {}).get("endpoint", prior.get("endpoint")),
                "osm_base": info.get("osm_base"),
                "elements": info.get("elements"),
                "element_types": info.get("element_types"),
                "bytes": info.get("bytes"),
                "attempts": result.get("attempts", []),
                "warning": "Overpass fetch failed; reused existing cache",
            }
            log(f"  [OSM] WARNING {name}: Overpass failed; reused cached {dest.name}")
        else:
            paths[name] = None
            layer_meta[name] = {
                "status": "unavailable",
                "attempts": result.get("attempts", []),
                "error": "Overpass fetch failed and no cached file exists",
            }
            log(f"  [OSM] WARNING {name}: unavailable (no cache); features will be NaN")

    if skip_osm:
        meta = {
            "available": False,
            "roads_available": False,
            "places_available": False,
            "layers": layer_meta,
            "query_bbox_wgs84_west_south_east_north": list(bbox),
            "query_bbox_s_w_n_e": s_w_n_e,
            "buffer_deg": OSM_BUFFER_DEG,
            "endpoints": OSM_ENDPOINTS,
            "metadata_file": str(meta_path),
            "note": "OSM skipped (--skip-osm); existing raw cache and metadata left untouched",
        }
        return paths, meta

    # Read (and normalise) existing metadata so the module's fields are kept.
    current = existing if isinstance(existing, dict) else {}
    for layer in OSM_LAYERS:
        name = layer["name"]
        entry = current.get(name, {}) if isinstance(current.get(name), dict) else {}
        entry.update({k: v for k, v in layer_meta[name].items() if v is not None})
        current[name] = entry
    unified = {
        "requested_bbox_s_w_n_e": s_w_n_e,
        "requested_bbox_wgs84_west_south_east_north": list(bbox),
        "buffer_deg": OSM_BUFFER_DEG,
        "endpoints": OSM_ENDPOINTS,
        "updated_utc": _utc_now(),
        "layers": layer_meta,
    }
    # Persist both a ``layers`` block and top-level ``highways``/``places``
    # entries so the raw cache is self-describing when inspected directly.
    top = dict(unified)
    for name, entry in layer_meta.items():
        top[name] = entry
    _write_json(meta_path, top)

    available = {name: paths[name] is not None for name in paths}
    meta = {
        "available": all(available.values()) if available else False,
        "layers": layer_meta,
        "query_bbox_wgs84_west_south_east_north": list(bbox),
        "query_bbox_s_w_n_e": s_w_n_e,
        "buffer_deg": OSM_BUFFER_DEG,
        "endpoints": OSM_ENDPOINTS,
        "metadata_file": str(meta_path),
    }
    return paths, meta


def _parse_osm_roads(raw: dict[str, Any]) -> gpd.GeoDataFrame:
    rows: list[dict[str, Any]] = []
    for element in raw.get("elements", []):
        if element.get("type") != "way":
            continue
        geometry = element.get("geometry") or []
        if len(geometry) < 2:
            continue
        tags = element.get("tags", {})
        rows.append(
            {
                "osm_id": element.get("id"),
                "highway": tags.get("highway"),
                "surface": tags.get("surface"),
                "name": tags.get("name"),
                "geometry": LineString(
                    [(float(p["lon"]), float(p["lat"])) for p in geometry]
                ),
            }
        )
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=WGS84_CRS)


def _road_group(highway: str | None) -> str:
    if highway is None:
        return "other"
    for group, values in OSM_ROAD_GROUPS.items():
        if highway in values:
            return group
    return "other"


def _surface_class(highway: str | None, surface: str | None) -> str:
    if surface in OSM_PAVED_SURFACES:
        return "paved"
    if surface in OSM_UNPAVED_SURFACES:
        return "unpaved"
    if surface is None and highway == "track":
        return "unpaved"
    return "unknown"


def _parse_osm_places(raw: dict[str, Any]) -> gpd.GeoDataFrame:
    rows: list[dict[str, Any]] = []
    for element in raw.get("elements", []):
        if element.get("type") != "node":
            continue
        tags = element.get("tags", {})
        rows.append(
            {
                "osm_id": element.get("id"),
                "place": tags.get("place"),
                "name": tags.get("name"),
                "population": tags.get("population"),
                "geometry": Point(float(element["lon"]), float(element["lat"])),
            }
        )
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=WGS84_CRS)


def _empty_osm_frame(
    cells: gpd.GeoDataFrame, *, roads: bool = True, places: bool = True
) -> pd.DataFrame:
    data: dict[str, Any] = {"h3_cell": cells["h3_cell"].to_numpy()}
    if roads:
        for col in ROAD_COLUMNS:
            data[col] = np.full(len(cells), np.nan, dtype=float)
    if places:
        for col in PLACE_COLUMNS:
            data[col] = np.full(len(cells), np.nan, dtype=float)
    return pd.DataFrame(data)


def _road_features(
    raw: dict[str, Any],
    cells: gpd.GeoDataFrame,
    cells_utm: gpd.GeoDataFrame,
    log: Callable[[str], None] = _log_default,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute road length, density and distance features from Overpass ways."""
    n = len(cells)
    roads_all = _parse_osm_roads(raw)
    if roads_all.empty:
        log("  [OSM] no highway ways parsed; road features are NaN")
        return _empty_osm_frame(cells, roads=True, places=False), {"ways_parsed": 0}
    roads = roads_all[~roads_all["highway"].isin(OSM_DROPPED_HIGHWAYS)].copy()
    roads["road_group"] = roads["highway"].map(_road_group)
    roads["surface_class"] = [
        _surface_class(h, s) for h, s in zip(roads["highway"], roads["surface"])
    ]
    group_counts = {
        "raw_ways": int(len(roads_all)),
        "dropped_ways": int(len(roads_all) - len(roads)),
        "kept_ways": int(len(roads)),
        "highway_types": {
            str(k): int(v) for k, v in roads["highway"].value_counts().items()
        },
        "road_groups": {
            str(k): int(v) for k, v in roads["road_group"].value_counts().items()
        },
        "surface_classes": {
            str(k): int(v) for k, v in roads["surface_class"].value_counts().items()
        },
    }
    roads_utm = roads.to_crs(METRIC_CRS)

    # Length per cell via geometric intersection with the H3 cell polygons.
    inter = gpd.overlay(
        roads_utm,
        cells_utm[["h3_cell", "geometry"]],
        how="intersection",
        keep_geom_type=True,
    )
    if inter.empty:
        piv = pd.DataFrame(0.0, index=cells_utm["h3_cell"], columns=OSM_ROAD_GROUP_ORDER)
        unpaved = pd.Series(0.0, index=cells_utm["h3_cell"])
        paved = pd.Series(0.0, index=cells_utm["h3_cell"])
    else:
        inter["length_km"] = inter.geometry.length / 1000.0
        piv = inter.pivot_table(
            index="h3_cell",
            columns="road_group",
            values="length_km",
            aggfunc="sum",
            fill_value=0.0,
        )
        for group in OSM_ROAD_GROUP_ORDER:
            if group not in piv.columns:
                piv[group] = 0.0
        piv = piv[OSM_ROAD_GROUP_ORDER].reindex(cells_utm["h3_cell"]).fillna(0.0)
        unpaved = (
            inter.loc[inter["surface_class"] == "unpaved"]
            .groupby("h3_cell")["length_km"]
            .sum()
            .reindex(cells_utm["h3_cell"])
            .fillna(0.0)
        )
        paved = (
            inter.loc[inter["surface_class"] == "paved"]
            .groupby("h3_cell")["length_km"]
            .sum()
            .reindex(cells_utm["h3_cell"])
            .fillna(0.0)
        )

    road_len = piv[OSM_ROAD_GROUP_ORDER].sum(axis=1)
    area_km2 = cells_utm.set_index("h3_cell")["cell_area_km2"]
    density = road_len / area_km2.reindex(road_len.index)

    # Distances: all kept roads (any group) and major roads only.
    cx, cy = _centroids_utm(cells_utm)
    cent_points = np.asarray(gpd.points_from_xy(cx, cy))
    road_geoms = roads_utm.geometry.to_numpy()
    cell_geoms = cells_utm.geometry.to_numpy()
    tree = STRtree(road_geoms)
    nearest_i = tree.nearest(cent_points)
    dist_road = np.array(
        [road_geoms[i].distance(p) for i, p in zip(nearest_i, cent_points)], dtype=float
    )
    nearest_cell = tree.nearest(cell_geoms)
    dist_road_cell = np.array(
        [road_geoms[i].distance(g) for i, g in zip(nearest_cell, cell_geoms)], dtype=float
    )

    major_mask = roads_utm["road_group"].to_numpy() == "major"
    major_geoms = road_geoms[major_mask]
    if major_geoms.size:
        major_tree = STRtree(major_geoms)
        major_i = major_tree.nearest(cent_points)
        dist_major = np.array(
            [major_geoms[i].distance(p) for i, p in zip(major_i, cent_points)], dtype=float
        )
    else:
        dist_major = np.full(n, np.nan, dtype=float)

    df = pd.DataFrame(
        {
            "h3_cell": cells["h3_cell"].to_numpy(),
            "road_len_km": road_len.to_numpy(dtype=float),
            "road_density_km_per_km2": density.to_numpy(dtype=float),
            "road_len_major_km": piv["major"].to_numpy(dtype=float),
            "road_len_minor_km": piv["minor"].to_numpy(dtype=float),
            "road_len_track_km": piv["track"].to_numpy(dtype=float),
            "road_len_path_km": piv["path"].to_numpy(dtype=float),
            "road_len_other_km": piv["other"].to_numpy(dtype=float),
            "road_len_unpaved_km": unpaved.to_numpy(dtype=float),
            "road_len_paved_km": paved.to_numpy(dtype=float),
            "dist_nearest_road_m": dist_road,
            "dist_nearest_road_cell_m": dist_road_cell,
            "dist_nearest_major_road_m": dist_major,
        }
    )
    group_counts.update(
        {
            "total_road_km_in_cells": float(road_len.sum()),
            "road_km_by_group": {
                group: float(piv[group].sum()) for group in OSM_ROAD_GROUP_ORDER
            },
            "unpaved_km_in_cells": float(unpaved.sum()),
            "paved_km_in_cells": float(paved.sum()),
            "cells_with_any_road": int((road_len > 0).sum()),
            "dist_nearest_road_m_mean": float(dist_road.mean()),
            "dist_nearest_road_m_max": float(dist_road.max()),
        }
    )
    return df, group_counts


def _place_features(
    raw: dict[str, Any],
    cells: gpd.GeoDataFrame,
    cells_utm: gpd.GeoDataFrame,
    log: Callable[[str], None] = _log_default,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute OSM place counts and nearest-place distances."""
    n = len(cells)
    places = _parse_osm_places(raw)
    if places.empty:
        log("  [OSM] no place nodes parsed; place features are NaN")
        out = _empty_osm_frame(cells, roads=False, places=True)
        return out, {"places_parsed": 0}
    places_utm = places.to_crs(METRIC_CRS)
    place_counts = (
        gpd.sjoin(
            places_utm,
            cells_utm[["h3_cell", "geometry"]],
            how="left",
            predicate="within",
        )
        .groupby("h3_cell")
        .size()
        .reindex(cells_utm["h3_cell"], fill_value=0)
    )
    settle_utm = places_utm[places_utm["place"].isin(OSM_SETTLEMENT_PLACES)]
    settle_counts = (
        gpd.sjoin(
            settle_utm,
            cells_utm[["h3_cell", "geometry"]],
            how="left",
            predicate="within",
        )
        .groupby("h3_cell")
        .size()
        .reindex(cells_utm["h3_cell"], fill_value=0)
    )

    cx, cy = _centroids_utm(cells_utm)
    cent = np.asarray(gpd.points_from_xy(cx, cy))
    pg = places_utm.geometry.to_numpy()
    ptree = STRtree(pg)
    pi = ptree.nearest(cent)
    dist_place = np.array(
        [pg[i].distance(p) for i, p in zip(pi, cent)], dtype=float
    )
    sg = settle_utm.geometry.to_numpy()
    if sg.size:
        stree = STRtree(sg)
        si = stree.nearest(cent)
        dist_settle = np.array(
            [sg[i].distance(p) for i, p in zip(si, cent)], dtype=float
        )
    else:
        dist_settle = np.full(n, np.nan, dtype=float)

    df = pd.DataFrame(
        {
            "h3_cell": cells["h3_cell"].to_numpy(),
            "osm_place_count": place_counts.to_numpy(dtype=np.int64),
            "osm_settlement_count": settle_counts.to_numpy(dtype=np.int64),
            "dist_nearest_place_m": dist_place,
            "dist_nearest_settlement_m": dist_settle,
        }
    )
    info = {
        "places_parsed": int(len(places)),
        "place_types": {
            str(k): int(v) for k, v in places["place"].value_counts().items()
        },
        "settlement_places_definition": sorted(OSM_SETTLEMENT_PLACES),
        "settlement_nodes": int(len(settle_utm)),
        "places_inside_cells": int(place_counts.sum()),
        "settlements_inside_cells": int(settle_counts.sum()),
        "cells_with_place": int((place_counts > 0).sum()),
        "cells_with_settlement": int((settle_counts > 0).sum()),
        "dist_nearest_place_m_mean": float(dist_place.mean()),
        "dist_nearest_place_m_max": float(dist_place.max()),
        "dist_nearest_settlement_m_mean": float(dist_settle.mean()),
        "dist_nearest_settlement_m_max": float(np.nanmax(dist_settle)),
    }
    return df, info


def build_osm_features(
    cells: gpd.GeoDataFrame,
    cfg: dict[str, Any],
    *,
    refresh_osm: bool = False,
    skip_osm: bool = False,
    log: Callable[[str], None] = _log_default,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build OSM road and place features; emit NaN columns if OSM is missing."""
    cells_utm = _cells_utm(cells)
    log("OpenStreetMap: loading/fetching Overpass layers")
    paths, osm_meta = _load_or_fetch_osm(
        cells, cfg, refresh_osm=refresh_osm, skip_osm=skip_osm, log=log
    )
    parts: list[pd.DataFrame] = []
    roads_ok = paths.get("highways") is not None
    places_ok = paths.get("places") is not None

    if roads_ok:
        with paths["highways"].open("r", encoding="utf-8") as fh:
            raw_roads = json.load(fh)
        road_df, road_meta = _road_features(raw_roads, cells, cells_utm, log=log)
        osm_meta["roads"] = road_meta
        log(
            f"  [OSM] roads: {road_meta.get('kept_ways', 0)} ways kept, "
            f"{road_meta.get('total_road_km_in_cells', 0):.1f} km in cells, "
            f"{road_meta.get('cells_with_any_road', 0)} cells with roads"
        )
        parts.append(road_df)
    else:
        parts.append(_empty_osm_frame(cells, roads=True, places=False))
        osm_meta["roads"] = {"status": "missing"}

    if places_ok:
        with paths["places"].open("r", encoding="utf-8") as fh:
            raw_places = json.load(fh)
        place_df, place_meta = _place_features(raw_places, cells, cells_utm, log=log)
        osm_meta["places"] = place_meta
        log(
            f"  [OSM] places: {place_meta.get('places_parsed', 0)} nodes, "
            f"{place_meta.get('places_inside_cells', 0)} inside cells, "
            f"{place_meta.get('cells_with_place', 0)} cells with places"
        )
        parts.append(place_df)
    else:
        parts.append(_empty_osm_frame(cells, roads=False, places=True))
        osm_meta["places"] = {"status": "missing"}

    osm_meta["roads_available"] = bool(roads_ok)
    osm_meta["places_available"] = bool(places_ok)
    osm_meta["available"] = bool(roads_ok and places_ok)
    out = cells[["h3_cell"]].merge(parts[0], on="h3_cell", how="left")
    out = out.merge(parts[1], on="h3_cell", how="left")
    out = out[["h3_cell"] + OSM_COLUMNS]
    return out, osm_meta


# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------


def _numeric_range(series: pd.Series) -> dict[str, float] | None:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return {
        "min": float(finite.min()),
        "p10": float(np.percentile(finite, 10)),
        "median": float(np.median(finite)),
        "mean": float(finite.mean()),
        "p90": float(np.percentile(finite, 90)),
        "max": float(finite.max()),
    }


def run_sanity_checks(
    df: pd.DataFrame,
    cells: gpd.GeoDataFrame,
    osm_available: bool,
    log: Callable[[str], None] = _log_default,
) -> dict[str, Any]:
    """Validate row coverage, missingness, ranges and known invariants."""
    checks: dict[str, Any] = {}
    errors: list[str] = []
    warnings: list[str] = []

    checks["n_rows"] = int(len(df))
    checks["expected_rows"] = int(len(cells))
    checks["n_columns"] = int(df.shape[1])
    checks["h3_cells_unique"] = bool(df["h3_cell"].is_unique)
    checks["h3_cells_match_grid"] = bool(
        set(df["h3_cell"]) == set(cells["h3_cell"]) and len(df) == len(cells)
    )
    if checks["n_rows"] != checks["expected_rows"]:
        errors.append(f"row count {checks['n_rows']} != grid cells {checks['expected_rows']}")
    if not checks["h3_cells_unique"]:
        errors.append("duplicated h3_cell values")
    if not checks["h3_cells_match_grid"]:
        errors.append("h3_cell set does not match the H3 grid")

    feature_cols = [c for c in df.columns if c != "h3_cell"]
    checks["feature_columns"] = feature_cols
    missing = df[feature_cols].isna().sum()
    checks["missing_by_column"] = {str(k): int(v) for k, v in missing.items() if v > 0}
    checks["missing_total_cells"] = int(df[feature_cols].isna().any(axis=1).sum())
    checks["missing_total_values"] = int(missing.sum())
    checks["osm_available"] = bool(osm_available)

    numeric_cols = [
        c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])
    ]
    non_numeric_cols = [c for c in feature_cols if c not in numeric_cols]
    checks["non_numeric_columns"] = non_numeric_cols
    inf_counts = {
        c: int(np.isinf(df[c].to_numpy(dtype=float)).sum()) for c in numeric_cols
    }
    checks["infinite_values"] = {k: v for k, v in inf_counts.items() if v > 0}
    if checks["infinite_values"]:
        errors.append(f"infinite values in {list(checks['infinite_values'])}")

    # Missingness: OSM columns may be missing only when OSM is unavailable.
    allowed_missing = set()
    if not osm_available:
        allowed_missing.update(OSM_COLUMNS)
    unexpected_missing = {
        c: n for c, n in checks["missing_by_column"].items() if c not in allowed_missing
    }
    checks["unexpected_missing_by_column"] = unexpected_missing
    if unexpected_missing:
        errors.append(f"unexpected missing values in {list(unexpected_missing)}")
    if not osm_available:
        warnings.append("OSM features are missing (OSM unavailable); raster features written")

    # Land-cover fractions: [0, 1], rows sum to 1 where pixels exist.
    lc_fracs = [c for c in WC_FRACTION_COLUMNS]
    lc_sum = df[lc_fracs].sum(axis=1, min_count=len(lc_fracs))
    checks["lc_fraction_sum_max_abs_error"] = float(
        np.nanmax(np.abs(lc_sum.to_numpy() - 1.0))
    )
    checks["lc_fraction_bounds_ok"] = bool(
        ((df[lc_fracs].to_numpy() >= -1e-9) & (df[lc_fracs].to_numpy() <= 1 + 1e-9)).all()
    )
    if checks["lc_fraction_sum_max_abs_error"] > 1e-6:
        errors.append("land-cover fractions do not sum to 1")
    if not checks["lc_fraction_bounds_ok"]:
        errors.append("land-cover fractions outside [0, 1]")
    checks["lc_burnable_max_abs_error"] = float(
        np.nanmax(
            np.abs(
                df["lc_burnable_frac"].to_numpy()
                - df[[f"lc_{n}_frac" for n in ("tree", "shrub", "grass", "crop", "wetland", "mangrove")]]
                .sum(axis=1)
                .to_numpy()
            )
        )
    )
    if checks["lc_burnable_max_abs_error"] > 1e-9:
        errors.append("burnable fraction inconsistent with class fractions")

    # Non-negative quantities.
    nonneg_cols = (
        [c for c in ROAD_COLUMNS if c.startswith("road_len")]
        + ["road_density_km_per_km2"]
        + ["dist_nearest_road_m", "dist_nearest_road_cell_m", "dist_nearest_major_road_m"]
        + ["dist_nearest_place_m", "dist_nearest_settlement_m"]
        + ["dist_nearest_builtup_m", "dist_nearest_builtup_cell_m"]
        + ["elev_std_m", "elev_range_m", "slope_std_deg"]
        + ["osm_place_count", "osm_settlement_count"]
    )
    neg = {
        c: int((df[c].to_numpy(dtype=float) < -1e-9).sum())
        for c in nonneg_cols
        if c in df.columns
    }
    checks["negative_value_counts"] = {k: v for k, v in neg.items() if v > 0}
    if checks["negative_value_counts"]:
        errors.append(f"negative values in {list(checks['negative_value_counts'])}")

    # Bounded quantities.
    checks["lc_valid_frac_range"] = _numeric_range(df["lc_valid_frac"])
    checks["terrain_valid_frac_range"] = _numeric_range(df["terrain_valid_frac"])
    checks["slope_range"] = _numeric_range(df["slope_mean_deg"])
    checks["aspect_sin_range"] = _numeric_range(df["aspect_sin"])
    checks["aspect_cos_range"] = _numeric_range(df["aspect_cos"])
    checks["aspect_strength_range"] = _numeric_range(df["aspect_strength"])
    for col, bounds in {
        "lc_valid_frac": (0.0, 1.0),
        "terrain_valid_frac": (0.0, 1.0),
        "aspect_sin": (-1.0, 1.0),
        "aspect_cos": (-1.0, 1.0),
        "aspect_strength": (0.0, 1.0),
    }.items():
        values = df[col].dropna().to_numpy(dtype=float)
        if values.size and (values.min() < bounds[0] - 1e-9 or values.max() > bounds[1] + 1e-9):
            errors.append(f"{col} outside {bounds}")
    slope_vals = df["slope_max_deg"].dropna().to_numpy(dtype=float)
    if slope_vals.size and (slope_vals.min() < 0 or slope_vals.max() >= 90):
        errors.append("slope outside [0, 90) degrees")
    if (
        df["elev_min_m"].notna().any()
        and (df["elev_min_m"] > df["elev_max_m"]).fillna(False).any()
    ):
        errors.append("elevation min > max")

    # Ranges for every numeric feature (useful for the memo and QC).
    ranges = {c: _numeric_range(df[c]) for c in numeric_cols}
    checks["ranges"] = {k: v for k, v in ranges.items() if v is not None}

    checks["errors"] = errors
    checks["warnings"] = warnings
    checks["passed"] = len(errors) == 0

    log("Sanity checks:")
    log(f"  rows: {checks['n_rows']} (grid cells: {checks['expected_rows']}); unique: {checks['h3_cells_unique']}")
    log(f"  features: {len(feature_cols)} numeric/non-numeric; non-numeric: {non_numeric_cols}")
    log(
        "  missing values: "
        + (
            "none"
            if checks["missing_total_values"] == 0
            else f"{checks['missing_total_values']} values in {checks['missing_by_column']}"
        )
    )
    log(f"  land-cover fraction sum max abs error: {checks['lc_fraction_sum_max_abs_error']:.2e}")
    log(
        f"  coverage: WorldCover min/max = {checks['lc_valid_frac_range']['min']:.4f}/"
        f"{checks['lc_valid_frac_range']['max']:.4f}; terrain min/max = "
        f"{checks['terrain_valid_frac_range']['min']:.4f}/{checks['terrain_valid_frac_range']['max']:.4f}"
    )
    lc_means = {col: float(df[col].mean()) for col in WC_FRACTION_COLUMNS}
    checks["lc_fraction_means"] = lc_means
    log(
        "  land-cover mean fractions: "
        + ", ".join(f"{k.replace('lc_', '').replace('_frac', '')}={v:.4f}" for k, v in lc_means.items())
    )
    log(
        f"  elevation mean/min/max (m): {df['elev_mean_m'].mean():.1f}/"
        f"{df['elev_min_m'].min():.1f}/{df['elev_max_m'].max():.1f}; "
        f"slope mean/max (deg): {df['slope_mean_deg'].mean():.2f}/{df['slope_max_deg'].max():.2f}"
    )
    log(
        f"  road length mean {df['road_len_km'].mean():.2f} km/cell, max {df['road_len_km'].max():.2f} km; "
        f"distance to nearest road mean {df['dist_nearest_road_m'].mean():.0f} m, max {df['dist_nearest_road_m'].max():.0f} m"
    )
    log(
        f"  built-up: {int((df['lc_builtup_frac'] > 0).sum())} cells with built-up; "
        f"dist to built-up mean {df['dist_nearest_builtup_m'].mean():.0f} m, max {df['dist_nearest_builtup_m'].max():.0f} m"
    )
    if "osm_place_count" in df.columns and df["osm_place_count"].notna().any():
        log(
            f"  OSM places: {int(df['osm_place_count'].sum())} nodes in cells; "
            f"settlements {int(df['osm_settlement_count'].sum())}; "
            f"nearest place mean {df['dist_nearest_place_m'].mean():.0f} m, max {df['dist_nearest_place_m'].max():.0f} m"
        )
    if errors:
        log("  FAILED checks: " + "; ".join(errors))
    else:
        log("  all hard checks passed")
    for warning in warnings:
        log(f"  WARNING: {warning}")
    return checks


# ---------------------------------------------------------------------------
# Memo
# ---------------------------------------------------------------------------


def _fmt(value: Any, digits: int = 2) -> str:
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def _rel_path(cfg: dict[str, Any], value: Any) -> str:
    """Render a path relative to the project root when possible (POSIX style)."""
    root = Path(cfg["paths"]["root"]).resolve()
    path = Path(str(value))
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return str(value).replace("\\", "/")


def write_static_features_notes(
    cfg: dict[str, Any], summary: dict[str, Any], mem_path: Path
) -> Path:
    """Write a concise, reproducible memo describing sources, methods and limits."""
    wc = summary["worldcover"]
    terrain = summary["terrain"]
    osm = summary["osm"]
    checks = summary["checks"]
    paths = {key: _rel_path(cfg, value) for key, value in summary["paths"].items()}
    osm_roads = osm.get("roads", {})
    osm_places = osm.get("places", {})
    osm_layers = osm.get("layers", {})
    hw_layer = osm_layers.get("highways", {})
    pl_layer = osm_layers.get("places", {})
    tile_records = terrain.get("tiles_used", [])
    n_local = sum(1 for r in tile_records if r.get("source") == "local_cache")
    n_sliver = sum(1 for r in tile_records if r.get("source") in ("sliver_cache", "remote_sliver"))
    n_failed = sum(1 for r in tile_records if r.get("source") == "failed")
    mosaic_shape = " x ".join(str(v) for v in terrain.get("mosaic_shape", []))

    missing_text = (
        "none"
        if checks["missing_total_values"] == 0
        else f"{checks['missing_total_values']} values ({checks['missing_by_column']})"
    )
    osm_status = "available" if osm.get("available") else "MISSING (NaN columns)"
    s_w_n_e = osm.get("query_bbox_s_w_n_e", [])
    endpoint_hw = hw_layer.get("endpoint", "n/a")
    osm_base_hw = hw_layer.get("osm_base", "n/a")
    osm_base_pl = pl_layer.get("osm_base", "n/a")

    lines: list[str] = []
    lines.append("# Static H3 features - Pantanal_E (H3 resolution 6)")
    lines.append("")
    lines.append(
        f"Generated by `scripts/03_build_static_features.py` on {summary['generated_utc']} "
        f"(runtime {summary['runtime_sec']:.1f} s)."
    )
    lines.append("")
    lines.append(
        "Paths below are relative to the project root (`Efrei/h3_wildfire`). "
        "Absolute paths are printed by the CLI and recorded in the run metadata."
    )
    lines.append("")
    lines.append("## Outputs")
    lines.append("")
    lines.append(f"- Final feature table (one row per H3 cell): `{paths['final']}`")
    lines.append(f"- WorldCover intermediate: `{paths['worldcover_interim']}`")
    lines.append(f"- Terrain intermediate: `{paths['terrain_interim']}`")
    lines.append(f"- OSM intermediate: `{paths['osm_interim']}`")
    lines.append(f"- Run metadata: `{paths['metadata']}`")
    lines.append(f"- Sanity checks: `{paths['sanity']}`")
    lines.append(f"- Raw cache root: `{paths['raw_static']}` (WorldCover tiles, DEM tiles/slivers, OSM JSON)")
    lines.append("")
    lines.append(
        f"The table contains **{summary['n_cells']} rows** (`h3_cell` plus "
        f"{summary['n_feature_columns']} feature columns) and matches the pilot grid "
        f"`{paths['cells']}` one-to-one. Full column descriptions are in the "
        "`FEATURE_DESCRIPTIONS` dictionary in `src/h3wildfire/static_features.py`."
    )
    lines.append("")
    lines.append("## Sources")
    lines.append("")
    lines.append(
        "- **ESA WorldCover 2021 v200, 10 m land cover** - "
        f"{cfg['static']['worldcover_url_root']} "
        "(tiles `ESA_WorldCover_10m_2021_v200_<tile>_Map.tif`, CC-BY 4.0; "
        "product version V2.0.0, epoch 2021)."
    )
    lines.append(
        "- **Copernicus DEM GLO-30** - "
        f"{cfg['static']['dem_url_root']} "
        "(`Copernicus_DSM_COG_10_<S|N><lat>_00_<E|W><lon>_00_DEM/...tif`, 30 m DSM, "
        "EGM2008 orthometric heights)."
    )
    lines.append(
        "- **OpenStreetMap via the Overpass API** - roads (`way[\"highway\"]`, "
        "`out body geom;`) and place nodes (`node[\"place\"]`, `out body;`), "
        "ODbL. Snapshot metadata: "
        f"highways base `{osm_base_hw}`, places base `{osm_base_pl}` "
        f"(fetched via `{endpoint_hw}`)."
    )
    lines.append("")
    lines.append("## Method")
    lines.append("")
    lines.append("### Cells and CRS")
    lines.append("")
    lines.append(
        f"- Input grid: `{paths['cells']}` - {summary['n_cells']} H3 res-6 cells "
        f"({cfg['aoi']['bbox_wgs84']} AOI, centres in Brazil); area ~"
        f"{summary['cell_area_km2_mean']:.2f} km2/cell (mean, UTM 21S)."
    )
    lines.append(
        "- Metric CRS for distances, areas, slope and aspect: **EPSG:32721** "
        "(WGS 84 / UTM zone 21S), appropriate for lon -57..-55. Source rasters remain "
        "in EPSG:4326 and are reprojected on the fly."
    )
    lines.append(
        "- Rows are kept in the input grid order; `h3_cell` is the merge key. No "
        "geometry column is stored in the feature table."
    )
    lines.append("")
    lines.append("### WorldCover land cover and built-up")
    lines.append("")
    lines.append(
        f"- Tiles used (3-degree WorldCover tiles covering all cell polygons): "
        f"{', '.join(wc['tiles'])}. All are cached under `data/raw/static/worldcover/`."
    )
    lines.append(
        "- **Class fractions are exact native 10 m pixel counts inside each H3 cell "
        "polygon** (source pixels whose centre lies in the cell), not a 100 m modal "
        "grid. A 100 m modal grid was tested and discarded: it reduced mapped "
        "built-up area from ~11.7 km2 to ~7.9 km2 and, more importantly, cut the "
        "number of cells containing any built-up from 440 to 38 because scattered "
        "rural built-up patches disappeared. Poconé's urban core did survive "
        "(6.35% built-up at 100 m vs 6.59% at 10 m), but the 100 m built-up "
        "distances had mean 54 km / max 156 km versus 5.9 km / 18.5 km at 10 m, "
        "which made them uninformative for most of the AOI. The 10 m count loop "
        "over 1,273 cells takes ~10 s."
    )
    lines.append(
        "- Fractions are `class_pixel_count / valid_pixel_count` per cell; all 11 "
        "WorldCover classes (10..100) are emitted, including all-zero snow/mangrove/moss "
        "columns for completeness. `lc_burnable_frac` = tree+shrub+grass+crop+wetland+"
        "mangrove (teaching proxy, not a fuel model)."
    )
    lines.append(
        f"- Coverage (`lc_valid_frac`) = assigned 10 m pixels / expected pixels from "
        f"the UTM cell area and local pixel area, capped at 1. Raw ratio range "
        f"{wc['coverage_raw_min']:.4f}..{wc['coverage_raw_max']:.4f} (slightly above 1 "
        "because the expected count uses a spherical local pixel area; it indicates "
        "complete coverage); capped coverage range "
        f"{checks['lc_valid_frac_range']['min']:.4f}.."
        f"{checks['lc_valid_frac_range']['max']:.4f}. All cell polygons are fully "
        "inside the four WorldCover tiles."
    )
    lines.append(
        f"- Built-up (class 50) 10 m pixels found inside cells: {wc['builtup_pixels_in_cells']} "
        f"in {wc['builtup_cells']} cells. Distance features use the 10 m built-up pixel "
        f"centres in a search area of cell bounds + {wc['builtup_buffer_deg']} deg: "
        "`dist_nearest_builtup_m` is centroid-to-nearest-built-up-pixel, "
        "`dist_nearest_builtup_cell_m` is 0 when the cell has built-up, otherwise the "
        "minimum distance from the cell polygon to the nearest built-up pixel."
    )
    lines.append("")
    lines.append("### Terrain (Copernicus DEM GLO-30)")
    lines.append("")
    lines.append(
        "- Tiles: 4 AOI tiles are cached locally (`S18W057`, `S18W056`, `S17W057`, "
        "`S17W056`); the remaining 12 tiles are only needed for thin cell-border "
        "slivers and are read as small windows from the public COG URLs, then cached "
        "as small GeoTIFFs under `data/raw/static/dem_slivers/`. "
        f"Tile reads this run: {n_local} local, {n_sliver} sliver, {n_failed} failed."
    )
    lines.append(
        "- The tiles are mosaicked on the native 1-arcsecond WGS 84 pixel-centre grid "
        f"({mosaic_shape}) and warped once with bilinear resampling to a "
        f"{terrain['target_grid']['resolution_m']:.0f} m UTM 21S grid "
        f"{terrain['target_grid']['shape'][0]} x {terrain['target_grid']['shape'][1]}."
    )
    lines.append(
        "- Slope and aspect use Horn's (1981) 3x3 operator on the 30 m UTM grid "
        "(so gradients are computed in metres): "
        "`slope = atan(sqrt((dz/dx)^2 + (dz/ds)^2))`, "
        "`downslope bearing = atan2(-dz/dx, dz/ds)` clockwise from north, where s is "
        "southward. Cells are aggregated over valid 30 m pixels: elevation mean/min/"
        "max/std/range; slope mean/max/p90/std."
    )
    lines.append(
        "- Aspect: slope-weighted circular mean per cell. `aspect_sin`/`aspect_cos` "
        "are the mean of sin/cos of downslope bearing weighted by slope (degrees); "
        "`aspect_strength` is the resultant vector length (0 = flat/no preferred "
        "direction, 1 = consistent). Flat cells get sin=cos=strength=0."
    )
    lines.append(
        "- `oxygen_proxy_hpa` is derived only from mean elevation "
        "(`0.20946 * 1013.25 * (1 - 2.25577e-5 * elev_mean_m)^5.25588`) and is nearly "
        "constant at Pantanal elevations; it is a proxy, not a measurement."
    )
    lines.append(
        f"- Coverage (`terrain_valid_frac`) min/max = "
        f"{terrain['coverage_min']:.4f}/{terrain['coverage_max']:.4f}; elevation mean "
        f"{_fmt(terrain['elevation_stats']['mean'], 1)} m, range "
        f"{_fmt(terrain['elevation_stats']['min'], 1)}-{_fmt(terrain['elevation_stats']['max'], 1)} m; "
        f"slope mean {_fmt(terrain['slope_stats']['mean'], 2)} deg, max "
        f"{_fmt(terrain['slope_stats']['max'], 2)} deg."
    )
    lines.append("")
    lines.append("### Roads and OSM places")
    lines.append("")
    lines.append(
        f"- Fetch bbox: cell bounds padded by {osm['buffer_deg']} deg, "
        f"(west, south, east, north) = {osm['query_bbox_wgs84_west_south_east_north']}; "
        f"Overpass bbox (s,w,n,e) = {s_w_n_e}. The buffer gives full edge cells and "
        "nearby context for nearest distances. Cached raw JSON: "
        "`data/raw/static/osm/osm_highways_pantanal_e.json` and "
        "`osm_places_pantanal_e.json`; query metadata in "
        "`data/raw/static/osm/osm_fetch_metadata.json`."
    )
    lines.append(
        f"- OSM status: **{osm_status}** (roads: {osm.get('roads_available')}, "
        f"places: {osm.get('places_available')}). If Overpass fails on a rerun, "
        "the module reuses the cache; if no cache exists it writes NaN OSM columns "
        "and records the failure rather than failing the raster features."
    )
    if osm.get("roads_available"):
        lines.append(
            f"- Highway ways: {osm_roads.get('raw_ways', 0)} parsed; "
            f"{osm_roads.get('dropped_ways', 0)} dropped "
            "(proposed/construction/services/etc.); "
            f"{osm_roads.get('kept_ways', 0)} used. Groups: "
            f"{osm_roads.get('road_groups', {})}. Surface tags: "
            f"{osm_roads.get('surface_classes', {})}."
        )
        lines.append(
            "- Road length = geometric intersection length of OSM ways with the cell "
            "polygon in UTM 21S. `road_density_km_per_km2` = total length / full cell "
            "area. Road groups: major (motorway/trunk/primary/secondary/tertiary + "
            "links), minor (unclassified/residential/service/living_street/road), "
            "track, path (path/footway/cycleway/bridleway/steps/pedestrian), other."
        )
        lines.append(
            f"- Total road length inside cells: {_fmt(osm_roads.get('total_road_km_in_cells', 0), 1)} km "
            f"(major {_fmt(osm_roads.get('road_km_by_group', {}).get('major', 0), 1)}, "
            f"minor {_fmt(osm_roads.get('road_km_by_group', {}).get('minor', 0), 1)}, "
            f"track {_fmt(osm_roads.get('road_km_by_group', {}).get('track', 0), 1)}); "
            f"unpaved {_fmt(osm_roads.get('unpaved_km_in_cells', 0), 1)} km, "
            f"paved {_fmt(osm_roads.get('paved_km_in_cells', 0), 1)} km. "
            "Surface tags are incomplete: unpaved = explicit unpaved surface values "
            "plus highway=track with missing surface; paved = explicit paved values; "
            "the remainder is unclassified surface."
        )
        lines.append(
            "- Distances are straight-line UTM distances to OSM road centrelines "
            "(not network distances): `dist_nearest_road_m` from the cell centroid, "
            "`dist_nearest_road_cell_m` from the cell polygon (0 if a road enters the "
            "cell), `dist_nearest_major_road_m` from the centroid to the nearest major "
            "road."
        )
    if osm.get("places_available"):
        lines.append(
            f"- Place nodes: {osm_places.get('places_parsed', 0)} within the padded "
            f"bbox; {osm_places.get('places_inside_cells', 0)} fall inside cells; "
            f"types {osm_places.get('place_types', {})}."
        )
        lines.append(
            f"- `osm_place_count` counts all place=* nodes in the cell; "
            f"`osm_settlement_count` counts populated places "
            f"{osm_places.get('settlement_places_definition', [])} "
            f"({osm_places.get('settlements_inside_cells', 0)} in cells). "
            "`city_block`, `suburb` and `neighbourhood` are counted as places but not "
            "as settlements. Distances are centroid-to-node straight-line distances."
        )
    lines.append("")
    lines.append("## Sanity checks (this run)")
    lines.append("")
    lines.append(f"- Rows: **{checks['n_rows']}**; unique `h3_cell`: {checks['h3_cells_unique']}; matches grid: {checks['h3_cells_match_grid']}.")
    lines.append(f"- Missing values: **{missing_text}**.")
    lines.append(
        f"- Land-cover fraction rows sum to 1 (max abs error "
        f"{checks['lc_fraction_sum_max_abs_error']:.2e}); fractions within [0,1]: "
        f"{checks['lc_fraction_bounds_ok']}."
    )
    lines.append(
        f"- Coverage: WorldCover min/max {checks['lc_valid_frac_range']['min']:.4f}/"
        f"{checks['lc_valid_frac_range']['max']:.4f}; terrain min/max "
        f"{checks['terrain_valid_frac_range']['min']:.4f}/"
        f"{checks['terrain_valid_frac_range']['max']:.4f}."
    )
    lines.append(
        "- No negative lengths/distances, no infinite values, no slope outside [0,90)."
    )
    lines.append(
        f"- OSM available: {checks['osm_available']}. "
        + ("All hard checks passed." if checks["passed"] else "FAILED: " + "; ".join(checks["errors"]))
    )
    lines.append("")
    lines.append("## Limitations and caveats")
    lines.append("")
    lines.append(
        "1. **OSM is a current (December 2026) snapshot**, not the 2019-2024 study "
        "period. Roads/places may have changed; OSM completeness varies (rural "
        "tracks and farms are mapped unevenly). `highway=track` and unpaved surface "
        "are the best available proxies for rural access; a mapped road is not a "
        "guaranteed firebreak."
    )
    lines.append(
        "2. **OSM distances are straight-line** (centroids/cell polygons to "
        "centrelines or nodes), not travel times or network distances. The fetch "
        "buffer is 0.25 deg, so a cell whose true nearest road/place lies farther "
        "outside the buffer would overestimate distance; this only affects cells near "
        "the AOI edge and is mitigated by the buffer and by padded tiles."
    )
    lines.append(
        "3. **WorldCover is a static 2021 product.** Built-up (class 50) covers only "
        "mapped built-up land and misses dispersed rural settlements (e.g. many "
        "farms/hamlets in the Pantanal); the OSM place features partly compensate. "
        "Fraction estimates are 10 m pixel counts (pixel-centre rule), so boundary "
        "pixels and H3 polygon vertices introduce ~sub-pixel noise; the burnable "
        "grouping is a teaching proxy, not measured fuel."
    )
    lines.append(
        "4. **DEM is a 30 m DSM** (includes canopy/buildings) with EGM2008 heights. "
        "Slope/aspect are sensitive to DEM noise; `slope_p90_deg` is provided to "
        "temper single-pixel extremes. Aspect is undefined on flat ground and is "
        "reported as a slope-weighted circular mean (`aspect_strength` conveys "
        "consistency); most of the Pantanal is flat, so aspect is a weak feature."
    )
    lines.append(
        "5. **Edge cells**: the H3 fill includes cells that extend slightly beyond "
        "the configured AOI bbox (cell bounds lat -18.034..-15.967, lon "
        "-57.032..-54.968). Extra WorldCover tiles and remote DEM sliver windows are "
        "used so every cell is fully covered by the static rasters; the OSM fetch is "
        "padded by 0.25 deg and built-up search by 0.25 deg. If remote sliver reads "
        "fail on a fresh machine without cache, affected cells would show lower "
        "`terrain_valid_frac`/missing terrain statistics."
    )
    lines.append(
        "6. **Oxygen proxy** is an elevation-only approximation (dry-air O2 fraction "
        "0.20946, standard atmosphere); it varies little across the pilot (~15 hPa) "
        "and should not be over-interpreted."
    )
    lines.append(
        "7. **Static features only**: no temporal land-use/fuel state, no population "
        "counts, no live fuel moisture; labels and weather are produced by other "
        "pipeline stages. These are selected road/lowland/forest covariates, not "
        "verified causal ignition drivers."
    )
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append("cd h3_wildfire")
    lines.append("python -m pip install -r requirements.txt")
    lines.append("python scripts/00_build_h3_grid.py              # once, if the grid is missing")
    lines.append("python scripts/03_build_static_features.py     # uses cached raw data when present")
    lines.append("# optional flags:")
    lines.append("python scripts/03_build_static_features.py --refresh-osm    # refetch OSM via Overpass")
    lines.append("python scripts/03_build_static_features.py --force-download # redownload WorldCover + DEM AOI tiles")
    lines.append("python scripts/03_build_static_features.py --skip-osm       # raster-only run, OSM columns NaN")
    lines.append("```")
    lines.append("")
    lines.append(
        "Run from the repo root or anywhere (paths resolve relative to the project "
        "root). Raw data and processed files are not committed. First run downloads "
        "~520 MB (4 WorldCover tiles ~343 MB + 4 DEM tiles ~180 MB) and ~13 MB OSM "
        "JSON; later runs are offline for OSM and use cached rasters/slivers. "
        f"Reference hardware: 16 CPU / 25 GB RAM; this run took {summary['runtime_sec']:.0f} s "
        "(the first cold run took ~80 s including remote DEM sliver downloads; "
        "warm-cache reruns take ~30 s)."
    )
    lines.append("")
    mem_path.parent.mkdir(parents=True, exist_ok=True)
    mem_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mem_path


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def build_static_features(
    cfg: dict[str, Any],
    *,
    force_download: bool = False,
    refresh_osm: bool = False,
    skip_osm: bool = False,
    log: Callable[[str], None] = _log_default,
) -> dict[str, Any]:
    """Run all static feature stages, write outputs and return a summary."""
    started = time.perf_counter()
    raw_static = Path(cfg["paths"]["raw_static"])
    interim_static = Path(cfg["paths"]["interim"]) / "static"
    processed = Path(cfg["paths"]["processed"])
    for directory in (raw_static, interim_static, processed):
        directory.mkdir(parents=True, exist_ok=True)

    cells = load_cells(cfg)
    cells_utm = _cells_utm(cells)
    log(
        f"Static features: {len(cells)} H3 cells, AOI bbox "
        f"{cfg['aoi']['bbox_wgs84']}, metric CRS {METRIC_CRS}"
    )

    wc_df, wc_meta = build_worldcover_features(
        cells, cfg, force_download=force_download, log=log
    )
    wc_interim = interim_static / "worldcover_cell.parquet"
    wc_df.to_parquet(wc_interim, index=False)
    log(f"  wrote {wc_interim}")

    terrain_df, terrain_meta = build_terrain_features(
        cells, cfg, force_download=force_download, log=log
    )
    terrain_interim = interim_static / "terrain_cell.parquet"
    terrain_df.to_parquet(terrain_interim, index=False)
    log(f"  wrote {terrain_interim}")

    osm_df, osm_meta = build_osm_features(
        cells, cfg, refresh_osm=refresh_osm, skip_osm=skip_osm, log=log
    )
    osm_interim = interim_static / "osm_cell.parquet"
    osm_df.to_parquet(osm_interim, index=False)
    log(f"  wrote {osm_interim}")

    # Merge on h3_cell, keeping input cell order.
    final = cells[["h3_cell"]].copy()
    for part in (wc_df[["h3_cell"] + WC_COLUMNS + BUILTUP_COLUMNS],
                 terrain_df[["h3_cell"] + TERRAIN_COLUMNS],
                 osm_df):
        final = final.merge(part, on="h3_cell", how="left", validate="one_to_one")
    final = final[["h3_cell"] + ALL_FEATURE_COLUMNS]
    if len(final) != len(cells):
        raise RuntimeError("merged feature table row count does not match the grid")

    checks = run_sanity_checks(final, cells, osm_available=bool(osm_meta.get("available")), log=log)

    final_path = processed / "static_features.parquet"
    final.to_parquet(final_path, index=False)
    log(f"  wrote {final_path} ({len(final)} rows x {final.shape[1]} columns)")

    sanity_path = interim_static / "sanity_checks.json"
    _write_json(sanity_path, checks)

    runtime_sec = time.perf_counter() - started
    summary: dict[str, Any] = {
        "generated_utc": _utc_now(),
        "runtime_sec": runtime_sec,
        "config_path": str(cfg.get("config_path", "configs/pantanal_res6.yaml")),
        "aoi_name": cfg["aoi"]["name"],
        "aoi_bbox_wgs84": cfg["aoi"]["bbox_wgs84"],
        "h3_resolution": cfg["h3"]["resolution"],
        "metric_crs": METRIC_CRS,
        "paths": {
            "cells": str(grid_path(cfg)),
            "raw_static": str(raw_static),
            "interim_static": str(interim_static),
            "processed": str(processed),
            "final": str(final_path),
            "worldcover_interim": str(wc_interim),
            "terrain_interim": str(terrain_interim),
            "osm_interim": str(osm_interim),
            "metadata": str(interim_static / "static_features_metadata.json"),
            "sanity": str(sanity_path),
            "memo": str(Path(cfg["paths"]["root"]) / "docs" / "static_features_notes.md"),
        },
        "n_cells": int(len(final)),
        "n_feature_columns": int(len(ALL_FEATURE_COLUMNS)),
        "feature_columns": ALL_FEATURE_COLUMNS,
        "feature_groups": FEATURE_GROUPS,
        "cell_area_km2_mean": float(cells_utm["cell_area_km2"].mean()),
        "checks": checks,
        "landcover_means": checks.get("lc_fraction_means", {}),
        "worldcover": wc_meta,
        "terrain": terrain_meta,
        "osm": osm_meta,
        "download_flags": {
            "force_download": force_download,
            "refresh_osm": refresh_osm,
            "skip_osm": skip_osm,
        },
    }
    metadata_path = interim_static / "static_features_metadata.json"
    _write_json(metadata_path, summary)

    memo_path = write_static_features_notes(
        cfg, summary, Path(cfg["paths"]["root"]) / "docs" / "static_features_notes.md"
    )
    log(f"  wrote {memo_path}")
    log(f"Static features complete in {runtime_sec:.1f}s")
    if not checks["passed"]:
        raise RuntimeError("Sanity checks failed: " + "; ".join(checks["errors"]))
    return summary


def format_summary(summary: dict[str, Any]) -> str:
    """Return a concise human-readable summary for the CLI."""
    paths = summary["paths"]
    lines = [
        "",
        "=== Static feature build summary ===",
        f"cells: {summary['n_cells']} | feature columns: {summary['n_feature_columns']}",
        f"final: {paths['final']}",
        f"interim: {paths['worldcover_interim']}, {paths['terrain_interim']}, {paths['osm_interim']}",
        f"memo: {paths['memo']}",
        f"metadata: {paths['metadata']}",
        f"OSM available: {summary['osm'].get('available')} (roads: {summary['osm'].get('roads_available')}, places: {summary['osm'].get('places_available')})",
        f"missing values: {summary['checks']['missing_total_values']}",
        f"sanity passed: {summary['checks']['passed']}",
        f"runtime: {summary['runtime_sec']:.1f}s",
    ]
    return "\n".join(lines)
