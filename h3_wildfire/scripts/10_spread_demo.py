"""Generate local H3 res-8 spread examples, PNGs, manifest and self-tests.

Run from anywhere (paths resolve against the project root):

    python scripts/10_spread_demo.py                 # standard examples + PNGs + manifest
    python scripts/10_spread_demo.py --mode tests    # self-test suite -> self_test_report.json
    python scripts/10_spread_demo.py --mode all      # examples, then tests
    python scripts/10_spread_demo.py --lat -16.38 --lon -56.11 \
        --date 2024-09-12 --hour 12 --horizon 24 --out artifacts/spread/custom.json

Outputs (default under artifacts/spread/):
    example_*.json          one response dict per example (compact, deterministic)
    example_*.png           optional static map of arrival times + burn mask + head path
    manifest.json           example index, API contract, benchmark, data inputs
    self_test_report.json   pass/fail test report with timings and key facts

The hourly weather table is built from the existing raw Open-Meteo cache on
first use (no network); pass --rebuild-weather to rebuild it explicitly.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import h3  # noqa: E402

from h3wildfire import hourly_weather as hw  # noqa: E402
from h3wildfire import spread as sp  # noqa: E402
from h3wildfire.config import load_config  # noqa: E402

DEFAULT_OUT_DIR = PROJECT_ROOT / "artifacts" / "spread"
GRID_PATH = PROJECT_ROOT / "data" / "grid" / "Pantanal_E_res6_cells.parquet"
FEATURE_STORE_PATH = PROJECT_ROOT / "data" / "processed" / "feature_store.parquet"
STATIC_PATH = PROJECT_ROOT / "data" / "processed" / "static_features.parquet"

#: Standard examples.  Cell coordinates are looked up from the grid parquet so
#: the "lat/lon from grid" requirement is exact.  Notes are for the demo panel.
EXAMPLES: list[dict[str, Any]] = [
    {
        "name": "example_2024-09-12_12h_unburned_86a8594f",
        "cell": "86a8594f7ffffff",
        "local_date": "2024-09-12",
        "start_hour": 12,
        "horizon_hours": 24,
        "label": "Unburned high-risk cell 86a8594f7ffffff (p_final 0.795, label=1)",
        "notes": (
            "Headline unburned example: wind at nearest grid (-16.5,-56.0) is from N at 3.71 m/s, "
            "RH 19%; spread heads S. Fuel is tree/wetland (fuel factor 0.335), so the 24 h footprint "
            "is moderate (nocturnal wind/RH damping makes the time-dependent run much smaller than a "
            "start-hour-held run)."
        ),
    },
    {
        "name": "example_2024-09-12_12h_burned_edge_86a85baf",
        "cell": "86a85baf7ffffff",
        "local_date": "2024-09-12",
        "start_hour": 12,
        "horizon_hours": 24,
        "label": "Recently burned top-risk cell 86a85baf7ffffff at the north AOI edge (p_final 0.925)",
        "notes": (
            "Burned + edge case: fh_cell_fire_30d=24, fh_days_since_fire=2 (last prior fire "
            "2024-09-10; target day excluded), so the parent is in the 30-day low-fuel burn mask "
            "(ROS x0.12) and ignition is flagged. 1,464 of 2,977 disk cells are outside the AOI "
            "parent grid and are excluded. Wind from N at 3.95 m/s, RH 19%: slow residual creep, "
            "leading edge SSW (start-hour wind toward S)."
        ),
    },
    {
        "name": "example_2024-09-12_12h_near_target_unburned_86a85ba07",
        "cell": "86a85ba07ffffff",
        "local_date": "2024-09-12",
        "start_hour": 12,
        "horizon_hours": 24,
        "label": "Unburned cell 86a85ba07ffffff, 13 km south of the top-risk cell (p_final 0.402)",
        "notes": (
            "Unburned alternative near 86a85baf7ffffff: same N wind / dry conditions, wetland-heavy "
            "fuel (0.43), leading edge S early then SSW as the wind veers SW in the evening."
        ),
    },
    {
        "name": "example_2024-09-12_12h_infra_unburned_86a85b547",
        "cell": "86a85b547ffffff",
        "local_date": "2024-09-12",
        "start_hour": 12,
        "horizon_hours": 24,
        "label": "Unburned moderate-risk crop cell 86a85b547ffffff near a road (p_final 0.584)",
        "notes": (
            "Suggested demo default for an unburned moderate-risk cell near infrastructure: "
            "road density 0.55 km/km2, 170 m to nearest road, 0.0% built-up. Larger 24 h footprint "
            "(more cropland/grass fuel); road attenuation is mild. Head SSW 199 deg."
        ),
    },
    {
        "name": "example_2024-09-12_12h_water_blocked_86a85bba",
        "cell": "86a85bba7ffffff",
        "local_date": "2024-09-12",
        "start_hour": 12,
        "horizon_hours": 24,
        "label": "Non-burnable water-dominant parent 86a85bba7ffffff (lc_water_frac 0.502)",
        "notes": (
            "Only water-dominant parent in the AOI: hard-masked as non-burnable. Ignition there is "
            "flagged ignition_blocked_water; no propagation; footprint metrics are zero."
        ),
    },
    {
        "name": "example_2024-08-12_12h_southerly_wind_86a8594f",
        "cell": "86a8594f7ffffff",
        "local_date": "2024-08-12",
        "start_hour": 12,
        "horizon_hours": 24,
        "label": "Direction validation: southerly wind at 86a8594f7ffffff, 2024-08-12 12:00",
        "notes": (
            "Wind at (-16.5,-56.0) is from 165 deg at 3.94 m/s (toward 345 deg, NNW), RH 19%; "
            "the footprint heads N, confirming the from -> toward (+180) conversion."
        ),
    },
    {
        "name": "example_2024-12-15_12h_wet_season_86a8594f",
        "cell": "86a8594f7ffffff",
        "local_date": "2024-12-15",
        "start_hour": 12,
        "horizon_hours": 24,
        "label": "Wet-season dampening: 86a8594f7ffffff, 2024-12-15 12:00",
        "notes": (
            "RH 76%, 8.3 mm rain on the day, 139 mm in the prior 30 days, 0 dry-spell days, "
            "wind 0.91 m/s: moisture damping leaves only the ignition cell burning in 24 h."
        ),
    },
]

REQUIRED_TOP_KEYS = {
    "engine",
    "model_version",
    "request",
    "aoi",
    "model",
    "ignition",
    "weather",
    "weather_timeline",
    "burn_mask",
    "times_h",
    "cells",
    "isochrones",
    "head_fire",
    "summary",
    "caveats",
}
REQUIRED_CELL_KEYS = {
    "h3_cell",
    "parent_h3",
    "lat",
    "lon",
    "ring",
    "arrival_h",
    "distance_km",
    "bearing_deg",
    "area_km2",
    "fuel_factor",
    "fuel_effective",
    "dominant_landcover",
    "burn_factor",
    "burnable",
    "hard_masked",
    "burned_recent",
    "low_fuel",
    "blocked_reason",
    "is_ignition",
    "ros_head_kph",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _rel(path: Path | str) -> str:
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except Exception:
        return str(path)


def _grid_lookup() -> pd.DataFrame:
    grid = pd.read_parquet(GRID_PATH, columns=["h3_cell", "lat", "lon"])
    return grid.set_index("h3_cell")[["lat", "lon"]]


def _cell_center(cell: str, lookup: pd.DataFrame | None = None) -> tuple[float, float]:
    lookup = _grid_lookup() if lookup is None else lookup
    if cell in lookup.index:
        row = lookup.loc[cell]
        return float(row["lat"]), float(row["lon"])
    lat, lon = h3.cell_to_latlng(cell)
    return float(lat), float(lon)


def _write_json(path: Path, obj: Any) -> int:
    text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def _compass_diff(a: float, b: float) -> float:
    """Absolute angular difference in degrees (0..180)."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _roundtrip_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2
    return 2.0 * 6371.0088 * math.asin(min(1.0, math.sqrt(a)))


# ---------------------------------------------------------------------------
# Static maps (optional PNG)
# ---------------------------------------------------------------------------
def render_result_png(result: dict[str, Any], path: Path, label: str | None = None) -> Path | None:
    """Render a simple static PNG of arrival times, burn mask and head path."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.cm import ScalarMappable
        from matplotlib.collections import PatchCollection
        from matplotlib.colors import Normalize
        from matplotlib.patches import Polygon as MplPolygon
    except Exception:  # pragma: no cover - matplotlib optional
        return None

    cells = result["cells"]
    if not cells or "ring" not in cells[0]:
        return None
    horizon = int(result["request"]["horizon_hours"])
    req = result["request"]
    ign = result["ignition"]
    summ = result["summary"]
    weather = result["weather"]

    lats = [c["lat"] for c in cells]
    lons = [c["lon"] for c in cells]
    lat0 = float(np.mean(lats))
    coslat = max(0.1, math.cos(math.radians(lat0)))

    reached = [c for c in cells if c["arrival_h"] is not None and not c["hard_masked"]]
    unreached = [c for c in cells if c["arrival_h"] is None and not c["hard_masked"] and not c["burned_recent"]]
    burn_unreached = [c for c in cells if c["arrival_h"] is None and c["burned_recent"] and not c["hard_masked"]]
    masked = [c for c in cells if c["hard_masked"]]

    fig, ax = plt.subplots(figsize=(7.4, 8.0), dpi=140)

    def _add(lst: list[dict[str, Any]], face: Any, edge: str, lw: float, alpha: float, z: int, **kw: Any) -> None:
        if not lst:
            return
        patches = [MplPolygon([(p[1], p[0]) for p in c["ring"]], closed=True) for c in lst]
        pc = PatchCollection(patches, facecolor=face, edgecolor=edge, linewidth=lw, alpha=alpha, zorder=z, **kw)
        ax.add_collection(pc)

    _add(masked, "#9ecae1", "#3182bd", 0.2, 0.9, 1)
    _add(burn_unreached, "#fcae91", "#cb181d", 0.2, 0.9, 1)
    _add(unreached, "#e6e6e6", "#bdbdbd", 0.15, 0.9, 1)
    if reached:
        arr = np.array([c["arrival_h"] for c in reached], dtype=float)
        norm = Normalize(vmin=0.0, vmax=float(max(horizon, 1)))
        cmap = plt.get_cmap("turbo")
        patches = [MplPolygon([(p[1], p[0]) for p in c["ring"]], closed=True) for c in reached]
        pc = PatchCollection(
            patches, cmap=cmap, norm=norm, edgecolor="#333333", linewidth=0.18, zorder=2
        )
        pc.set_array(arr)
        ax.add_collection(pc)
        sm = ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array(arr)
        cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("arrival time (hours from ignition)")

    # Burned parent outlines (res-6 hexagons).
    for parent in result["burn_mask"]["burned_parents_in_mesh"]:
        boundary = h3.cell_to_boundary(parent)
        xs = [float(lo) for _la, lo in boundary]
        ys = [float(la) for la, _lo in boundary]
        ax.plot(xs + [xs[0]], ys + [ys[0]], color="#b2182b", lw=0.9, ls="--", alpha=0.8, zorder=3)

    # Head path.
    head_fire = result["head_fire"]
    if head_fire and len(head_fire.get("path", [])) > 1:
        by_id = {c["h3_cell"]: c for c in cells}
        pts = [by_id[h] for h in head_fire["path"] if h in by_id]
        ax.plot([c["lon"] for c in pts], [c["lat"] for c in pts], color="black", lw=1.6, zorder=4)
        ax.scatter([pts[-1]["lon"]], [pts[-1]["lat"]], marker="o", s=38, c="black", zorder=5)

    ax.scatter(
        [ign["lon"]], [ign["lat"]], marker="*", s=210, c="#ffd400", edgecolors="black", linewidths=0.8, zorder=6
    )

    xmin, xmax = min(lons), max(lons)
    ymin, ymax = min(lats), max(lats)
    dx = max(0.02, (xmax - xmin) * 0.08)
    dy = max(0.02, (ymax - ymin) * 0.08)
    ax.set_xlim(xmin - dx, xmax + dx)
    ax.set_ylim(ymin - dy, ymax + dy)
    ax.set_aspect(1.0 / coslat)
    ax.set_xlabel("longitude (deg)")
    ax.set_ylabel("latitude (deg)")
    ax.grid(alpha=0.18, lw=0.5)

    # Wind arrow in axes coordinates (north up, lon compressed by cos(lat)).
    toward = float(weather["wind_toward_deg"])
    sx = math.sin(math.radians(toward)) * coslat
    sy = math.cos(math.radians(toward))
    norm = math.hypot(sx, sy) or 1.0
    sx, sy = sx / norm, sy / norm
    cx, cy, length = 0.92, 0.93, 0.065
    ax.annotate(
        "",
        xy=(cx + length * sx, cy + length * sy),
        xytext=(cx, cy),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", color="#1f4e79", lw=2.2),
        zorder=10,
    )
    ax.text(
        cx,
        cy + 0.018,
        f"wind from {weather['wind_from_deg']:.0f} deg -> toward {weather['wind_toward_deg']:.0f} deg "
        f"({weather['wind_toward_compass']}); {weather['wind_speed_ms']:.1f} m/s, RH {weather['rh_pct']:.0f}%",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.5,
        color="#1f4e79",
        zorder=10,
    )

    title = label or f"{req['local_date']} {req['start_hour']:02d}:00 local | {req['lat']:.5f}, {req['lon']:.5f}"
    if len(title) > 76:
        title = title[:73] + "..."
    ax.set_title(title, fontsize=9.0, loc="left", pad=10)
    head_txt = (
        f"head {summ['head_fire_compass']} ({summ['head_fire_bearing_deg']} deg)"
        if summ.get("head_fire_compass")
        else "head n/a"
    )
    info = (
        f"status: {summ['status']}\n"
        f"{head_txt}; max distance {summ['max_distance_km']} km; area {summ['burned_area_km2']} km2; "
        f"cells {summ['n_cells_burned']}/{summ['n_cells_in_mesh']}\n"
        f"grey = unreached; salmon = burned parent low-fuel; blue = hard-masked; dashed red = burned parents; "
        f"black line = head path; star = ignition"
    )
    ax.text(
        0.015,
        0.015,
        info,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#999999", alpha=0.92),
        zorder=11,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------
def run_examples(
    out_dir: Path = DEFAULT_OUT_DIR,
    render_png: bool = True,
    rebuild_weather: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the standard examples, write JSON/PNG/manifest, return the manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if rebuild_weather:
        hw.build_hourly_table(force=True, verbose=verbose)

    t0 = time.time()
    warm = sp.warm_up()
    warm_up_ms = round((time.time() - t0) * 1000.0, 1)
    lookup = _grid_lookup()

    entries: list[dict[str, Any]] = []
    per_example_ms: dict[str, float] = {}
    for ex in EXAMPLES:
        lat, lon = _cell_center(ex["cell"], lookup)
        t1 = time.time()
        result = sp.simulate_spread(
            lat,
            lon,
            ex["local_date"],
            ex["start_hour"],
            horizon_hours=ex["horizon_hours"],
        )
        runtime_ms = round((time.time() - t1) * 1000.0, 1)
        per_example_ms[ex["name"]] = runtime_ms
        json_path = out_dir / f"{ex['name']}.json"
        size_bytes = _write_json(json_path, result)
        png_path: Path | None = None
        if render_png:
            try:
                png_path = render_result_png(result, out_dir / f"{ex['name']}.png", label=ex["label"])
            except Exception:  # pragma: no cover - rendering is optional
                png_path = None
        summ = result["summary"]
        entries.append(
            {
                "name": ex["name"],
                "label": ex["label"],
                "notes": ex["notes"],
                "cell": ex["cell"],
                "parent_h3": result["ignition"]["parent_h3"],
                "request": result["request"],
                "files": {
                    "json": _rel(json_path),
                    "png": _rel(png_path) if png_path is not None else None,
                },
                "json_bytes": size_bytes,
                "runtime_ms": runtime_ms,
                "status": summ["status"],
                "ignition_status": summ["ignition_status"],
                "ignition_burned": summ["ignition_burned"],
                "head_fire_bearing_deg": summ["head_fire_bearing_deg"],
                "head_fire_compass": summ["head_fire_compass"],
                "farthest_cell_bearing_deg": summ["farthest_cell_bearing_deg"],
                "max_distance_km": summ["max_distance_km"],
                "burned_area_km2": summ["burned_area_km2"],
                "n_cells_burned": summ["n_cells_burned"],
                "n_cells_in_mesh": summ["n_cells_in_mesh"],
                "n_burned_parents": summ["n_burned_parents"],
                "horizon_confidence": summ["horizon_confidence"],
                "weather": {
                    k: result["weather"][k]
                    for k in (
                        "time_local",
                        "grid_lat",
                        "grid_lon",
                        "grid_distance_km",
                        "temperature_c",
                        "rh_pct",
                        "rain_day_mm",
                        "wind_speed_ms",
                        "wind_gust_ms",
                        "wind_from_deg",
                        "wind_toward_deg",
                        "wind_toward_compass",
                    )
                },
            }
        )
        if verbose:
            print(
                f"[example] {ex['name']}: {runtime_ms:.0f} ms, {size_bytes / 1e6:.2f} MB | "
                f"status={summ['status']}, head={summ['head_fire_compass']} "
                f"({summ['head_fire_bearing_deg']} deg), max={summ['max_distance_km']} km, "
                f"area={summ['burned_area_km2']} km2, cells={summ['n_cells_burned']}/{summ['n_cells_in_mesh']}"
            )

    # Warm repeated-call benchmark on the headline example.
    first = EXAMPLES[0]
    lat, lon = _cell_center(first["cell"], lookup)
    repeat_ms: list[float] = []
    for _ in range(3):
        t1 = time.time()
        sp.simulate_spread(lat, lon, first["local_date"], first["start_hour"], horizon_hours=first["horizon_hours"])
        repeat_ms.append(round((time.time() - t1) * 1000.0, 1))

    benchmark = {
        "warm_up_ms": warm_up_ms,
        "per_example_ms": per_example_ms,
        "repeat_call_ms_headline": repeat_ms,
        "repeat_call_median_ms": round(float(np.median(repeat_ms)), 1) if repeat_ms else None,
        "note": (
            "Per-example times include the first res-8 mesh build for that cell; repeated calls on the "
            "same cell reuse cached mesh geometry and are typically much faster. Timings are single-run "
            "wall clock on this machine, not a rigorous benchmark."
        ),
    }

    manifest: dict[str, Any] = {
        "engine": sp.ENGINE,
        "model_version": sp.MODEL_VERSION,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": (
            "Local H3 res-8 ignition-to-spread feasibility examples: hourly 2024 weather, parent res-6 "
            "static fuel/terrain/road priors, 30-day parent burn mask, time-dependent Dijkstra. "
            "Uncalibrated process-inspired heuristic; not an operational fire-spread model."
        ),
        "api": {
            "import": "from h3wildfire.spread import simulate_spread, warm_up  # add src/ to sys.path",
            "signature": (
                "simulate_spread(lat, lon, local_date, start_hour, horizon_hours=24, radius_km=25.0, "
                "*, include_unreached=True, include_rings=True, time_dependent=True) -> dict"
            ),
            "warm_up": "warm_up()  # call once at server start; preloads tables (~1-2 s)",
            "example_call": (
                "simulate_spread(-16.38109, -56.11480, '2024-09-12', 12, horizon_hours=24)"
            ),
            "weather_table": "data/processed/weather_hourly_2024.parquet",
            "thread_safe": True,
            "errors": "ValueError with a user-safe message for outside AOI, bad date/hour/horizon/radius",
        },
        "inputs": {
            "hourly_weather": "data/processed/weather_hourly_2024.parquet",
            "static_features": "data/processed/static_features.parquet",
            "feature_store": "data/processed/feature_store.parquet",
            "grid": "data/grid/Pantanal_E_res6_cells.parquet",
            "raw_hourly_cache": "data/raw/weather/hourly_2024-*.json",
        },
        "examples": entries,
        "benchmark": benchmark,
        "warm_up_info": warm,
        "caveats": sp.CAVEATS,
        "self_test_report": None,
    }
    manifest_path = out_dir / "manifest.json"
    _write_json(manifest_path, manifest)
    if verbose:
        print(f"[manifest] {manifest_path} ({len(entries)} examples)")
    return manifest


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------
class _Skip(Exception):
    pass


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _as_facts(**kwargs: Any) -> dict[str, Any]:
    return {k: v for k, v in kwargs.items()}


def test_weather_table_and_lookup() -> dict[str, Any]:
    table_path, _raw = hw.default_paths()
    _check(table_path.exists(), f"hourly weather table missing: {table_path}")
    store = hw.load_hourly_weather()
    _check(store.n_grid == 81, f"expected 81 grid points, got {store.n_grid}")
    _check(store.n_hours == 8784, f"expected 8784 hours, got {store.n_hours}")
    _check(store.n_repaired == 0, f"current cache should need no repairs, got {store.n_repaired}")
    _check(str(store.times[0]) == "2024-01-01 00:00:00", "weather table should start 2024-01-01 00:00 local")
    _check(str(store.times[-1]) == "2024-12-31 23:00:00", "weather table should end 2024-12-31 23:00 local")
    for var, arr in store.variables.items():
        _check(bool(np.isfinite(arr).all()), f"non-finite values in weather variable {var}")
    df = pd.read_parquet(table_path)
    _check(len(df) == 81 * 8784, f"expected {81 * 8784} rows in parquet, got {len(df)}")
    _check(set(hw.TABLE_COLUMNS).issubset(df.columns), "parquet missing expected columns")

    target = (-16.000942147393943, -55.95863927306904)
    near = hw.nearest_grid_point(*target)
    _check((near["grid_lat"], near["grid_lon"]) == (-16.0, -56.0), f"wrong nearest grid for target: {near}")
    _check(4.0 < near["distance_km"] < 5.0, f"unexpected grid distance for target: {near['distance_km']}")
    s = hw.weather_at(*target, "2024-09-12", 12)
    _check(s["time_local"] == "2024-09-12T12:00", "snapshot time mismatch")
    _check(abs(s["wind_from_deg"] - 2.0) < 1e-6, f"target wind_from expected 2, got {s['wind_from_deg']}")
    _check(abs(s["wind_toward_deg"] - 182.0) < 1e-6, f"target wind_toward expected 182, got {s['wind_toward_deg']}")
    _check(abs(s["wind_speed_ms"] - 3.95) < 1e-6, f"target wind speed expected 3.95, got {s['wind_speed_ms']}")
    _check(abs(s["wind_gust_ms"] - 9.5) < 1e-6, f"target gust expected 9.5, got {s['wind_gust_ms']}")
    _check(abs(s["rh_pct"] - 19.0) < 1e-6, f"target RH expected 19, got {s['rh_pct']}")
    _check(abs(s["temperature_c"] - 38.7) < 1e-6, f"target temp expected 38.7, got {s['temperature_c']}")
    _check(s["rain_mm"] == 0.0 and s["rain_day_mm"] == 0.0, "target rain expected 0")
    _check(s["wind_from_compass"] == "N" and s["wind_toward_compass"] == "S", "target compass labels wrong")

    near2 = hw.nearest_grid_point(-16.38109, -56.11480)
    _check((near2["grid_lat"], near2["grid_lon"]) == (-16.5, -56.0), f"wrong grid for 86a8594f: {near2}")
    ser = hw.weather_series(*target, "2024-09-12", 12, n_hours=25)
    _check(len(ser) == 25, f"expected 25 timeline entries, got {len(ser)}")
    _check(ser[0]["local_time"] == "2024-09-12T12:00" and ser[-1]["local_time"] == "2024-09-13T12:00", "series times wrong")
    _check(all(not x["clamped"] for x in ser), "mid-year series should not be clamped")
    _check(max(x["rh_pct"] for x in ser) > ser[0]["rh_pct"] + 10, "expected nocturnal RH rise")
    return _as_facts(
        n_grid=store.n_grid,
        n_hours=store.n_hours,
        table_bytes=table_path.stat().st_size,
        target_nearest_grid=near,
        target_snapshot={k: s[k] for k in ("wind_from_deg", "wind_toward_deg", "wind_speed_ms", "wind_gust_ms", "rh_pct", "temperature_c")},
        series_end=ser[-1]["local_time"],
        rh_night_max=max(x["rh_pct"] for x in ser),
    )


def test_weather_repair_fallback() -> dict[str, Any]:
    arr = np.array(
        [
            [1.0, 2.0, np.nan, 4.0, 5.0],
            [np.nan, np.nan, np.nan, np.nan, np.nan],
            [10.0, np.nan, np.nan, 13.0, 14.0],
        ]
    )
    repaired, n_missing = hw._repair_matrix(arr, np.array([-16.0, -16.25, -16.5]), np.array([-56.0, -56.0, -56.0]))
    _check(n_missing == 8, f"expected 8 missing values detected, got {n_missing}")
    _check(bool(np.isfinite(repaired).all()), "repaired matrix still has non-finite values")
    _check(repaired.shape == arr.shape, "repair changed shape")
    _check(abs(float(repaired[0, 2]) - 3.0) < 0.5, f"time interpolation unexpected: {repaired[0]}")
    return _as_facts(n_missing=n_missing, repaired_row0=[round(float(v), 3) for v in repaired[0]])


def test_wind_conventions_and_direction() -> dict[str, Any]:
    _check(hw.wind_from_toward(2) == (2.0, 182.0), "wind_from_toward(2) wrong")
    _check(hw.wind_from_toward(350) == (350.0, 170.0), "wind_from_toward(350) wrong")
    _check(hw.wind_from_toward(0) == (0.0, 180.0), "wind_from_toward(0) wrong")
    _check(hw.wind_from_toward(180) == (180.0, 0.0), "wind_from_toward(180) wrong")
    for deg, expected in [(0, "N"), (45, "NE"), (90, "E"), (135, "SE"), (180, "S"), (182, "S"), (225, "SW"), (270, "W"), (345, "NNW")]:
        _check(hw.compass_16(deg) == expected, f"compass_16({deg}) expected {expected}, got {hw.compass_16(deg)}")

    lat, lon = _cell_center("86a8594f7ffffff")
    north_wind = sp.simulate_spread(lat, lon, "2024-09-12", 12, horizon_hours=24)
    w = north_wind["weather"]
    s = north_wind["summary"]
    _check(abs(w["wind_toward_deg"] - 176.0) < 1e-6, f"expected wind toward 176 at 86a8594f, got {w['wind_toward_deg']}")
    _check(s["head_fire_compass"] == "S", f"expected S head for N wind, got {s['head_fire_compass']}")
    _check(_compass_diff(s["head_fire_bearing_deg"], w["wind_toward_deg"]) < 30.0, "head bearing too far from wind-toward")

    south_wind = sp.simulate_spread(lat, lon, "2024-08-12", 12, horizon_hours=24)
    w2 = south_wind["weather"]
    s2 = south_wind["summary"]
    _check(abs(w2["wind_from_deg"] - 165.0) < 1e-6, f"2024-08-12 wind_from expected 165, got {w2['wind_from_deg']}")
    _check(abs(w2["wind_toward_deg"] - 345.0) < 1e-6, f"2024-08-12 wind_toward expected 345, got {w2['wind_toward_deg']}")
    _check(s2["head_fire_compass"] == "N", f"expected N head for S wind, got {s2['head_fire_compass']}")
    _check(_compass_diff(s2["head_fire_bearing_deg"], w2["wind_toward_deg"]) < 40.0, "south-wind head too far from wind-toward")
    return _as_facts(
        north_wind_head=[s["head_fire_bearing_deg"], s["head_fire_compass"]],
        north_wind_toward=w["wind_toward_deg"],
        south_wind_head=[s2["head_fire_bearing_deg"], s2["head_fire_compass"]],
        south_wind_toward=w2["wind_toward_deg"],
        south_wind_case="2024-08-12 12:00",
    )


def test_unburned_high_risk_case() -> dict[str, Any]:
    lat, lon = _cell_center("86a8594f7ffffff")
    r = sp.simulate_spread(lat, lon, "2024-09-12", 12, horizon_hours=24)
    s, ig, bm = r["summary"], r["ignition"], r["burn_mask"]
    _check(r["engine"] == sp.ENGINE, "engine key wrong")
    _check(REQUIRED_TOP_KEYS == set(r.keys()), f"top-level keys changed: {sorted(set(r.keys()) ^ REQUIRED_TOP_KEYS)}")
    _check(s["status"] == "spread", f"expected status spread, got {s['status']}")
    _check(s["ignition_status"] == "ok", f"expected ignition_status ok, got {s['ignition_status']}")
    _check(ig["h3_cell_res8"] == "88a8594f01fffff", f"unexpected ignition res-8 cell {ig['h3_cell_res8']}")
    _check(ig["parent_h3"] == "86a8594f7ffffff", f"unexpected ignition parent {ig['parent_h3']}")
    _check(ig["burned_recent"] is False and ig["ignition_burned"] is False, "ignition should be unburned")
    _check(ig["burnable"] is True and ig["hard_masked"] is False and ig["blocked_reason"] is None, "ignition should be burnable")
    _check(bm["ignition_burned"] is False, "burn_mask ignition flag wrong")
    _check(s["head_fire_compass"] == "S", f"head compass expected S, got {s['head_fire_compass']}")
    _check(160.0 <= s["head_fire_bearing_deg"] <= 200.0, f"head bearing outside south sector: {s['head_fire_bearing_deg']}")
    _check(130.0 <= s["farthest_cell_bearing_deg"] <= 220.0, f"farthest-cell bearing outside south sector: {s['farthest_cell_bearing_deg']}")
    _check(5.0 <= s["max_distance_km"] <= 15.0, f"max distance out of expected range: {s['max_distance_km']}")
    _check(50 <= s["n_cells_burned"] <= 400, f"burned cell count out of expected range: {s['n_cells_burned']}")
    _check(50.0 <= s["burned_area_km2"] <= 400.0, f"burned area out of expected range: {s['burned_area_km2']}")
    _check(2000 <= s["n_cells_in_mesh"] <= 2700, f"mesh size out of range: {s['n_cells_in_mesh']}")
    _check(s["n_cells_spread"] == s["n_cells_burned"] - 1, "n_cells_spread should be n_cells_burned - 1")
    iso = r["isochrones"]
    counts = [iso[k]["n_cells"] for k in ("3", "6", "12", "24")]
    _check(counts == sorted(counts), f"isochrone counts not monotone: {counts}")
    _check(iso["24"]["n_cells"] == s["n_cells_burned"] and abs(iso["24"]["area_km2"] - s["burned_area_km2"]) < 0.02, "24h isochrone != summary")
    _check(iso["1"]["n_cells"] == 1, "1h isochrone should contain only the ignition cell here")
    return _as_facts(
        status=s["status"],
        head=[s["head_fire_bearing_deg"], s["head_fire_compass"]],
        farthest_cell_bearing=[s["farthest_cell_bearing_deg"], r["head_fire"]["farthest_cell_compass"]],
        max_distance_km=s["max_distance_km"],
        burned_area_km2=s["burned_area_km2"],
        n_cells_burned=s["n_cells_burned"],
        n_cells_in_mesh=s["n_cells_in_mesh"],
        isochrone_n={k: v["n_cells"] for k, v in iso.items()},
        isochrone_head={k: v["head_compass"] for k, v in iso.items()},
    )


def test_burned_edge_case() -> dict[str, Any]:
    lat, lon = _cell_center("86a85baf7ffffff")
    r = sp.simulate_spread(lat, lon, "2024-09-12", 12, horizon_hours=24)
    s, ig, bm = r["summary"], r["ignition"], r["burn_mask"]
    _check(s["status"] == "spread_limited_recently_burned", f"unexpected status: {s['status']}")
    _check(s["ignition_status"] == "recently_burned", f"unexpected ignition_status: {s['ignition_status']}")
    _check(ig["burned_recent"] is True and ig["ignition_burned"] is True, "ignition should be flagged as burned")
    _check(ig["burnable"] is False, "burned ignition cell should not be a normal burnable fuel bed")
    _check(ig["low_fuel"] is True and ig["blocked_reason"] is None and ig["hard_masked"] is False, "burned ignition should be low-fuel, not hard-masked")
    _check(abs(ig["burn_factor"] - sp.BURNED_FUEL_FACTOR) < 1e-9, "burn factor should be 0.12")
    _check(abs(ig["fh_cell_fire_30d"] - 24.0) < 1e-9 and abs(ig["fh_days_since_fire"] - 2.0) < 1e-9, "unexpected fire-history context")
    _check(ig["parent_h3"] == "86a85baf7ffffff", "ignition parent wrong")
    _check(bm["ignition_burned"] is True, "burn_mask.ignition_burned should be true")
    _check("86a85baf7ffffff" in bm["burned_parents_in_mesh"], "ignition parent missing from burned_parents_in_mesh")
    _check(bm["n_burned_parents"] == len(bm["burned_parents_in_mesh"]) and bm["n_burned_parents"] >= 10, "burned parent count inconsistent/too small")
    mesh = s["mesh"]
    _check(1200 <= s["n_cells_in_mesh"] <= 1400, f"edge mesh size out of expected range: {s['n_cells_in_mesh']}")
    _check(mesh["n_excluded_outside_aoi"] > 1000, f"expected many AOI-excluded cells at north edge, got {mesh['n_excluded_outside_aoi']}")
    _check(
        mesh["n_disk_cells_before_aoi_filter"] == s["n_cells_in_mesh"] + mesh["n_excluded_outside_aoi"] + mesh["n_excluded_beyond_radius"],
        "mesh exclusion counts do not add up",
    )
    _check(s["n_burned_parents"] >= 10 and s["n_mesh_cells_burned_recent"] >= 300, "burn mask coverage unexpectedly small")
    _check(0.5 <= s["max_distance_km"] <= 4.0, f"burned residual spread distance out of range: {s['max_distance_km']}")
    _check(2 <= s["n_cells_burned"] <= 40, f"burned residual cell count out of range: {s['n_cells_burned']}")
    _check(130.0 <= s["head_fire_bearing_deg"] <= 230.0, f"burned head direction out of S/SSE/SSW sector: {s['head_fire_bearing_deg']}")
    _check(s["head_fire_compass"] in {"S", "SSW", "SSE", "SE"}, f"unexpected burned head compass: {s['head_fire_compass']}")
    reached = [c for c in r["cells"] if c["arrival_h"] is not None]
    _check(len(reached) == s["n_cells_reached"] == s["n_cells_burned"], "reached/burned counts inconsistent for burned target")
    _check(all(c["burned_recent"] and (not c["burnable"]) and c["low_fuel"] for c in reached), "reached cells should all be burned low-fuel")
    _check(all(c["parent_h3"] == "86a85baf7ffffff" for c in reached), "residual creep escaped the burned parent unexpectedly")
    _check(s["n_cells_burned_recent_reached"] == s["n_cells_burned"], "burned-recent reached count wrong")
    # Independent mesh-size check: all res-8 cells within 25 km of the r8 centroid whose parent is in the AOI grid.
    k = sp._mesh_k(25.0)
    r8 = ig["h3_cell_res8"]
    clat, clon = h3.cell_to_latlng(r8)
    parents = set(pd.read_parquet(GRID_PATH, columns=["h3_cell"])["h3_cell"])
    expected_n = sum(
        1
        for c in h3.grid_disk(r8, k)
        if h3.cell_to_parent(c, 6) in parents and _roundtrip_km(clat, clon, *h3.cell_to_latlng(c)) <= 25.0 + 1e-9
    )
    _check(expected_n == s["n_cells_in_mesh"], f"independent mesh count {expected_n} != reported {s['n_cells_in_mesh']}")
    return _as_facts(
        status=s["status"],
        head=[s["head_fire_bearing_deg"], s["head_fire_compass"]],
        farthest_cell_bearing=[s["farthest_cell_bearing_deg"], r["head_fire"]["farthest_cell_compass"]],
        max_distance_km=s["max_distance_km"],
        burned_area_km2=s["burned_area_km2"],
        n_cells_burned=s["n_cells_burned"],
        n_cells_in_mesh=s["n_cells_in_mesh"],
        excluded_outside_aoi=mesh["n_excluded_outside_aoi"],
        excluded_beyond_radius=mesh["n_excluded_beyond_radius"],
        n_burned_parents=s["n_burned_parents"],
        n_mesh_cells_burned_recent=s["n_mesh_cells_burned_recent"],
        independent_mesh_count=expected_n,
    )


def test_water_nonburnable_case() -> dict[str, Any]:
    lat, lon = _cell_center("86a85bba7ffffff")
    r = sp.simulate_spread(lat, lon, "2024-09-12", 12, horizon_hours=24)
    s, ig = r["summary"], r["ignition"]
    _check(s["status"] == "ignition_blocked_water", f"unexpected status: {s['status']}")
    _check(ig["hard_masked"] is True and ig["burnable"] is False, "water ignition should be hard-masked / non-burnable")
    _check(ig["blocked_reason"] == "water", f"unexpected blocked_reason: {ig['blocked_reason']}")
    _check(ig["dominant_landcover"] == "water", "expected water-dominant parent")
    _check(s["n_cells_reached"] == 1, f"expected only the ignition cell reached, got {s['n_cells_reached']}")
    _check(s["n_cells_burned"] == 0 and s["n_cells_spread"] == 0, "blocked ignition must have zero burned/spread cells")
    _check(s["burned_area_km2"] == 0.0 and s["max_distance_km"] == 0.0, "blocked ignition footprint metrics must be zero")
    _check(s["head_fire_bearing_deg"] is None and s["head_fire_compass"] is None, "blocked ignition should have no head direction")
    _check(r["head_fire"] is None, "blocked ignition should have head_fire=None")
    _check(all(v["n_cells"] == 0 and v["area_km2"] == 0.0 for v in r["isochrones"].values()), "isochrones should be empty for blocked ignition")
    reached = [c for c in r["cells"] if c["arrival_h"] is not None]
    _check(len(reached) == 1 and reached[0]["is_ignition"] and reached[0]["hard_masked"], "only the hard-masked ignition cell should have an arrival")
    hard = [c for c in r["cells"] if c["hard_masked"]]
    _check(len(hard) >= 1 and all(c["blocked_reason"] == "water" and not c["burnable"] for c in hard), "water-masked cells malformed")
    _check(all(c["parent_h3"] == "86a85bba7ffffff" for c in hard), "unexpected hard-masked parents")

    # Water-adjacent ignition diverts spread around the hard-masked water body.
    lat2, lon2 = _cell_center("86a85bbafffffff")
    r2 = sp.simulate_spread(lat2, lon2, "2024-09-12", 12, horizon_hours=24)
    reached2 = [c for c in r2["cells"] if c["arrival_h"] is not None]
    _check(r2["summary"]["status"] == "spread", "water-adjacent ignition should spread")
    _check(all(not c["hard_masked"] for c in reached2), "no hard-masked cell may be reached")
    _check(r2["summary"]["head_fire_compass"] == "E", f"expected eastward diversion around the water parent, got {r2['summary']['head_fire_compass']}")
    return _as_facts(
        water_case={"status": s["status"], "n_reached": s["n_cells_reached"], "n_burned": s["n_cells_burned"], "hard_masked_cells": len(hard)},
        water_adjacent_case={
            "cell": "86a85bbafffffff",
            "status": r2["summary"]["status"],
            "head": [r2["summary"]["head_fire_bearing_deg"], r2["summary"]["head_fire_compass"]],
            "isochrone_heads": {k: v["head_compass"] for k, v in r2["isochrones"].items()},
            "n_cells_burned": r2["summary"]["n_cells_burned"],
        },
    )


def test_edge_meshes_and_radius() -> dict[str, Any]:
    grid = pd.read_parquet(GRID_PATH, columns=["h3_cell", "lat", "lon", "geometry"])
    parents = set(grid["h3_cell"])
    extremes = {
        "south": str(grid.loc[grid["lat"].idxmin(), "h3_cell"]),
        "north": str(grid.loc[grid["lat"].idxmax(), "h3_cell"]),
        "west": str(grid.loc[grid["lon"].idxmin(), "h3_cell"]),
        "east": str(grid.loc[grid["lon"].idxmax(), "h3_cell"]),
    }
    facts: dict[str, Any] = {}
    for name, cell in extremes.items():
        lat, lon = _cell_center(cell)
        r = sp.simulate_spread(lat, lon, "2024-09-12", 12, horizon_hours=24)
        s = r["summary"]
        m = s["mesh"]
        _check(m["n_excluded_outside_aoi"] > 1000, f"{name} edge: expected >1000 outside-AOI exclusions, got {m['n_excluded_outside_aoi']}")
        _check(all(c["parent_h3"] in parents for c in r["cells"]), f"{name} edge: non-AOI parent in cells")
        _check(m["n_cells"] == s["n_cells_in_mesh"] == len(r["cells"]), f"{name} edge: mesh count mismatch")
        _check(m["n_cells"] + m["n_excluded_outside_aoi"] + m["n_excluded_beyond_radius"] == m["n_disk_cells_before_aoi_filter"], f"{name} edge: exclusion sum mismatch")
        r8 = r["ignition"]["h3_cell_res8"]
        clat, clon = h3.cell_to_latlng(r8)
        max_d = max(_roundtrip_km(clat, clon, c["lat"], c["lon"]) for c in r["cells"])
        _check(max_d <= 25.0 + 0.02, f"{name} edge: cell {max_d:.2f} km beyond 25 km radius")
        facts[name] = {
            "cell": cell,
            "mesh": m["n_cells"],
            "excluded_outside_aoi": m["n_excluded_outside_aoi"],
            "status": s["status"],
            "head": s["head_fire_compass"],
            "n_cells_burned": s["n_cells_burned"],
        }
    _check(extremes["north"] == "86a85baf7ffffff", f"expected northmost parent 86a85baf7ffffff, got {extremes['north']}")

    lat, lon = _cell_center("86a8594f7ffffff")
    # Radius scaling and exact radius enforcement.
    radius_facts: dict[str, Any] = {}
    prev_n = -1
    for rad in (5.0, 10.0, 15.0, 20.0, 25.0):
        r = sp.simulate_spread(lat, lon, "2024-09-12", 12, horizon_hours=24, radius_km=rad)
        n = r["summary"]["n_cells_in_mesh"]
        _check(n == len(r["cells"]), f"radius {rad}: cell count mismatch")
        _check(n > prev_n, f"radius {rad}: mesh did not grow with radius")
        prev_n = n
        r8 = r["ignition"]["h3_cell_res8"]
        clat, clon = h3.cell_to_latlng(r8)
        max_d = max(_roundtrip_km(clat, clon, c["lat"], c["lon"]) for c in r["cells"])
        _check(max_d <= rad + 0.02, f"radius {rad}: cell at {max_d:.2f} km exceeds radius")
        radius_facts[str(int(rad))] = {"mesh_cells": n, "max_center_distance_km": round(max_d, 2), "grid_disk_k": r["summary"]["mesh"]["grid_disk_k"]}
    return _as_facts(extremes=facts, radius_scaling=radius_facts)


def test_horizons_and_confidence() -> dict[str, Any]:
    lat, lon = _cell_center("86a8594f7ffffff")
    facts: dict[str, Any] = {}
    prev_n = -1
    prev_area = -1.0
    prev_maxd = -1.0
    for hz in (1, 2, 3, 6, 8, 12, 24):
        r = sp.simulate_spread(lat, lon, "2024-09-12", 12, horizon_hours=hz)
        s = r["summary"]
        expected_keys = sorted({str(t) for t in sp.ISOCHRONE_HOURS if t <= hz} | {str(hz)}, key=int)
        _check(list(r["isochrones"].keys()) == expected_keys, f"h={hz}: isochrone keys {list(r['isochrones'].keys())} != {expected_keys}")
        _check(r["times_h"] == [int(k) for k in expected_keys], f"h={hz}: times_h mismatch")
        _check(s["horizon_hours"] == hz and r["request"]["horizon_hours"] == hz, f"h={hz}: horizon not recorded")
        _check(s["n_cells_burned"] >= prev_n, f"h={hz}: burned cells not monotone")
        _check(s["burned_area_km2"] >= prev_area - 1e-9, f"h={hz}: area not monotone")
        _check(s["max_distance_km"] >= prev_maxd - 1e-9, f"h={hz}: max distance not monotone")
        prev_n, prev_area, prev_maxd = s["n_cells_burned"], s["burned_area_km2"], s["max_distance_km"]
        expected_conf = {
            1: "moderate", 2: "moderate", 3: "moderate", 6: "low", 8: "very_low", 12: "very_low", 24: "speculative"
        }[hz]
        _check(s["horizon_confidence"] == expected_conf, f"h={hz}: confidence {s['horizon_confidence']} != {expected_conf}")
        for key, iso in r["isochrones"].items():
            t = int(key)
            _check(iso["confidence"] == sp._horizon_confidence(t), f"h={hz}: isochrone {key} confidence wrong")
            reached_t = [c for c in r["cells"] if c["arrival_h"] is not None and not c["hard_masked"] and c["arrival_h"] <= t + 1e-9]
            _check(len(reached_t) == iso["n_cells"], f"h={hz}: isochrone {key} n_cells mismatch")
            front_arr = [f["arrival_h"] for f in iso["front"]]
            _check(all((t - 1 - 1e-9) < a <= t + 1e-9 for a in front_arr), f"h={hz}: isochrone {key} front arrival outside ({t-1}, {t}]")
            _check(iso["n_front"] == len(iso["front"]), f"h={hz}: isochrone {key} n_front mismatch")
        _check(len(r["cells"]) == s["n_cells_in_mesh"], f"h={hz}: unreached cells missing from cells list")
        if hz == 1:
            _check(s["n_cells_burned"] == 1 and s["max_distance_km"] == 0.0 and s["head_fire_bearing_deg"] is None, "h=1 unexpected spread")
            _check(r["head_fire"] is not None and r["head_fire"]["bearing_deg"] is None, "h=1 head_fire should exist without bearing")
            _check(r["isochrones"]["1"]["n_front"] == 0, "h=1 front should be empty")
        facts[str(hz)] = {
            "status": s["status"],
            "n_cells_burned": s["n_cells_burned"],
            "burned_area_km2": s["burned_area_km2"],
            "max_distance_km": s["max_distance_km"],
            "head": s["head_fire_compass"],
            "isochrone_n": {k: v["n_cells"] for k, v in r["isochrones"].items()},
            "front_n": {k: v["n_front"] for k, v in r["isochrones"].items()},
            "confidence": s["horizon_confidence"],
        }
    return _as_facts(horizons=facts)


def test_time_dependent_vs_static_and_wet_season() -> dict[str, Any]:
    lat, lon = _cell_center("86a8594f7ffffff")
    td = sp.simulate_spread(lat, lon, "2024-09-12", 12, horizon_hours=24, time_dependent=True)
    st = sp.simulate_spread(lat, lon, "2024-09-12", 12, horizon_hours=24, time_dependent=False)
    _check(td["weather"]["time_mode"] == "time_dependent_hourly", "time_mode wrong for default")
    _check(st["weather"]["time_mode"] == "start_hour_hold", "time_mode wrong for static ablation")
    _check(td["request"]["time_dependent"] is True and st["request"]["time_dependent"] is False, "request flags wrong")
    _check(td["summary"]["n_cells_burned"] < st["summary"]["n_cells_burned"], "nocturnal damping should shrink the time-dependent 24h footprint")
    _check(td["summary"]["max_distance_km"] < st["summary"]["max_distance_km"], "time-dependent max distance should be smaller for this night-crossing run")
    _check(td["summary"]["head_fire_compass"] == "S" and st["summary"]["head_fire_compass"] == "S", "both runs should head S")
    _check(td["head_fire"] != st["head_fire"], "time-dependent and static runs should not share the same head path")

    wet = sp.simulate_spread(lat, lon, "2024-12-15", 12, horizon_hours=24)
    ws = wet["summary"]
    ww = wet["weather"]
    _check(ws["status"] == "spread", "wet-season ignition should still be a valid unburned ignition")
    _check(ww["rh_pct"] >= 70.0 and ww["rain_day_mm"] >= 5.0, f"expected wet conditions, got RH {ww['rh_pct']} rain_day {ww['rain_day_mm']}")
    _check(ws["n_cells_burned"] <= 3, f"wet season should barely spread, got {ws['n_cells_burned']} cells")
    _check(ws["max_distance_km"] <= 2.0, f"wet season spread too far: {ws['max_distance_km']} km")
    return _as_facts(
        time_dependent={"n_cells_burned": td["summary"]["n_cells_burned"], "max_distance_km": td["summary"]["max_distance_km"], "head": td["summary"]["head_fire_compass"]},
        start_hour_hold={"n_cells_burned": st["summary"]["n_cells_burned"], "max_distance_km": st["summary"]["max_distance_km"], "head": st["summary"]["head_fire_compass"]},
        wet_season={"date": "2024-12-15", "rh_pct": ww["rh_pct"], "rain_day_mm": ww["rain_day_mm"], "rain_30d_mm": ww["rain_30d_mm"], "dry_spell_days": ww["dry_spell_days"], "n_cells_burned": ws["n_cells_burned"], "max_distance_km": ws["max_distance_km"]},
    )


def test_cells_contract_and_isochrones() -> dict[str, Any]:
    lat, lon = _cell_center("86a8594f7ffffff")
    r = sp.simulate_spread(lat, lon, "2024-09-12", 12, horizon_hours=24)
    cells = r["cells"]
    s = r["summary"]
    ig = r["ignition"]
    _check(len(cells) == s["n_cells_in_mesh"] == len({c["h3_cell"] for c in cells}), "cells duplicated or count mismatch")
    _check(all(REQUIRED_CELL_KEYS.issubset(c.keys()) for c in cells), "cell missing required keys")
    _check(cells[0]["is_ignition"] and cells[0]["h3_cell"] == ig["h3_cell_res8"] and cells[0]["arrival_h"] == 0.0, "ignition cell not first")
    _check(cells[0]["distance_km"] == 0.0 and cells[0]["bearing_deg"] == 0.0, "ignition cell distance/bearing should be 0")
    reached = [c for c in cells if c["arrival_h"] is not None]
    unreached = [c for c in cells if c["arrival_h"] is None]
    _check(len(reached) == s["n_cells_reached"], "reached count mismatch")
    _check(len(reached) + len(unreached) == len(cells), "reached + unreached != cells")
    _check(all(c["arrival_h"] <= r["request"]["horizon_hours"] + 1e-9 for c in reached), "arrival beyond horizon")
    _check(all(reached[i]["arrival_h"] <= reached[i + 1]["arrival_h"] for i in range(len(reached) - 1)), "reached cells not sorted by arrival")
    _check(all(unreached[i]["distance_km"] <= unreached[i + 1]["distance_km"] for i in range(len(unreached) - 1)), "unreached cells not sorted by distance")
    footprint = [c for c in reached if not c["hard_masked"]]
    _check(len(footprint) == s["n_cells_burned"], "footprint count mismatch")
    _check(abs(sum(c["area_km2"] for c in footprint) - s["burned_area_km2"]) < 0.6, "footprint area sum differs from summary beyond rounding")
    _check(abs(max(c["distance_km"] for c in footprint) - s["max_distance_km"]) < 0.02, "max distance mismatch")
    _check(all(not c["hard_masked"] for c in reached), "hard-masked cell reached")
    _check(all(c["burnable"] == ((not c["hard_masked"]) and (not c["burned_recent"])) for c in cells), "burnable rule inconsistent")
    _check(all(c["low_fuel"] == (c["burned_recent"] or c["fuel_factor"] < sp.LOW_FUEL_FUEL_THRESHOLD) for c in cells), "low_fuel rule inconsistent")
    _check(all(c["blocked_reason"] in (None, "water", "builtup", "low_fuel") for c in cells), "unexpected blocked_reason")
    _check(all((c["hard_masked"] == (c["blocked_reason"] is not None)) for c in cells), "hard_masked / blocked_reason inconsistent")
    _check(all(abs(c["burn_factor"] - (sp.BURNED_FUEL_FACTOR if c["burned_recent"] else 1.0)) < 1e-9 for c in cells), "burn_factor inconsistent")
    _check(all(abs(c["fuel_effective"] - round(c["fuel_factor"] * c["burn_factor"], 3)) < 0.002 for c in cells), "fuel_effective inconsistent")
    # Ring geometry: 6 vertices in (lat, lon) order, matching h3 for a sample.
    for c in cells[:40]:
        _check("ring" in c and len(c["ring"]) == 6, "ring must have 6 vertices")
        _check(all(len(p) == 2 and -19.0 < p[0] < -15.0 and -58.0 < p[1] < -54.0 for p in c["ring"]), f"ring coordinates not (lat, lon): {c['ring'][:2]}")
    sample = cells[123]
    expected_ring = [[round(float(la), 5), round(float(lo), 5)] for la, lo in h3.cell_to_boundary(sample["h3_cell"])]
    _check(sample["ring"] == expected_ring, "ring does not match h3.cell_to_boundary")
    _check(all(c["parent_h3"] == h3.cell_to_parent(c["h3_cell"], 6) for c in cells[:100]), "parent_h3 mismatch")
    # Isochrone consistency.
    for key, iso in r["isochrones"].items():
        t = int(key)
        reached_t = [c for c in footprint if c["arrival_h"] <= t + 1e-9]
        _check(len(reached_t) == iso["n_cells"], f"isochrone {key}: n_cells mismatch")
        area_t = round(sum(c["area_km2"] for c in reached_t), 2)
        _check(abs(area_t - iso["area_km2"]) < 0.6, f"isochrone {key}: area mismatch ({area_t} vs {iso['area_km2']})")
        _check(iso["n_front"] == len(iso["front"]), f"isochrone {key}: n_front mismatch")
        for f in iso["front"]:
            c = next((x for x in cells if x["h3_cell"] == f["h3_cell"]), None)
            _check(c is not None and c["arrival_h"] is not None, f"front cell {f['h3_cell']} missing")
            _check(f["arrival_h"] == c["arrival_h"], f"front cell arrival {f['arrival_h']} != cell arrival {c['arrival_h']}")
            _check((t - 1 - 1e-9) < f["arrival_h"] <= t + 1e-9, f"front cell arrival {f['arrival_h']} not in ({t-1}, {t}]")
        _check(iso["max_distance_km"] <= s["max_distance_km"] + 0.02, f"isochrone {key}: max distance exceeds summary")
    _check(r["isochrones"]["24"]["n_cells"] == s["n_cells_burned"], "24h isochrone != summary burned cells")
    _check(len(r["weather_timeline"]) == r["request"]["horizon_hours"] + 1, "timeline length wrong")
    _check(r["weather_timeline"][0]["wind_from_deg"] == r["weather"]["wind_from_deg"], "timeline t0 wind mismatch")
    return _as_facts(
        cells=len(cells),
        reached=len(reached),
        footprint=len(footprint),
        first_cell=cells[0]["h3_cell"],
        ring_vertices=6,
        isochrone_fronts={k: v["n_front"] for k, v in r["isochrones"].items()},
        sample_ring=sample["ring"],
    )


def test_head_path_and_direction() -> dict[str, Any]:
    lat, lon = _cell_center("86a8594f7ffffff")
    r = sp.simulate_spread(lat, lon, "2024-09-12", 12, horizon_hours=24)
    hf = r["head_fire"]
    s = r["summary"]
    _check(hf is not None, "head_fire missing")
    by_id = {c["h3_cell"]: c for c in r["cells"]}
    path = hf["path"]
    _check(len(path) >= 2 and path[0] == r["ignition"]["h3_cell_res8"], "head path should start at ignition")
    _check(path[-1] == hf["h3_cell"], "head path should end at head cell")
    _check(all(path[i + 1] in h3.grid_disk(path[i], 1) for i in range(len(path) - 1)), "head path is not a contiguous neighbour chain")
    _check(all(by_id[path[i]]["arrival_h"] <= by_id[path[i + 1]]["arrival_h"] + 1e-9 for i in range(len(path) - 1)), "head path arrivals not nondecreasing")
    _check(abs(hf["distance_km"] - s["max_distance_km"]) < 0.02, "head distance != max distance")
    _check(hf["arrival_h"] == by_id[hf["h3_cell"]]["arrival_h"], "head arrival mismatch")
    _check(hf["bearing_deg"] == s["head_fire_bearing_deg"] and hf["compass"] == s["head_fire_compass"], "head fields inconsistent with summary")
    _check(hf["farthest_cell_bearing_deg"] == s["farthest_cell_bearing_deg"], "farthest-cell bearing inconsistent")
    _check(hf["bearing_method"] == sp.HEAD_BEARING_METHOD, "head bearing method text changed")
    _check(_compass_diff(hf["bearing_deg"], s["wind_toward_deg"]) < 25.0, "head bearing far from start-hour wind toward")
    _check(hf["farthest_cell_bearing_deg"] != hf["bearing_deg"], "expected robust head to differ from noisy single farthest cell in this case")
    # Burned case: short path, same contract.
    lat2, lon2 = _cell_center("86a85baf7ffffff")
    r2 = sp.simulate_spread(lat2, lon2, "2024-09-12", 12, horizon_hours=24)
    hf2 = r2["head_fire"]
    _check(hf2 is not None and 2 <= len(hf2["path"]) <= 5, f"burned head path unexpected: {None if hf2 is None else hf2['path']}")
    _check(hf2["path"][0] == r2["ignition"]["h3_cell_res8"] and hf2["path"][-1] == hf2["h3_cell"], "burned head path endpoints wrong")
    return _as_facts(
        unburned_path=hf["path"],
        unburned_head=[hf["bearing_deg"], hf["compass"]],
        farthest_cell_bearing=[hf["farthest_cell_bearing_deg"], hf["farthest_cell_compass"]],
        burned_path=hf2["path"],
        burned_head=[hf2["bearing_deg"], hf2["compass"]],
        burned_farthest=[hf2["farthest_cell_bearing_deg"], hf2["farthest_cell_compass"]],
    )


def test_burn_mask_rule() -> dict[str, Any]:
    fs = pd.read_parquet(FEATURE_STORE_PATH, columns=["h3_cell", "local_date", "fh_cell_fire_30d", "fh_days_since_fire"])
    f24 = fs[fs["local_date"].astype(str).str.startswith("2024")]
    _check(bool(((f24["fh_cell_fire_30d"] > 0) == (f24["fh_days_since_fire"] <= 30)).all()), "fh_cell_fire_30d>0 is not equivalent to days_since_fire<=30")
    day = f24[f24["local_date"].astype(str) == "2024-09-12"].set_index("h3_cell")
    _check(int((day["fh_cell_fire_30d"] > 0).sum()) == 82, f"expected 82 burned parents on 2024-09-12, got {int((day['fh_cell_fire_30d'] > 0).sum())}")
    target_row = day.loc["86a85baf7ffffff"]
    _check(float(target_row["fh_cell_fire_30d"]) == 24.0 and float(target_row["fh_days_since_fire"]) == 2.0, "target fire-history context changed")

    lat, lon = _cell_center("86a85baf7ffffff")
    r = sp.simulate_spread(lat, lon, "2024-09-12", 12, horizon_hours=24)
    bm = r["burn_mask"]
    reached = [c for c in r["cells"] if c["arrival_h"] is not None]
    mismatches = 0
    for c in reached:
        expected = float(day.loc[c["parent_h3"], "fh_cell_fire_30d"]) > 0
        mismatches += int(expected != c["burned_recent"])
        mismatches += int(c["burned_recent"] and c["burnable"])
    _check(mismatches == 0, f"{mismatches} burn-mask inconsistencies on reached cells")
    all_cells = r["cells"]
    expected_list = sorted({c["parent_h3"] for c in all_cells if float(day.loc[c["parent_h3"], "fh_cell_fire_30d"]) > 0})
    _check(sorted(bm["burned_parents_in_mesh"]) == expected_list, "burned_parents_in_mesh does not match feature-store rule")
    _check(bm["n_burned_parents"] == len(expected_list), "n_burned_parents mismatch")
    _check(bm["n_mesh_cells_burned_recent"] == sum(1 for c in all_cells if c["burned_recent"]), "burned-recent cell count mismatch")
    _check(bm["n_mesh_cells_hard_masked"] == sum(1 for c in all_cells if c["hard_masked"]), "hard-masked cell count mismatch")
    _check(r["ignition"]["ignition_burned"] is True, "target ignition should be flagged burned")
    # Igniting outside the burn mask is not flagged.
    lat2, lon2 = _cell_center("86a8594f7ffffff")
    r2 = sp.simulate_spread(lat2, lon2, "2024-09-12", 12, horizon_hours=24)
    _check(r2["ignition"]["ignition_burned"] is False and r2["burn_mask"]["ignition_burned"] is False, "unburned ignition wrongly flagged")
    _check(r2["summary"]["n_burned_parents"] >= 0 and len(r2["burn_mask"]["burned_parents_in_mesh"]) == r2["summary"]["n_burned_parents"], "burn parent count mismatch in unburned case")
    return _as_facts(
        burned_parents_2024_09_12=int((day["fh_cell_fire_30d"] > 0).sum()),
        target={"fh_cell_fire_30d": 24.0, "fh_days_since_fire": 2.0, "ignition_burned": True},
        burned_parents_in_target_mesh=bm["n_burned_parents"],
        burned_recent_cells_in_target_mesh=bm["n_mesh_cells_burned_recent"],
        unburned_case_burned_parents=r2["burn_mask"]["n_burned_parents"],
    )


def test_fuel_classification_rules() -> dict[str, Any]:
    normal = sp.classify_fuel(0.8, water_frac=0.0, builtup_frac=0.02, dominant="tree")
    _check(normal["burnable"] and not normal["hard_masked"] and normal["blocked_reason"] is None, "normal fuel misclassified")
    _check(normal["low_fuel"] is False and normal["burn_factor"] == 1.0, "normal fuel flags wrong")
    water = sp.classify_fuel(0.5, water_frac=0.6, dominant="wetland")
    _check(water["hard_masked"] and water["blocked_reason"] == "water" and not water["burnable"], "water rule failed")
    built = sp.classify_fuel(0.5, builtup_frac=0.6, dominant="grass")
    _check(built["hard_masked"] and built["blocked_reason"] == "builtup" and not built["burnable"], "built-up rule failed")
    built_dom = sp.classify_fuel(0.5, builtup_frac=0.2, dominant="builtup")
    _check(built_dom["hard_masked"] and built_dom["blocked_reason"] == "builtup", "built-up-dominant rule failed")
    low = sp.classify_fuel(0.03, dominant="bare")
    _check(low["hard_masked"] and low["blocked_reason"] == "low_fuel" and low["low_fuel"], "low-fuel hard mask failed")
    burned = sp.classify_fuel(0.8, dominant="tree", burned_recent=True)
    _check((not burned["hard_masked"]) and burned["burned_recent"] and burned["low_fuel"], "burned rule flags wrong")
    _check((not burned["burnable"]) and abs(burned["burn_factor"] - sp.BURNED_FUEL_FACTOR) < 1e-9, "burned rule burnable/burn_factor wrong")
    _check(abs(burned["fuel_effective"] - 0.8 * sp.BURNED_FUEL_FACTOR) < 1e-9, "burned fuel_effective wrong")
    return _as_facts(
        normal=normal,
        water={k: water[k] for k in ("hard_masked", "blocked_reason", "burnable")},
        builtup={k: built[k] for k in ("hard_masked", "blocked_reason", "burnable")},
        low_fuel_hard={k: low[k] for k in ("hard_masked", "blocked_reason", "low_fuel")},
        burned={k: burned[k] for k in ("hard_masked", "burnable", "low_fuel", "burn_factor", "fuel_effective")},
    )


def test_invalid_requests() -> dict[str, Any]:
    lat, lon = _cell_center("86a8594f7ffffff")
    cases = [
        ("outside bbox", {"lat": -15.9, "lon": -56.0}, "outside the pilot AOI bbox"),
        ("outside AOI parent grid", {"lat": -17.98, "lon": -56.98}, "outside the pilot AOI H3 parent grid"),
        ("2023 date", {"local_date": "2023-09-12"}, "only"),
        ("2025 date", {"local_date": "2025-01-01"}, "only"),
        ("bad date", {"local_date": "not-a-date"}, "local_date"),
        ("hour 24", {"start_hour": 24}, "start_hour"),
        ("hour -1", {"start_hour": -1}, "start_hour"),
        ("horizon 0", {"horizon_hours": 0}, "horizon_hours"),
        ("horizon 25", {"horizon_hours": 25}, "horizon_hours"),
        ("radius 0", {"radius_km": 0.0}, "radius_km"),
        ("radius 30", {"radius_km": 30.0}, "radius_km"),
        ("non-finite lat", {"lat": float("nan")}, "lat"),
        ("non-numeric lat", {"lat": "abc"}, "lat"),
        ("fractional hour", {"start_hour": 12.5}, "start_hour"),
    ]
    checked: dict[str, str] = {}
    for name, override, expected_substr in cases:
        kwargs = {"lat": lat, "lon": lon, "local_date": "2024-09-12", "start_hour": 12, "horizon_hours": 24}
        kwargs.update(override)
        try:
            sp.simulate_spread(**kwargs)
        except ValueError as exc:
            msg = str(exc)
            _check(len(msg) > 10, f"{name}: ValueError message too short")
            _check(expected_substr.lower() in msg.lower(), f"{name}: message missing {expected_substr!r}: {msg}")
            checked[name] = msg
        except Exception as exc:  # noqa: BLE001
            raise AssertionError(f"{name}: expected ValueError, got {type(exc).__name__}: {exc}") from exc
        else:
            raise AssertionError(f"{name}: expected ValueError, but the call succeeded")
    return _as_facts(checked=checked)


def test_determinism_and_json_strictness() -> dict[str, Any]:
    lat, lon = _cell_center("86a8594f7ffffff")
    a = sp.simulate_spread(lat, lon, "2024-09-12", 12, horizon_hours=24)
    b = sp.simulate_spread(lat, lon, "2024-09-12", 12, horizon_hours=24)
    ja = json.dumps(a, ensure_ascii=False, separators=(",", ":"), allow_nan=False, sort_keys=True)
    jb = json.dumps(b, ensure_ascii=False, separators=(",", ":"), allow_nan=False, sort_keys=True)
    _check(ja == jb, "repeated calls are not deterministic")
    _check("NaN" not in ja and "Infinity" not in ja, "JSON contains NaN/Infinity tokens")
    short = json.dumps(a, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    _check(len(short.encode("utf-8")) < 3_000_000, "example JSON unexpectedly large")
    # Strictness for edge/burned/water cases too.
    for cell in ("86a85baf7ffffff", "86a85bba7ffffff", "86a85b547ffffff"):
        la, lo = _cell_center(cell)
        r = sp.simulate_spread(la, lo, "2024-09-12", 12, horizon_hours=24)
        text = json.dumps(r, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        _check(len(text) > 10_000, f"{cell}: suspiciously small JSON")
    return _as_facts(
        deterministic=True,
        headline_json_bytes=len(short.encode("utf-8")),
        headline_json_mb=round(len(short.encode("utf-8")) / 1e6, 2),
    )


def test_thread_safety() -> dict[str, Any]:
    cells = ["86a8594f7ffffff", "86a85baf7ffffff", "86a85ba07ffffff", "86a85b547ffffff", "86a85bba7ffffff", "86a85bbafffffff"]
    pts = [_cell_center(c) for c in cells]
    seq = [sp.simulate_spread(la, lo, "2024-09-12", 12, horizon_hours=24) for la, lo in pts]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=6) as pool:
        par = list(pool.map(lambda p: sp.simulate_spread(p[0], p[1], "2024-09-12", 12, horizon_hours=24), pts))
    elapsed_ms = round((time.time() - t0) * 1000.0, 1)
    ok = all(
        json.dumps(x, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        == json.dumps(y, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        for x, y in zip(seq, par)
    )
    _check(ok, "concurrent results differ from sequential results")
    return _as_facts(concurrent_6_calls_ms=elapsed_ms, identical_to_sequential=True, cells=cells)


def test_options_include_unreached_and_rings() -> dict[str, Any]:
    lat, lon = _cell_center("86a8594f7ffffff")
    full = sp.simulate_spread(lat, lon, "2024-09-12", 12, horizon_hours=24)
    lean = sp.simulate_spread(lat, lon, "2024-09-12", 12, horizon_hours=24, include_unreached=False)
    bare = sp.simulate_spread(lat, lon, "2024-09-12", 12, horizon_hours=24, include_unreached=False, include_rings=False)
    _check(len(full["cells"]) == full["summary"]["n_cells_in_mesh"], "default should include unreached cells")
    _check(len(lean["cells"]) == lean["summary"]["n_cells_reached"], "include_unreached=False should keep reached cells only")
    _check(all(c["arrival_h"] is not None for c in lean["cells"]), "lean cells should all have arrival")
    _check("ring" in full["cells"][0] and "ring" not in bare["cells"][0], "include_rings flag not respected")
    _check(lean["summary"] == full["summary"], "options should not change the simulation summary")
    _check(len(json.dumps(bare, separators=(",", ":"))) < len(json.dumps(lean, separators=(",", ":"))), "ring removal should shrink JSON")
    return _as_facts(
        default_cells=len(full["cells"]),
        reached_only_cells=len(lean["cells"]),
        no_ring_cells=len(bare["cells"]),
        default_json_bytes=len(json.dumps(full, separators=(",", ":"), ensure_ascii=False)),
        lean_json_bytes=len(json.dumps(lean, separators=(",", ":"), ensure_ascii=False)),
        bare_json_bytes=len(json.dumps(bare, separators=(",", ":"), ensure_ascii=False)),
    )


def test_runtime_and_json_budget() -> dict[str, Any]:
    # Use a fresh cell not exercised by other tests so the first call includes a mesh build.
    fresh_cell = "86a8598afffffff"
    _check(fresh_cell in _grid_lookup().index, f"fresh benchmark cell {fresh_cell} missing from grid")
    lat, lon = _cell_center(fresh_cell)
    t0 = time.time()
    r = sp.simulate_spread(lat, lon, "2024-09-12", 12, horizon_hours=24)
    first_ms = round((time.time() - t0) * 1000.0, 1)
    t0 = time.time()
    sp.simulate_spread(lat, lon, "2024-09-12", 12, horizon_hours=24)
    second_ms = round((time.time() - t0) * 1000.0, 1)
    t0 = time.time()
    sp.simulate_spread(lat, lon, "2024-09-12", 12, horizon_hours=24)
    third_ms = round((time.time() - t0) * 1000.0, 1)
    size = len(json.dumps(r, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    _check(first_ms < 1500.0, f"first call after warm_up took {first_ms} ms (>1500 ms)")
    _check(second_ms < 500.0 and third_ms < 500.0, f"warm repeat calls took {second_ms}/{third_ms} ms (>500 ms)")
    _check(size < 3_000_000, f"JSON size {size} bytes exceeds 3 MB budget")
    return _as_facts(
        cell=fresh_cell,
        first_call_ms=first_ms,
        repeat_calls_ms=[second_ms, third_ms],
        json_bytes=size,
        json_mb=round(size / 1e6, 2),
        n_cells_in_mesh=r["summary"]["n_cells_in_mesh"],
        n_cells_burned=r["summary"]["n_cells_burned"],
    )


def test_examples_present(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    manifest_path = Path(out_dir) / "manifest.json"
    if not manifest_path.exists():
        raise _Skip("manifest.json not generated yet; run --mode examples first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("examples", [])
    _check(len(entries) == len(EXAMPLES), f"manifest has {len(entries)} examples, expected {len(EXAMPLES)}")
    facts: dict[str, Any] = {}
    for ex, meta in zip(EXAMPLES, entries):
        json_path = PROJECT_ROOT / meta["files"]["json"]
        _check(json_path.exists(), f"example JSON missing: {json_path}")
        r = json.loads(json_path.read_text(encoding="utf-8"))
        _check(REQUIRED_TOP_KEYS == set(r.keys()), f"{ex['name']}: top-level keys wrong")
        _check(r["request"]["lat"] == round(_cell_center(ex["cell"])[0], 6), f"{ex['name']}: lat not from grid")
        _check(r["request"]["local_date"] == ex["local_date"] and r["request"]["start_hour"] == ex["start_hour"], f"{ex['name']}: request mismatch")
        _check(json_path.stat().st_size < 3_000_000, f"{ex['name']}: JSON too large")
        png_rel = meta["files"].get("png")
        if png_rel:
            _check((PROJECT_ROOT / png_rel).exists(), f"{ex['name']}: PNG missing: {png_rel}")
        facts[ex["name"]] = {
            "status": r["summary"]["status"],
            "head": [r["summary"]["head_fire_bearing_deg"], r["summary"]["head_fire_compass"]],
            "json_bytes": json_path.stat().st_size,
            "png": png_rel,
        }
    return _as_facts(examples=facts)


#: (name, test callable, needs out_dir for example test)
_TESTS: list[tuple[str, Callable[..., dict[str, Any]]]] = [
    ("weather_table_and_lookup", test_weather_table_and_lookup),
    ("weather_repair_fallback", test_weather_repair_fallback),
    ("wind_conventions_and_direction", test_wind_conventions_and_direction),
    ("unburned_high_risk_case", test_unburned_high_risk_case),
    ("burned_edge_case", test_burned_edge_case),
    ("water_nonburnable_case", test_water_nonburnable_case),
    ("edge_meshes_and_radius", test_edge_meshes_and_radius),
    ("horizons_and_confidence", test_horizons_and_confidence),
    ("time_dependent_vs_static_and_wet_season", test_time_dependent_vs_static_and_wet_season),
    ("cells_contract_and_isochrones", test_cells_contract_and_isochrones),
    ("head_path_and_direction", test_head_path_and_direction),
    ("burn_mask_rule", test_burn_mask_rule),
    ("fuel_classification_rules", test_fuel_classification_rules),
    ("invalid_requests", test_invalid_requests),
    ("determinism_and_json_strictness", test_determinism_and_json_strictness),
    ("thread_safety", test_thread_safety),
    ("options_include_unreached_and_rings", test_options_include_unreached_and_rings),
    ("runtime_and_json_budget", test_runtime_and_json_budget),
    ("examples_present", test_examples_present),
]


def run_self_tests(out_dir: Path = DEFAULT_OUT_DIR, verbose: bool = True) -> dict[str, Any]:
    """Run the spread-engine self-test suite and write ``self_test_report.json``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_warm = time.time()
    warm = sp.warm_up()
    warm_up_ms = round((time.time() - t_warm) * 1000.0, 1)

    results: list[dict[str, Any]] = []
    passed = failed = skipped = 0
    for name, fn in _TESTS:
        t0 = time.time()
        try:
            facts = fn(out_dir) if name == "examples_present" else fn()
            duration_ms = round((time.time() - t0) * 1000.0, 1)
            if isinstance(facts, dict) and facts.get("skipped"):
                status = "skipped"
                skipped += 1
                detail: dict[str, Any] = facts
            else:
                status = "passed"
                passed += 1
                detail = facts if isinstance(facts, dict) else {}
        except _Skip as exc:
            status = "skipped"
            skipped += 1
            detail = {"reason": str(exc)}
            duration_ms = round((time.time() - t0) * 1000.0, 1)
        except Exception as exc:  # noqa: BLE001
            status = "failed"
            failed += 1
            detail = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
            duration_ms = round((time.time() - t0) * 1000.0, 1)
        results.append({"name": name, "status": status, "duration_ms": duration_ms, "facts": detail})
        if verbose:
            tag = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}[status]
            print(f"[{tag}] {name} ({duration_ms:.0f} ms)" + (f" -- {detail.get('error', '')}" if status == "failed" else ""))

    report = {
        "engine": sp.ENGINE,
        "model_version": sp.MODEL_VERSION,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "warm_up_ms": warm_up_ms,
        "warm_up": warm,
        "summary": {"total": len(results), "passed": passed, "failed": failed, "skipped": skipped},
        "tests": results,
    }
    report_path = out_dir / "self_test_report.json"
    _write_json(report_path, report)
    if verbose:
        print(f"[self-test] {passed} passed, {failed} failed, {skipped} skipped -> {report_path}")
    return report


def run_custom(args: argparse.Namespace) -> None:
    """Run a single custom point and print/write the response."""
    t0 = time.time()
    sp.warm_up()
    r = sp.simulate_spread(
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
    ms = round((time.time() - t0) * 1000.0, 1)
    s = r["summary"]
    print(
        f"status={s['status']} head={s['head_fire_bearing_deg']} ({s['head_fire_compass']}) "
        f"max={s['max_distance_km']} km area={s['burned_area_km2']} km2 cells={s['n_cells_burned']}/{s['n_cells_in_mesh']} "
        f"({ms} ms incl. warm-up)"
    )
    print(f"wind: from {r['weather']['wind_from_deg']} deg -> toward {r['weather']['wind_toward_deg']} deg "
          f"({r['weather']['wind_toward_compass']}), {r['weather']['wind_speed_ms']} m/s, RH {r['weather']['rh_pct']}%")
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        size = _write_json(out_path, r)
        print(f"wrote {out_path} ({size / 1e6:.2f} MB)")
        if not args.no_png:
            try:
                png = render_result_png(r, out_path.with_suffix(".png"), label=f"{args.date} {args.hour:02d}:00 | {args.lat:.5f}, {args.lon:.5f}")
                if png:
                    print(f"wrote {png}")
            except Exception as exc:  # pragma: no cover
                print(f"PNG rendering skipped: {exc}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate local H3 res-8 spread examples, PNGs, manifest and self-tests."
    )
    parser.add_argument("--mode", choices=["examples", "tests", "all"], default="examples", help="What to run (default: examples).")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory (default: artifacts/spread).")
    parser.add_argument("--no-png", action="store_true", help="Skip static PNG rendering.")
    parser.add_argument("--rebuild-weather", action="store_true", help="Rebuild weather_hourly_2024.parquet from raw cache first.")
    # Custom single run.
    parser.add_argument("--lat", type=float, default=None, help="Custom run: ignition latitude (inside AOI).")
    parser.add_argument("--lon", type=float, default=None, help="Custom run: ignition longitude (inside AOI).")
    parser.add_argument("--date", default="2024-09-12", help="Custom run: local date YYYY-MM-DD.")
    parser.add_argument("--hour", type=int, default=12, help="Custom run: local start hour 0-23.")
    parser.add_argument("--horizon", type=int, default=24, help="Custom run: horizon hours 1-24.")
    parser.add_argument("--radius", type=float, default=sp.DEFAULT_RADIUS_KM, help="Custom run: mesh radius km (1-25).")
    parser.add_argument("--out", default=None, help="Custom run: write response JSON to this path.")
    parser.add_argument("--no-unreached", action="store_true", help="Custom run: omit unreached cells.")
    parser.add_argument("--no-rings", action="store_true", help="Custom run: omit cell boundary rings.")
    parser.add_argument("--static-weather", action="store_true", help="Custom run: hold start-hour weather (ablation).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.lat is not None or args.lon is not None:
        if args.lat is None or args.lon is None:
            print("ERROR: --lat and --lon must be given together", file=sys.stderr)
            return 2
        try:
            run_custom(args)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        return 0

    out_dir = Path(args.out_dir)
    if args.rebuild_weather:
        hw.build_hourly_table(force=True)

    exit_code = 0
    if args.mode in ("examples", "all"):
        manifest = run_examples(out_dir=out_dir, render_png=not args.no_png, rebuild_weather=False)
    else:
        manifest = None
    if args.mode in ("tests", "all"):
        report = run_self_tests(out_dir=out_dir)
        if report["summary"]["failed"] > 0:
            exit_code = 1
        if args.mode == "all" and manifest is not None:
            manifest["self_test_report"] = {
                "report": "self_test_report.json",
                "generated_utc": report["generated_utc"],
                "summary": report["summary"],
            }
            _write_json(out_dir / "manifest.json", manifest)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
