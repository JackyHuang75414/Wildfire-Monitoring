"""Visualization helpers for H3 wildfire risk predictions.

Two MVP visuals are produced from a predictions table (one row per
``h3_cell x local_date``):

1. A static PNG for one selected date: H3 cells colored by ``p_final``,
   observed reference-fire positive cells outlined in black with black
   centroid markers, a fixed-bin colorbar and a top-cells table.  No external
   basemap is used.
2. A self-contained interactive HTML page (Leaflet 1.9.4 from a CDN) with a
   date slider, the same H3 polygons colored by ``p_final``, an observed-fire
   overlay, a legend and a top-cells panel.  All daily probabilities and
   compact geometry are embedded, so the page needs no prediction API; only
   the Leaflet CSS/JS are fetched from the CDN.

Both visuals use the same global, fixed probability bins so colors are
comparable across dates.  ``p_final`` is a detection-risk proxy (probability
of at least one AQUA_M-T active-fire detection in the cell-day), not an
ignition or burned-area probability.  The time slider is retrospective.

The module is deliberately standalone: it reads the H3 grid and a predictions
parquet, and does not import modeling code.  Paths are handled with pathlib
and file handles so non-ASCII Windows paths work.
"""

from __future__ import annotations

import json
import math
import textwrap
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

# ---------------------------------------------------------------------------
# Visual constants
# ---------------------------------------------------------------------------

REQUIRED_PREDICTION_COLUMNS: tuple[str, ...] = ("h3_cell", "local_date", "label", "p_final")
REQUIRED_GRID_COLUMNS: tuple[str, ...] = ("h3_cell", "geometry")

# Fixed probability bins shared by the PNG, the HTML legend and the manifest.
# Bin k contains values in [lower_k, upper_k); the last bin has no upper bound
# in practice (p_final <= 1).  Tuned for the rare-event probability scale
# (median ~2e-4, top cells ~1e-1).
COLOR_THRESHOLDS: tuple[float, ...] = (1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 5e-3, 2e-2)
COLOR_HEX: tuple[str, ...] = (
    "#ffffcc",
    "#ffeda0",
    "#fed976",
    "#feb24c",
    "#fd8d3c",
    "#fc4e2a",
    "#e31a1c",
    "#b10026",
)
COLOR_LABELS: tuple[str, ...] = (
    "< 1e-4",
    "1e-4 - 2e-4",
    "2e-4 - 3e-4",
    "3e-4 - 5e-4",
    "5e-4 - 1e-3",
    "1e-3 - 5e-3",
    "5e-3 - 2e-2",
    ">= 2e-2",
)
MISSING_COLOR = "#d9d9d9"
OBSERVED_COLOR = "#111111"
OBSERVED_MARKER_EDGE = "#ffffff"

# Probability quantization in the HTML (5 decimals).  The static PNG and the
# manifest keep the full float precision.
PROB_SCALE = 100_000
COORD_DECIMALS = 5

SELECTION_TOP_K = 10
SELECTION_METRICS: tuple[str, ...] = ("top10_mean", "p_sum", "p_max")
SELECTION_METRIC_TEXT = {
    "top10_mean": "top-10 mean p_final",
    "p_sum": "sum of p_final (expected detected cell-days)",
    "p_max": "maximum p_final",
}

LEAFLET_CSS_URL = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
LEAFLET_JS_URL = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _log_default(message: str) -> None:
    print(message, flush=True)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _display_path(path: Path, grid_path: Path) -> str:
    """Render a path relative to the project root when the grid lives in data/grid."""
    try:
        root = grid_path.resolve().parents[2]
        return path.resolve().relative_to(root).as_posix()
    except Exception:  # noqa: BLE001 - best effort display only
        return str(path).replace("\\", "/")


def _fmt_p(p: float | None) -> str:
    """Compact probability formatting for tables and captions."""
    if p is None or not math.isfinite(float(p)):
        return "n/a"
    p = float(p)
    if p >= 0.01:
        return f"{p:.3f}"
    if p >= 0.001:
        return f"{p:.4f}"
    return f"{p:.2e}"


def _bin_index(p: float) -> int:
    idx = 0
    for threshold in COLOR_THRESHOLDS:
        if p >= threshold:
            idx += 1
        else:
            break
    return min(idx, len(COLOR_HEX) - 1)


def _color_for(p: float) -> str:
    if p is None or not math.isfinite(float(p)):
        return MISSING_COLOR
    return COLOR_HEX[_bin_index(float(p))]


def _polygon_exterior(geom: Any) -> list[tuple[float, float]]:
    """Return an exterior ring as [(lon, lat), ...] without the closing point."""
    geom_type = getattr(geom, "geom_type", "")
    if geom_type == "Polygon":
        poly = geom
    elif geom_type == "MultiPolygon":
        poly = max(geom.geoms, key=lambda g: g.area)
    else:
        raise ValueError(f"Unsupported geometry type for a map cell: {geom_type}")
    coords = list(poly.exterior.coords)
    if len(coords) > 1 and coords[0] == coords[-1]:
        coords = coords[:-1]
    if len(coords) < 3:
        raise ValueError("Cell polygon has fewer than 3 vertices")
    return [(float(lon), float(lat)) for lon, lat in coords]


def _ring_latlng(geom: Any, decimals: int = COORD_DECIMALS) -> list[list[float]]:
    return [
        [round(lat, decimals), round(lon, decimals)]
        for lon, lat in _polygon_exterior(geom)
    ]


def _centroid_latlng(
    geom: Any, lat: float | None, lon: float | None, decimals: int = COORD_DECIMALS
) -> list[float]:
    """Use the H3 cell centre (lat/lon columns) when available, else polygon centroid."""
    if lat is not None and lon is not None and math.isfinite(float(lat)) and math.isfinite(float(lon)):
        return [round(float(lat), decimals), round(float(lon), decimals)]
    centroid = geom.centroid
    return [round(float(centroid.y), decimals), round(float(centroid.x), decimals)]


# ---------------------------------------------------------------------------
# Prediction data
# ---------------------------------------------------------------------------


@dataclass
class MapData:
    """Validated prediction table aligned to the grid (days x cells).

    ``p_final`` and ``labels`` are matrices with shape ``(n_dates, n_cells)``;
    NaN marks a cell-day without a prediction.  ``rings`` and ``centroids``
    use Leaflet's ``[lat, lon]`` order and are rounded for the HTML payload.
    """

    grid: gpd.GeoDataFrame
    h3_cells: list[str]
    rings: list[list[list[float]]]
    centroids: list[list[float]]
    dates: list[str]
    p_final: np.ndarray
    labels: np.ndarray
    aoi_bounds: tuple[float, float, float, float]
    predictions_path: Path
    grid_path: Path
    n_prediction_rows: int
    n_extra_prediction_cells: int
    n_grid_cells_without_predictions: int
    n_missing_probability: int
    n_missing_label: int
    n_observed_cell_days: int
    n_observed_cells: int
    label_definition: str
    run_label: str


def load_map_data(
    predictions_path: str | Path,
    grid_path: str | Path,
    *,
    log: Callable[[str], None] = _log_default,
) -> MapData:
    """Load, validate and align predictions with the H3 grid.

    Missing grid cells/dates become NaN (gray on the map); extra prediction
    cells that are not in the grid are dropped with a warning.  Duplicate
    ``(h3_cell, local_date)`` rows and out-of-range probabilities are errors.
    """
    predictions_path = Path(predictions_path).resolve()
    grid_path = Path(grid_path).resolve()
    if not predictions_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")
    if not grid_path.exists():
        raise FileNotFoundError(f"Grid file not found: {grid_path}")

    grid = gpd.read_parquet(grid_path)
    if grid.crs is None:
        grid = grid.set_crs("EPSG:4326")
    elif grid.crs.to_epsg() != 4326:
        grid = grid.to_crs("EPSG:4326")
    for column in REQUIRED_GRID_COLUMNS:
        if column not in grid.columns:
            raise ValueError(f"Grid {grid_path} is missing required column {column!r}")
    if grid["h3_cell"].duplicated().any():
        raise ValueError("Grid contains duplicated h3_cell values")

    pred = pd.read_parquet(predictions_path)
    missing_cols = [c for c in REQUIRED_PREDICTION_COLUMNS if c not in pred.columns]
    if missing_cols:
        raise ValueError(
            f"Predictions {predictions_path} are missing required columns: {missing_cols}"
        )

    pred = pred.copy()
    parsed_dates = pd.to_datetime(pred["local_date"], errors="raise")
    pred["local_date"] = parsed_dates.dt.strftime("%Y-%m-%d")
    pred["h3_cell"] = pred["h3_cell"].astype(str)
    n_rows_raw = int(len(pred))

    if pred.duplicated(["h3_cell", "local_date"]).any():
        dupes = int(pred.duplicated(["h3_cell", "local_date"]).sum())
        raise ValueError(
            f"Predictions contain {dupes} duplicated (h3_cell, local_date) rows"
        )
    if pred.empty:
        raise ValueError("Predictions table is empty")

    p_values = pd.to_numeric(pred["p_final"], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(p_values)
    if np.isinf(p_values).any():
        raise ValueError(
            f"p_final contains {int(np.isinf(p_values).sum())} infinite values"
        )
    out_of_range = finite & ((p_values < -1e-12) | (p_values > 1.0 + 1e-12))
    if out_of_range.any():
        bad = p_values[out_of_range]
        raise ValueError(
            f"p_final must be in [0, 1]; found {int(out_of_range.sum())} values "
            f"outside range (min {bad.min():.4g}, max {bad.max():.4g})"
        )
    p_values = np.clip(p_values, 0.0, 1.0)

    label_raw = pd.to_numeric(pred["label"], errors="coerce")
    n_missing_label = int(label_raw.isna().sum())
    label_binary = (label_raw.fillna(0).to_numpy() > 0).astype(np.int8)

    grid_cells = grid["h3_cell"].astype(str).tolist()
    cell_to_idx = {cell: i for i, cell in enumerate(grid_cells)}
    pred_cells = pred["h3_cell"].to_numpy()
    known_mask = np.isin(pred_cells, list(cell_to_idx))
    extra_cells = sorted(set(pred_cells[~known_mask].tolist()))
    n_extra = len(extra_cells)
    if n_extra:
        log(
            f"WARNING: {n_extra} prediction cells are not in the H3 grid and were "
            f"dropped from the map ({extra_cells[:5]}{'...' if n_extra > 5 else ''})"
        )
    pred_known = pred.loc[known_mask].reset_index(drop=True)
    p_known = p_values[known_mask]
    label_known = label_binary[known_mask]
    if pred_known.empty:
        raise ValueError("No prediction rows match cells in the H3 grid")

    dates = sorted(pred_known["local_date"].unique().tolist())
    date_to_day = {date: i for i, date in enumerate(dates)}
    day_idx = pred_known["local_date"].map(date_to_day).to_numpy(dtype=np.int64)
    cell_idx = pred_known["h3_cell"].map(cell_to_idx).to_numpy(dtype=np.int64)

    n_days, n_cells = len(dates), len(grid_cells)
    p_matrix = np.full((n_days, n_cells), np.nan, dtype=float)
    label_matrix = np.zeros((n_days, n_cells), dtype=np.int8)
    p_matrix[day_idx, cell_idx] = p_known
    label_matrix[day_idx, cell_idx] = label_known

    h3_cells = grid_cells
    rings = [_ring_latlng(geom) for geom in grid.geometry]
    lat_col = grid["lat"].to_numpy(dtype=float) if "lat" in grid.columns else [None] * n_cells
    lon_col = grid["lon"].to_numpy(dtype=float) if "lon" in grid.columns else [None] * n_cells
    centroids = [
        _centroid_latlng(geom, lat_col[i], lon_col[i])
        for i, geom in enumerate(grid.geometry)
    ]
    bounds = tuple(float(v) for v in grid.total_bounds)

    pred_cell_set = set(pred_known["h3_cell"].unique().tolist())
    n_grid_without = int(sum(1 for cell in grid_cells if cell not in pred_cell_set))
    n_missing_prob = int(np.isnan(p_matrix).sum())

    # Run label for captions: smoke vs final test-year predictions.
    path_lower = str(predictions_path).lower()
    if "artifacts_smoke" in path_lower or "smoke" in predictions_path.parent.name.lower():
        run_label = "smoke predictions"
    elif predictions_path.name == "test_predictions.parquet":
        run_label = "test-year predictions"
    else:
        run_label = predictions_path.name

    label_definition = (
        "label == 1: at least one AQUA_M-T active-fire detection in the cell on "
        "that local day (reference-like label; observed positive cells); "
        "label == 0: no AQUA_M-T detection in the reference table "
        "(not proof of no fire)."
    )
    data = MapData(
        grid=grid,
        h3_cells=h3_cells,
        rings=rings,
        centroids=centroids,
        dates=dates,
        p_final=p_matrix,
        labels=label_matrix,
        aoi_bounds=bounds,
        predictions_path=predictions_path,
        grid_path=grid_path,
        n_prediction_rows=n_rows_raw,
        n_extra_prediction_cells=n_extra,
        n_grid_cells_without_predictions=n_grid_without,
        n_missing_probability=n_missing_prob,
        n_missing_label=n_missing_label,
        n_observed_cell_days=int(label_matrix.sum()),
        n_observed_cells=int((label_matrix.sum(axis=0) > 0).sum()),
        label_definition=label_definition,
        run_label=run_label,
    )
    return data


def _row_metrics(p_row: np.ndarray, label_row: np.ndarray) -> dict[str, Any]:
    """Daily summary metrics used for date selection and captions."""
    finite = np.isfinite(p_row)
    n_valid = int(finite.sum())
    n_obs = int(label_row.sum())
    if n_valid == 0:
        return {
            "n_valid": 0,
            "p_sum": float("nan"),
            "p_max": float("nan"),
            "top10_mean": float("nan"),
            "n_observed": n_obs,
        }
    values = p_row[finite]
    k = min(SELECTION_TOP_K, values.size)
    top_mean = float(np.sort(values)[-k:].mean())
    return {
        "n_valid": n_valid,
        "p_sum": float(values.sum()),
        "p_max": float(values.max()),
        "top10_mean": top_mean,
        "n_observed": n_obs,
    }


def day_metrics(data: MapData) -> list[dict[str, Any]]:
    """Return daily metrics for every date (in ascending date order)."""
    rows: list[dict[str, Any]] = []
    for day in range(len(data.dates)):
        metrics = _row_metrics(data.p_final[day], data.labels[day])
        rows.append({"date": data.dates[day], "day_index": day, **metrics})
    return rows


def select_highest_risk_date(
    data: MapData,
    metric: str = "top10_mean",
) -> dict[str, Any]:
    """Pick the date with the largest daily metric (ties -> earliest date)."""
    if metric not in SELECTION_METRICS:
        raise ValueError(
            f"Unknown selection metric {metric!r}; choose one of {SELECTION_METRICS}"
        )
    rows = day_metrics(data)
    values = np.array(
        [float(row[metric]) if row[metric] is not None else np.nan for row in rows],
        dtype=float,
    )
    valid = np.isfinite(values)
    if not valid.any():
        raise ValueError("No date has any valid p_final value")
    masked = np.where(valid, values, -np.inf)
    day_index = int(np.argmax(masked))
    row = rows[day_index]
    return {
        "day_index": day_index,
        "date": data.dates[day_index],
        "selection_metric": metric,
        "selection_metric_text": SELECTION_METRIC_TEXT[metric],
        "selection_value": float(values[day_index]),
        "daily": row,
        "n_dates": len(data.dates),
        "selection_reason": (
            f"highest {SELECTION_METRIC_TEXT[metric]} across {len(data.dates)} dates"
        ),
    }


def get_date_selection(
    data: MapData,
    *,
    date: str | None = None,
    select_metric: str = "top10_mean",
) -> dict[str, Any]:
    """Return the selected date info, either explicit ``date`` or highest-risk."""
    if date is not None:
        date = str(date)
        if date not in data.dates:
            raise ValueError(
                f"Date {date!r} is not in the predictions; available range "
                f"{data.dates[0]} .. {data.dates[-1]} ({len(data.dates)} dates)"
            )
        day_index = data.dates.index(date)
        daily = _row_metrics(data.p_final[day_index], data.labels[day_index])
        return {
            "day_index": day_index,
            "date": date,
            "selection_metric": select_metric,
            "selection_metric_text": SELECTION_METRIC_TEXT[select_metric],
            "selection_value": float(daily[select_metric]),
            "daily": daily,
            "n_dates": len(data.dates),
            "selection_reason": "user-specified date (--date)",
            "user_specified": True,
        }
    selection = select_highest_risk_date(data, select_metric)
    selection["user_specified"] = False
    return selection


def top_cells(data: MapData, day_index: int, k: int = 10) -> list[dict[str, Any]]:
    """Return the top-k cells by p_final for a day (ties -> lower cell index)."""
    if k < 1:
        raise ValueError("top-k must be >= 1")
    p_row = data.p_final[day_index]
    label_row = data.labels[day_index]
    scores = np.where(np.isfinite(p_row), p_row, -1.0)
    order = np.argsort(-scores, kind="stable")
    result: list[dict[str, Any]] = []
    for idx in order:
        if not np.isfinite(p_row[idx]):
            continue
        i = int(idx)
        result.append(
            {
                "rank": len(result) + 1,
                "cell_index": i,
                "h3_cell": data.h3_cells[i],
                "p_final": float(p_row[i]),
                "observed": bool(label_row[i] > 0),
                "lat": float(data.centroids[i][0]),
                "lon": float(data.centroids[i][1]),
            }
        )
        if len(result) >= k:
            break
    return result


def observed_cells(data: MapData, day_index: int) -> list[dict[str, Any]]:
    """Return observed (label=1) cells for a day, sorted by p_final descending."""
    indices = np.flatnonzero(data.labels[day_index] > 0)
    p_row = data.p_final[day_index]
    order = sorted(
        (int(i) for i in indices),
        key=lambda i: (-(p_row[i] if np.isfinite(p_row[i]) else -1.0), i),
    )
    return [
        {
            "cell_index": i,
            "h3_cell": data.h3_cells[i],
            "p_final": float(p_row[i]) if np.isfinite(p_row[i]) else None,
            "lat": float(data.centroids[i][0]),
            "lon": float(data.centroids[i][1]),
        }
        for i in order
    ]


# ---------------------------------------------------------------------------
# Static PNG
# ---------------------------------------------------------------------------


def _draw_top_table(
    ax: Any, data: MapData, day_index: int, top: list[dict[str, Any]], selection: dict[str, Any],
    *, source_display: str,
) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    date = data.dates[day_index]
    daily = selection["daily"]

    ax.text(
        0.0, 1.0, f"Top {len(top)} cells by p_final", transform=ax.transAxes,
        fontsize=12.5, fontweight="bold", va="top", color="#1b1b1b",
    )
    ax.text(
        0.0, 0.945, f"Date: {date}", transform=ax.transAxes,
        fontsize=9.5, va="top", color="#555555",
    )

    columns = [(0.02, "#"), (0.10, "H3 cell"), (0.74, "p_final"), (0.94, "obs")]
    header_y = 0.885
    for x, label in columns:
        ha = "right" if label == "p_final" else ("center" if label == "obs" else "left")
        ax.text(
            x, header_y, label, transform=ax.transAxes, fontsize=8.8,
            fontweight="bold", color="#333333", ha=ha, va="bottom",
        )
    ax.plot([0.0, 1.0], [header_y - 0.008, header_y - 0.008], transform=ax.transAxes,
            color="#c9c4ba", linewidth=0.7)

    row_y = header_y - 0.052
    row_step = 0.051
    for rank, row in enumerate(top, start=1):
        if row["observed"]:
            ax.add_patch(
                Rectangle(
                    (0.0, row_y - 0.022), 1.0, 0.045,
                    transform=ax.transAxes, facecolor="#fde2e1",
                    edgecolor="none", zorder=0,
                )
            )
        ax.text(0.02, row_y, str(rank), transform=ax.transAxes, fontsize=8.3,
                va="center", color="#333333", zorder=2)
        ax.text(0.10, row_y, row["h3_cell"], transform=ax.transAxes, fontsize=8.5,
                family="monospace", va="center", color="#111111", zorder=2)
        ax.text(0.74, row_y, _fmt_p(row["p_final"]), transform=ax.transAxes,
                fontsize=8.5, ha="right", va="center", color="#111111", zorder=2)
        ax.text(0.94, row_y, "Y" if row["observed"] else "-", transform=ax.transAxes,
                fontsize=8.5, ha="center", va="center",
                color="#b10026" if row["observed"] else "#777777",
                fontweight="bold" if row["observed"] else "normal", zorder=2)
        row_y -= row_step

    summary_top = row_y - 0.01
    lines = [
        f"Observed AQUA_M-T positives: {int(daily['n_observed'])}",
        f"p_sum = {_fmt_p(daily['p_sum'])} | p_max = {_fmt_p(daily['p_max'])} | top-10 mean = {_fmt_p(daily['top10_mean'])}",
        f"Cells: {len(data.h3_cells):,} | dates: {len(data.dates)} | rows: {data.n_prediction_rows:,}",
        f"Selected by: {selection['selection_reason']}",
        f"Source: {source_display} ({data.run_label})",
    ]
    y = summary_top
    for line in lines:
        ax.text(0.0, y, textwrap.fill(line, 62), transform=ax.transAxes,
                fontsize=8.0, va="top", color="#444444", linespacing=1.25)
        y -= 0.038
    ax.text(
        0.0, max(y - 0.006, 0.010),
        textwrap.fill(
            "p_final = probability of >=1 AQUA_M-T active-fire detection in the "
            "cell-day. Detection-risk proxy, not ignition or burned area. "
            "Color bins are fixed across all dates.",
            62,
        ),
        transform=ax.transAxes, fontsize=7.6, va="top", color="#777777", linespacing=1.25,
    )


def make_static_map(
    data: MapData,
    selection: dict[str, Any],
    out_path: str | Path,
    *,
    title: str,
    subtitle: str,
    top: list[dict[str, Any]],
    source_display: str,
    dpi: int = 150,
) -> dict[str, Any]:
    """Render the static PNG for one date and return metadata."""
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    day_index = int(selection["day_index"])
    date = data.dates[day_index]
    p_row = data.p_final[day_index]
    label_row = data.labels[day_index]
    facecolors = [_color_for(p) for p in p_row]

    fig = plt.figure(figsize=(15.2, 9.8), facecolor="white")
    ax_map = fig.add_axes([0.035, 0.135, 0.555, 0.785])
    ax_table = fig.add_axes([0.635, 0.155, 0.345, 0.765])
    cax = fig.add_axes([0.075, 0.090, 0.43, 0.017])

    # Map of H3 polygons.
    ax_map.set_facecolor("#fbfaf6")
    data.grid.plot(
        ax=ax_map,
        color=facecolors,
        edgecolor="#8f8b83",
        linewidth=0.28,
        zorder=1,
    )
    observed_mask = label_row > 0
    if observed_mask.any():
        data.grid.loc[observed_mask].boundary.plot(
            ax=ax_map, color=OBSERVED_COLOR, linewidth=1.9,
            linestyle=(0, (4.0, 2.2)), zorder=5,
        )
        obs_lats = np.array([data.centroids[i][0] for i in np.flatnonzero(observed_mask)])
        obs_lons = np.array([data.centroids[i][1] for i in np.flatnonzero(observed_mask)])
        ax_map.scatter(
            obs_lons, obs_lats, s=34, c=OBSERVED_COLOR,
            edgecolors=OBSERVED_MARKER_EDGE, linewidths=1.35, zorder=7,
        )

    mean_lat = 0.5 * (data.aoi_bounds[1] + data.aoi_bounds[3])
    ax_map.set_aspect(1.0 / max(math.cos(math.radians(mean_lat)), 0.2))
    ax_map.set_xlim(data.aoi_bounds[0] - 0.035, data.aoi_bounds[2] + 0.035)
    ax_map.set_ylim(data.aoi_bounds[1] - 0.035, data.aoi_bounds[3] + 0.035)
    ax_map.set_xlabel("Longitude (deg)", fontsize=8.5, color="#444444")
    ax_map.set_ylabel("Latitude (deg)", fontsize=8.5, color="#444444")
    ax_map.tick_params(labelsize=7.5, colors="#555555", length=3)
    ax_map.grid(True, color="#e4e0d8", linewidth=0.6, zorder=0)
    for spine in ax_map.spines.values():
        spine.set_color("#c9c4ba")
        spine.set_linewidth(0.8)

    # Colorbar with fixed bins.
    cmap = ListedColormap(list(COLOR_HEX))
    boundaries = [0.0, *COLOR_THRESHOLDS, 1.0]
    norm = BoundaryNorm(boundaries, cmap.N)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(
        sm, cax=cax, orientation="horizontal", spacing="uniform", ticks=boundaries
    )
    cbar.ax.set_xticklabels(
        ["0", "1e-4", "2e-4", "3e-4", "5e-4", "1e-3", "5e-3", "2e-2", "1"],
        fontsize=7.4,
    )
    cbar.ax.tick_params(length=2, pad=1.5, colors="#555555")
    cbar.outline.set_edgecolor("#bdb8ae")
    cbar.outline.set_linewidth(0.6)
    cbar.set_label(
        "p_final: daily probability of >=1 AQUA_M-T active-fire detection in the cell "
        "(fixed bins across dates)",
        fontsize=8.2, color="#444444", labelpad=3,
    )

    # Observed overlay legend.
    obs_handles = [
        Patch(
            facecolor="none", edgecolor=OBSERVED_COLOR, linestyle="--",
            linewidth=1.7, label=f"Observed AQUA_M-T positive cell (n={int(observed_mask.sum())})",
        ),
        Line2D(
            [0], [0], marker="o", color="none", markerfacecolor=OBSERVED_COLOR,
            markeredgecolor=OBSERVED_MARKER_EDGE, markeredgewidth=1.2,
            markersize=8, label="Observed fire centroid",
        ),
    ]
    fig.legend(
        handles=obs_handles, loc="lower left", bbox_to_anchor=(0.565, 0.050),
        frameon=False, fontsize=8.0, handlelength=2.4, labelspacing=0.45,
        borderaxespad=0.0,
    )

    _draw_top_table(
        ax_table, data, day_index, top, selection, source_display=source_display
    )

    # Headings and footer.
    fig.text(0.035, 0.965, title, fontsize=16.5, fontweight="bold", color="#171717")
    fig.text(0.035, 0.932, subtitle, fontsize=9.7, color="#555555")
    footer = (
        f"Source: {source_display} ({data.run_label}) | observed cells = label=1 "
        f"(AQUA_M-T reference) | selection: {selection['selection_reason']} | "
        "no basemap | p_final is a detection-risk proxy, not ignition or burned area."
    )
    fig.text(0.035, 0.012, footer, fontsize=7.2, color="#777777", style="italic")

    with out_path.open("wb") as fh:
        fig.savefig(fh, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    return {
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "date": date,
        "dpi": dpi,
        "n_cells": len(data.h3_cells),
        "n_observed": int(observed_mask.sum()),
        "top_cells": [
            {
                "rank": row["rank"],
                "h3_cell": row["h3_cell"],
                "p_final": row["p_final"],
                "observed": row["observed"],
            }
            for row in top
        ],
    }


# ---------------------------------------------------------------------------
# Interactive Leaflet HTML
# ---------------------------------------------------------------------------


def _build_html_payload(
    data: MapData,
    selection: dict[str, Any],
    *,
    title: str,
    subtitle: str,
    note: str,
    source_display: str,
    top_k: int,
) -> dict[str, Any]:
    """Build the compact JSON payload embedded in the HTML page."""
    finite = np.isfinite(data.p_final)
    scaled = np.full(data.p_final.shape, -1, dtype=np.int32)
    scaled[finite] = np.rint(data.p_final[finite] * PROB_SCALE).astype(np.int32)
    # Top values cannot exceed 100000; clamp defensively.
    scaled = np.clip(scaled, -1, PROB_SCALE)
    thresholds_scaled = [
        int(round(threshold * PROB_SCALE)) for threshold in COLOR_THRESHOLDS
    ]
    observed = [
        [int(i) for i in np.flatnonzero(data.labels[day] > 0)]
        for day in range(len(data.dates))
    ]
    cells_payload = [
        {"h3": data.h3_cells[i], "c": data.centroids[i], "r": data.rings[i]}
        for i in range(len(data.h3_cells))
    ]
    selection_info = (
        f"Initial day = highest {SELECTION_METRIC_TEXT[selection['selection_metric']]} "
        f"({_fmt_p(selection['selection_value'])}) across {len(data.dates)} dates"
        if not selection.get("user_specified")
        else f"Day selected by --date: {selection['date']} "
        f"({SELECTION_METRIC_TEXT[selection['selection_metric']]} = {_fmt_p(selection['selection_value'])})"
    )
    payload: dict[str, Any] = {
        "title": title,
        "subtitle": subtitle,
        "note": note,
        "source": f"Source: {source_display} ({data.run_label})",
        "selectionInfo": selection_info,
        "selected": int(selection["day_index"]),
        "selectedDate": data.dates[int(selection["day_index"])],
        "selectMetric": selection["selection_metric"],
        "selectMetricText": SELECTION_METRIC_TEXT[selection["selection_metric"]],
        "topK": int(top_k),
        "scale": PROB_SCALE,
        "thresholds": thresholds_scaled,
        "thresholdsP": [float(t) for t in COLOR_THRESHOLDS],
        "colors": list(COLOR_HEX),
        "labels": list(COLOR_LABELS),
        "missingColor": MISSING_COLOR,
        "dates": data.dates,
        "cells": cells_payload,
        "prob": scaled.ravel(order="C").tolist(),
        "observed": observed,
        "nCells": int(len(data.h3_cells)),
        "nDays": int(len(data.dates)),
        "nRows": int(data.n_prediction_rows),
        "nObservedCellDays": int(data.n_observed_cell_days),
        "nObservedCells": int(data.n_observed_cells),
        "nMissingProbability": int(data.n_missing_probability),
        "labelDefinition": data.label_definition,
        "legendTitle": "p_final color bins (fixed across dates)",
        "observedLabel": "Observed AQUA_M-T positive cell (label=1)",
        "missingLabel": "No prediction",
        "generatedUtc": _utc_now(),
    }
    return payload


def _html_template() -> str:
    """Return the HTML/CSS/JS shell; ``__DATA__`` is replaced with the payload."""
    return r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>H3 wildfire risk map - time slider</title>
<link rel="stylesheet" href="__LEAFLET_CSS__">
<style>
:root {
  --ink: #1b1b1b; --muted: #66635d; --line: #dedad2; --paper: #faf8f4;
  --card: #ffffff; --accent: #b10026;
}
* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body {
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  color: var(--ink); background: #f1efe9; font-size: 14px;
}
#app {
  display: grid; grid-template-columns: minmax(0, 1fr) 360px;
  grid-template-rows: minmax(0, 1fr) auto; height: 100vh;
}
#map { grid-column: 1; grid-row: 1; background: #f4f1ea; }
#side {
  grid-column: 2; grid-row: 1 / span 2; background: var(--card);
  border-left: 1px solid var(--line); overflow-y: auto;
  padding: 16px 18px 22px;
}
#side h1 { font-size: 18px; line-height: 1.28; margin: 0 0 6px; letter-spacing: -0.01em; }
#side h2 {
  font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em;
  color: #4b4843; margin: 18px 0 7px;
}
.muted { color: var(--muted); }
.small { font-size: 11.5px; line-height: 1.45; }
.datecard {
  margin-top: 12px; padding: 11px 12px; background: var(--paper);
  border: 1px solid var(--line); border-radius: 8px;
}
#dateBig { font-size: 25px; font-weight: 700; letter-spacing: 0.01em; line-height: 1.1; }
#dayStats { font-size: 11.5px; margin-top: 6px; line-height: 1.5; }
.legend-row { display: flex; align-items: center; gap: 8px; margin: 4px 0; font-size: 12px; }
.swatch { width: 24px; height: 12px; border: 1px solid rgba(0,0,0,.22); border-radius: 2px; flex: 0 0 auto; }
.obsrow { display: flex; align-items: center; gap: 8px; margin: 6px 0 0; font-size: 12px; }
.obs-symbol {
  display: inline-block; width: 22px; height: 13px; border: 2px dashed #111;
  border-radius: 2px; flex: 0 0 auto; background: transparent;
}
.obs-dot {
  display: inline-block; width: 11px; height: 11px; border-radius: 50%;
  background: #111; border: 2px solid #fff; box-shadow: 0 0 0 1px #111;
  margin: 0 5px 0 4px; flex: 0 0 auto;
}
.missing-symbol {
  display: inline-block; width: 22px; height: 12px; background: #d9d9d9;
  border: 1px solid #bbb; border-radius: 2px; flex: 0 0 auto;
}
#topTable { width: 100%; border-collapse: collapse; font-size: 12px; }
#topTable th {
  text-align: left; font-size: 10px; text-transform: uppercase; letter-spacing: 0.05em;
  color: #77736c; font-weight: 600; padding: 3px 3px 5px; border-bottom: 1px solid var(--line);
}
#topTable th:nth-child(3), #topTable td:nth-child(3) { text-align: right; }
#topTable th:nth-child(4), #topTable td:nth-child(4) { text-align: center; }
#topTable td { padding: 4px 3px; border-bottom: 1px solid #f0ede7; }
#topTable td.h3 { font-family: ui-monospace, SFMono-Regular, Consolas, "Liberation Mono", monospace; font-size: 11.5px; }
#topTable tbody tr { cursor: pointer; }
#topTable tbody tr:hover { background: #f6f2ea; }
#topTable tbody tr.observed { background: #fdf0ef; }
#topTable tbody tr.observed:hover { background: #fbe5e3; }
#topTable td.obs { font-weight: 700; color: #b10026; }
#topTable td.obs.no { color: #a5a19a; font-weight: 400; }
.hint { font-size: 11px; color: var(--muted); margin: 7px 0 0; }
#note { margin-top: 16px; }
#source { margin-top: 8px; }
#controls {
  grid-column: 1; grid-row: 2; background: var(--card);
  border-top: 1px solid var(--line); padding: 9px 16px 8px;
}
#controls .row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
#controls .row.sub { margin-top: 4px; }
#controls button {
  font: inherit; font-size: 12px; padding: 5px 9px; border: 1px solid #cfcac1;
  background: #fff; color: #2a2825; border-radius: 6px; cursor: pointer;
}
#controls button:hover { background: #f6f3ed; }
#controls button:focus-visible, #dateSlider:focus-visible, #obsToggle:focus-visible {
  outline: 2px solid #1f6fb2; outline-offset: 2px;
}
#dateSlider { flex: 1 1 240px; min-width: 160px; accent-color: var(--accent); cursor: pointer; }
#sliderDate {
  font-family: ui-monospace, SFMono-Regular, Consolas, "Liberation Mono", monospace;
  font-size: 12.5px; min-width: 82px; text-align: center;
}
.obs-toggle { display: inline-flex; align-items: center; gap: 5px; font-size: 12px; margin-left: auto; cursor: pointer; }
#selectionInfo { font-size: 11px; }
.leaflet-container { font-family: inherit; }
.leaflet-control-attribution { font-size: 10px; background: rgba(255,255,255,.72); color: #555; }
.leaflet-control-scale-line { font-size: 10px; }
.leaflet-popup-content-wrapper { border-radius: 8px; }
.leaflet-popup-content { margin: 10px 12px; font-size: 12px; line-height: 1.45; }
.pop-h3 { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 12px; font-weight: 700; }
.pop-date { color: var(--muted); font-size: 11px; margin: 2px 0 6px; }
.pop-row { display: flex; justify-content: space-between; gap: 14px; margin: 2px 0; }
.pop-row span { color: var(--muted); }
#fallback {
  position: fixed; inset: 0; background: rgba(250,248,244,.97); z-index: 9999;
  display: flex; align-items: center; justify-content: center; padding: 24px;
}
#fallback[hidden] { display: none !important; }
#fallback > div { max-width: 520px; background: #fff; border: 1px solid var(--line); border-radius: 10px; padding: 22px 24px; }
#fallback h2 { margin: 0 0 8px; font-size: 18px; }
#fallback p { margin: 0; color: #555; line-height: 1.5; }
@media (max-width: 920px) {
  #app { grid-template-columns: 1fr; grid-template-rows: 56vh auto auto; height: auto; min-height: 100vh; }
  #map { grid-column: 1; grid-row: 1; height: 56vh; }
  #side { grid-column: 1; grid-row: 2; border-left: 0; border-top: 1px solid var(--line); overflow: visible; }
  #controls { grid-column: 1; grid-row: 3; }
  .obs-toggle { margin-left: 0; }
}
</style>
</head>
<body>
<div id="app">
  <div id="map" role="application" aria-label="H3 wildfire detection-risk map"></div>
  <aside id="side">
    <header>
      <h1 id="title">Pantanal_E - H3 wildfire detection-risk proxy</h1>
      <p id="subtitle" class="muted small"></p>
    </header>
    <section class="datecard" aria-live="polite">
      <div id="dateBig"></div>
      <div id="dayStats" class="muted"></div>
    </section>
    <section class="legend">
      <h2 id="legendTitle">p_final color bins (fixed across dates)</h2>
      <div id="legendBins"></div>
      <div class="obsrow"><span class="obs-symbol"></span><span>Observed AQUA_M-T positive cell (label=1)</span></div>
      <div class="obsrow"><span class="missing-symbol"></span><span>No prediction</span></div>
    </section>
    <section class="topcells">
      <h2><span id="topHeading">Top cells</span> <span id="topDate" class="muted"></span></h2>
      <table id="topTable" aria-label="Top cells by p_final">
        <thead><tr><th>#</th><th>H3 cell</th><th>p_final</th><th title="Observed AQUA_M-T positive cell">obs</th></tr></thead>
        <tbody id="topBody"></tbody>
      </table>
      <p class="hint">Click a row or a cell on the map to focus it and see its popup.</p>
    </section>
    <p id="note" class="muted small"></p>
    <p id="source" class="muted small"></p>
  </aside>
  <footer id="controls">
    <div class="row">
      <button id="btnPrev" type="button" aria-label="Previous day">&#9664;</button>
      <button id="btnPlay" type="button" aria-label="Play through dates">Play</button>
      <button id="btnNext" type="button" aria-label="Next day">&#9654;</button>
      <input id="dateSlider" type="range" min="0" max="0" step="1" value="0" aria-label="Date slider">
      <span id="sliderDate" aria-live="polite"></span>
      <button id="btnRisk" type="button">Highest-risk day</button>
      <label class="obs-toggle"><input id="obsToggle" type="checkbox" checked> Observed fire</label>
    </div>
    <div class="row sub"><span id="selectionInfo" class="muted small"></span></div>
  </footer>
</div>
<div id="fallback" hidden>
  <div>
    <h2>Leaflet could not be loaded</h2>
    <p>This interactive map loads Leaflet from unpkg.com. Check your internet connection, or replace the CDN links in this file with a local copy of Leaflet. The static PNG next to this file works offline.</p>
  </div>
</div>
<noscript>This interactive map requires JavaScript. The static PNG next to this file shows a single date without JavaScript.</noscript>
<script src="__LEAFLET_JS__"></script>
<script>const MAP_DATA = __DATA__;</script>
<script>
(function () {
  "use strict";
  var D = MAP_DATA;
  var fallback = document.getElementById("fallback");
  if (!window.L) {
    document.getElementById("app").style.display = "none";
    fallback.hidden = false;
    window.MAP_READY = false;
    return;
  }
  var N = D.cells.length, T = D.dates.length;
  var SCALE = D.scale, TH = D.thresholds, COLORS = D.colors;
  var MISSING = D.missingColor;
  var currentDay = D.selected;
  var showObserved = true;
  var playTimer = null;
  var obsSets = {};

  var $ = function (id) { return document.getElementById(id); };
  var slider = $("dateSlider"), dateBig = $("dateBig"), dayStats = $("dayStats");
  var topBody = $("topBody"), topDate = $("topDate"), sliderDate = $("sliderDate");
  var btnPlay = $("btnPlay"), obsToggle = $("obsToggle"), btnRisk = $("btnRisk");
  var topHeading = $("topHeading");

  document.title = D.title + " (" + D.dates[0] + " to " + D.dates[T - 1] + ")";
  $("title").textContent = D.title;
  $("subtitle").textContent = D.subtitle;
  $("note").textContent = D.note;
  $("source").textContent = D.source;
  $("selectionInfo").textContent = D.selectionInfo;
  topHeading.textContent = "Top " + D.topK + " cells";

  function esc(value) {
    return String(value).replace(/[&<>"']/g, function (ch) {
      return {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[ch];
    });
  }
  function fmtP(scaled) {
    if (scaled === null || scaled === undefined || scaled < 0) return "n/a";
    var p = scaled / SCALE;
    if (p >= 0.01) return p.toFixed(3);
    if (p >= 0.001) return p.toFixed(4);
    return p.toExponential(2);
  }
  function fmtPFull(p) {
    if (p === null || p === undefined || !isFinite(p)) return "n/a";
    if (p >= 0.01) return p.toFixed(4);
    if (p >= 0.001) return p.toFixed(5);
    return p.toExponential(2);
  }
  function probAt(day, i) { return D.prob[day * N + i]; }
  function binIndex(scaled) {
    if (scaled < 0) return -1;
    var k = 0;
    while (k < TH.length && scaled >= TH[k]) k += 1;
    return Math.min(k, COLORS.length - 1);
  }
  function colorFor(scaled) {
    var k = binIndex(scaled);
    return k < 0 ? MISSING : COLORS[k];
  }
  function observedIndices(day) {
    if (!obsSets[day]) obsSets[day] = new Set(D.observed[day] || []);
    return obsSets[day];
  }

  // Legend swatches.
  var legendBins = $("legendBins");
  for (var b = 0; b < D.labels.length; b += 1) {
    var row = document.createElement("div");
    row.className = "legend-row";
    var sw = document.createElement("span");
    sw.className = "swatch";
    sw.style.background = D.colors[b];
    var lab = document.createElement("span");
    lab.textContent = D.labels[b];
    row.appendChild(sw);
    row.appendChild(lab);
    legendBins.appendChild(row);
  }

  // Map and layers.
  var map = L.map("map", {
    preferCanvas: true,
    zoomControl: true,
    attributionControl: false,
    minZoom: 6,
    maxZoom: 14,
    zoomSnap: 0.25
  });
  L.control.scale({imperial: false, position: "bottomright"}).addTo(map);
  L.control.attribution({prefix: false, position: "bottomright"})
    .addAttribution("H3 res 6 - no basemap")
    .addTo(map);

  var cellLayers = D.cells.map(function (cell, i) {
    var layer = L.polygon(cell.r, {
      color: "#6e6a62", weight: 0.35, opacity: 0.55,
      fillColor: MISSING, fillOpacity: 0.88, bubblingMouseEvents: false
    });
    layer.on("click", function () { focusCell(i, false); });
    return layer;
  });
  L.layerGroup(cellLayers).addTo(map);
  var obsGroup = L.layerGroup().addTo(map);
  var hiGroup = L.layerGroup().addTo(map);
  var popup = L.popup({maxWidth: 270, closeButton: true});

  var allBounds = L.latLngBounds(D.cells.flatMap(function (c) { return c.r; }));
  map.fitBounds(allBounds, {padding: [10, 10]});

  function popupHtml(i) {
    var s = probAt(currentDay, i);
    var obs = observedIndices(currentDay).has(i);
    return '<div class="pop">' +
      '<div class="pop-h3">' + esc(D.cells[i].h3) + '</div>' +
      '<div class="pop-date">' + esc(D.dates[currentDay]) + '</div>' +
      '<div class="pop-row"><span>p_final</span><b>' + fmtPFull(s / SCALE) + '</b></div>' +
      '<div class="pop-row"><span>observed AQUA_M-T</span><b>' + (obs ? "yes (label=1)" : "no") + '</b></div>' +
      '</div>';
  }
  function showPopup(i) {
    popup.setLatLng(D.cells[i].c).setContent(popupHtml(i)).openOn(map);
  }
  function focusCell(i, pan) {
    if (pan) {
      map.setView(D.cells[i].c, Math.max(map.getZoom(), 10.5), {animate: true, duration: 0.35});
    }
    hiGroup.clearLayers();
    L.polygon(D.cells[i].r, {
      color: "#111111", weight: 2.8, opacity: 0.95, fill: false,
      dashArray: "2 4", interactive: false
    }).addTo(hiGroup);
    showPopup(i);
  }

  function updateObserved(day) {
    obsGroup.clearLayers();
    if (!showObserved) return;
    var list = D.observed[day] || [];
    for (var j = 0; j < list.length; j += 1) {
      var i = list[j];
      L.polygon(D.cells[i].r, {
        color: "#111111", weight: 2.2, opacity: 0.95, fill: false,
        dashArray: "5 3", interactive: false
      }).addTo(obsGroup);
      L.circleMarker(D.cells[i].c, {
        radius: 5, color: "#ffffff", weight: 2,
        fillColor: "#111111", fillOpacity: 1, interactive: false
      }).addTo(obsGroup);
    }
  }

  function updatePanel(day) {
    var base = day * N;
    var nValid = 0, pSum = 0, pMax = 0;
    var ranked = [];
    for (var i = 0; i < N; i += 1) {
      var s = D.prob[base + i];
      if (s >= 0) {
        var p = s / SCALE;
        nValid += 1;
        pSum += p;
        if (p > pMax) pMax = p;
        ranked.push([s, i]);
      }
    }
    ranked.sort(function (a, b) { return (b[0] - a[0]) || (a[1] - b[1]); });
    var k = Math.min(D.topK, ranked.length);
    var top = ranked.slice(0, k);
    var top10 = ranked.slice(0, Math.min(10, ranked.length));
    var top10mean = 0;
    if (top10.length) {
      for (var q = 0; q < top10.length; q += 1) top10mean += top10[q][0] / SCALE;
      top10mean /= top10.length;
    }
    var obs = (D.observed[day] || []).length;
    var obsSet = observedIndices(day);
    var meanP = nValid ? pSum / nValid : NaN;

    dateBig.textContent = D.dates[day];
    sliderDate.textContent = D.dates[day];
    topDate.textContent = "(" + D.dates[day] + ")";
    dayStats.textContent =
      "Observed AQUA_M-T positives: " + obs +
      " | cells with prediction: " + nValid.toLocaleString() + "/" + N.toLocaleString() +
      " | mean p: " + (isFinite(meanP) ? fmtPFull(meanP) : "n/a") +
      " | max p: " + fmtPFull(pMax) +
      " | p_sum: " + pSum.toFixed(3);

    var html = "";
    for (var r = 0; r < top.length; r += 1) {
      var idx = top[r][1];
      var isObs = obsSet.has(idx);
      html += '<tr data-i="' + idx + '"' + (isObs ? ' class="observed"' : "") + '>' +
        '<td>' + (r + 1) + '</td>' +
        '<td class="h3">' + esc(D.cells[idx].h3) + '</td>' +
        '<td>' + fmtP(top[r][0]) + '</td>' +
        '<td class="obs' + (isObs ? "" : " no") + '" title="' +
        (isObs ? "Observed AQUA_M-T positive" : "Not observed (label=0)") + '">' +
        (isObs ? "&#9679;" : "&#8211;") + '</td></tr>';
    }
    topBody.innerHTML = html;
    var rows = topBody.querySelectorAll("tr");
    for (var z = 0; z < rows.length; z += 1) {
      rows[z].addEventListener("click", function () {
        focusCell(Number(this.getAttribute("data-i")), true);
      });
    }
    if (window.MAP_STATE) {
      window.MAP_STATE.currentDate = D.dates[day];
      window.MAP_STATE.observedOnDay = obs;
      window.MAP_STATE.topRows = top.length;
      window.MAP_STATE.nValid = nValid;
    }
  }

  function updateDay(day) {
    day = Math.max(0, Math.min(T - 1, Number(day)));
    currentDay = day;
    slider.value = String(day);
    var base = day * N;
    for (var i = 0; i < N; i += 1) {
      cellLayers[i].setStyle({fillColor: colorFor(D.prob[base + i])});
    }
    hiGroup.clearLayers();
    map.closePopup();
    updateObserved(day);
    updatePanel(day);
    if (window.MAP_STATE) window.MAP_STATE.currentDay = day;
  }

  function stopPlay() {
    if (playTimer !== null) {
      window.clearInterval(playTimer);
      playTimer = null;
    }
    btnPlay.textContent = "Play";
  }
  function startPlay() {
    if (playTimer !== null) return;
    if (currentDay >= T - 1) updateDay(0);
    btnPlay.textContent = "Pause";
    playTimer = window.setInterval(function () {
      if (currentDay >= T - 1) { stopPlay(); return; }
      updateDay(currentDay + 1);
    }, 650);
  }

  slider.max = String(T - 1);
  slider.addEventListener("input", function () {
    stopPlay();
    updateDay(Number(slider.value));
  });
  $("btnPrev").addEventListener("click", function () {
    stopPlay();
    updateDay(currentDay - 1);
  });
  $("btnNext").addEventListener("click", function () {
    stopPlay();
    updateDay(currentDay + 1);
  });
  btnPlay.addEventListener("click", function () {
    if (playTimer === null) startPlay(); else stopPlay();
  });
  btnRisk.addEventListener("click", function () {
    stopPlay();
    updateDay(D.selected);
  });
  obsToggle.addEventListener("change", function () {
    showObserved = obsToggle.checked;
    updateObserved(currentDay);
  });

  window.MAP_STATE = {
    nCells: N, nDays: T, currentDay: D.selected, selected: D.selected,
    topK: D.topK, source: D.source
  };
  updateDay(D.selected);
  window.MAP_READY = true;
})();
</script>
</body>
</html>
"""


def make_interactive_html(
    data: MapData,
    selection: dict[str, Any],
    out_path: str | Path,
    *,
    title: str,
    subtitle: str,
    source_display: str,
    top_k: int = 10,
    note: str = "",
) -> dict[str, Any]:
    """Write the self-contained Leaflet time-slider HTML and return metadata."""
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    top = top_cells(data, int(selection["day_index"]), top_k)
    payload = _build_html_payload(
        data, selection,
        title=title, subtitle=subtitle, note=note,
        source_display=source_display, top_k=top_k,
    )
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    # Defensive escaping for an inline <script> context.
    data_json = data_json.replace("</", "<\\/")
    html = _html_template()
    html = html.replace("__LEAFLET_CSS__", LEAFLET_CSS_URL)
    html = html.replace("__LEAFLET_JS__", LEAFLET_JS_URL)
    html = html.replace("__DATA__", data_json)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(html)
    return {
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "n_cells": len(data.h3_cells),
        "n_dates": len(data.dates),
        "n_probabilities": int(data.p_final.size),
        "prob_quantization": f"1/{PROB_SCALE}",
        "coord_decimals": COORD_DECIMALS,
        "leaflet": {"css": LEAFLET_CSS_URL, "js": LEAFLET_JS_URL, "version": "1.9.4"},
        "selected_date": data.dates[int(selection["day_index"])],
        "initial_top_cells": [
            {
                "rank": row["rank"],
                "h3_cell": row["h3_cell"],
                "p_final": row["p_final"],
                "observed": row["observed"],
            }
            for row in top
        ],
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def build_map_outputs(
    predictions_path: str | Path,
    grid_path: str | Path,
    out_dir: str | Path,
    *,
    date: str | None = None,
    select_metric: str = "top10_mean",
    top_k: int = 10,
    dpi: int = 150,
    aoi_name: str = "Pantanal_E",
    title: str | None = None,
    run_label: str | None = None,
    log: Callable[[str], None] = _log_default,
) -> dict[str, Any]:
    """Build the static PNG, the Leaflet HTML and a JSON manifest."""
    started = time.perf_counter()
    predictions_path = Path(predictions_path).resolve()
    grid_path = Path(grid_path).resolve()
    out_dir = Path(out_dir).resolve()
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if dpi < 50:
        raise ValueError("dpi must be >= 50")

    log(f"Loading predictions: {predictions_path}")
    log(f"Loading grid:        {grid_path}")
    data = load_map_data(predictions_path, grid_path, log=log)
    if run_label:
        data.run_label = run_label
    log(
        f"  {len(data.dates)} dates ({data.dates[0]} .. {data.dates[-1]}), "
        f"{len(data.h3_cells)} grid cells, {data.n_prediction_rows:,} prediction rows, "
        f"{int(data.n_observed_cell_days)} observed AQUA_M-T positive cell-days "
        f"in {data.n_observed_cells} cells"
    )
    if data.n_missing_probability:
        log(f"  WARNING: {data.n_missing_probability} cell-days have no p_final (shown gray)")
    if data.n_grid_cells_without_predictions:
        log(
            f"  WARNING: {data.n_grid_cells_without_predictions} grid cells have no "
            "predictions on any date (shown gray)"
        )

    selection = get_date_selection(data, date=date, select_metric=select_metric)
    day_index = int(selection["day_index"])
    selected_date = data.dates[day_index]
    top = top_cells(data, day_index, top_k)
    observed = observed_cells(data, day_index)
    source_display = _display_path(predictions_path, grid_path)
    base_title = title or f"{aoi_name} - H3 wildfire detection-risk proxy"
    date_min, date_max = data.dates[0], data.dates[-1]
    subtitle = (
        f"Daily p_final = probability of >=1 AQUA_M-T active-fire detection in the cell-day "
        f"| H3 res 6 | {len(data.h3_cells):,} cells | {len(data.dates)} dates "
        f"({date_min} to {date_max}) | {data.run_label}"
    )
    png_title = f"{base_title} - {selected_date}"
    note = (
        "p_final = probability of >=1 AQUA_M-T active-fire detection in the "
        "cell-day (detection-risk proxy, not ignition or burned area). Observed = "
        "AQUA-M-T positive cell-day (label=1); no detection is not proof of no "
        "fire. Retrospective time slider; no 3D; no basemap."
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"risk_map_{selected_date}.png"
    log(
        f"Selected date: {selected_date} "
        f"({selection['selection_reason']}; "
        f"{selection['selection_metric_text']} = {_fmt_p(selection['selection_value'])})"
    )
    log(
        f"  observed positives: {int(selection['daily']['n_observed'])}; "
        f"top-3: "
        + ", ".join(f"{row['h3_cell']}={_fmt_p(row['p_final'])}" for row in top[:3])
    )

    png_meta = make_static_map(
        data, selection, png_path,
        title=png_title, subtitle=subtitle, top=top,
        source_display=source_display, dpi=dpi,
    )
    log(f"  wrote PNG: {png_path} ({png_meta['bytes'] / 1e6:.2f} MB)")

    html_path = out_dir / "risk_map_time_slider.html"
    html_meta = make_interactive_html(
        data, selection, html_path,
        title=base_title, subtitle=subtitle, source_display=source_display,
        top_k=top_k, note=note,
    )
    log(f"  wrote HTML: {html_path} ({html_meta['bytes'] / 1e6:.2f} MB)")

    manifest_path = out_dir / "map_manifest.json"
    runtime_sec = time.perf_counter() - started
    manifest: dict[str, Any] = {
        "generated_utc": _utc_now(),
        "generator": "scripts/06_predict_and_map.py",
        "runtime_sec": round(runtime_sec, 2),
        "title": base_title,
        "aoi_name": aoi_name,
        "inputs": {
            "predictions": str(predictions_path),
            "predictions_display": source_display,
            "grid": str(grid_path),
            "n_prediction_rows": data.n_prediction_rows,
            "n_grid_cells": len(data.h3_cells),
            "n_dates": len(data.dates),
            "date_min": date_min,
            "date_max": date_max,
            "extra_prediction_cells_dropped": data.n_extra_prediction_cells,
            "grid_cells_without_predictions": data.n_grid_cells_without_predictions,
            "missing_probability_cell_days": data.n_missing_probability,
            "missing_label_values": data.n_missing_label,
            "run_label": data.run_label,
        },
        "probability": {
            "column": "p_final",
            "min": float(np.nanmin(data.p_final)) if np.isfinite(data.p_final).any() else None,
            "max": float(np.nanmax(data.p_final)) if np.isfinite(data.p_final).any() else None,
            "missing": int(data.n_missing_probability),
            "bins": {
                "thresholds": [float(t) for t in COLOR_THRESHOLDS],
                "labels": list(COLOR_LABELS),
                "colors": list(COLOR_HEX),
                "missing_color": MISSING_COLOR,
                "note": "fixed across all dates; bin k is [lower, upper), last bin unbounded above",
            },
        },
        "labels": {
            "column": "label",
            "definition": data.label_definition,
            "observed_positive_cell_days": int(data.n_observed_cell_days),
            "observed_cells": int(data.n_observed_cells),
            "dates_with_observed_positives": int((data.labels.sum(axis=1) > 0).sum()),
        },
        "selection": {
            "date": selected_date,
            "day_index": day_index,
            "selection_metric": selection["selection_metric"],
            "selection_metric_text": selection["selection_metric_text"],
            "selection_value": selection["selection_value"],
            "selection_reason": selection["selection_reason"],
            "user_specified": bool(selection.get("user_specified")),
            "daily": selection["daily"],
            "top_cells": [
                {
                    "rank": row["rank"],
                    "h3_cell": row["h3_cell"],
                    "p_final": row["p_final"],
                    "observed": row["observed"],
                }
                for row in top
            ],
            "observed_cells": [
                {
                    "h3_cell": row["h3_cell"],
                    "p_final": row["p_final"],
                    "cell_index": row["cell_index"],
                }
                for row in observed
            ],
        },
        "outputs": {
            "png": png_meta,
            "html": html_meta,
            "manifest": str(manifest_path),
        },
        "notes": [
            "p_final is a detection-risk proxy, not an ignition or burned-area probability.",
            "Observed fire = AQUA_M-T positive cell-day (label=1); reference-like labels.",
            "The HTML embeds all dates; p_final is rounded to 5 decimals and coordinates to 5 decimals.",
            "Leaflet 1.9.4 is loaded from unpkg.com; the rest of the HTML is self-contained.",
            "No basemap (tiles) is used; PNG and HTML share the same fixed probability bins.",
            "Time slider is retrospective; no 3D or forecasting UI is included.",
        ],
    }
    with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
        # ASCII-escaped JSON keeps the non-ASCII Windows paths valid and readable
        # in any JSON parser regardless of the local console/tool encoding.
        json.dump(manifest, fh, indent=2, ensure_ascii=True, default=str)
        fh.write("\n")

    log(f"  wrote manifest: {manifest_path}")
    log(f"Done in {runtime_sec:.1f}s")
    manifest["outputs"]["manifest"] = str(manifest_path)
    return manifest


def format_manifest_summary(manifest: dict[str, Any]) -> str:
    """Short CLI summary for a completed map build."""
    sel = manifest["selection"]
    outputs = manifest["outputs"]
    lines = [
        "=== Map build summary ===",
        f"selected date: {sel['date']} ({sel['selection_reason']})",
        f"selection metric: {sel['selection_metric']} = {_fmt_p(sel['selection_value'])}",
        f"observed positives on date: {int(sel['daily']['n_observed'])}",
        f"top-3 cells: " + ", ".join(
            f"{row['h3_cell']}={_fmt_p(row['p_final'])}" for row in sel["top_cells"][:3]
        ),
        f"PNG:  {outputs['png']['path']} ({outputs['png']['bytes'] / 1e6:.2f} MB)",
        f"HTML: {outputs['html']['path']} ({outputs['html']['bytes'] / 1e6:.2f} MB)",
        f"manifest: {outputs['manifest']}",
    ]
    return "\n".join(lines)
