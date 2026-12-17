"""Build the cell-day fire-history features and the model feature store."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h3
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import haversine_distances

from .grid import load_or_build_cells


def _fire_cell_day_path(cfg: dict[str, Any], table: str | None = None) -> Path:
    """Resolve the fire cell-day table declared in the config."""
    default = "data/processed/fire_cell_day_ref.parquet"
    raw = table or cfg.get("labels", {}).get("primary_table", default)
    path = Path(raw)
    return path if path.is_absolute() else Path(cfg["paths"]["root"]) / path


def _cell_index(cells: pd.DataFrame) -> tuple[dict[str, int], np.ndarray]:
    cell_ids = cells["h3_cell"].tolist()
    return {cell: i for i, cell in enumerate(cell_ids)}, cells[["lat", "lon"]].to_numpy(dtype=float)


def _build_fire_matrices(
    cfg: dict[str, Any],
    cells: pd.DataFrame,
    fire_cell_day: pd.DataFrame,
    dates: pd.DatetimeIndex,
    cell_to_idx: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Return dense daily matrices of detection counts and FRP sums."""
    n_days, n_cells = len(dates), len(cells)
    counts = np.zeros((n_days, n_cells), dtype=np.int32)
    frp = np.zeros((n_days, n_cells), dtype=np.float32)

    fire = fire_cell_day.copy()
    fire["local_date"] = pd.to_datetime(fire["local_date"]).dt.normalize()
    fire = fire[fire["h3_cell"].isin(cell_to_idx)]
    if fire.empty:
        raise RuntimeError("No fire detections in the H3 cell set; check the fire ingestion output.")

    fire["row"] = (fire["local_date"] - dates[0]).dt.days.to_numpy()
    fire["cell_idx"] = fire["h3_cell"].map(cell_to_idx).to_numpy()
    fire = fire[(fire["row"] >= 0) & (fire["row"] < n_days)]
    if "n_detections" in fire:
        counts[fire["row"].to_numpy(), fire["cell_idx"].to_numpy()] = fire["n_detections"].to_numpy(dtype=np.int32)
    else:
        counts[fire["row"].to_numpy(), fire["cell_idx"].to_numpy()] = 1
    if "frp_sum" in fire:
        frp[fire["row"].to_numpy(), fire["cell_idx"].to_numpy()] = fire["frp_sum"].to_numpy(dtype=np.float32)
    return counts, frp


def _add_oxygen_proxy(df: pd.DataFrame) -> pd.DataFrame:
    """Add the altitude-derived oxygen-partial-pressure proxy if elevation exists.

    Near sea level this feature is almost constant; it is included because the
    project brief asks for altitude/oxygen variables, but its importance will be
    reported honestly. The barometric formula uses the mean elevation of a cell.
    """
    if any(("oxygen" in c.lower() or "partial_pressure" in c.lower()) for c in df.columns):
        return df
    candidates = [c for c in df.columns if "elev" in c.lower()]
    if not candidates:
        return df
    elev_col = candidates[0]
    elevation = df[elev_col].astype(float).clip(lower=0.0)
    pressure_pa = 101325.0 * (1.0 - 2.25577e-5 * elevation) ** 5.25588
    df["o2_partial_pressure_pa"] = 0.2095 * pressure_pa
    return df


def _window_sum(matrix: np.ndarray, target_indices: np.ndarray, window: int) -> np.ndarray:
    """Sum rows in [target-window, target) for each target row index.

    ``target_indices`` are row positions of the target days. Counts on the
    target day itself are therefore excluded.
    """
    cumulative = np.vstack([np.zeros((1, matrix.shape[1]), dtype=matrix.dtype), np.cumsum(matrix, axis=0)])
    start = np.maximum(target_indices - window, 0)
    return cumulative[target_indices] - cumulative[start]


def _neighbor_matrix(cells: pd.DataFrame, cell_to_idx: dict[str, int]) -> sparse.csr_matrix:
    rows, cols = [], []
    for j, cell in enumerate(cells["h3_cell"]):
        for neighbor in h3.grid_disk(cell, 1):
            i = cell_to_idx.get(neighbor)
            if i is not None and i != j:
                rows.append(j)
                cols.append(i)
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(cells), len(cells)))


def build_fire_history(cfg: dict[str, Any]) -> pd.DataFrame:
    """Create fire-history features for each target cell-day.

    All history features at a target day d use detections strictly before d.
    That is essential to avoid target leakage.
    """
    cells = load_or_build_cells(cfg)
    fire_cell_day = pd.read_parquet(_fire_cell_day_path(cfg))
    cell_to_idx, coords = _cell_index(cells)
    cell_ids = cells["h3_cell"].tolist()

    history_start = pd.Timestamp(cfg["time"]["history_start"])
    target_start = pd.Timestamp(cfg["time"]["train_start"])
    target_end = pd.Timestamp(cfg["time"]["test_end"])
    dates = pd.date_range(history_start, target_end, freq="D")
    target_indices = np.where(dates >= target_start)[0]
    target_dates = dates[target_indices]

    counts, frp = _build_fire_matrices(cfg, cells, fire_cell_day, dates, cell_to_idx)
    n_days, n_cells = counts.shape
    adjacency = _neighbor_matrix(cells, cell_to_idx)
    neighbor_counts = adjacency.dot(counts.T).T.astype(np.float32)
    fire_rows = np.where(counts > 0, np.arange(n_days)[:, None], -1)
    last_fire = np.maximum.accumulate(fire_rows, axis=0)
    previous_last_fire = np.vstack([np.full((1, n_cells), -1), last_fire[:-1]])
    days_since = target_indices[:, None] - previous_last_fire[target_indices]
    days_since = np.where(previous_last_fire[target_indices] < 0, 9999, days_since).astype(np.float32)

    # Fire-episode proxies. True ignition points are unavailable in the open
    # active-fire files, so a new episode is represented by a cell-day with
    # fire after at least `gap` fire-free days in that cell.
    gap = int(cfg["features"].get("fire_episode_gap_days", 3))
    has_fire = counts > 0
    prior_fire_any = np.zeros_like(has_fire)
    for lag in range(1, gap + 1):
        prior_fire_any[lag:] |= has_fire[:-lag]
    episode_start = has_fire & ~prior_fire_any
    episode_starts = episode_start.astype(np.int32)
    neighbor_episode_starts = adjacency.dot(episode_starts.T).T.astype(np.float32)
    episode_rows = np.where(episode_start, np.arange(n_days)[:, None], -1)
    last_episode_start = np.maximum.accumulate(episode_rows, axis=0)
    previous_episode_start = np.vstack([np.full((1, n_cells), -1), last_episode_start[:-1]])
    days_since_episode = target_indices[:, None] - previous_episode_start[target_indices]
    days_since_episode = np.where(
        previous_episode_start[target_indices] < 0, 9999, days_since_episode
    ).astype(np.float32)

    # Pairwise cell-centroid distances in km; used for distance to the nearest
    # fire-affected cell in the previous 30 days, and to the nearest episode
    # start cell in the previous 30 days.
    rad = np.deg2rad(coords)
    pairwise_km = haversine_distances(rad).astype(np.float32) * 6371.0
    distance = np.full((len(target_indices), n_cells), 100.0, dtype=np.float32)
    distance_episode = np.full((len(target_indices), n_cells), 100.0, dtype=np.float32)
    for j, t in enumerate(target_indices):
        fire_cells = np.flatnonzero(counts[max(t - 30, 0) : t].sum(axis=0) > 0)
        if fire_cells.size:
            distance[j] = pairwise_km[:, fire_cells].min(axis=1)
        start_cells = np.flatnonzero(episode_start[max(t - 30, 0) : t].sum(axis=0) > 0)
        if start_cells.size:
            distance_episode[j] = pairwise_km[:, start_cells].min(axis=1)

    feats = {
        "fh_cell_fire_1d": _window_sum(counts, target_indices, 1).astype(np.float32),
        "fh_cell_fire_3d": _window_sum(counts, target_indices, 3).astype(np.float32),
        "fh_cell_fire_7d": _window_sum(counts, target_indices, 7).astype(np.float32),
        "fh_cell_fire_30d": _window_sum(counts, target_indices, 30).astype(np.float32),
        "fh_cell_fire_365d": _window_sum(counts, target_indices, 365).astype(np.float32),
        "fh_neighbor_fire_1d": _window_sum(neighbor_counts, target_indices, 1).astype(np.float32),
        "fh_neighbor_fire_3d": _window_sum(neighbor_counts, target_indices, 3).astype(np.float32),
        "fh_neighbor_fire_7d": _window_sum(neighbor_counts, target_indices, 7).astype(np.float32),
        "fh_neighbor_fire_30d": _window_sum(neighbor_counts, target_indices, 30).astype(np.float32),
        "fh_neighbor_fire_365d": _window_sum(neighbor_counts, target_indices, 365).astype(np.float32),
        "fh_cell_frp_30d": _window_sum(frp, target_indices, 30).astype(np.float32),
        "fh_cell_frp_365d": _window_sum(frp, target_indices, 365).astype(np.float32),
        "fh_cell_episodes_365d": _window_sum(episode_starts, target_indices, 365).astype(np.float32),
        "fh_neighbor_episodes_365d": _window_sum(neighbor_episode_starts, target_indices, 365).astype(np.float32),
        "fh_days_since_fire": days_since,
        "fh_days_since_episode_start": days_since_episode,
        "fh_dist_nearest_fire_30d_km": distance,
        "fh_dist_nearest_episode_start_30d_km": distance_episode,
    }

    n_target, n_cells = target_indices.size, len(cells)
    out = pd.DataFrame(
        {
            "h3_cell": np.tile(np.array(cell_ids, dtype=object), n_target),
            "local_date": np.repeat(target_dates.strftime("%Y-%m-%d").to_numpy(), n_cells),
        }
    )
    for name, values in feats.items():
        out[name] = values.reshape(-1)
    out_path = Path(cfg["paths"]["interim"]) / "fire_history_cell_day.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    print(f"Wrote {len(out):,} fire-history rows to {out_path}")
    return out


def _spatial_holdout(cells: pd.DataFrame, fraction: float, seed: int) -> pd.Series:
    """Flag a contiguous eastern strip of H3 res-4 parents.

    A random cell split leaves adjacent test cells around training cells. This
    contiguous strip is a more honest (though still coarse) spatial holdout.
    It is prepared for a future spatial-generalisation experiment; the MVP does
    not exclude these cells from training, so it is not a spatial validation.
    """
    parents = cells[["parent_h3_res4", "lon"]].drop_duplicates("parent_h3_res4")
    parent_latlon = {
        parent: h3.cell_to_latlng(parent) for parent in parents["parent_h3_res4"]
    }
    parents["parent_lon"] = parents["parent_h3_res4"].map(lambda p: parent_latlon[p][1])
    parents = parents.sort_values("parent_lon")
    n_holdout = max(1, int(round(len(parents) * fraction)))
    holdout = set(parents["parent_h3_res4"].iloc[-n_holdout:])
    flag = cells["parent_h3_res4"].isin(holdout).astype(bool)
    return pd.Series(flag.to_numpy(), index=cells["h3_cell"])


def build_feature_store(cfg: dict[str, Any]) -> pd.DataFrame:
    """Merge weather, static, fire-history features, labels and splits."""
    cells = load_or_build_cells(cfg)
    base_dates = pd.date_range(cfg["time"]["train_start"], cfg["time"]["test_end"], freq="D")
    base = pd.MultiIndex.from_product(
        [cells["h3_cell"].tolist(), base_dates.strftime("%Y-%m-%d").tolist()],
        names=["h3_cell", "local_date"],
    ).to_frame(index=False)

    weather = pd.read_parquet(Path(cfg["paths"]["processed"]) / "weather_cell_day.parquet")
    weather["local_date"] = pd.to_datetime(weather["local_date"]).dt.strftime("%Y-%m-%d")
    wx_cols = [c for c in weather.columns if c.startswith("wx_")]
    base = base.merge(
        weather[["h3_cell", "local_date", *wx_cols]].drop_duplicates(["h3_cell", "local_date"]),
        on=["h3_cell", "local_date"], how="left", validate="one_to_one",
    )

    static_path = Path(cfg["paths"]["processed"]) / "static_features.parquet"
    if static_path.exists():
        static = pd.read_parquet(static_path)
        # Keep the join key and numeric feature columns only. String/identifier
        # fields such as the dominant-class label cannot be model inputs.
        keep_key = static[["h3_cell"]].copy()
        numeric = static.select_dtypes(include=[np.number, "bool"]).copy()
        numeric = numeric.drop(columns=[c for c in ["lc_dominant_code"] if c in numeric.columns])
        static = pd.concat([keep_key, numeric], axis=1)
        base = base.merge(static.drop_duplicates("h3_cell"), on="h3_cell", how="left", validate="many_to_one")
    else:
        print("Static features not found yet; feature store will omit them.")

    fire_hist_path = Path(cfg["paths"]["interim"]) / "fire_history_cell_day.parquet"
    if fire_hist_path.exists():
        fire_hist = pd.read_parquet(fire_hist_path)
        base = base.merge(fire_hist, on=["h3_cell", "local_date"], how="left", validate="one_to_one")
    else:
        base = base.merge(build_fire_history(cfg), on=["h3_cell", "local_date"], how="left", validate="one_to_one")

    fire_cell_day = pd.read_parquet(_fire_cell_day_path(cfg))
    fire_cell_day["local_date"] = pd.to_datetime(fire_cell_day["local_date"]).dt.strftime("%Y-%m-%d")
    pos = fire_cell_day[["h3_cell", "local_date", "n_detections"]].copy()
    pos["label"] = 1
    base = base.merge(pos[["h3_cell", "local_date", "label"]], on=["h3_cell", "local_date"], how="left")
    base["label"] = base["label"].fillna(0).astype("int8")

    date = pd.to_datetime(base["local_date"])
    split = np.select(
        [
            (date >= cfg["time"]["train_start"]) & (date <= cfg["time"]["train_end"]),
            (date >= cfg["time"]["calibration_start"]) & (date <= cfg["time"]["calibration_end"]),
            (date >= cfg["time"]["test_start"]) & (date <= cfg["time"]["test_end"]),
        ],
        ["train", "calibration", "test"],
        default="unused",
    )
    base["split"] = split
    base["is_spatial_holdout"] = base["h3_cell"].map(
        _spatial_holdout(cells, cfg["split"]["spatial_holdout_fraction"], cfg["split"]["random_seed"])
    ).astype(bool)
    base = _add_oxygen_proxy(base)

    out_path = Path(cfg["paths"]["processed"]) / "feature_store.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base.to_parquet(out_path, index=False)
    print(f"Wrote feature store: {len(base):,} rows, {base.shape[1]} columns -> {out_path}")
    print("Splits:\n", base["split"].value_counts().to_string())
    print("Positive rate:", float(base["label"].mean()))
    return base
