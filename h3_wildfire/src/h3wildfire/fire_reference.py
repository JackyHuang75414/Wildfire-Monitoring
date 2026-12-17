"""Derive reference-satellite fire labels from the all-satellite ingestion.

INPE's Brasil_sat_ref product is a consistent reference-satellite series. In
2020 its cell-day positives in the pilot AOI overlap almost exactly with the
AQUA_M-T rows of the all-satellite product (99%+), while AQUA_M-T retains FRP.
This module therefore creates a primary reference-like label table by filtering
the all-satellite table to AQUA_M-T. The original all-satellite tables are kept
for a sensor-mix sensitivity check.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def build_reference_labels(cfg: dict[str, Any], satellite: str | None = None) -> dict[str, Any]:
    satellite = satellite or cfg["labels"].get("reference_satellite", "AQUA_M-T")
    processed = Path(cfg["paths"]["processed"])
    interim = Path(cfg["paths"]["interim"])
    points = pd.read_parquet(interim / "fire_points.parquet")
    ref = points[points["satellite"] == satellite].copy()
    if ref.empty:
        raise RuntimeError(f"No detections found for reference satellite {satellite}")
    ref_path = interim / "fire_points_ref.parquet"
    ref.to_parquet(ref_path, index=False)

    ref["local_time"] = pd.to_datetime(ref["local_time"], utc=True).dt.tz_convert(cfg["time"]["timezone"])
    valid = ref["frp"].notna() & (ref["frp"] > 0)
    ref["frp_valid"] = ref["frp"].where(valid)
    grouped = ref.groupby(["h3_cell", "local_date"], sort=True)
    cd = grouped.agg(
        n_detections=("frp", "size"),
        n_frp_valid=("frp_valid", "count"),
        frp_sum=("frp_valid", "sum"),
        frp_max=("frp_valid", "max"),
        frp_mean=("frp_valid", "mean"),
        first_detection_local=("local_time", "min"),
        last_detection_local=("local_time", "max"),
    ).reset_index()
    # Match the all-satellite table convention: frp_sum is 0.0 when no
    # valid FRP-bearing detection exists, so dense cumulative FRP histories
    # never propagate NaNs.
    cd["frp_sum"] = cd["frp_sum"].fillna(0.0)
    cd["n_satellites"] = 1
    cd["satellites"] = satellite
    # Keep a stable column order similar to the all-satellite cell-day table.
    cd = cd[
        [
            "h3_cell", "local_date", "n_detections", "n_frp_valid", "frp_sum", "frp_max",
            "frp_mean", "n_satellites", "satellites", "first_detection_local", "last_detection_local",
        ]
    ]
    out_path = processed / "fire_cell_day_ref.parquet"
    cd.to_parquet(out_path, index=False)
    summary = {
        "satellite": satellite,
        "points": int(len(ref)),
        "cell_days": int(len(cd)),
        "by_year": {
            str(int(year)): int(count)
            for year, count in pd.to_datetime(cd["local_date"]).dt.year.value_counts().sort_index().items()
        },
        "unique_cells": int(cd["h3_cell"].nunique()),
        "note": (
            "Reference-like labels: AQUA_M-T rows from focos_br_todos-sats. "
            "INPE Brasil_sat_ref cell-day overlap: 2019 849/850, 2020 3013/3043, "
            "2021 355/361, 2022 119/120, 2023 730/735, 2024 903/906 in the pilot AOI."
        ),
    }
    (processed / "fire_cell_day_ref_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary
