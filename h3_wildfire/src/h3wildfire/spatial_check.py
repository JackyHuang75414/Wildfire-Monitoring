"""Spatial block holdout check for the H3 MVP.

Base specialists and the meta combiner are trained without the contiguous
eastern-strip cells flagged by ``is_spatial_holdout``. Those cells are then
scored as an unseen spatial block in 2023/2024. This is a single, coarse block
holdout, not full spatial cross-validation; the 0.25-degree weather grid is
shared between the held-out strip and training cells.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from .modeling import (
    _climatology_predictions,
    _fit_meta,
    _lgbm,
    _persistence_predictions,
    _ranking_by_day,
    evaluate,
)


def run_spatial_check(cfg: dict[str, Any]) -> dict[str, Any]:
    artifacts = Path(cfg["paths"]["artifacts"])
    store = pd.read_parquet(Path(cfg["paths"]["processed"]) / "feature_store.parquet")
    groups = json.loads((artifacts / "feature_groups.json").read_text(encoding="utf-8"))
    hold_flag = store["is_spatial_holdout"].astype(bool)
    train = store[(store["split"] == "train") & ~hold_flag].copy()
    cal = store[(store["split"] == "calibration") & ~hold_flag].copy()
    cal_hold = store[(store["split"] == "calibration") & hold_flag].copy()
    test = store[(store["split"] == "test") & ~hold_flag].copy()
    test_hold = store[(store["split"] == "test") & hold_flag].copy()

    y_train = train["label"].to_numpy()
    y_cal = cal["label"].to_numpy()
    y_test = test["label"].to_numpy()
    y_test_hold = test_hold["label"].to_numpy()
    y_cal_hold = cal_hold["label"].to_numpy()

    print("Spatial holdout rows:", len(train), len(cal), len(cal_hold), len(test), len(test_hold))
    print("Holdout positives 2023/2024:", int(y_cal_hold.sum()), int(y_test_hold.sum()))

    names = list(groups)
    cal_probs: dict[str, np.ndarray] = {}
    test_probs: dict[str, np.ndarray] = {}
    hold23_probs: dict[str, np.ndarray] = {}
    hold24_probs: dict[str, np.ndarray] = {}
    spec_metrics: dict[str, Any] = {}
    for name, features in groups.items():
        model = _lgbm()
        model.fit(train[features], y_train)
        p_cal = model.predict_proba(cal[features])[:, 1]
        p_test = model.predict_proba(test[features])[:, 1]
        p_23 = model.predict_proba(cal_hold[features])[:, 1]
        p_24 = model.predict_proba(test_hold[features])[:, 1]
        cal_probs[name], test_probs[name] = p_cal, p_test
        hold23_probs[name], hold24_probs[name] = p_23, p_24
        spec_metrics[name] = {
            "test_seen_2024": evaluate(y_test, p_test),
            "holdout_2024": evaluate(y_test_hold, p_24),
            "holdout_2023": evaluate(y_cal_hold, p_23),
        }
        print(f"  {name}: holdout 2024 PR-AUC={spec_metrics[name]['holdout_2024']['pr_auc']:.4f}")

    X_cal = logit(np.clip(np.column_stack([cal_probs[n] for n in names]), 1e-7, 1 - 1e-7))
    X_hold23 = logit(np.clip(np.column_stack([hold23_probs[n] for n in names]), 1e-7, 1 - 1e-7))
    X_hold24 = logit(np.clip(np.column_stack([hold24_probs[n] for n in names]), 1e-7, 1 - 1e-7))
    X_test = logit(np.clip(np.column_stack([test_probs[n] for n in names]), 1e-7, 1 - 1e-7))
    intercept, weights = _fit_meta(X_cal, y_cal)
    p_hold23 = expit(intercept + X_hold23 @ weights)
    p_hold24 = expit(intercept + X_hold24 @ weights)
    p_test = expit(intercept + X_test @ weights)
    y_hold_pooled = np.concatenate([y_cal_hold, y_test_hold])
    p_hold_pooled = np.concatenate([p_hold23, p_hold24])

    all_features = sorted({f for flist in groups.values() for f in flist})
    baseline = _lgbm()
    baseline.fit(train[all_features], y_train)
    b_cal = baseline.predict_proba(cal[all_features])[:, 1]
    b_hold23 = baseline.predict_proba(cal_hold[all_features])[:, 1]
    b_hold24 = baseline.predict_proba(test_hold[all_features])[:, 1]
    b_test = baseline.predict_proba(test[all_features])[:, 1]

    p_clim_hold23 = _climatology_predictions(train, cal_hold)
    p_clim_hold24 = _climatology_predictions(train, test_hold)
    p_persist_hold23 = _persistence_predictions(train, cal_hold)
    p_persist_hold24 = _persistence_predictions(train, test_hold)
    p_clim_test = _climatology_predictions(train, test)
    p_persist_test = _persistence_predictions(train, test)

    grid_path = Path(cfg["paths"]["grid"]) / f"{cfg['aoi']['name']}_res{cfg['h3']['resolution']}_cells.parquet"
    grid = gpd.read_parquet(grid_path)
    holdout_cells = test_hold["h3_cell"].unique().tolist()
    area_km2 = None
    parent_count = None
    if len(holdout_cells):
        g = grid[grid["h3_cell"].isin(holdout_cells)].to_crs(32721)
        area_km2 = float(g.area.sum() / 1e6)
        parent_count = int(g["parent_h3_res4"].nunique())

    out: dict[str, Any] = {
        "description": "Contiguous eastern-strip spatial block holdout. Base specialists and meta are trained without holdout cells; weather grid is shared.",
        "holdout": {
            "cells": len(holdout_cells),
            "parent_res4_cells": parent_count,
            "area_km2": area_km2,
            "fraction_of_aoi_cells": len(holdout_cells) / grid["h3_cell"].nunique(),
            "train_rows": len(train),
            "calibration_rows": len(cal),
            "test_seen_rows": len(test),
            "holdout_2023_rows": len(cal_hold),
            "holdout_2024_rows": len(test_hold),
            "holdout_2023_positives": int(y_cal_hold.sum()),
            "holdout_2024_positives": int(y_test_hold.sum()),
        },
        "meta": {
            "weights": {n: float(w) for n, w in zip(names, weights)},
            "intercept": intercept,
            "holdout_2023": evaluate(y_cal_hold, p_hold23),
            "holdout_2024": evaluate(y_test_hold, p_hold24),
            "holdout_pooled_2023_2024": evaluate(y_hold_pooled, p_hold_pooled),
            "seen_2024": evaluate(y_test, p_test),
            "holdout_2024_per_day_ranking": _ranking_by_day(test_hold, y_test_hold, p_hold24),
            "holdout_pooled_per_day_ranking": _ranking_by_day(
                pd.concat([cal_hold, test_hold], ignore_index=True),
                y_hold_pooled,
                p_hold_pooled,
            ),
        },
        "single_all_features_baseline": {
            "holdout_2023": evaluate(y_cal_hold, b_hold23),
            "holdout_2024": evaluate(y_test_hold, b_hold24),
            "holdout_pooled_2023_2024": evaluate(
                y_hold_pooled, np.concatenate([b_hold23, b_hold24])
            ),
            "seen_2024": evaluate(y_test, b_test),
        },
        "persistence_baseline": {
            "holdout_2024": evaluate(y_test_hold, p_persist_hold24),
            "seen_2024": evaluate(y_test, p_persist_test),
        },
        "climatology_baseline": {
            "holdout_2024": evaluate(y_test_hold, p_clim_hold24),
            "seen_2024": evaluate(y_test, p_clim_test),
        },
        "specialists": spec_metrics,
    }
    (artifacts / "spatial_validation.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(
        {
            "meta_holdout_2024": out["meta"]["holdout_2024"],
            "meta_seen_2024": out["meta"]["seen_2024"],
            "baseline_holdout_2024": out["single_all_features_baseline"]["holdout_2024"],
        },
        indent=2,
    ))
    print(f"Wrote {artifacts / 'spatial_validation.json'}")
    return out
