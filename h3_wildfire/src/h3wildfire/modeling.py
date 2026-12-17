"""Train small specialist models, baselines, and a non-negative meta combiner.

The first MVP uses fixed small LightGBM settings. No validation split is used
for hyperparameter selection, so the 2023 calibration year is not reused for
base-model selection. Specialist probabilities are used as raw ranking scores;
the final probability is produced by a non-negative logistic combination of
their logits fitted on 2023 (the "calibration" split) and evaluated on 2024.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

# Primary feature-group patterns. Static groups receive a small shared dynamic
# context below, otherwise they would be constant across days for each cell.
GROUP_PATTERNS = {
    "weather": [r"^wx_(temp|rh|rain|season|dry)"],
    "wind": [r"^wx_wind", r"oxygen", r"o2_", r"partial_pressure"],
    "fire_history": [r"^fh_"],
    "road": [r"road"],
    "terrain": [r"^dem_", r"^elev", r"^slope", r"^aspect", r"^tpi", r"^terrain"],
    "settlement": [r"builtup", r"built_up", r"settlement", r"place", r"^pop", r"^urban"],
    "fuel": [r"^wc_", r"^lc_", r"^landcover", r"^fuel", r"^canopy"],
}

DYNAMIC_CONTEXT = {
    "road": ["wx_wind_speed_mean", "wx_wind_u_mean", "wx_wind_v_mean",
             "wx_rain_30d_sum", "wx_season_sin", "wx_season_cos"],
    "terrain": ["wx_temp_mean", "wx_rh_mean", "wx_wind_speed_mean",
                "wx_wind_u_mean", "wx_wind_v_mean", "wx_rain_30d_sum",
                "wx_season_sin", "wx_season_cos"],
    "settlement": ["wx_temp_mean", "wx_rh_mean", "wx_rain_30d_sum",
                   "wx_season_sin", "wx_season_cos"],
    "fuel": ["wx_temp_mean", "wx_rh_mean", "wx_rain_30d_sum",
             "wx_season_sin", "wx_season_cos"],
}

EXCLUDE = {"label", "split", "h3_cell", "local_date", "is_spatial_holdout",
           "lat", "lon", "geometry", "h3_res", "parent_h3_res4",
           "lc_valid_frac", "terrain_valid_frac"}


def infer_feature_groups(columns: list[str]) -> dict[str, list[str]]:
    cols = [c for c in columns if c not in EXCLUDE]
    groups: dict[str, list[str]] = {}
    for group, patterns in GROUP_PATTERNS.items():
        groups[group] = [c for c in cols if any(re.search(p, c) for p in patterns)]

    # Built-up land should be a settlement feature, not a fuel class.
    groups["settlement"] = [c for c in groups["settlement"] if c not in groups["terrain"]]
    groups["fuel"] = [
        c for c in groups["fuel"]
        if not any(k in c.lower() for k in ("built", "urban", "settlement", "place"))
    ]
    groups["road"] = [c for c in groups["road"] if c not in groups["terrain"]]

    # Terrain owns elevation; the wind model also needs altitude for the
    # altitude/oxygen context, so this overlap is intentional and documented.
    elevation_cols = [c for c in cols if "elev" in c.lower()]
    groups["wind"] = sorted(set(groups["wind"] + elevation_cols))
    groups["weather"] = [c for c in groups["weather"] if c not in groups["wind"]]

    # Dynamic conditioning for otherwise static specialists.
    for group, context in DYNAMIC_CONTEXT.items():
        if group in groups:
            groups[group] = sorted(set(groups[group] + [c for c in context if c in cols]))

    # Any unassigned feature is kept rather than silently dropped. This is
    # mostly useful while static-feature column names are still evolving.
    used = {c for values in groups.values() for c in values}
    remaining = [c for c in cols if c not in used and c not in EXCLUDE]
    if remaining:
        groups.setdefault("fuel", [])
        groups["fuel"] = sorted(set(groups["fuel"] + remaining))
    return {k: v for k, v in groups.items() if v}


def _lgbm() -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=15,
        max_depth=3,
        min_child_samples=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        n_jobs=-1,
        random_state=0,
        verbose=-1,
    )


def _fit_meta(X_logit: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Fit non-negative weights on logits; intercept gives final calibration."""
    n, k = X_logit.shape

    def objective(theta: np.ndarray) -> float:
        intercept = theta[0]
        weights = theta[1:]
        eta = intercept + X_logit @ weights
        loss = np.mean(np.logaddexp(0.0, eta) - y * eta)
        return float(loss + 1e-5 * np.sum(weights**2))

    bounds = [(-10.0, 10.0)] + [(0.0, 5.0)] * k
    x0 = np.r_[0.0, np.ones(k) / k]
    result = minimize(objective, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
    if not result.success:
        print("Meta optimisation warning:", result.message)
    return float(result.x[0]), result.x[1:]


def evaluate(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    top_n = max(1, int(0.10 * len(p)))
    order = np.argsort(p)[::-1][:top_n]
    base = y.mean()
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "base_rate": float(base),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))),
        "top10_precision": float(y[order].mean()),
        "top10_recall": float(y[order].sum() / max(y.sum(), 1)),
        "top10_lift": float(y[order].mean() / base) if base > 0 else float("nan"),
    }


def _climatology_predictions(train: pd.DataFrame, target: pd.DataFrame, alpha: float = 50.0) -> np.ndarray:
    """Cell × month historical rate with Bayesian smoothing; train years only."""
    global_rate = float(train["label"].mean())
    tr = train[["h3_cell", "local_date", "label"]].copy()
    tr["month"] = pd.to_datetime(tr["local_date"]).dt.month
    tg = target[["h3_cell", "local_date"]].copy()
    tg["month"] = pd.to_datetime(tg["local_date"]).dt.month
    cm = tr.groupby(["h3_cell", "month"])["label"].agg(["sum", "count"]).reset_index()
    cm["p_cm"] = (cm["sum"] + alpha * global_rate) / (cm["count"] + alpha)
    cell = tr.groupby("h3_cell")["label"].agg(["sum", "count"]).reset_index()
    cell["p_cell"] = (cell["sum"] + alpha * global_rate) / (cell["count"] + alpha)
    out = tg.merge(cm[["h3_cell", "month", "p_cm"]], on=["h3_cell", "month"], how="left")
    out = out.merge(cell[["h3_cell", "p_cell"]], on="h3_cell", how="left")
    out["p_climatology"] = out["p_cm"].fillna(out["p_cell"]).fillna(global_rate)
    return out["p_climatology"].to_numpy(dtype=float)


def _persistence_predictions(train: pd.DataFrame, target: pd.DataFrame) -> np.ndarray:
    features = [c for c in (
        "fh_cell_fire_1d", "fh_neighbor_fire_1d",
        "fh_cell_fire_3d", "fh_neighbor_fire_3d",
    ) if c in train.columns]
    if not features:
        return np.full(len(target), float(train["label"].mean()))
    clf = LogisticRegression(C=1.0, max_iter=500)
    clf.fit(train[features], train["label"])
    return clf.predict_proba(target[features])[:, 1]


def _ranking_by_day(target: pd.DataFrame, y: np.ndarray, p: np.ndarray, ks=(5, 10, 20)) -> dict[str, float]:
    tmp = target[["local_date"]].copy()
    tmp["y"] = np.asarray(y).astype(int)
    tmp["p"] = np.asarray(p, dtype=float)
    rows: list[dict[str, float]] = []
    for _, group in tmp.groupby("local_date"):
        positives = int(group["y"].sum())
        if positives == 0:
            continue
        order = np.argsort(-group["p"].to_numpy())
        yy = group["y"].to_numpy()[order]
        row = {"positives": positives}
        for k in ks:
            kk = min(k, len(yy))
            row[f"precision@{k}"] = float(yy[:kk].mean())
            row[f"recall@{k}"] = float(yy[:kk].sum() / positives)
        rows.append(row)
    if not rows:
        return {"days_with_fire": 0}
    df = pd.DataFrame(rows)
    return {
        "days_with_fire": int(len(df)),
        **{f"mean_{c}": float(df[c].mean()) for c in df.columns if c != "positives"},
    }


def _shap_summary(model: lgb.LGBMClassifier, X: pd.DataFrame, n: int = 5000, seed: int = 0) -> list[dict[str, Any]]:
    """Mean signed/absolute TreeSHAP contributions on a random test sample.

    Signs are log-odds directions within the specialist's own model, not causal
    effects. Shared context columns can absorb part of a domain signal.
    """
    if len(X) > n:
        X = X.sample(n=n, random_state=seed)
    contrib = model.booster_.predict(X, pred_contrib=True)
    shap = np.asarray(contrib)[:, :-1]
    summary = pd.DataFrame(
        {
            "feature": X.columns,
            "mean_abs_shap": np.abs(shap).mean(axis=0),
            "mean_signed_shap": shap.mean(axis=0),
            "sample_n": len(X),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    records = summary.head(10).to_dict("records")
    for row in records:
        row["mean_abs_shap"] = float(row["mean_abs_shap"])
        row["mean_signed_shap"] = float(row["mean_signed_shap"])
        row["sample_n"] = int(row["sample_n"])
    return records


def _subset_metrics(df: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    date = pd.to_datetime(df["local_date"])
    prior = (
        df.get("fh_cell_fire_3d", pd.Series(0, index=df.index)).fillna(0)
        + df.get("fh_neighbor_fire_3d", pd.Series(0, index=df.index)).fillna(0)
    ) > 0
    season = date.dt.month.isin([7, 8, 9, 10, 11])
    out: dict[str, Any] = {}
    for name, mask in {
        "fire_season_jul_nov": season.to_numpy(),
        "outside_fire_season": (~season).to_numpy(),
        "new_or_unburned_3d": (~prior).to_numpy(),
        "continuation_3d": prior.to_numpy(),
    }.items():
        if mask.sum() and np.asarray(y)[mask].sum() > 0:
            out[name] = evaluate(np.asarray(y)[mask], np.asarray(p)[mask])
    return out


def train_all(cfg: dict[str, Any]) -> dict[str, Any]:
    artifact_dir = Path(cfg["paths"]["artifacts"])
    model_dir = artifact_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    store = pd.read_parquet(Path(cfg["paths"]["processed"]) / "feature_store.parquet")
    train = store[store["split"] == "train"].copy()
    cal = store[store["split"] == "calibration"].copy()
    test = store[store["split"] == "test"].copy()
    y_train = train["label"].to_numpy()
    y_cal = cal["label"].to_numpy()
    y_test = test["label"].to_numpy()
    print("Train/cal/test rows:", len(train), len(cal), len(test))
    print("Positive rates:", float(y_train.mean()), float(y_cal.mean()), float(y_test.mean()))

    groups = infer_feature_groups(store.columns.tolist())
    # Drop constant columns (e.g. all-zero snow/mangrove classes) after the
    # training split is known; they carry no information for any model.
    constant = {c for c in train.columns if c not in EXCLUDE and train[c].nunique(dropna=True) <= 1}
    if constant:
        print("Dropping constant features:", sorted(constant))
    groups = {k: [c for c in v if c not in constant] for k, v in groups.items()}
    groups = {k: v for k, v in groups.items() if v}
    (artifact_dir / "feature_groups.json").write_text(
        json.dumps(groups, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Feature groups:", {k: len(v) for k, v in groups.items()})

    raw_cal: dict[str, np.ndarray] = {}
    raw_test: dict[str, np.ndarray] = {}
    metrics: dict[str, Any] = {
        "specialists": {},
        "splits": {"train": len(train), "cal": len(cal), "test": len(test)},
        "notes": {
            "label": "INPE active-fire detection in cell during target local day (proxy)",
            "hyperparameters": "fixed; not selected on 2023",
            "specialist_probabilities": "raw LightGBM probabilities; final meta is calibrated on 2023",
        },
    }

    for name, features in groups.items():
        print(f"Training specialist: {name} ({len(features)} features)")
        model = _lgbm()
        model.fit(train[features], y_train)
        p_cal = model.predict_proba(cal[features])[:, 1]
        p_test = model.predict_proba(test[features])[:, 1]
        raw_cal[name], raw_test[name] = p_cal, p_test
        joblib.dump({"model": model, "features": features}, model_dir / f"{name}.joblib")
        metrics["specialists"][name] = {
            "features": features,
            "calibration": evaluate(y_cal, p_cal),
            "test": evaluate(y_test, p_test),
            "test_by_season": _subset_metrics(test, y_test, p_test),
            "top_shap": _shap_summary(model, test[features]),
        }
        print(f"  test PR-AUC={metrics['specialists'][name]['test']['pr_auc']:.4f} "
              f"ROC-AUC={metrics['specialists'][name]['test']['roc_auc']:.4f}")

    names = list(groups)
    X_cal = logit(np.clip(np.column_stack([raw_cal[n] for n in names]), 1e-7, 1 - 1e-7))
    X_test = logit(np.clip(np.column_stack([raw_test[n] for n in names]), 1e-7, 1 - 1e-7))
    intercept, weights = _fit_meta(X_cal, y_cal)
    p_cal_meta = expit(intercept + X_cal @ weights)
    p_test_meta = expit(intercept + X_test @ weights)

    p_cal_avg = np.column_stack([raw_cal[n] for n in names]).mean(axis=1)
    p_test_avg = np.column_stack([raw_test[n] for n in names]).mean(axis=1)

    all_features = sorted({f for flist in groups.values() for f in flist})
    baseline = _lgbm()
    print(f"Training all-feature LightGBM baseline ({len(all_features)} features)")
    baseline.fit(train[all_features], y_train)
    p_test_all = baseline.predict_proba(test[all_features])[:, 1]
    p_cal_all = baseline.predict_proba(cal[all_features])[:, 1]
    joblib.dump({"model": baseline, "features": all_features}, model_dir / "baseline_all_features.joblib")

    p_test_clim = _climatology_predictions(train, test)
    p_cal_clim = _climatology_predictions(train, cal)
    p_test_persist = _persistence_predictions(train, test)
    p_cal_persist = _persistence_predictions(train, cal)

    # A weather+wind-only combined baseline.
    ww_features = sorted(set(groups.get("weather", []) + groups.get("wind", [])))
    p_test_weather_wind = None
    if ww_features:
        ww = _lgbm()
        ww.fit(train[ww_features], y_train)
        p_test_weather_wind = ww.predict_proba(test[ww_features])[:, 1]
        joblib.dump({"model": ww, "features": ww_features}, model_dir / "baseline_weather_wind.joblib")

    metrics["meta"] = {
        "weights": {n: float(w) for n, w in zip(names, weights)},
        "normalized_weights": {n: float(w / weights.sum()) if weights.sum() > 0 else None
                               for n, w in zip(names, weights)},
        "intercept": intercept,
        "calibration": evaluate(y_cal, p_cal_meta),
        "test": evaluate(y_test, p_test_meta),
        "test_by_season": _subset_metrics(test, y_test, p_test_meta),
        "test_per_day_ranking": _ranking_by_day(test, y_test, p_test_meta),
    }
    metrics["equal_average"] = {
        "calibration": evaluate(y_cal, p_cal_avg),
        "test": evaluate(y_test, p_test_avg),
    }
    metrics["single_all_features_baseline"] = {
        "calibration": evaluate(y_cal, p_cal_all),
        "test": evaluate(y_test, p_test_all),
        "test_per_day_ranking": _ranking_by_day(test, y_test, p_test_all),
        "top_shap": _shap_summary(baseline, test[all_features]),
    }
    metrics["climatology_baseline"] = {
        "calibration": evaluate(y_cal, p_cal_clim),
        "test": evaluate(y_test, p_test_clim),
        "test_per_day_ranking": _ranking_by_day(test, y_test, p_test_clim),
    }
    metrics["persistence_baseline"] = {
        "calibration": evaluate(y_cal, p_cal_persist),
        "test": evaluate(y_test, p_test_persist),
        "test_per_day_ranking": _ranking_by_day(test, y_test, p_test_persist),
    }
    if p_test_weather_wind is not None:
        metrics["weather_wind_baseline"] = {"test": evaluate(y_test, p_test_weather_wind)}
    metrics["test_per_day_ranking_meta"] = _ranking_by_day(test, y_test, p_test_meta)
    metrics["setting"] = {
        "train": f"{cfg['time']['train_start']}..{cfg['time']['train_end']}",
        "calibration": f"{cfg['time']['calibration_start']}..{cfg['time']['calibration_end']}",
        "test": f"{cfg['time']['test_start']}..{cfg['time']['test_end']}",
        "calibration_data_used_for": "meta logistic weights only (no per-specialist calibration, no hyperparameter selection)",
        "weather_time_alignment": "target-day daily aggregates (treat as forecast/reanalysis; see README limitations)",
        "meta_combination": "non-negative logistic stack on raw specialist logits",
    }
    (artifact_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    pred = test[["h3_cell", "local_date", "label", "is_spatial_holdout"]].copy()
    for n in names:
        pred[f"p_{n}"] = raw_test[n]
    pred["p_final"] = p_test_meta
    pred["p_equal_average"] = p_test_avg
    pred["p_all_features_baseline"] = p_test_all
    pred["p_climatology"] = p_test_clim
    pred["p_persistence"] = p_test_persist
    pred.to_parquet(artifact_dir / "test_predictions.parquet", index=False)

    total_weight = float(weights.sum())
    meta_info = {
        "specialists": names,
        "weights": {n: float(w) for n, w in zip(names, weights)},
        "normalized_weights": {
            n: (float(w / total_weight) if total_weight > 0 else None) for n, w in zip(names, weights)
        },
        "intercept": intercept,
        "calibration_split": f"{cfg['time']['calibration_start']}..{cfg['time']['calibration_end']}",
        "test_split": f"{cfg['time']['test_start']}..{cfg['time']['test_end']}",
        "note": (
            "Non-negative logistic stack of raw specialist probabilities on logit scale. "
            f"Meta weights fitted on {cfg['time']['calibration_start']}..{cfg['time']['calibration_end']}; "
            f"{cfg['time']['test_start']}..{cfg['time']['test_end']} held out. No per-specialist Platt "
            "calibration was used, avoiding calibration/meta double dipping."
        ),
    }
    (artifact_dir / "meta.json").write_text(
        json.dumps(meta_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Meta weights:", meta_info["weights"])
    print("Meta test:", metrics["meta"]["test"])
    print("Baseline test:", metrics["single_all_features_baseline"]["test"])
    return metrics
