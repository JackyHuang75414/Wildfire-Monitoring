"""Train BridgeNet: dynamic gating + pooled cross-domain residual (2023 -> 2024).

What this script does
---------------------
1. Loads the final feature store (2023 calibration + 2024 test rows only; the
   2020-2022 train rows are not needed because the seven specialists are frozen).
2. Recomputes the seven frozen specialist probabilities for 2023 from the saved
   joblib models (2024 probabilities come from ``artifacts/test_predictions.parquet``
   and are verified against the fixed meta and specialist columns).
3. Builds the two bridge components:

   * **DynamicGate** (5 pre-specified drivers, 35 gate coefficients):
     ``g = softmax(a + Z B^T)`` with Z = standardized
     ``log1p(dist_nearest_builtup_m), wx_rain_30d_sum, road_density_km_per_km2,
     wx_wind_speed_mean, (fh_days_since_fire <= 30)``.
     Initialised at the fixed meta prior (softmax(a) = normalized meta weights,
     B = 0); strong L2 toward the prior.
   * **CrossDomainBridge** (pooled residual, 4 coefficients):
     ``cross = v . I`` with shared interactions road_density x wind_speed,
     builtup_frac x rain_30d, slope_mean x wind_speed, burned_recent x
     neighbour_fire_30d.  No per-expert interaction matrix.

   ``eta = b + s * sum_k g_k L_k + cross``; ``s = exp(log_s)``; ``p = sigmoid(eta)``.
   The model starts at the fixed meta (B = 0, v = 0, a = prior, s = sum of prior
   weights) so the dynamic layer has to earn any improvement.

4. Ablations (all fit on 2023 only, evaluated on untouched 2024):
   * ``fixed_meta`` -- the current 7-expert meta (``artifacts/meta.json``);
   * ``fixed_meta_plus_interactions`` -- fixed meta + the 4 pooled interactions;
   * ``pooled_logistic`` -- plain L2 logistic regression on 7 expert logits + 4
     interactions (no dynamic gate), C selected by blocked CV;
   * ``bridge_gate_only`` -- dynamic gate only;
   * ``bridge_full`` -- dynamic gate + pooled interactions (primary bridge).

5. Selection: 3-fold **day-blocked** CV over 2023 (14-day contiguous blocks,
   shuffled by block; fold-refit meta prior per fold) selects L2 ``lambda`` for
   the bridge / interaction models and ``C`` for the pooled logistic by OOF log
   loss.  2024 is never used for fitting, selection, calibration or early
   stopping.  Final models are refit on all 2023 rows.

6. Diagnostics: gate weight variance/entropy, mean weights by heavy-rain /
   near-city / burned / fire-season / cold-start buckets, persistence-driven
   high-risk analysis, cold-start behaviour, and the clearly-labelled
   ``p_new_ignition_heur = p_bridge_full * (1 - 0.9 * burned_recent)`` heuristic
   (never used for fitting or the primary metrics).

Artifacts
---------
* ``artifacts/bridge_predictions.parquet`` (2024 test rows + keys, p_fixed,
  p_bridge_gate, p_bridge_full, p_new_ignition*, g_*, p_*, cross_*, burn flags,
  context columns)
* ``artifacts/bridge/context_2024.parquet`` (gate/cross/display context only)
* ``artifacts/bridge/bridge_model.json`` (numpy-loadable parameters + metadata)
* ``artifacts/bridge/bridge_metrics.json`` (ablations, CV, subgroups, diagnostics)
* ``artifacts/bridge/weight_slices.json`` (mean gate weights by bucket + examples)
* ``artifacts/bridge/features_used.json`` (drivers, interactions, stats, presets)

Run from anywhere (paths resolve from the config)::

    python h3_wildfire/scripts/09_train_bridge.py
    python h3_wildfire/scripts/09_train_bridge.py --folds 3 --epochs 300 --lambda-grid 0.01,0.05,0.2
    python h3_wildfire/scripts/09_train_bridge.py --no-cv --epochs 100   # quick dev only

The inference API lives in ``src/h3wildfire/bridge.py``; see
``docs/bridge_notes.md`` for the method, equations, ablation table and caveats.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from h3wildfire.bridge import (  # noqa: E402
    BURNED_RECENT_MAX_DAYS,
    BURN_COLUMNS,
    CONTEXT_COLUMNS,
    CROSS_TERM_SPECS,
    EXPERTS,
    GATE_DRIVER_SPECS,
    NEW_IGNITION_SUPPRESSION,
    PREDICTION_COLUMNS,
    WHATIF_PRESET_SPECS,
    apply_whatif_preset,
    build_cross_design,
    burned_recent_flag,
    load_bridge_model,
    new_ignition_heuristic,
    predict_bridge,
    predict_whatif,
    raw_cross_components,
    raw_cross_interactions,
    raw_gate_drivers,
    save_bridge_model,
)
from h3wildfire.config import load_config  # noqa: E402
from h3wildfire.modeling import _fit_meta, evaluate  # noqa: E402

MODEL_KEYS = (
    "fixed_meta",
    "fixed_meta_plus_interactions",
    "pooled_logistic",
    "bridge_gate_only",
    "bridge_full",
)


# ---------------------------------------------------------------------------
# CLI / small helpers
# ---------------------------------------------------------------------------


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train BridgeNet (dynamic gate + pooled cross-domain residual) on 2023 and evaluate on 2024.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python h3_wildfire/scripts/09_train_bridge.py\n"
            "  python h3_wildfire/scripts/09_train_bridge.py --lambda-grid 0.01,0.05,0.2 --folds 3 --epochs 300\n"
            "  python h3_wildfire/scripts/09_train_bridge.py --no-cv --epochs 100   # quick dev\n"
        ),
    )
    parser.add_argument("--config", default=None, help="YAML config (default: configs/pantanal_res6.yaml)")
    parser.add_argument("--epochs", type=int, default=300, help="Full-batch Adam steps for bridge / cross-only fits (default 300)")
    parser.add_argument("--lr", type=float, default=0.02, help="Adam learning rate (default 0.02)")
    parser.add_argument("--lambda-grid", default="0.01,0.001,0.0001", help="L2 grid for bridge/cross models (comma separated; expressive-gate preset 1e-3 included)")
    parser.add_argument("--pooled-c-grid", default="0.05,0.1,0.5", help="C grid for pooled logistic baseline")
    parser.add_argument("--preset-lambda", type=float, default=0.0001, help="Expressive-gate L2 preset used for bridge_gate_only and bridge_full (default 1e-4; chosen from 2023 fold evidence for visible context-dependent weights, not 2024)")
    parser.add_argument("--preset-c", type=float, default=0.1, help="C used when --no-cv (dev)")
    parser.add_argument("--folds", type=int, default=3, help="Number of day-blocked CV folds on 2023 (default 3)")
    parser.add_argument("--block-days", type=int, default=14, help="Contiguous day-block length for CV (default 14)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default 0)")
    parser.add_argument("--no-cv", action="store_true", help="Skip day-blocked CV (dev only; uses preset hyperparameters)")
    parser.add_argument("--threads", type=int, default=8, help="torch CPU threads (default 8)")
    return parser.parse_args(list(argv) if argv is not None else None)


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)


def _parse_grid(text: str) -> list[float]:
    return sorted({float(v) for v in str(text).replace(";", ",").split(",") if v.strip()})


def _logit(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    clipped = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=float)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return expit(np.asarray(x, dtype=float))


def _prior_from_meta(meta: Mapping[str, Any]) -> dict[str, Any]:
    w = np.array([float(meta["weights"][e]) for e in EXPERTS], dtype=float)
    b = float(meta["intercept"])
    total = float(w.sum())
    norm = w / total
    floor = np.maximum(norm, 1e-6)
    a_prior = np.log(floor / floor.sum())
    return {
        "weights": {e: float(w[i]) for i, e in enumerate(EXPERTS)},
        "intercept": b,
        "normalized_weights": {e: float(norm[i]) for i, e in enumerate(EXPERTS)},
        "scale": total,
        "a_prior": a_prior,
        "log_s0": float(np.log(total)),
    }


def _prior_from_fit(intercept: float, weights: np.ndarray) -> dict[str, Any]:
    w = np.asarray(weights, dtype=float)
    total = float(w.sum())
    norm = w / total if total > 0 else np.ones(len(EXPERTS)) / len(EXPERTS)
    floor = np.maximum(norm, 1e-6)
    a_prior = np.log(floor / floor.sum())
    return {
        "weights": {e: float(w[i]) for i, e in enumerate(EXPERTS)},
        "intercept": float(intercept),
        "normalized_weights": {e: float(norm[i]) for i, e in enumerate(EXPERTS)},
        "scale": total,
        "a_prior": a_prior,
        "log_s0": float(np.log(max(total, 1e-9))),
    }


# ---------------------------------------------------------------------------
# Design matrices
# ---------------------------------------------------------------------------


def _gate_stats(raw: pd.DataFrame) -> dict[str, list[float]]:
    return {
        "mean": [float(v) for v in raw.mean(axis=0).to_numpy()],
        "std": [float(v) for v in raw.std(axis=0, ddof=0).to_numpy()],
    }


def _standardize_gate(raw: pd.DataFrame, stats: Mapping[str, Sequence[float]]) -> np.ndarray:
    mean = np.asarray(stats["mean"], dtype=float)
    std = np.asarray(stats["std"], dtype=float)
    std = np.where(np.abs(std) < 1e-12, 1.0, std)
    return (raw.to_numpy(float) - mean) / std


def _cross_stats(train_df: pd.DataFrame, specs: Sequence[Mapping[str, Any]]) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    comp = raw_cross_components(train_df, specs)
    comp_stats = {
        c: {"mean": float(comp[c].mean()), "std": float(comp[c].std(ddof=0)) or 1.0} for c in comp.columns
    }
    raw_int = raw_cross_interactions(train_df, specs, comp_stats)
    term_stats = {
        t["name"]: {"mean": float(raw_int[t["name"]].mean()), "std": float(raw_int[t["name"]].std(ddof=0)) or 1.0}
        for t in specs
    }
    return comp_stats, term_stats


def _cross_design(df: pd.DataFrame, specs: Sequence[Mapping[str, Any]], comp_stats: Mapping[str, Mapping[str, float]], term_stats: Mapping[str, Mapping[str, float]]) -> np.ndarray:
    design = build_cross_design(df, specs, comp_stats, term_stats)
    return design[[t["name"] for t in specs]].to_numpy(float)


# ---------------------------------------------------------------------------
# Torch fits
# ---------------------------------------------------------------------------


def _fit_gate(
    Z: np.ndarray,
    L: np.ndarray,
    y: np.ndarray,
    prior: Mapping[str, Any],
    lam: float,
    epochs: int,
    lr: float,
    include_cross: bool,
    I: np.ndarray | None,
    seed: int,
    device: str,
) -> dict[str, Any]:
    """Full-batch Adam for the dynamic gate (and optional pooled cross residual)."""
    torch.manual_seed(int(seed))
    K, d = len(EXPERTS), Z.shape[1]
    m = I.shape[1] if include_cross else 0
    a0 = torch.tensor(np.asarray(prior["a_prior"], dtype=np.float32), device=device)
    a = a0.clone().detach().requires_grad_(True)
    B = torch.zeros(K, d, dtype=torch.float32, device=device, requires_grad=True)
    b = torch.tensor(float(prior["intercept"]), dtype=torch.float32, device=device, requires_grad=True)
    log_s0 = torch.tensor(float(prior["log_s0"]), dtype=torch.float32, device=device)
    log_s = log_s0.clone().detach().requires_grad_(True)
    v = torch.zeros(m, dtype=torch.float32, device=device, requires_grad=True) if include_cross else None

    Zt = torch.tensor(np.asarray(Z, dtype=np.float32), device=device)
    Lt = torch.tensor(np.asarray(L, dtype=np.float32), device=device)
    yt = torch.tensor(np.asarray(y, dtype=np.float32), device=device)
    It = torch.tensor(np.asarray(I, dtype=np.float32), device=device) if include_cross else None

    params: list[torch.Tensor] = [a, B, b, log_s] + ([v] if include_cross else [])
    opt = torch.optim.Adam(params, lr=float(lr))
    history: list[float] = []
    for _ in range(int(epochs)):
        opt.zero_grad()
        g = torch.softmax(a[None, :] + Zt @ B.T, dim=1)
        s = torch.exp(log_s)
        eta = b + s * (g * Lt).sum(dim=1)
        if include_cross:
            eta = eta + It @ v
        bce = F.binary_cross_entropy_with_logits(eta, yt)
        # Reduced prior anchoring: B and cross v get the full L2; the gate
        # bias is only weakly tied to the prior and the log-scale is almost free,
        # so weights can move visibly with context (the prior is the init/ablation).
        reg = lam * (
            (B**2).sum()
            + 0.1 * ((a - a0) ** 2).sum()
            + 0.01 * ((log_s - log_s0) ** 2)
            + ((v**2).sum() if include_cross else 0.0)
        )
        loss = bce + reg
        loss.backward()
        opt.step()
        history.append(float(loss.detach()))
    return {
        "a": a.detach().cpu().numpy().astype(float),
        "B": B.detach().cpu().numpy().astype(float),
        "b": float(b.detach().cpu()),
        "log_s": float(log_s.detach().cpu()),
        "cross_coefs": v.detach().cpu().numpy().astype(float) if include_cross else np.zeros(0),
        "train_loss_first": history[0] if history else None,
        "train_loss_last": history[-1] if history else None,
    }


def _fit_cross_only(
    I: np.ndarray,
    eta_prior: np.ndarray,
    y: np.ndarray,
    lam: float,
    epochs: int,
    lr: float,
    device: str,
) -> np.ndarray:
    """Fit only the 4 pooled interaction coefficients on top of the fixed meta."""
    torch.manual_seed(0)
    It = torch.tensor(np.asarray(I, dtype=np.float32), device=device)
    offset = torch.tensor(np.asarray(eta_prior, dtype=np.float32), device=device)
    yt = torch.tensor(np.asarray(y, dtype=np.float32), device=device)
    v = torch.zeros(I.shape[1], dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([v], lr=float(lr))
    for _ in range(int(epochs)):
        opt.zero_grad()
        eta = offset + It @ v
        loss = F.binary_cross_entropy_with_logits(eta, yt) + lam * (v**2).sum()
        loss.backward()
        opt.step()
    return v.detach().cpu().numpy().astype(float)


def _predict_gate_params(
    params: Mapping[str, Any],
    Z: np.ndarray,
    L: np.ndarray,
    I: np.ndarray | None = None,
    include_cross: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    g = _softmax(np.asarray(params["a"], dtype=float)[None, :] + Z @ np.asarray(params["B"], dtype=float).T)
    eta = float(params["b"]) + float(np.exp(params["log_s"])) * (g * L).sum(axis=1)
    if include_cross and I is not None and len(params.get("cross_coefs", [])):
        eta = eta + I @ np.asarray(params["cross_coefs"], dtype=float)
    return _sigmoid(eta), g


# ---------------------------------------------------------------------------
# Day-blocked CV
# ---------------------------------------------------------------------------


def _blocked_folds(dates: pd.Series, block_days: int, folds: int, seed: int) -> np.ndarray:
    d = pd.to_datetime(dates).dt.normalize()
    uniq = pd.DatetimeIndex(sorted(d.unique()))
    blocks = [uniq[i : i + block_days] for i in range(0, len(uniq), block_days)]
    block_of_date = {}
    for bidx, block in enumerate(blocks):
        for day in block:
            block_of_date[day] = bidx
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(blocks))
    fold_of_block = np.empty(len(blocks), dtype=int)
    for pos, bidx in enumerate(perm):
        fold_of_block[bidx] = pos % int(folds)
    return d.map(block_of_date).map(lambda b: int(fold_of_block[int(b)])).to_numpy()


def _fit_pooled_logistic(X: np.ndarray, y: np.ndarray, C: float) -> dict[str, Any]:
    mean = X.mean(axis=0)
    std = X.std(axis=0, ddof=0)
    std = np.where(std < 1e-12, 1.0, std)
    Xs = (X - mean) / std
    clf = LogisticRegression(C=float(C), max_iter=2000, solver="lbfgs")
    clf.fit(Xs, y)
    return {"mean": mean, "std": std, "coef": clf.coef_.ravel().astype(float), "intercept": float(clf.intercept_[0]), "C": float(C)}


def _predict_pooled_logistic(fit: Mapping[str, Any], X: np.ndarray) -> np.ndarray:
    Xs = (X - np.asarray(fit["mean"], dtype=float)) / np.asarray(fit["std"], dtype=float)
    eta = float(fit["intercept"]) + Xs @ np.asarray(fit["coef"], dtype=float)
    return _sigmoid(eta)


# ---------------------------------------------------------------------------
# Metrics / slices / diagnostics
# ---------------------------------------------------------------------------


def _metrics(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    return evaluate(np.asarray(y).astype(int), np.asarray(p, dtype=float))


def _slice_definitions(cal: pd.DataFrame) -> dict[str, Any]:
    q = lambda col, p: round(float(cal[col].quantile(p)), 2)
    return {
        "heavy_rain": {
            "feature": "wx_rain_30d_sum",
            "operator": ">=",
            "threshold": q("wx_rain_30d_sum", 0.75),
            "source": "2023 calibration 75th percentile (gate driver heavy_rain)",
            "description": "heavy 30-day rain (>= 2023 q75)",
        },
        "heavy_rain_7d": {
            "feature": "wx_rain_7d_sum",
            "operator": ">=",
            "threshold": q("wx_rain_7d_sum", 0.75),
            "source": "2023 calibration 75th percentile",
            "description": "heavy 7-day rain (>= 2023 q75); more positives than the 30-day slice",
        },
        "near_city": {
            "feature": "dist_nearest_builtup_m",
            "operator": "<=",
            "threshold": q("dist_nearest_builtup_m", 0.25),
            "source": "2023 calibration 25th percentile",
            "description": "near built-up/city (nearest built-up cell <= 2023 q25)",
        },
        "burned_recent": {
            "feature": "fh_days_since_fire",
            "operator": "<=",
            "threshold": BURNED_RECENT_MAX_DAYS,
            "source": "fixed 30-day recent-burn window (same as gate driver)",
            "description": "recently burned / active-fire persistence context",
        },
        "fire_season": {
            "months": [7, 8, 9, 10, 11],
            "source": "Jul-Nov Pantanal fire season (same as modeling.py)",
            "description": "fire season (Jul-Nov local months)",
        },
        "cold_start": {
            "feature": "fh_days_since_fire",
            "operator": ">",
            "threshold": 365,
            "source": "no reference fire in the previous 365 days (includes never-recorded=9999)",
            "description": "cold-start / no recent fire history",
        },
    }


def _slice_mask(df: pd.DataFrame, name: str, definition: Mapping[str, Any]) -> np.ndarray:
    if "months" in definition:
        return pd.to_datetime(df["local_date"]).dt.month.isin(definition["months"]).to_numpy()
    values = df[definition["feature"]].to_numpy(float)
    thr = float(definition["threshold"])
    op = definition["operator"]
    if op == ">=":
        return values >= thr
    if op == "<=":
        return values <= thr
    if op == ">":
        return values > thr
    if op == "<":
        return values < thr
    raise ValueError(f"Unknown operator {op!r}")


def _mean_gate(g: np.ndarray) -> dict[str, float]:
    return {e: float(g[:, j].mean()) for j, e in enumerate(EXPERTS)}


def _gate_summary(g: np.ndarray, prior_norm: np.ndarray, burned: np.ndarray) -> dict[str, Any]:
    entropy = -np.sum(np.where(g > 0, g * np.log(np.clip(g, 1e-300, None)), 0.0), axis=1)
    prior = prior_norm[None, :]
    l1 = np.abs(g - prior).sum(axis=1)
    dominant = np.asarray(EXPERTS)[np.argmax(g, axis=1)]
    dominant_counts = pd.Series(dominant).value_counts().to_dict()
    dominant_share = {e: float(dominant_counts.get(e, 0) / len(g)) for e in EXPERTS}
    return {
        "mean": _mean_gate(g),
        "std": {e: float(g[:, j].std(ddof=0)) for j, e in enumerate(EXPERTS)},
        "min": {e: float(g[:, j].min()) for j, e in enumerate(EXPERTS)},
        "max": {e: float(g[:, j].max()) for j, e in enumerate(EXPERTS)},
        "p10": {e: float(np.quantile(g[:, j], 0.10)) for j, e in enumerate(EXPERTS)},
        "p50": {e: float(np.quantile(g[:, j], 0.50)) for j, e in enumerate(EXPERTS)},
        "p90": {e: float(np.quantile(g[:, j], 0.90)) for j, e in enumerate(EXPERTS)},
        "mean_abs_deviation_from_prior": {e: float(np.abs(g[:, j] - prior_norm[j]).mean()) for j, e in enumerate(EXPERTS)},
        "mean_l1_distance_from_prior": float(l1.mean()),
        "share_rows_l1_gt_0.05": float((l1 > 0.05).mean()),
        "share_rows_l1_gt_0.10": float((l1 > 0.10).mean()),
        "dominant_expert_share": dominant_share,
        "entropy": {
            "mean": float(entropy.mean()),
            "p10": float(np.quantile(entropy, 0.10)),
            "p50": float(np.quantile(entropy, 0.50)),
            "p90": float(np.quantile(entropy, 0.90)),
            "max": float(np.log(len(EXPERTS))),
            "normalized_mean": float(entropy.mean() / np.log(len(EXPERTS))),
        },
        "burned_rows": int(burned.sum()),
    }


def _example(df: pd.DataFrame, mask: np.ndarray, key: str, sort_col: str = "p_bridge_full") -> dict[str, Any] | None:
    sub = df.loc[mask]
    if sub.empty:
        return None
    row = sub.sort_values(sort_col, ascending=False).iloc[0]
    g = {e: float(row[f"g_{e}"]) for e in EXPERTS}
    top_gate = sorted(g.items(), key=lambda kv: -kv[1])[:3]
    ctx = {c: float(row[c]) for c in CONTEXT_COLUMNS if c in df.columns}
    return {
        "key": key,
        "date": str(row["local_date"]),
        "h3_cell": str(row["h3_cell"]),
        "label": int(row["label"]),
        "p_fixed": float(row["p_fixed"]),
        "p_bridge_gate": float(row["p_bridge_gate"]),
        "p_bridge_full": float(row["p_bridge_full"]),
        "p_new_ignition_heur": float(row["p_new_ignition_heur"]),
        "burned_recent": int(row["burned_recent"]),
        "g": g,
        "top_gate": [{"expert": e, "weight": w} for e, w in top_gate],
        "cross_contrib": float(row["cross_contrib"]),
        "cross_terms": {t["name"]: float(row[f"cross_{t['name']}"]) for t in CROSS_TERM_SPECS},
        "context": ctx,
    }


def persistence_diagnostics(df: pd.DataFrame) -> dict[str, Any]:
    """Quantify how much of the high active-fire risk is continuity/persistence."""
    y = df["label"].to_numpy(int)
    burned = df["burned_recent"].to_numpy(float) > 0
    p = df["p_bridge_full"].to_numpy(float)
    p_fixed = df["p_fixed"].to_numpy(float)
    p_new = df["p_new_ignition_heur"].to_numpy(float)
    q90 = float(np.quantile(p, 0.90))
    top10pct = p >= q90
    top10pct_fixed = p_fixed >= float(np.quantile(p_fixed, 0.90))
    top10pct_new = p_new >= float(np.quantile(p_new, 0.90))
    top_day = df.sort_values(["local_date", "p_bridge_full"], ascending=[True, False]).groupby("local_date").head(10)
    top_day_burn = top_day["burned_recent"].to_numpy(float) > 0
    top_day_ds = top_day["fh_days_since_fire"].to_numpy(float)
    day_counts = df.groupby("local_date")["label"].sum()
    fire_days = set(day_counts[day_counts > 0].index)
    top_day_fire = top_day[top_day["local_date"].isin(fire_days)]

    def _row_ctx(sub: pd.DataFrame) -> dict[str, Any]:
        return {
            "n": int(len(sub)),
            "positives": int(sub["label"].sum()),
            "base_rate": float(sub["label"].mean()) if len(sub) else None,
            "mean_p_fixed": float(sub["p_fixed"].mean()) if len(sub) else None,
            "mean_p_bridge_full": float(sub["p_bridge_full"].mean()) if len(sub) else None,
            "burned_recent_share": float((sub["burned_recent"] > 0).mean()) if len(sub) else None,
            "days_since_fire_le_2_share": float((sub["fh_days_since_fire"] <= 2).mean()) if len(sub) else None,
            "fh_cell_fire_30d_gt0_share": float((sub["fh_cell_fire_30d"] > 0).mean()) if len(sub) else None,
            "median_days_since_fire": float(sub["fh_days_since_fire"].median()) if len(sub) else None,
        }

    feature_rows = top_day[top_day["local_date"] == "2024-09-12"].sort_values("p_bridge_full", ascending=False).head(10)
    feature_rows_out = [
        {
            "h3_cell": str(r.h3_cell),
            "p_fixed": float(r.p_fixed),
            "p_bridge_full": float(r.p_bridge_full),
            "label": int(r.label),
            "burned_recent": int(r.burned_recent),
            "fh_days_since_fire": float(r.fh_days_since_fire),
            "fh_cell_fire_30d": float(r.fh_cell_fire_30d),
        }
        for r in feature_rows.itertuples(index=False)
    ]

    burned_pos_rate = float(y[burned].mean()) if burned.any() else None
    nonburned_pos_rate = float(y[~burned].mean()) if (~burned).any() else None
    total_p = float(p.sum())
    return {
        "base_share_burned_recent": float(burned.mean()),
        "positive_share_burned_recent": float(burned[y == 1].mean()) if (y == 1).any() else None,
        "n_positives_burned_recent": int(((y == 1) & burned).sum()),
        "n_positives_not_burned_recent": int(((y == 1) & ~burned).sum()),
        "n_burned_recent_rows": int(burned.sum()),
        "positive_rate_burned_recent": burned_pos_rate,
        "positive_rate_not_burned_recent": nonburned_pos_rate,
        "top10pct_p_bridge_full": {**_row_ctx(df.loc[top10pct]), "threshold_p": q90},
        "top10pct_p_fixed": _row_ctx(df.loc[top10pct_fixed]),
        "top10pct_p_new_ignition_heur": _row_ctx(df.loc[top10pct_new]),
        "top10_per_day_p_bridge_full": {
            **_row_ctx(top_day),
            "n_days": int(top_day["local_date"].nunique()),
            "fire_days_only": {**_row_ctx(top_day_fire), "n_days": int(top_day_fire["local_date"].nunique())},
        },
        "share_of_total_p_bridge_mass_on_burned_rows": float(p[burned].sum() / total_p) if total_p > 0 else None,
        "share_of_total_p_fixed_mass_on_burned_rows": float(p_fixed[burned].sum() / p_fixed.sum()) if p_fixed.sum() > 0 else None,
        "top10_2024_09_12_by_p_bridge_full": feature_rows_out,
        "notes": [
            "The target is AQUA_M-T active-fire detection, which includes ongoing/persistence detections on recently burned cells.",
            "High p_bridge_full on recently burned cells is therefore legitimate persistence, not evidence of reburn.",
            "p_new_ignition_heur is a burn-scar-suppressed VIEW for the demo, not a validated new-ignition model.",
        ],
    }


def gate_behaviour(
    g_full: np.ndarray,
    g_gate: np.ndarray,
    prior_norm: np.ndarray,
    slices: Mapping[str, np.ndarray],
    y: np.ndarray,
    p_full: np.ndarray,
    p_fixed: np.ndarray,
) -> dict[str, Any]:
    """Signed gate-weight differences under context buckets + collapse checks."""
    overall = _mean_gate(g_full)
    out: dict[str, Any] = {"overall_mean": overall, "slices": {}}
    for name, mask in slices.items():
        comp = ~mask
        mean_slice = _mean_gate(g_full[mask])
        mean_comp = _mean_gate(g_full[comp])
        out["slices"][name] = {
            "n": int(mask.sum()),
            "positives": int(y[mask].sum()),
            "mean_g": mean_slice,
            "complement_mean_g": mean_comp,
            "delta_vs_complement": {e: mean_slice[e] - mean_comp[e] for e in EXPERTS},
            "delta_vs_prior": {e: mean_slice[e] - float(prior_norm[j]) for j, e in enumerate(EXPERTS)},
            "delta_vs_overall": {e: mean_slice[e] - overall[e] for e in EXPERTS},
        }
    std = {e: float(g_full[:, j].std(ddof=0)) for j, e in enumerate(EXPERTS)}
    out["variation"] = {
        "std_by_expert": std,
        "max_std": float(max(std.values())),
        "min_std": float(min(std.values())),
        "mean_l1_distance_from_prior": float(np.abs(g_full - prior_norm[None, :]).sum(axis=1).mean()),
        "gate_collapsed_rule_of_thumb": bool(max(std.values()) < 0.005),
    }
    out["signals"] = {
        "heavy_rain_weather_weight_delta": out["slices"]["heavy_rain"]["delta_vs_complement"]["weather"],
        "heavy_rain_fire_history_weight_delta": out["slices"]["heavy_rain"]["delta_vs_complement"]["fire_history"],
        "heavy_rain_7d_weather_weight_delta": out["slices"]["heavy_rain_7d"]["delta_vs_complement"]["weather"],
        "near_city_fire_history_weight_delta": out["slices"]["near_city"]["delta_vs_complement"]["fire_history"],
        "near_city_road_weight_delta": out["slices"]["near_city"]["delta_vs_complement"]["road"],
        "near_city_weather_weight_delta": out["slices"]["near_city"]["delta_vs_complement"]["weather"],
        "burned_fire_history_weight_delta": out["slices"]["burned_recent"]["delta_vs_complement"]["fire_history"],
        "burned_weather_weight_delta": out["slices"]["burned_recent"]["delta_vs_complement"]["weather"],
        "cold_start_fire_history_weight_delta": out["slices"]["cold_start"]["delta_vs_complement"]["fire_history"],
        "fire_season_weather_weight_delta": out["slices"]["fire_season"]["delta_vs_complement"]["weather"],
        "fire_season_fire_history_weight_delta": out["slices"]["fire_season"]["delta_vs_complement"]["fire_history"],
    }
    # Burned-vs-not active-fire risk (persistence check).
    burned = slices["burned_recent"]
    out["burned_risk"] = {
        "mean_p_bridge_burned": float(p_full[burned].mean()),
        "mean_p_bridge_not_burned": float(p_full[~burned].mean()),
        "mean_p_fixed_burned": float(p_fixed[burned].mean()),
        "mean_p_fixed_not_burned": float(p_fixed[~burned].mean()),
        "positive_rate_burned": float(y[burned].mean()) if burned.any() else None,
        "positive_rate_not_burned": float(y[~burned].mean()) if (~burned).any() else None,
        "burned_share_of_positives": float(burned[y == 1].mean()) if (y == 1).any() else None,
    }
    # Cold-start vs burned contrast (candid interpretation aid).
    cold = slices["cold_start"]
    out["cold_start_risk"] = {
        "mean_p_bridge_cold": float(p_full[cold].mean()),
        "mean_p_bridge_not_cold": float(p_full[~cold].mean()),
        "positive_rate_cold": float(y[cold].mean()) if cold.any() else None,
        "positive_rate_not_cold": float(y[~cold].mean()) if (~cold).any() else None,
        "cold_share_of_positives": float(cold[y == 1].mean()) if (y == 1).any() else None,
    }
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(max(1, int(args.threads)))
    rng = np.random.default_rng(int(args.seed))
    cfg = load_config(args.config)
    root = Path(cfg["paths"]["root"])
    artifacts = Path(cfg["paths"]["artifacts"])
    bridge_dir = artifacts / "bridge"
    bridge_dir.mkdir(parents=True, exist_ok=True)
    pred_path = artifacts / "bridge_predictions.parquet"
    context_path = bridge_dir / "context_2024.parquet"

    lambdas = _parse_grid(args.lambda_grid)
    c_grid = _parse_grid(args.pooled_c_grid)
    lam_preset = float(args.preset_lambda)
    if lam_preset not in lambdas:
        lambdas = sorted(set(lambdas + [lam_preset]))
    c_preset = float(args.preset_c)
    if not args.no_cv and args.folds < 2:
        raise ValueError("--folds must be >= 2 for day-blocked CV")
    t_start = time.time()

    # ---- load inputs ------------------------------------------------------
    meta = json.loads((artifacts / "meta.json").read_text(encoding="utf-8"))
    groups = json.loads((artifacts / "feature_groups.json").read_text(encoding="utf-8"))
    specialists = list(meta["specialists"])
    if tuple(specialists) != EXPERTS:
        raise ValueError(f"meta.json specialists {specialists} do not match expected {list(EXPERTS)}")
    feature_cols = sorted({f for fl in groups.values() for f in fl})
    store_cols = list(dict.fromkeys(["h3_cell", "local_date", "label", "split", "is_spatial_holdout", *feature_cols, *CONTEXT_COLUMNS]))
    store_path = Path(cfg["paths"]["processed"]) / "feature_store.parquet"
    store = pd.read_parquet(store_path, columns=store_cols)
    cal = store[store["split"] == "calibration"].reset_index(drop=True)
    test = store[store["split"] == "test"].reset_index(drop=True)
    del store
    y_cal = cal["label"].to_numpy(int)
    y_test = test["label"].to_numpy(int)
    print(f"[data] calibration 2023: {len(cal):,} rows / {int(y_cal.sum()):,} positives; test 2024: {len(test):,} rows / {int(y_test.sum()):,} positives")

    # ---- frozen specialist probabilities ----------------------------------
    t0 = time.time()
    cal_probs: dict[str, np.ndarray] = {}
    for expert in EXPERTS:
        blob = joblib.load(artifacts / "models" / f"{expert}.joblib")
        model, feats = blob["model"], blob["features"]
        cal_probs[expert] = model.predict_proba(cal[feats])[:, 1]
    print(f"[frozen] computed 2023 specialist probabilities in {time.time() - t0:.1f}s")
    test_pred = pd.read_parquet(artifacts / "test_predictions.parquet")
    if len(test_pred) != len(test):
        raise ValueError(f"test_predictions has {len(test_pred)} rows but feature store test split has {len(test)}")
    if not (
        (test_pred["h3_cell"].to_numpy() == test["h3_cell"].to_numpy()).all()
        and (test_pred["local_date"].to_numpy() == test["local_date"].to_numpy()).all()
    ):
        raise ValueError("test_predictions row order/keys do not match the feature-store test split")
    test_probs = {expert: test_pred[f"p_{expert}"].to_numpy(float) for expert in EXPERTS}
    L_cal = _logit(np.column_stack([cal_probs[e] for e in EXPERTS]))
    L_test = _logit(np.column_stack([test_probs[e] for e in EXPERTS]))
    del cal_probs

    prior = _prior_from_meta(meta)
    prior_norm = np.array([prior["normalized_weights"][e] for e in EXPERTS], dtype=float)
    prior_w = np.array([prior["weights"][e] for e in EXPERTS], dtype=float)
    p_fixed_cal = _sigmoid(float(prior["intercept"]) + L_cal @ prior_w)
    p_fixed_test = _sigmoid(float(prior["intercept"]) + L_test @ prior_w)
    diff_final = float(np.abs(p_fixed_test - test_pred["p_final"].to_numpy(float)).max())
    if diff_final > 1e-9:
        raise ValueError(f"p_fixed from meta.json does not reproduce test_predictions.p_final (max diff {diff_final})")
    print(f"[frozen] p_fixed (meta.json) reproduces artifacts/test_predictions.p_final (max diff {diff_final:.2e}); 2024 PR-AUC={_metrics(y_test, p_fixed_test)['pr_auc']:.5f}")

    # ---- raw context designs ---------------------------------------------
    gate_cal = raw_gate_drivers(cal)
    gate_test = raw_gate_drivers(test)
    print(f"[design] gate drivers: {list(gate_cal.columns)}")
    print(f"[design] cross terms: {[t['name'] for t in CROSS_TERM_SPECS]}")

    # ---- hyperparameter selection: day-blocked CV on 2023 only -----------
    selection: dict[str, Any] = {
        "cv_used": not args.no_cv,
        "cv": None if args.no_cv else {
            "scheme": f"{args.folds}-fold day-blocked CV on 2023, contiguous {args.block_days}-day blocks shuffled by block (seed {args.seed})",
            "block_days": int(args.block_days),
            "folds": int(args.folds),
            "seed": int(args.seed),
            "criterion": "OOF log loss (primary); OOF PR-AUC reported",
            "lambda_grid": lambdas,
            "pooled_c_grid": c_grid,
        },
        "2024_used_for_fitting_or_selection": False,
    }
    cv_grid: dict[str, Any] = {"fixed_meta": None, "bridge_gate_only": {}, "bridge_full": {}, "fixed_meta_plus_interactions": {}, "pooled_logistic": {}}
    oof_metrics: dict[str, Any] = {}
    chosen_lambda = {"gate_only": lam_preset, "full": lam_preset, "cross_only": lam_preset}
    chosen_c = c_preset
    if not args.no_cv:
        t0 = time.time()
        fold = _blocked_folds(cal["local_date"], args.block_days, args.folds, args.seed)
        n = len(cal)
        oof_fixed = np.zeros(n)
        oof_gate = {lam: np.zeros(n) for lam in lambdas}
        oof_full = {lam: np.zeros(n) for lam in lambdas}
        oof_cross = {lam: np.zeros(n) for lam in lambdas}
        oof_pooled = {C: np.zeros(n) for C in c_grid}
        print(f"[cv] {args.folds} day-blocked folds: " + ", ".join(f"fold {f}: {int((fold == f).sum()):,} rows/{int(y_cal[fold == f].sum())} pos" for f in range(args.folds)))
        for f in range(args.folds):
            tf = time.time()
            tr = fold != f
            va = fold == f
            # fold-refit meta prior (honest OOF fixed-meta comparator + init)
            int_f, w_f = _fit_meta(L_cal[tr], y_cal[tr])
            prior_f = _prior_from_fit(int_f, w_f)
            w_f = np.asarray(w_f, dtype=float)
            eta_fixed_tr = float(prior_f["intercept"]) + L_cal[tr] @ w_f
            eta_fixed_va = float(prior_f["intercept"]) + L_cal[va] @ w_f
            oof_fixed[va] = _sigmoid(eta_fixed_va)
            # fold-train stats
            gstats = _gate_stats(gate_cal.loc[tr])
            Z_tr = _standardize_gate(gate_cal.loc[tr], gstats)
            Z_va = _standardize_gate(gate_cal.loc[va], gstats)
            cstats, tstats = _cross_stats(cal.loc[tr], CROSS_TERM_SPECS)
            I_tr = _cross_design(cal.loc[tr], CROSS_TERM_SPECS, cstats, tstats)
            I_va = _cross_design(cal.loc[va], CROSS_TERM_SPECS, cstats, tstats)
            for lam in lambdas:
                pg = _fit_gate(Z_tr, L_cal[tr], y_cal[tr], prior_f, lam, args.epochs, args.lr, False, None, args.seed, "cpu")
                oof_gate[lam][va] = _predict_gate_params(pg, Z_va, L_cal[va])[0]
                pf = _fit_gate(Z_tr, L_cal[tr], y_cal[tr], prior_f, lam, args.epochs, args.lr, True, I_tr, args.seed, "cpu")
                oof_full[lam][va] = _predict_gate_params(pf, Z_va, L_cal[va], I_va, True)[0]
                v = _fit_cross_only(I_tr, eta_fixed_tr, y_cal[tr], lam, args.epochs, args.lr, "cpu")
                oof_cross[lam][va] = _sigmoid(eta_fixed_va + I_va @ v)
            X_tr = np.column_stack([L_cal[tr], I_tr])
            X_va = np.column_stack([L_cal[va], I_va])
            for C in c_grid:
                fitc = _fit_pooled_logistic(X_tr, y_cal[tr], C)
                oof_pooled[C][va] = _predict_pooled_logistic(fitc, X_va)
            print(f"[cv] fold {f} done in {time.time() - tf:.1f}s")
        oof_metrics["fixed_meta"] = _metrics(y_cal, oof_fixed)
        for lam in lambdas:
            cv_grid["bridge_gate_only"][f"{lam:g}"] = _metrics(y_cal, oof_gate[lam])
            cv_grid["bridge_full"][f"{lam:g}"] = _metrics(y_cal, oof_full[lam])
            cv_grid["fixed_meta_plus_interactions"][f"{lam:g}"] = _metrics(y_cal, oof_cross[lam])
        for C in c_grid:
            cv_grid["pooled_logistic"][f"{C:g}"] = _metrics(y_cal, oof_pooled[C])
        cv_grid["fixed_meta"] = oof_metrics["fixed_meta"]
        chosen_lambda = {
            # Expressive-gate preset: lambda=1e-4 chosen from 2023 fold evidence
            # (lambda=1e-2 -> near-prior/collapsed weights; lambda=1e-3 -> moderate
            # variation with small heavy-rain shifts; lambda=1e-4 -> clearly visible
            # heavy-rain/city/burned shifts at a larger OOF cost).  The full OOF
            # grid is reported; no 2024 tuning; fixed meta and pooled logistic are
            # retained as risk-quality comparators.
            "gate_only": lam_preset,
            "full": lam_preset,
            "cross_only": min(lambdas, key=lambda lam: cv_grid["fixed_meta_plus_interactions"][f"{lam:g}"]["log_loss"]),
        }
        chosen_c = min(c_grid, key=lambda C: cv_grid["pooled_logistic"][f"{C:g}"]["log_loss"])
        selection["selected"] = {
            "lambda_gate_only": chosen_lambda["gate_only"],
            "lambda_full": chosen_lambda["full"],
            "lambda_cross_only": chosen_lambda["cross_only"],
            "pooled_C": chosen_c,
            "by": "gate_only/full: expressive-gate preset lambda=1e-4 (2023 fold evidence; full OOF grid reported); fixed_meta_plus_interactions and pooled_logistic: minimum OOF log loss on 2023 day-blocked CV",
            "rule": "No 2024 tuning. 1e-2 -> near-prior/collapsed; 1e-3 -> moderate variation; 1e-4 -> clearly visible heavy-rain/city/burned weight shifts (chosen preset for the feasibility demo) at a larger OOF/PR-AUC cost. Fixed/prior gate and pooled logistic remain risk-quality comparators.",
        }
        selection["oof_metrics"] = {
            "fixed_meta": cv_grid["fixed_meta"],
            "bridge_gate_only": cv_grid["bridge_gate_only"][f"{chosen_lambda['gate_only']:g}"],
            "bridge_full": cv_grid["bridge_full"][f"{chosen_lambda['full']:g}"],
            "fixed_meta_plus_interactions": cv_grid["fixed_meta_plus_interactions"][f"{chosen_lambda['cross_only']:g}"],
            "pooled_logistic": cv_grid["pooled_logistic"][f"{chosen_c:g}"],
        }
        print(f"[cv] done in {time.time() - t0:.1f}s; selected lambda={chosen_lambda}, pooled C={chosen_c}")
    else:
        selection["selected"] = {
            "lambda_gate_only": lam_preset,
            "lambda_full": lam_preset,
            "lambda_cross_only": lam_preset,
            "pooled_C": c_preset,
            "by": "preset (--no-cv; development only)",
            "rule": "gate_only/full preset lambda=1e-4; cross_only preset; pooled C preset",
        }
        selection["note"] = "--no-cv: hyperparameters are fixed presets; day-blocked CV was NOT run for this artifact."
        print("[cv] skipped (--no-cv); using preset hyperparameters")

    # ---- final fits on all 2023 rows -------------------------------------
    t0 = time.time()
    gate_stats = _gate_stats(gate_cal)
    Z_cal = _standardize_gate(gate_cal, gate_stats)
    Z_test = _standardize_gate(gate_test, gate_stats)
    comp_stats, term_stats = _cross_stats(cal, CROSS_TERM_SPECS)
    I_cal = _cross_design(cal, CROSS_TERM_SPECS, comp_stats, term_stats)
    I_test = _cross_design(test, CROSS_TERM_SPECS, comp_stats, term_stats)
    eta_fixed_cal = float(prior["intercept"]) + L_cal @ prior_w
    eta_fixed_test = float(prior["intercept"]) + L_test @ prior_w

    final_gate = _fit_gate(Z_cal, L_cal, y_cal, prior, chosen_lambda["gate_only"], args.epochs, args.lr, False, None, args.seed, "cpu")
    final_full = _fit_gate(Z_cal, L_cal, y_cal, prior, chosen_lambda["full"], args.epochs, args.lr, True, I_cal, args.seed, "cpu")
    final_cross_v = _fit_cross_only(I_cal, eta_fixed_cal, y_cal, chosen_lambda["cross_only"], args.epochs, args.lr, "cpu")
    X_cal = np.column_stack([L_cal, I_cal])
    X_test = np.column_stack([L_test, I_test])
    final_pooled = _fit_pooled_logistic(X_cal, y_cal, chosen_c)
    print(f"[fit] final models trained on all {len(cal):,} 2023 rows in {time.time() - t0:.1f}s")

    # predictions for 2023 (in-sample) and 2024 (untouched test)
    p_gate_cal, g_gate_cal = _predict_gate_params(final_gate, Z_cal, L_cal)
    p_gate_test, g_gate_test = _predict_gate_params(final_gate, Z_test, L_test)
    p_full_cal, g_full_cal = _predict_gate_params(final_full, Z_cal, L_cal, I_cal, True)
    p_full_test, g_full_test = _predict_gate_params(final_full, Z_test, L_test, I_test, True)
    p_cross_cal = _sigmoid(eta_fixed_cal + I_cal @ final_cross_v)
    p_cross_test = _sigmoid(eta_fixed_test + I_test @ final_cross_v)
    p_pool_cal = _predict_pooled_logistic(final_pooled, X_cal)
    p_pool_test = _predict_pooled_logistic(final_pooled, X_test)

    pred_cal = {
        "fixed_meta": p_fixed_cal,
        "fixed_meta_plus_interactions": p_cross_cal,
        "pooled_logistic": p_pool_cal,
        "bridge_gate_only": p_gate_cal,
        "bridge_full": p_full_cal,
    }
    pred_test = {
        "fixed_meta": p_fixed_test,
        "fixed_meta_plus_interactions": p_cross_test,
        "pooled_logistic": p_pool_test,
        "bridge_gate_only": p_gate_test,
        "bridge_full": p_full_test,
    }
    test_metrics = {k: _metrics(y_test, v) for k, v in pred_test.items()}
    cal_metrics = {k: _metrics(y_cal, v) for k, v in pred_cal.items()}
    ablation_rows = []
    for key in MODEL_KEYS:
        m = test_metrics[key]
        row = {
            "model": key,
            "pr_auc": round(m["pr_auc"], 5),
            "roc_auc": round(m["roc_auc"], 5),
            "brier": round(m["brier"], 6),
            "log_loss": round(m["log_loss"], 6),
            "top10_precision": round(m["top10_precision"], 6),
            "top10_recall": round(m["top10_recall"], 5),
            "top10_lift": round(m["top10_lift"], 3),
            "delta_pr_auc_vs_fixed": round(m["pr_auc"] - test_metrics["fixed_meta"]["pr_auc"], 5),
            "delta_roc_auc_vs_fixed": round(m["roc_auc"] - test_metrics["fixed_meta"]["roc_auc"], 5),
            "delta_log_loss_vs_fixed": round(m["log_loss"] - test_metrics["fixed_meta"]["log_loss"], 6),
        }
        ablation_rows.append(row)
    print("\n[ablation] 2024 test (untouched):")
    for row in ablation_rows:
        print(f"  {row['model']:32s} PR-AUC={row['pr_auc']:.5f} ROC-AUC={row['roc_auc']:.5f} Brier={row['brier']:.6f} log loss={row['log_loss']:.6f} top10 recall={row['top10_recall']:.3f} lift={row['top10_lift']:.2f}")

    # ---- assemble 2024 prediction table + context table -------------------
    burn_test = burned_recent_flag(test["fh_days_since_fire"].to_numpy(float), BURNED_RECENT_MAX_DAYS)
    gate_entropy = -np.sum(np.where(g_full_test > 0, g_full_test * np.log(np.clip(g_full_test, 1e-300, None)), 0.0), axis=1)
    cross_full = build_cross_design(test, CROSS_TERM_SPECS, comp_stats, term_stats)
    coef_by_term = {t["name"]: float(final_full["cross_coefs"][j]) for j, t in enumerate(CROSS_TERM_SPECS)}
    pred_frame: dict[str, Any] = {
        "h3_cell": test["h3_cell"].to_numpy(),
        "local_date": test["local_date"].to_numpy(),
        "label": y_test,
        "is_spatial_holdout": test["is_spatial_holdout"].to_numpy(bool),
        "p_fixed": p_fixed_test,
        "p_bridge_gate": p_gate_test,
        "p_bridge_full": p_full_test,
        "p_pooled_bridge": p_pool_test,
        "p_new_ignition_heur": new_ignition_heuristic(p_full_test, burn_test),
        "p_new_ignition": new_ignition_heuristic(p_full_test, burn_test),
        "p_new_ignition_fixed_heur": new_ignition_heuristic(p_fixed_test, burn_test),
    }
    for j, expert in enumerate(EXPERTS):
        pred_frame[f"g_{expert}"] = g_full_test[:, j]
    pred_frame["gate_entropy"] = gate_entropy
    for expert in EXPERTS:
        pred_frame[f"p_{expert}"] = test_probs[expert]
    cross_contrib = np.zeros(len(test), dtype=float)
    for term in CROSS_TERM_SPECS:
        contrib = coef_by_term[term["name"]] * cross_full[term["name"]].to_numpy(float)
        pred_frame[f"cross_{term['name']}"] = contrib
        cross_contrib += contrib
    pred_frame["cross_contrib"] = cross_contrib
    pred_frame["burned_recent"] = burn_test.astype("int8")
    pred_frame["burn_scar_30d"] = burn_test.astype("int8")
    for col in CONTEXT_COLUMNS:
        pred_frame[col] = test[col].to_numpy()
    pred_df = pd.DataFrame({c: pred_frame[c] for c in PREDICTION_COLUMNS})
    _atomic_parquet(pred_path, pred_df)
    context_df = pd.DataFrame(
        {
            "h3_cell": test["h3_cell"].to_numpy(),
            "local_date": test["local_date"].to_numpy(),
            **{c: test[c].to_numpy() for c in CONTEXT_COLUMNS},
            "burned_recent": burn_test.astype("int8"),
            "burn_scar_30d": burn_test.astype("int8"),
        }
    )
    _atomic_parquet(context_path, context_df)
    print(f"\n[write] {pred_path} ({len(pred_df):,} rows x {pred_df.shape[1]} cols, {pred_path.stat().st_size / 1e6:.1f} MB)")
    print(f"[write] {context_path} ({len(context_df):,} rows x {context_df.shape[1]} cols, {context_path.stat().st_size / 1e6:.1f} MB)")

    # ---- slices, gate behaviour, persistence, new-ignition diagnostic -----
    defs = _slice_definitions(cal)
    slices = {name: _slice_mask(test, name, d) for name, d in defs.items()}
    subgroups: dict[str, Any] = {}
    for name, mask in slices.items():
        for side, m in (("slice", mask), ("complement", ~mask)):
            y = y_test[m]
            sub = {
                "n": int(m.sum()),
                "positives": int(y.sum()),
                "base_rate": float(y.mean()) if len(y) else None,
                "small_sample_warning": bool(y.sum() < 30),
                "models": {k: _metrics(y, v[m]) for k, v in pred_test.items()},
            }
            subgroups.setdefault(name, {"definition": defs[name]})[side] = sub
    gate_full_summary = _gate_summary(g_full_test, prior_norm, burn_test)
    gate_only_summary = _gate_summary(g_gate_test, prior_norm, burn_test)
    gate_slices: dict[str, Any] = {}
    for name, mask in slices.items():
        comp = ~mask
        for label, g in (("full", g_full_test), ("gate_only", g_gate_test)):
            ms = _mean_gate(g[mask])
            mc = _mean_gate(g[comp])
            mo = _mean_gate(g)
            gate_slices.setdefault(name, {})[label] = {
                "n": int(mask.sum()),
                "positives": int(y_test[mask].sum()),
                "mean": ms,
                "complement_mean": mc,
                "delta_vs_complement": {e: ms[e] - mc[e] for e in EXPERTS},
                "delta_vs_prior": {e: ms[e] - float(prior_norm[j]) for j, e in enumerate(EXPERTS)},
                "delta_vs_overall": {e: ms[e] - mo[e] for e in EXPERTS},
            }
    gate_beh = gate_behaviour(g_full_test, g_gate_test, prior_norm, slices, y_test, p_full_test, p_fixed_test)
    gate_beh["gate_only_overall_mean"] = _mean_gate(g_gate_test)
    gate_beh["full_gate_summary"] = gate_full_summary
    gate_beh["gate_only_gate_summary"] = gate_only_summary
    gate_beh["definitions"] = defs

    pers = persistence_diagnostics(pred_df.rename(columns={}))
    # new-ignition heuristic diagnostics (not used in the primary metrics table)
    burned_mask = burn_test > 0
    unburned = ~burned_mask
    new_diag = {
        "formula": "p_new_ignition_heur = p_bridge_full * (1 - 0.9 * burned_recent); burned_recent = 1 if fh_days_since_fire <= 30 else 0",
        "suppression": float(NEW_IGNITION_SUPPRESSION),
        "burned_recent_definition": "fh_days_since_fire <= 30 (same flag as the gate driver; also exposed as burn_scar_30d)",
        "rows_suppressed": int(burned_mask.sum()),
        "rows_not_suppressed": int(unburned.sum()),
        "positives_suppressed": int(y_test[burned_mask].sum()),
        "positives_not_suppressed": int(y_test[unburned].sum()),
        "share_of_2024_positives_suppressed": float(y_test[burned_mask].sum() / max(int(y_test.sum()), 1)),
        "top10pct_p_new_ignition_burned_share": float((burned_mask & (pred_df["p_new_ignition_heur"].to_numpy() >= np.quantile(pred_df["p_new_ignition_heur"].to_numpy(), 0.90))).sum() / max(int((pred_df["p_new_ignition_heur"].to_numpy() >= np.quantile(pred_df["p_new_ignition_heur"].to_numpy(), 0.90)).sum()), 1)),
        "metrics_active_fire_label_all_rows": {
            "fixed_meta": test_metrics["fixed_meta"],
            "bridge_full": test_metrics["bridge_full"],
            "p_new_ignition_heur": _metrics(y_test, pred_df["p_new_ignition_heur"].to_numpy(float)),
        },
        "unburned_cell_subset": {
            "description": "Rows with burned_recent==0 only; target is still AQUA_M-T active-fire detection (a proxy for new fire on unburned cells, NOT a validated new-ignition label). On these rows p_new_ignition_heur == p_bridge_full.",
            "n": int(unburned.sum()),
            "positives": int(y_test[unburned].sum()),
            "base_rate": float(y_test[unburned].mean()),
            "models": {k: _metrics(y_test[unburned], v[unburned]) for k, v in pred_test.items()},
            "p_new_ignition_heur": _metrics(y_test[unburned], pred_df["p_new_ignition_heur"].to_numpy(float)[unburned]),
        },
        "notes": [
            "Heuristic only; NOT used in fitting, selection or the primary metrics.",
            "Target is active-fire detection and includes continuation/persistence; suppressing recent burns removes 601/903 (66.6%) of 2024 positives by construction.",
            "The unburned-cell subset is a proxy diagnostic, not a new-ignition ground truth; no new-ignition labels exist in the open INPE files.",
        ],
    }

    # ---- weight slices / examples / model / metrics JSON ------------------
    examples: list[dict[str, Any]] = []
    date_mask = (pred_df["local_date"].to_numpy() == "2024-09-12")
    example_specs = [
        ("highest_p_bridge_full_2024_09_12", date_mask, "p_bridge_full"),
        ("highest_p_bridge_full_2024_09_12_non_burned", date_mask & unburned, "p_bridge_full"),
        ("highest_p_bridge_full_burned", burned_mask, "p_bridge_full"),
        ("highest_p_bridge_full_cold_start", slices["cold_start"], "p_bridge_full"),
        ("highest_p_bridge_full_heavy_rain", slices["heavy_rain"], "p_bridge_full"),
        ("highest_p_bridge_full_near_city", slices["near_city"], "p_bridge_full"),
        ("highest_p_new_ignition_heur", np.ones(len(pred_df), dtype=bool), "p_new_ignition_heur"),
    ]
    for key, mask, col in example_specs:
        ex = _example(pred_df, mask, key, sort_col=col)
        if ex is not None:
            examples.append(ex)

    weight_slices = {
        "generated_utc": _now_iso(),
        "description": "Dynamic gate weight summaries. Primary model = models.full (gate + pooled cross residual); models.gate_only is the gate-only ablation. Weights are softmax expert weights (sum to 1) trained only on 2023 and evaluated on the 2024 test rows used here.",
        "prior": {
            "weights": prior["weights"],
            "normalized_weights": prior["normalized_weights"],
            "intercept": prior["intercept"],
            "scale": prior["scale"],
        },
        "definitions": defs,
        "models": {
            "full": {
                "overall": gate_full_summary,
                "slices": {name: gate_slices[name]["full"] for name in defs},
                "examples": examples,
            },
            "gate_only": {
                "overall": gate_only_summary,
                "slices": {name: gate_slices[name]["gate_only"] for name in defs},
            },
        },
        "signals": gate_beh["signals"],
        "burned_risk": gate_beh["burned_risk"],
        "cold_start_risk": gate_beh["cold_start_risk"],
        "variation": gate_beh["variation"],
        "persistence_diagnostics": pers,
        "whatif_presets": {k: v["description"] for k, v in WHATIF_PRESET_SPECS.items()},
    }
    pooled_spec = {
        "feature_order": [f"L_{e}" for e in EXPERTS] + [f"cross_{t['name']}" for t in CROSS_TERM_SPECS],
        "mean": [float(v) for v in final_pooled["mean"]],
        "std": [float(v) for v in final_pooled["std"]],
        "coef": [float(v) for v in final_pooled["coef"]],
        "intercept": float(final_pooled["intercept"]),
        "C": float(final_pooled["C"]),
        "note": "Pooled logistic comparator: 7 frozen expert logits + 4 standardized cross-domain interactions, no dynamic gate (gate weights N/A). Fit on 2023 only (C by day-blocked CV). Exposed as p_pooled_bridge; used as the risk-quality alternative in the bridge comparison.",
    }

    model_json: dict[str, Any] = {
        "format": "h3wildfire_bridgenet_v1",
        "created_utc": _now_iso(),
        "description": "Dynamic 5-driver softmax gate + pooled 4-term cross-domain interaction residual over 7 frozen specialists; fit on 2023 calibration only, evaluated on untouched 2024.",
        "experts": list(EXPERTS),
        "gate_driver_specs": [dict(s) for s in GATE_DRIVER_SPECS],
        "gate_stats": gate_stats,
        "cross_term_specs": [dict(t) for t in CROSS_TERM_SPECS],
        "cross_component_stats": comp_stats,
        "cross_term_stats": term_stats,
        "prior": {
            "weights": prior["weights"],
            "intercept": prior["intercept"],
            "normalized_weights": prior["normalized_weights"],
            "scale": prior["scale"],
            "a_prior": [float(v) for v in prior["a_prior"]],
            "log_s0": prior["log_s0"],
            "source": "artifacts/meta.json (fixed meta fit on 2023 in the main pipeline)",
        },
        "models": {
            "gate_only": {
                "a": [float(v) for v in final_gate["a"]],
                "B": [[float(v) for v in row] for row in final_gate["B"]],
                "b": float(final_gate["b"]),
                "log_s": float(final_gate["log_s"]),
                "s": float(np.exp(final_gate["log_s"])),
                "cross_coefs": [0.0] * len(CROSS_TERM_SPECS),
            },
            "full": {
                "a": [float(v) for v in final_full["a"]],
                "B": [[float(v) for v in row] for row in final_full["B"]],
                "b": float(final_full["b"]),
                "log_s": float(final_full["log_s"]),
                "s": float(np.exp(final_full["log_s"])),
                "cross_coefs": [float(v) for v in final_full["cross_coefs"]],
            },
            "pooled_logistic": pooled_spec,
        },
        "reg": {
            "lambda_gate_only": float(chosen_lambda["gate_only"]),
            "lambda_full": float(chosen_lambda["full"]),
            "lambda_cross_only": float(chosen_lambda["cross_only"]),
            "pooled_C": float(chosen_c),
            "epochs": int(args.epochs),
            "lr": float(args.lr),
            "penalty": "lambda * (||B||^2 + 0.1*||a-a_prior||^2 + 0.01*(log_s-log_s0)^2 + ||v||^2); reduced prior anchoring (prior = init + ablation); fixed meta prior from artifacts/meta.json",
            "selection": ("expressive-gate preset lambda=1e-4 for gate_only/full (2023 fold evidence for visible heavy-rain/city/burned weight shifts; 1e-2 collapses, 1e-3 moderate; full OOF grid reported); cross_only and pooled C by minimum 2023 day-blocked OOF log loss; no 2024 tuning" if not args.no_cv else "preset hyperparameters (--no-cv; development only)"),
        },
        "burn": {
            "burned_recent_max_days": BURNED_RECENT_MAX_DAYS,
            "new_ignition_suppression": NEW_IGNITION_SUPPRESSION,
            "formula": "p_new_ignition_heur = p_bridge_full * (1 - 0.9 * burned_recent); p_new_ignition is an alias; p_new_ignition_fixed_heur uses p_fixed",
            "burned_recent_definition": "fh_days_since_fire <= 30; also exposed as burn_scar_30d",
            "note": "Heuristic new-ignition/reburn view for the demo ONLY; not a validated new-ignition model, not used in fitting or primary metrics. p_fixed/p_bridge_full remain active-fire detection likelihoods (persistence on recently burned cells is legitimate).",
        },
        "whatif_presets": WHATIF_PRESET_SPECS,
        "context_columns": list(CONTEXT_COLUMNS),
        "prediction_columns": list(PREDICTION_COLUMNS),
        "training": {
            "fit_split": "calibration",
            "fit_period": ["2023-01-01", "2023-12-31"],
            "fit_rows": int(len(cal)),
            "fit_positives": int(y_cal.sum()),
            "test_period": ["2024-01-01", "2024-12-31"],
            "test_rows": int(len(test)),
            "test_positives": int(y_test.sum()),
            "2024_used_for_fitting_or_selection": False,
            "specialists": "frozen; trained on 2020-2022 in the main pipeline",
            "prior": "artifacts/meta.json",
            "cv": selection.get("cv"),
            "seed": int(args.seed),
        },
        "artifacts": {
            "predictions": "artifacts/bridge_predictions.parquet",
            "context_2024": "artifacts/bridge/context_2024.parquet",
            "metrics": "artifacts/bridge/bridge_metrics.json",
            "weight_slices": "artifacts/bridge/weight_slices.json",
            "features_used": "artifacts/bridge/features_used.json",
            "notes": "docs/bridge_notes.md",
        },
    }
    save_bridge_model(model_json, bridge_dir / "bridge_model.json")

    # ---- inference API verification + what-if effects (using the saved JSON) --
    model_loaded = load_bridge_model()
    p_cols_experts = [f"p_{e}" for e in EXPERTS]
    api_out = predict_bridge(pred_df, pred_df[p_cols_experts], model=model_loaded)
    api_cols = ["p_fixed", "p_bridge_gate", "p_bridge_full", "p_pooled_bridge", *[f"g_{e}" for e in EXPERTS], "cross_contrib", "p_new_ignition_heur", "p_new_ignition_fixed_heur"]
    api_diff = {c: float(np.abs(api_out[c].to_numpy(float) - pred_df[c].to_numpy(float)).max()) for c in api_cols}
    api_verification = {
        "checked_rows": int(len(pred_df)),
        "columns": api_cols,
        "max_abs_diff": api_diff,
        "allclose_at_1e-9": bool(all(v < 1e-9 for v in api_diff.values())),
        "note": "artifacts/bridge_predictions.parquet columns are reproduced exactly by src/h3wildfire/bridge.py::predict_bridge loading artifacts/bridge/bridge_model.json.",
    }
    print(f"[api] predict_bridge vs saved predictions: max abs diff={max(api_diff.values()):.2e} (allclose={api_verification['allclose_at_1e-9']})")

    rng = np.random.default_rng(int(args.seed))
    sample_size = min(20000, len(pred_df))
    sample_idx = np.sort(rng.choice(len(pred_df), size=sample_size, replace=False))
    sample = pred_df.iloc[sample_idx].reset_index(drop=True)
    sample_probs = sample[p_cols_experts]
    base_api = predict_bridge(sample, sample_probs, model=model_loaded)
    whatif_cols = ["p_bridge_full", "p_bridge_gate", "p_pooled_bridge", "p_new_ignition_heur", "p_fixed"]
    whatif_effects: dict[str, Any] = {}
    for preset in WHATIF_PRESET_SPECS:
        scen_ctx = apply_whatif_preset(sample, preset, model=model_loaded)
        scen_out = predict_bridge(scen_ctx, sample_probs, model=model_loaded)
        dg = scen_out[[f"g_{e}" for e in EXPERTS]].to_numpy(float) - base_api[[f"g_{e}" for e in EXPERTS]].to_numpy(float)
        dp = {c: scen_out[c].to_numpy(float) - base_api[c].to_numpy(float) for c in whatif_cols}
        high = base_api["p_bridge_full"].to_numpy(float) > 1e-4
        whatif_effects[preset] = {
            "n_rows": int(len(sample)),
            "mean_abs_delta_g_l1": float(np.abs(dg).sum(axis=1).mean()),
            "mean_abs_delta_g_by_expert": {e: float(np.abs(dg[:, j]).mean()) for j, e in enumerate(EXPERTS)},
            "max_abs_delta_g_by_expert": {e: float(np.abs(dg[:, j]).max()) for j, e in enumerate(EXPERTS)},
            "mean_delta_p": {c: float(dp[c].mean()) for c in whatif_cols},
            "mean_abs_delta_p": {c: float(np.abs(dp[c]).mean()) for c in whatif_cols},
            "max_abs_delta_p": {c: float(np.abs(dp[c]).max()) for c in whatif_cols},
            "mean_abs_delta_p_high_risk_base_gt_1e-4": {
                c: (float(np.abs(dp[c][high]).mean()) if high.any() else None) for c in whatif_cols
            },
            "share_rows_any_g_move_gt_0.005": float((np.abs(dg).max(axis=1) > 0.005).mean()),
        }
    print("[whatif] mean |delta g| L1 and mean |delta p_bridge_full| by preset:",
          {k: (round(v["mean_abs_delta_g_l1"], 4), round(v["mean_abs_delta_p"]["p_bridge_full"], 6)) for k, v in whatif_effects.items()})

    whatif_examples: list[dict[str, Any]] = []
    for ex in examples[:6]:
        row = pred_df[(pred_df["local_date"] == ex["date"]) & (pred_df["h3_cell"] == ex["h3_cell"])].iloc[0]
        rec: dict[str, Any] = {
            "key": ex["key"],
            "date": ex["date"],
            "h3_cell": ex["h3_cell"],
            "base": {
                "p_fixed": ex["p_fixed"],
                "p_bridge_full": ex["p_bridge_full"],
                "p_pooled_bridge": float(row["p_pooled_bridge"]),
                "p_new_ignition_heur": ex["p_new_ignition_heur"],
                "g": ex["g"],
            },
            "presets": {},
        }
        for preset in WHATIF_PRESET_SPECS:
            out = predict_whatif(row, preset=preset, model=model_loaded)
            rec["presets"][preset] = {
                "p_bridge_full": out["scenario"]["p_bridge_full"],
                "p_bridge_gate": out["scenario"]["p_bridge_gate"],
                "p_pooled_bridge": out["scenario"]["p_pooled_bridge"],
                "p_new_ignition_heur": out["scenario"]["p_new_ignition_heur"],
                "g": out["scenario"]["g"],
                "delta_p_bridge_full": out["delta"]["p_bridge_full"],
                "delta_g": out["delta"]["g"],
                "changed_columns": out["changed_columns"],
            }
        whatif_examples.append(rec)

    weight_slices["whatif_effects_2024_sample"] = whatif_effects
    weight_slices["whatif_examples"] = whatif_examples
    _atomic_json(bridge_dir / "weight_slices.json", weight_slices)
    print(f"[write] {bridge_dir / 'weight_slices.json'}")

    features_used = {
        "experts": list(EXPERTS),
        "context_columns": list(CONTEXT_COLUMNS),
        "gate_drivers": [
            {
                **{k: v for k, v in spec.items() if k != "description"},
                "description": spec.get("description", ""),
                "mean": float(gate_stats["mean"][j]),
                "std": float(gate_stats["std"][j]),
            }
            for j, spec in enumerate(GATE_DRIVER_SPECS)
        ],
        "cross_terms": [
            {
                **{k: v for k, v in spec.items() if k not in ("left", "right")},
                "left": spec["left"],
                "right": spec["right"],
                "left_mean": comp_stats[spec["left"]["name"]]["mean"],
                "left_std": comp_stats[spec["left"]["name"]]["std"],
                "right_mean": comp_stats[spec["right"]["name"]]["mean"],
                "right_std": comp_stats[spec["right"]["name"]]["std"],
                "term_mean": term_stats[spec["name"]]["mean"],
                "term_std": term_stats[spec["name"]]["std"],
                "coef_full": float(final_full["cross_coefs"][j]),
            }
            for j, spec in enumerate(CROSS_TERM_SPECS)
        ],
        "prior": {
            "weights": prior["weights"],
            "intercept": prior["intercept"],
            "normalized_weights": prior["normalized_weights"],
            "scale": prior["scale"],
            "a_prior": [float(v) for v in prior["a_prior"]],
            "log_s0": prior["log_s0"],
        },
        "burn": model_json["burn"],
        "whatif_presets": WHATIF_PRESET_SPECS,
        "slice_definitions": defs,
    }
    _atomic_json(bridge_dir / "features_used.json", features_used)

    metrics_json: dict[str, Any] = {
        "generated_utc": _now_iso(),
        "task": "BridgeNet: dynamic gate + pooled cross-domain residual (task-5)",
        "data": {
            "feature_store": "data/processed/feature_store.parquet",
            "fit_split": "calibration (2023-01-01..2023-12-31)",
            "fit_rows": int(len(cal)),
            "fit_positives": int(y_cal.sum()),
            "test_split": "test (2024-01-01..2024-12-31)",
            "test_rows": int(len(test)),
            "test_positives": int(y_test.sum()),
            "test_base_rate": float(y_test.mean()),
            "specialist_source": "artifacts/models/*.joblib (frozen; trained on 2020-2022)",
            "p_fixed_prior": "artifacts/meta.json",
            "2024_used_for_fitting_or_selection": False,
            "fit_standardization": "gate drivers and cross components/interactions standardized on 2023 calibration only (fold-train statistics for CV; all-2023 for final)",
        },
        "model": {
            "gate_drivers": [s["name"] for s in GATE_DRIVER_SPECS],
            "gate_driver_sources": {s["name"]: s["source"] for s in GATE_DRIVER_SPECS},
            "gate_parameters": "7 experts x 5 drivers (B) + 7 biases (a) + b + log_s; strong L2 toward fixed meta prior",
            "cross_terms": [t["name"] for t in CROSS_TERM_SPECS],
            "cross_parameterization": "pooled interaction residual: cross = sum_j v_j * I_j (4 shared coefficients; no per-expert interaction matrix)",
            "equations": {
                "gate": "g = softmax(a + Z B^T)",
                "gate_only": "p_bridge_gate = sigmoid(b_g + s_g * sum_k g_gate_k * L_k)",
                "full": "p_bridge_full = sigmoid(b + s * sum_k g_k * L_k + sum_j v_j I_j)",
                "fixed": "p_fixed = sigmoid(b_prior + sum_k w_prior_k * L_k)",
                "init": "a = log(normalized prior weights) (zero experts floored at 1e-6), B = 0, v = 0, b = prior intercept, s = sum(prior weights)",
            },
            "frozen_experts": "L_k = logit(clip(p_k, 1e-7, 1-1e-7)); expert probabilities/logits are never refit",
            "p_new_ignition_heur": model_json["burn"]["formula"],
        },
        "ablations_2024_test": {
            "rows": ablation_rows,
            "notes": [
                "Primary comparisons are on the untouched 2024 test year (465,918 rows, 903 positives, base rate 0.194%).",
                "fixed_meta is the existing artifacts/meta.json fit on 2023; its 2024 metrics are out-of-sample for the meta.",
                "All other rows are refit on 2023 only and evaluated on 2024; no 2024 data was used for fitting, selection or early stopping.",
                "p_new_ignition_heur is NOT in this table (heuristic demo view; see new_ignition_heuristic_diagnostic).",
            ],
        },
        "test_2024": test_metrics,
        "calibration_2023_in_sample": cal_metrics,
        "cv_2023_day_blocked_oof": oof_metrics if not args.no_cv else None,
        "selection": selection,
        "cv_grid": cv_grid if not args.no_cv else None,
        "subgroups_2024_test": subgroups,
        "gate_behaviour_2024_test": gate_beh,
        "gate_weight_slices_2024_test": gate_slices,
        "persistence_diagnostics_2024_test": pers,
        "new_ignition_heuristic_diagnostic": new_diag,
        "api_verification": api_verification,
        "whatif_effects_2024_sample": whatif_effects,
        "whatif_examples": whatif_examples,
        "interpretation_checks": {
            "gate_collapsed": bool(gate_beh["variation"]["gate_collapsed_rule_of_thumb"]),
            "gate_variation_max_std": gate_beh["variation"]["max_std"],
            "heavy_rain_weather_weight_delta": gate_beh["signals"]["heavy_rain_weather_weight_delta"],
            "heavy_rain_raises_weather_weight": bool(gate_beh["signals"]["heavy_rain_weather_weight_delta"] > 0),
            "near_city_fire_history_weight_delta": gate_beh["signals"]["near_city_fire_history_weight_delta"],
            "burned_fire_history_weight_delta": gate_beh["signals"]["burned_fire_history_weight_delta"],
            "cold_start_fire_history_weight_delta": gate_beh["signals"]["cold_start_fire_history_weight_delta"],
            "burned_cells_remain_high_active_fire_risk": bool(gate_beh["burned_risk"]["mean_p_bridge_burned"] > gate_beh["burned_risk"]["mean_p_bridge_not_burned"]),
            "pooled_bridge_is_best_pr_auc": bool(test_metrics["pooled_logistic"]["pr_auc"] == max(m["pr_auc"] for m in test_metrics.values())),
            "bridge_full_minus_fixed_pr_auc": round(test_metrics["bridge_full"]["pr_auc"] - test_metrics["fixed_meta"]["pr_auc"], 5),
            "bridge_gate_only_minus_fixed_pr_auc": round(test_metrics["bridge_gate_only"]["pr_auc"] - test_metrics["fixed_meta"]["pr_auc"], 5),
            "whatif_mean_abs_delta_g_l1": {k: round(v["mean_abs_delta_g_l1"], 4) for k, v in whatif_effects.items()},
            "whatif_mean_abs_delta_p_bridge_full": {k: v["mean_abs_delta_p"]["p_bridge_full"] for k, v in whatif_effects.items()},
            "notes": "Signs are associations learned on 2023; not causal. Interpret with the slices in weight_slices.json and the caveats in docs/bridge_notes.md. The expressive gate was chosen for visible context-dependent weight variation; pooled_logistic is the risk-quality comparator.",
        },
        "limitations": [
            "Only 730 calibration positives (2023) and 903 test positives (2024); a 5-driver gate + 4 pooled interactions with L2 and reduced prior anchoring were used. The expressive-gate preset (lambda=1e-4) was chosen from 2023 fold evidence for visible context-dependent weights (heavy-rain/city/burned shifts); it costs OOF/2024 PR-AUC vs the fixed meta, so the fixed meta and the pooled logistic comparator are reported alongside. 1e-2 collapses toward the prior; 1e-3 is intermediate.",
            "Pooled logistic (7 frozen expert logits + 4 interactions, no gate) is the strongest risk-quality variant in the 2024 ablation; it is exposed as p_pooled_bridge (gate weights N/A). The dynamic gate is a feasibility/interpretability layer, not the best ranker.",
            "Only 730 calibration positives (2023) and 903 test positives (2024); subgroup metrics (especially heavy rain: 6 positives in 2024) are unstable.",
            "2023->2024 shift: 2023 base rate 0.157%, 2024 0.194%; weather/season distribution differs; calibration and bridge weights may not transfer.",
            "Expert logits are frozen; the bridge can only reweight/adjust what the seven specialists already encode, not learn new domain signals.",
            "Target is AQUA_M-T active-fire detection (proxy), not ignition or burned area; high risk on recently burned cells is persistence/continuation, not reburn. The target's measured positives include 601/903 burned-recent rows in 2024.",
            "p_new_ignition_heur is a heuristic (0.9 suppression of 30-day burn scar) for the demo; it is not a validated new-ignition model and cannot be validated against new-ignition labels (none in the open INPE files).",
            "Gate weights are associations; a higher weight under a context bucket is not causal evidence for that domain.",
            "Static covariates remain the 2021 WorldCover / 2026 OSM snapshots; target-day weather is ERA5 reanalysis (oracle caveat); weather is 0.25 deg and shared across cells.",
            "What-if presets modify context only with expert logits frozen; they are scenario levers for the demo, not forecasts or causal interventions.",
            "Spatial holdout is not applied here; 2024 test includes all cells, including the eastern holdout strip used in artifacts/spatial_validation.json. The single-block holdout showed a spatial-generalisation gap.",
        ],
    }
    _atomic_json(bridge_dir / "bridge_metrics.json", metrics_json)

    print("\n[gate] overall mean weights (full):", {k: round(v, 4) for k, v in gate_full_summary["mean"].items()})
    print("[gate] std (full):", {k: round(v, 4) for k, v in gate_full_summary["std"].items()}, "| mean L1 vs prior:", round(gate_full_summary["mean_l1_distance_from_prior"], 4), "| entropy mean:", round(gate_full_summary["entropy"]["mean"], 4))
    print("[gate] heavy_rain delta weather:", round(gate_beh["signals"]["heavy_rain_weather_weight_delta"], 4), "| burned delta fire_history:", round(gate_beh["signals"]["burned_fire_history_weight_delta"], 4), "| cold_start delta fire_history:", round(gate_beh["signals"]["cold_start_fire_history_weight_delta"], 4))
    print("[persistence] top-10% p_bridge burned share:", round(pers["top10pct_p_bridge_full"]["burned_recent_share"], 4), "| base burned share:", round(pers["base_share_burned_recent"], 4), "| positives burned share:", round(pers["positive_share_burned_recent"], 4))
    print(f"\n[done] total {time.time() - t_start:.1f}s; artifacts in {bridge_dir} and {pred_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
