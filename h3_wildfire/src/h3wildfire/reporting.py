"""Generate a compact results markdown from the training artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def _metrics_row(name: str, m: dict[str, Any]) -> str:
    return (
        f"| {name} | {m.get('pr_auc', float('nan')):.4f} | {m.get('roc_auc', float('nan')):.4f} | "
        f"{m.get('brier', float('nan')):.5f} | {m.get('log_loss', float('nan')):.5f} | "
        f"{m.get('top10_recall', float('nan')):.3f} | {m.get('top10_lift', float('nan')):.2f} |"
    )


def write_results(cfg: dict[str, Any]) -> Path:
    artifacts = Path(cfg["paths"]["artifacts"])
    processed = Path(cfg["paths"]["processed"])
    metrics = json.loads((artifacts / "metrics.json").read_text(encoding="utf-8"))
    meta = json.loads((artifacts / "meta.json").read_text(encoding="utf-8"))

    lines: list[str] = []
    test_window = metrics.get("setting", {}).get("test", "test")
    test_year = str(test_window).split("..")[-1][:4] if ".." in str(test_window) else str(test_window)
    lines.append("# H3 Wildfire MVP — Results Tables\n")
    lines.append(
        "Generated from `artifacts/metrics.json`. Test metrics below are on the "
        f"untouched {test_year} test split; meta weights are fitted on the calibration "
        "window; label counts cover 2019–2024. Raw JSON is in `artifacts/metrics.json`.\n"
    )

    lines.append(f"## Test metrics ({test_year}, AQUA_M-T reference-like label)\n")
    lines.append("| Model | PR-AUC | ROC-AUC | Brier | Log loss | Top-10% recall | Top-10% lift |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name, info in metrics.get("specialists", {}).items():
        lines.append(_metrics_row(f"{name} specialist", info.get("test", {})))
    for key, label in [
        ("meta", "Meta combiner (non-negative logistic)"),
        ("equal_average", "Equal probability average"),
        ("single_all_features_baseline", "Single all-feature LightGBM"),
        ("weather_wind_baseline", "Weather + wind LightGBM"),
        ("persistence_baseline", "Persistence logistic (1d/3d)"),
        ("climatology_baseline", "Cell x month climatology"),
    ]:
        if key in metrics and "test" in metrics[key]:
            lines.append(_metrics_row(label, metrics[key]["test"]))
    lines.append("")

    lines.append("## Meta weights (fit on 2023 only)\n")
    lines.append("| Specialist | Weight | Normalized |")
    lines.append("|---|---:|---:|")
    for name, weight in meta.get("weights", {}).items():
        norm = meta.get("normalized_weights", {}).get(name)
        lines.append(f"| {name} | {weight:.4f} | {norm if norm is None else f'{norm:.3f}'} |")
    lines.append(f"\nIntercept: {meta.get('intercept', float('nan')):.4f}. Weights are not causal or independent domain attributions.\n")

    lines.append("## Subgroup checks (meta combiner)\n")
    lines.append("| Subset | Rows | Positives | Base rate | PR-AUC | ROC-AUC | Top-10% lift |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name, m in metrics.get("meta", {}).get("test_by_season", {}).items():
        lines.append(
            f"| {name} | {m['n']:,} | {m['positives']:,} | {m['base_rate']:.5f} | "
            f"{m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['top10_lift']:.2f} |"
        )
    lines.append("")

    lines.append("## Per-day ranking among cells on days with at least one positive\n")
    lines.append("| Model | Days | Precision@5 | Recall@5 | Precision@10 | Recall@10 | Precision@20 | Recall@20 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key, label in [
        ("meta", "Meta combiner"),
        ("single_all_features_baseline", "Single all-feature LightGBM"),
        ("persistence_baseline", "Persistence logistic"),
        ("climatology_baseline", "Climatology"),
    ]:
        if key == "meta":
            r = metrics.get("meta", {}).get("test_per_day_ranking", {})
        else:
            r = metrics.get(key, {}).get("test_per_day_ranking", {})
        if not r:
            continue
        lines.append(
            f"| {label} | {r.get('days_with_fire', 0)} | {r.get('mean_precision@5', float('nan')):.4f} | "
            f"{r.get('mean_recall@5', float('nan')):.3f} | {r.get('mean_precision@10', float('nan')):.4f} | "
            f"{r.get('mean_recall@10', float('nan')):.3f} | {r.get('mean_precision@20', float('nan')):.4f} | "
            f"{r.get('mean_recall@20', float('nan')):.3f} |"
        )
    lines.append("")

    lines.append("## Top mean-absolute SHAP features per specialist (test sample)\n")
    for name, info in metrics.get("specialists", {}).items():
        top = info.get("top_shap", [])[:5]
        if not top:
            continue
        lines.append(f"### {name}\n")
        lines.append("| Feature | Mean |SHAP| | Mean signed SHAP |")
        lines.append("|---|---:|---:|")
        for row in top:
            lines.append(f"| {row['feature']} | {row['mean_abs_shap']:.4f} | {row['mean_signed_shap']:+.4f} |")
        lines.append("")

    baseline_top = metrics.get("single_all_features_baseline", {}).get("top_shap", [])[:10]
    if baseline_top:
        lines.append("## Top mean-absolute SHAP features — single all-feature LightGBM\n")
        lines.append("| Feature | Mean |SHAP| | Mean signed SHAP |")
        lines.append("|---|---:|---:|")
        for row in baseline_top:
            lines.append(f"| {row['feature']} | {row['mean_abs_shap']:.4f} | {row['mean_signed_shap']:+.4f} |")
        lines.append("")

    summary_path = processed / "fire_cell_day_ref_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        lines.append("## Primary label counts\n")
        lines.append(f"Reference-like satellite `{summary.get('satellite')}`: {summary.get('points', 0):,} detections, "
                     f"{summary.get('cell_days', 0):,} positive cell-days, {summary.get('unique_cells', 0):,} cells.\n")
        lines.append("| Year | Positive cell-days |")
        lines.append("|---|---:|")
        for year, count in summary.get("by_year", {}).items():
            lines.append(f"| {year} | {count:,} |")
        lines.append("")
        lines.append(f"_{summary.get('note', '')}_\n")

    lines.append("## Caveats\n")
    lines.append("- Label is AQUA_M-T active-fire **detection**, not ignition or burned area.")
    lines.append("- Target-day ERA5 weather is a perfect-forecast upper bound; archived forecast issue times are not used.")
    lines.append("- 2020 is an extreme fire year in training; 2023 is mild; 2024 prevalence differs.")
    lines.append("- Spatial generalisation is not validated; the eastern-strip flag was not excluded from base training.")
    lines.append("- Static specialists receive shared weather context; elevation is shared by wind and terrain.")
    lines.append("- Brier/log loss are dominated by the rare-event base rate; PR-AUC, top-10% lift and per-day ranking are more informative.")
    out = artifacts / "results_tables.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    return out
