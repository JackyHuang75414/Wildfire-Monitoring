"""Build the H3 risk map (static PNG) and Leaflet time-slider HTML.

Development / smoke run (writes under artifacts_smoke/map):
    python scripts/06_predict_and_map.py \
        --predictions artifacts_smoke/test_predictions.parquet \
        --out-dir artifacts_smoke/map

Final test-year run (defaults; writes under artifacts/map):
    python scripts/06_predict_and_map.py

If the default final predictions file is missing but
``artifacts_smoke/test_predictions.parquet`` exists, the script falls back to
the smoke predictions and writes to ``artifacts_smoke/map``.  Pass
``--predictions`` explicitly to override; relative paths resolve against the
project root.

Outputs (default out-dir):
    risk_map_<YYYY-MM-DD>.png     static map for the selected/highest-risk date
    risk_map_time_slider.html     self-contained Leaflet page with all dates
    map_manifest.json             selection, bins, counts and file metadata
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from h3wildfire.config import load_config  # noqa: E402
from h3wildfire.mapping import (  # noqa: E402
    SELECTION_METRICS,
    build_map_outputs,
    format_manifest_summary,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render an H3 wildfire detection-risk map (static PNG) and an "
            "interactive Leaflet time-slider HTML from a predictions parquet."
        )
    )
    parser.add_argument(
        "--config",
        default=None,
        help="YAML config (default: configs/pantanal_res6.yaml).",
    )
    parser.add_argument(
        "--predictions",
        default=None,
        help=(
            "Predictions parquet (default: artifacts/test_predictions.parquet; "
            "falls back to artifacts_smoke/test_predictions.parquet when the "
            "default is missing). Relative paths resolve against the project root."
        ),
    )
    parser.add_argument(
        "--grid",
        default=None,
        help="H3 grid parquet (default: from config, data/grid/<AOI>_res<N>_cells.parquet).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help=(
            "Output directory (default: artifacts/map, or artifacts_smoke/map when "
            "the smoke predictions are used). Relative paths resolve against the project root."
        ),
    )
    parser.add_argument(
        "--date",
        default=None,
        help="YYYY-MM-DD date to map in the PNG and show initially in the HTML.",
    )
    parser.add_argument(
        "--select-metric",
        default="top10_mean",
        choices=list(SELECTION_METRICS),
        help=(
            "Metric used to pick the default highest-risk date: top10_mean "
            "(mean p_final of the 10 highest cells), p_sum or p_max."
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of top cells shown in the table/panel (default: 10).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="PNG resolution in dots per inch (default: 150).",
    )
    parser.add_argument(
        "--title", default=None, help="Map title (default: '<AOI> - H3 wildfire detection-risk proxy')."
    )
    parser.add_argument(
        "--aoi-name", default=None, help="AOI name used in the default title (default: from config)."
    )
    return parser.parse_args(argv)


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = load_config(args.config)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: could not load config: {exc}", file=sys.stderr)
        return 2
    root = Path(cfg["paths"]["root"]).resolve()

    aoi_name = args.aoi_name or cfg["aoi"]["name"]
    grid_path = (
        _resolve(root, args.grid)
        if args.grid
        else Path(cfg["paths"]["grid"])
        / f"{cfg['aoi']['name']}_res{cfg['h3']['resolution']}_cells.parquet"
    )

    final_predictions = Path(cfg["paths"]["artifacts"]) / "test_predictions.parquet"
    smoke_predictions = root / "artifacts_smoke" / "test_predictions.parquet"
    used_smoke_fallback = False
    if args.predictions is not None:
        predictions_path = _resolve(root, args.predictions)
    elif final_predictions.exists():
        predictions_path = final_predictions
    elif smoke_predictions.exists():
        predictions_path = smoke_predictions
        used_smoke_fallback = True
        print(
            "WARNING: final predictions not found at "
            f"{final_predictions}; using smoke predictions at {smoke_predictions}"
        )
    else:
        print(
            "ERROR: no predictions found. Expected "
            f"{final_predictions} or {smoke_predictions}. Run the training script "
            "first or pass --predictions.",
            file=sys.stderr,
        )
        return 2

    if args.out_dir is not None:
        out_dir = _resolve(root, args.out_dir)
    elif "artifacts_smoke" in predictions_path.resolve().parts or used_smoke_fallback:
        out_dir = root / "artifacts_smoke" / "map"
    else:
        out_dir = Path(cfg["paths"]["artifacts"]) / "map"

    if not predictions_path.exists():
        print(f"ERROR: predictions file not found: {predictions_path}", file=sys.stderr)
        return 2
    if not grid_path.exists():
        print(f"ERROR: grid file not found: {grid_path}", file=sys.stderr)
        return 2

    print("=== H3 wildfire risk map ===")
    print(f"project root: {root}")
    print(f"predictions:  {predictions_path}")
    print(f"grid:         {grid_path}")
    print(f"out-dir:      {out_dir}")
    try:
        manifest = build_map_outputs(
            predictions_path,
            grid_path,
            out_dir,
            date=args.date,
            select_metric=args.select_metric,
            top_k=args.top_k,
            dpi=args.dpi,
            aoi_name=aoi_name,
            title=args.title,
        )
    except Exception as exc:  # noqa: BLE001 - report a concise CLI error
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(format_manifest_summary(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
