"""Build static H3 features from WorldCover, Copernicus DEM and OSM.

Run from anywhere:
    python h3_wildfire/scripts/03_build_static_features.py

Outputs (relative to the project root):
    data/processed/static_features.parquet       one row per H3 cell
    data/interim/static/worldcover_cell.parquet  per-cell WorldCover features
    data/interim/static/terrain_cell.parquet     per-cell DEM features
    data/interim/static/osm_cell.parquet         per-cell OSM features
    data/interim/static/static_features_metadata.json
    data/interim/static/sanity_checks.json
    docs/static_features_notes.md                concise method/limitations memo

Raw data are cached under data/raw/static (WorldCover tiles, DEM tiles/sliver
windows, OSM Overpass JSON + fetch metadata).  Re-running reuses the cache;
pass --force-download to redownload the WorldCover/DEM tiles and --refresh-osm
to refetch Overpass.  If Overpass is unavailable and no cache exists, the
raster-based features are still written and the OSM columns are NaN.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from h3wildfire.config import ensure_dirs, load_config  # noqa: E402
from h3wildfire.static_features import (  # noqa: E402
    build_static_features,
    format_summary,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build static per-cell features for the Pantanal_E H3 pilot from "
            "ESA WorldCover 2021, Copernicus DEM GLO-30 and OpenStreetMap."
        )
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to the YAML config (default: configs/pantanal_res6.yaml).",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Redownload the WorldCover and DEM AOI tiles even if cached.",
    )
    parser.add_argument(
        "--refresh-osm",
        action="store_true",
        help="Refetch the OSM highway/place layers via Overpass instead of using the cache.",
    )
    parser.add_argument(
        "--skip-osm",
        action="store_true",
        help="Skip OSM entirely; raster features are written and OSM columns are NaN.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    cfg["config_path"] = str(Path(args.config).resolve()) if args.config else str(
        PROJECT_ROOT / "configs" / "pantanal_res6.yaml"
    )
    ensure_dirs(cfg)
    print("=== H3 Wildfire static features ===")
    print(f"project root: {cfg['paths']['root']}")
    print(f"config: {cfg['config_path']}")
    summary = build_static_features(
        cfg,
        force_download=args.force_download,
        refresh_osm=args.refresh_osm,
        skip_osm=args.skip_osm,
    )
    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
