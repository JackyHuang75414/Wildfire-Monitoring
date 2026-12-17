"""Download/cache Open-Meteo weather and build H3 cell-day weather features.

Run:
    python h3_wildfire/scripts/02_download_weather.py
    python h3_wildfire/scripts/02_download_weather.py --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from h3wildfire.config import ensure_dirs, load_config  # noqa: E402
from h3wildfire.weather import download_hourly, build_grid_daily, build_cell_daily  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Re-download cached weather JSON")
    parser.add_argument("--only-cell-daily", action="store_true", help="Skip network/cache parsing")
    args = parser.parse_args()
    cfg = load_config()
    ensure_dirs(cfg)
    if args.only_cell_daily:
        build_cell_daily(cfg)
        return
    download_hourly(cfg, force=args.force)
    grid_daily = build_grid_daily(cfg, force=args.force)
    build_cell_daily(cfg, grid_daily=grid_daily)


if __name__ == "__main__":
    main()
