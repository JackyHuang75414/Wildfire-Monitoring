"""Download INPE BDQueimadas active-fire archives and build the H3 fire tables.

What this script does
---------------------
1. Downloads the INPE Programa Queimadas annual "all satellites" archives
   ``focos_br_todos-sats_<year>.zip`` for the years in ``labels.years`` of the
   YAML config (2019-2024 by default) and caches them under ``data/raw/fire``
   together with a SHA-256 provenance manifest (``data/raw/fire/manifest.json``).
   Cached archives are verified and reused; a year that is unavailable at the
   source is reported and skipped while the available years are processed.
2. Streams each (large) CSV from the ZIP in chunks, keeps detections inside the
   AOI bounding box, removes exact duplicate source rows (counted), assigns each
   detection to an H3 cell, keeps only cells in the pilot grid, converts the
   UTC overpass time ``data_pas`` to ``America/Cuiaba`` local time and attributes
   each detection to its local calendar day.
3. Writes:

   * ``data/interim/fire_points.parquet`` -- one row per retained detection.
   * ``data/processed/fire_cell_day.parquet`` -- one row per cell and local day
     with at least one detection (positive cell-days only).

4. Prints sanity checks (AOI count, rows by year/state/satellite, date range,
   missing values, FRP coverage, positive cell-days vs total grid-days, and
   reconciliation checks).

Source and licence
------------------
INPE BDQueimadas, product ``focos_br_todos-sats``:
https://dataserver-coids.inpe.br/queimadas/queimadas/focos/csv/anual/Brasil_todos_sats/
Data are distributed by INPE's Programa Queimadas under CC BY-SA 4.0
(https://data.inpe.br/queimadas/portal/faq/, items 36 and 46). Please cite:
INPE. Banco de Dados de queimadas. http://www.inpe.br/queimadas/bdqueimadas

Usage
-----
Run from anywhere (paths in the config are resolved relative to the project
root)::

    python h3_wildfire/scripts/01_download_fire.py
    python h3_wildfire/scripts/01_download_fire.py --years 2019 2020
    python h3_wildfire/scripts/01_download_fire.py --refresh       # re-download
    python h3_wildfire/scripts/01_download_fire.py --offline       # cache only
    python h3_wildfire/scripts/01_download_fire.py --dry-run       # no parquet writes
    python h3_wildfire/scripts/01_download_fire.py --config path/to/config.yaml

The pipeline is deterministic: source archives are pinned by SHA-256 in the
manifest, rows are sorted, and the sanity report ends with reconciliation
checks. See ``docs/fire_ingest_notes.md`` for the data memo and caveats.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from h3wildfire.config import load_config  # noqa: E402
from h3wildfire.fire_data import format_sanity_report, run_ingest  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="01_download_fire.py",
        description=(
            "Download/cache INPE BDQueimadas annual active-fire archives, build "
            "the H3 point and cell-day fire tables, and print sanity checks."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python h3_wildfire/scripts/01_download_fire.py\n"
            "  python h3_wildfire/scripts/01_download_fire.py --years 2019 2020 --refresh\n"
            "  python h3_wildfire/scripts/01_download_fire.py --offline --dry-run\n"
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to the YAML config (default: configs/pantanal_res6.yaml).",
    )
    parser.add_argument(
        "--years",
        nargs="+",
        default=None,
        metavar="YEAR",
        help=(
            "Source years to ingest, space- or comma-separated "
            "(default: labels.years from the config)."
        ),
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-download cached annual archives instead of reusing them.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Never download; use only valid cached archives (missing years are skipped).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the full ingestion and sanity checks without writing parquet outputs.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=500_000,
        help="CSV rows per streamed chunk (default: 500000).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level for progress messages (default: INFO).",
    )
    return parser.parse_args(argv)


def _parse_years(values: list[str] | None) -> list[int] | None:
    """Turn ``['2019', '2020,2021']`` into ``[2019, 2020, 2021]``."""
    if values is None:
        return None
    years: list[int] = []
    for value in values:
        for part in str(value).split(","):
            part = part.strip()
            if part:
                years.append(int(part))
    return sorted(set(years))


def main(argv: list[str] | None = None) -> int:
    """Entry point: ingest, print the sanity report, return a process exit code."""
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(message)s",
        stream=sys.stdout,
        force=True,
    )
    cfg = load_config(args.config)
    years = _parse_years(args.years)
    result = run_ingest(
        cfg,
        years=years,
        refresh=args.refresh,
        write=not args.dry_run,
        chunksize=args.chunksize,
        allow_download=not args.offline,
    )
    print()
    print(format_sanity_report(result.report))

    if not result.years_ingested:  # pragma: no cover - run_ingest raises first
        print("ERROR: no source year could be ingested.")
        return 1
    if result.missing_years:
        print(
            f"\nNOTE: source years {result.missing_years} were unavailable; "
            f"outputs cover {result.years_ingested}."
        )
    if args.dry_run:
        print("\nDry run: no parquet outputs were written.")
    else:
        print(
            "\nDone. Outputs:\n"
            f"  {result.output_paths['fire_points']}\n"
            f"  {result.output_paths['fire_cell_day']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
