"""Build and save the H3 pilot cell table.

Run from anywhere:
    python h3_wildfire/scripts/00_build_h3_grid.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from h3wildfire.config import ensure_dirs, load_config  # noqa: E402
from h3wildfire.grid import load_or_build_cells  # noqa: E402


def main() -> None:
    cfg = load_config()
    ensure_dirs(cfg)
    cells = load_or_build_cells(cfg, force=True)
    out = Path(cfg["paths"]["grid"]) / f"{cfg['aoi']['name']}_res{cfg['h3']['resolution']}_cells.parquet"
    print(f"Wrote {len(cells)} cells to {out}")
    print(cells[["h3_cell", "lat", "lon", "parent_h3_res4"]].head().to_string(index=False))


if __name__ == "__main__":
    main()
