"""Run the contiguous eastern-strip spatial block holdout check."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from h3wildfire.config import load_config  # noqa: E402
from h3wildfire.spatial_check import run_spatial_check  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    run_spatial_check(load_config(args.config))


if __name__ == "__main__":
    main()
