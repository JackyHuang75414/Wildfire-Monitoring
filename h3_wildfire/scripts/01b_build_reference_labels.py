"""Create reference-satellite (AQUA_M-T) labels from the all-satellite fire tables."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from h3wildfire.config import ensure_dirs, load_config  # noqa: E402
from h3wildfire.fire_reference import build_reference_labels  # noqa: E402


def main() -> None:
    cfg = load_config()
    ensure_dirs(cfg)
    build_reference_labels(cfg)


if __name__ == "__main__":
    main()
