"""Train all specialist models, calibrate them, and fit the meta combiner."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from h3wildfire.config import ensure_dirs, load_config  # noqa: E402
from h3wildfire.modeling import train_all  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="YAML config (default: configs/pantanal_res6.yaml)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    train_all(cfg)


if __name__ == "__main__":
    main()
