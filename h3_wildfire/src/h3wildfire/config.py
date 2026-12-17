"""Load the pilot configuration and resolve paths relative to the project root."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "pantanal_res6.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML config and add a resolved project root.

    Paths in the config are interpreted relative to the project root, not the
    current working directory, so scripts can be called from anywhere.
    """
    config_path = Path(path or DEFAULT_CONFIG).resolve()
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    cfg["paths"]["root"] = str(config_path.parents[1])
    root = Path(cfg["paths"]["root"])

    # Resolve every declared path under the project root.
    for key, value in list(cfg["paths"].items()):
        if key == "root" or value is None:
            continue
        p = Path(value)
        cfg["paths"][key] = str(p if p.is_absolute() else root / p)

    return cfg


def ensure_dirs(cfg: dict[str, Any]) -> None:
    """Create declared output directories."""
    for key, value in cfg["paths"].items():
        if key == "root" or value is None:
            continue
        Path(value).mkdir(parents=True, exist_ok=True)
