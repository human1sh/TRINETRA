"""Configuration loader and path resolution for unified TRINETRA pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "trinetra.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and attach resolved project root."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)
    cfg["_project_root"] = str(PROJECT_ROOT)
    return cfg


def resolve_path(cfg: dict[str, Any], rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to the TRINETRA project root."""
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return Path(cfg["_project_root"]) / p
