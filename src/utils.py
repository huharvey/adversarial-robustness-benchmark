"""Shared paths and configuration loading."""

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read an experiment configuration from a YAML mapping."""
    try:
        with path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}: {error}") from error
    if not isinstance(config, dict):
        raise ValueError(f"Expected a configuration mapping in {path}")
    return config
