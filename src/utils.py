"""Shared paths and configuration loading."""

from collections.abc import Set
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


def write_artifacts(outputs: dict[Path, bytes], *, frozen: Set[Path] = frozenset()) -> None:
    """Check frozen files before writing and replace each output atomically."""
    from tempfile import NamedTemporaryFile

    for path in frozen:
        if path.exists() and path.read_bytes() != outputs[path]:
            raise ValueError(f"Frozen index differs: {path}. Use a separate output path.")
    for path, content in outputs.items():
        if path.exists() and path.read_bytes() == content:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            staged = Path(stream.name)
        try:
            staged.write_bytes(content)
            if path in frozen:
                try:
                    path.hardlink_to(staged)
                except FileExistsError:
                    if path.read_bytes() != content:
                        raise ValueError(f"Frozen index differs: {path}") from None
            else:
                staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
