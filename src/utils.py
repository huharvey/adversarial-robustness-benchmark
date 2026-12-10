"""Shared paths and configuration loading."""

from collections.abc import Set
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read YAML, resolving an optional `extends` path relative to the YAML file."""
    return _load_config(path, ())


def _load_config(path: Path, ancestors: tuple[Path, ...]) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in ancestors:
        chain = " -> ".join(str(item) for item in (*ancestors, resolved))
        raise ValueError(f"Circular configuration inheritance: {chain}")

    try:
        with path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}: {error}") from error
    if not isinstance(config, dict):
        raise ValueError(f"Expected a configuration mapping in {path}")
    if "extends" not in config:
        return config

    parent = config.pop("extends")
    if not isinstance(parent, str) or not parent.strip():
        raise ValueError(f"extends must be a nonempty configuration path in {path}")
    base = _load_config(path.parent / parent, (*ancestors, resolved))
    return _merge_config(base, config)


def _merge_config(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Merge mappings recursively and replace all other values."""
    result = base.copy()
    for key, value in overrides.items():
        previous = result.get(key)
        if isinstance(previous, dict) and isinstance(value, dict):
            result[key] = _merge_config(previous, value)
        else:
            result[key] = value
    return result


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
