"""Records shared by image loading and frozen test-set selection."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class IndexedSample:
    """One labeled image, with its path relative to the configured image directory."""

    sample_id: str
    image_path: Path
    label: int
