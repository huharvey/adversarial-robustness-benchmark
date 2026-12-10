"""Read and write sample records for the common ImageNet benchmark."""

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

INDEX_FIELDS = ("sample_id", "image_path", "label")


@dataclass(frozen=True)
class IndexedSample:
    """One labeled image, with its path relative to the configured image directory."""

    sample_id: str
    image_path: Path
    label: int


def read_index(path: Path) -> list[IndexedSample]:
    samples = []
    ids = set()
    image_paths = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(INDEX_FIELDS):
            raise ValueError(f"Expected the columns {', '.join(INDEX_FIELDS)} in {path}")
        for row in reader:
            sample_id = row["sample_id"]
            image_name = row["image_path"]
            if not image_name or not row["label"] or None in row:
                raise ValueError(f"Incomplete row in {path}:{reader.line_num}")
            image_path = Path(image_name)
            label = int(row["label"])
            if (not sample_id or sample_id in ids or image_path in image_paths
                    or image_path.is_absolute() or ":" in image_name or "\\" in image_name
                    or image_path == Path(".") or ".." in image_path.parts
                    or not 0 <= label < 1000):
                raise ValueError(f"Invalid or duplicate sample in {path}:{reader.line_num}")
            ids.add(sample_id)
            image_paths.add(image_path)
            samples.append(IndexedSample(sample_id, image_path, label))
    if not samples:
        raise ValueError(f"No samples in {path}")
    return samples


def csv_text(fields: Iterable[str], rows: Iterable[Iterable]) -> str:
    stream = StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(fields)
    writer.writerows(rows)
    return stream.getvalue()


def index_text(samples: Iterable[IndexedSample]) -> str:
    return csv_text(INDEX_FIELDS, (
        (sample.sample_id, sample.image_path.as_posix(), sample.label)
        for sample in samples
    ))
