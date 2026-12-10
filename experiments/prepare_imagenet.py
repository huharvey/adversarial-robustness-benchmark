"""Prepare a fixed 500-image candidate set from the original ImageNet validation split."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from src.datasets import IndexedSample, index_text
from src.utils import DEFAULT_CONFIG, PROJECT_ROOT, load_config, write_artifacts

DATASET = "timm/mini-imagenet"
REVISION = "bd8779f9d33c061ea6e75fdd3bce4e43dd679060"
SHARDS = {
    "test-00000-of-00002.parquet": "c8396c79a7ff683da1513362f241c120897a2579494dd337027326a42c41705c",
    "test-00001-of-00002.parquet": "eb5e3415fc5eea2f64fa5343bcc6d3f846d1204829aabd35adbc4ff92ce5dbbb",
}
PER_CLASS = 5


def prepare(image_dir: Path, candidate_index: Path) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from timm.data import ImageNetInfo

    storage = image_dir / ".source"
    imagenet_labels = {synset: index for index, synset in enumerate(ImageNetInfo().label_names())}
    split_counts = Counter()
    selected_counts = Counter()
    candidates = []
    images = {}
    for name, expected_hash in SHARDS.items():
        path = storage / "data" / name
        if not path.is_file():
            path = Path(hf_hub_download(
                DATASET, filename=f"data/{name}", repo_type="dataset", revision=REVISION,
                local_dir=storage,
            ))
        print(f"Reading {path.name}", flush=True)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
                raise ValueError(f"Unexpected shard checksum for {path}")
        parquet = pq.ParquetFile(path)
        features = json.loads(parquet.schema_arrow.metadata[b"huggingface"])["info"]["features"]
        class_ids = [imagenet_labels[synset] for synset in features["label"]["names"]]
        for batch in parquet.iter_batches(batch_size=128, columns=["image", "label"]):
            for item in batch.to_pylist():
                label = class_ids[item["label"]]
                split_counts[label] += 1
                if selected_counts[label] >= PER_CLASS:
                    continue
                image = item["image"]
                relative_path = Path(image["path"]).name
                sample_id = Path(relative_path).stem
                if not sample_id.startswith("ILSVRC2012_val_") or relative_path in images:
                    raise ValueError(f"Unexpected or duplicate validation filename: {relative_path}")
                candidates.append(IndexedSample(sample_id, Path(relative_path), label))
                images[relative_path] = image["bytes"]
                selected_counts[label] += 1
    if len(split_counts) != 100 or set(split_counts.values()) != {50}:
        raise ValueError("Expected the 5000 original validation images in 100 classes")

    for name, content in images.items():
        existing = image_dir / name
        if existing.is_file() and existing.read_bytes() != content:
            raise ValueError(f"Existing image differs from the source: {existing}")
    index = index_text(sorted(candidates, key=lambda sample: sample.sample_id))
    if candidate_index.exists() and candidate_index.read_bytes() != index.encode("utf-8"):
        raise ValueError(f"Frozen candidate index differs: {candidate_index}")
    for name, content in images.items():
        image = image_dir / name
        if not image.exists():
            write_artifacts({image: content})
    write_artifacts({candidate_index: index.encode("utf-8")}, frozen={candidate_index})
    print(f"Prepared {len(candidates)} images in {len(selected_counts)} classes: {candidate_index}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    try:
        config = load_config(args.config)["data"]
        prepare(PROJECT_ROOT / config["image_dir"], PROJECT_ROOT / config["candidate_index"])
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
