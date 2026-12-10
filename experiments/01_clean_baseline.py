"""Measure clean ImageNet accuracy and freeze the common test indices."""

import hashlib
import json
import platform
import random
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from experiments._cli import checked_config, experiment_parser
from src.datasets import INDEX_FIELDS, IndexedSample, csv_text, index_text, read_index
from src.metrics import accuracy
from src.utils import PROJECT_ROOT, write_artifacts

MODEL_ROLES = ("cnn", "transformer")


def freeze_samples(
    common: list[IndexedSample], test_size: int, subset_size: int, seed: int,
) -> tuple[list[IndexedSample], list[IndexedSample]]:
    if not 0 < subset_size <= test_size:
        raise ValueError("Require 0 < data.slow_attack_subset_size <= data.test_size")
    if len(common) < test_size:
        raise ValueError(f"Only {len(common)} images classified correctly by both; need {test_size}")
    ordered = sorted(common, key=lambda sample: sample.sample_id)
    test = sorted(random.Random(seed).sample(ordered, test_size), key=lambda sample: sample.sample_id)
    subset = sorted(random.Random(seed).sample(test, subset_size), key=lambda sample: sample.sample_id)
    return test, subset


def predict(classifier, samples: list[IndexedSample], image_dir: Path, device, batch_size: int) -> list[int]:
    import torch
    from PIL import Image

    predictions = []
    with torch.inference_mode():
        for start in range(0, len(samples), batch_size):
            pixels = []
            for sample in samples[start:start + batch_size]:
                with Image.open(image_dir / sample.image_path) as image:
                    pixels.append(classifier.preprocess(image.convert("RGB")))
            batch = torch.stack(pixels).to(device)
            predictions.extend(classifier(batch).argmax(dim=1).tolist())
            if len(predictions) % (batch_size * 8) == 0 or len(predictions) == len(samples):
                print(f"  {len(predictions)}/{len(samples)}", flush=True)
    return predictions


def run(config: dict, config_path: Path, device_name: str, batch_size: int, cpu_threads: int) -> None:
    import torch
    from src.models import load_classifier

    if batch_size <= 0 or cpu_threads <= 0:
        raise ValueError("--batch-size and --cpu-threads must be positive")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in the current PyTorch environment")
    device = torch.device(device_name)
    if device.type == "cpu":
        torch.set_num_threads(cpu_threads)

    data = config["data"]
    candidate_index = PROJECT_ROOT / data["candidate_index"]
    if not candidate_index.is_file():
        raise ValueError("Candidate index is missing. Run python -m experiments.prepare_imagenet first.")
    samples = read_index(candidate_index)
    labels = [sample.label for sample in samples]
    image_dir = PROJECT_ROOT / data["image_dir"]
    weights_dir = PROJECT_ROOT / config["models"]["weights_dir"]

    predictions = {}
    models = {}
    summaries = []
    for role in MODEL_ROLES:
        spec = config["models"][role]
        print(f"Evaluating {spec['name']} on {device}", flush=True)
        classifier = load_classifier(spec, weights_dir, device, config["image_size"])
        predicted = predict(classifier, samples, image_dir, device, batch_size)
        predictions[role] = predicted
        models[role] = {**spec, "preprocessing": classifier.data_config}
        top1 = accuracy(predicted, labels)
        correct = sum(prediction == label for prediction, label in zip(predicted, labels, strict=True))
        summaries.append((role, spec["name"], len(samples), correct, f"{top1:.6f}"))
        print(f"  Top-1: {correct}/{len(samples)} ({top1:.2%})", flush=True)
        del classifier

    candidate_predictions = list(zip(
        samples, predictions["cnn"], predictions["transformer"], strict=True,
    ))
    common = [sample for sample, cnn, vit in candidate_predictions if sample.label == cnn == vit]
    seed = config["seed"]
    test, subset = freeze_samples(common, data["test_size"], data["slow_attack_subset_size"], seed)
    test_ids = {sample.sample_id for sample in test}
    subset_ids = {sample.sample_id for sample in subset}
    test_path = PROJECT_ROOT / data["test_index"]
    subset_path = PROJECT_ROOT / data["slow_attack_index"]
    tables = PROJECT_ROOT / config["paths"]["tables"]
    logs = PROJECT_ROOT / config["paths"]["logs"]
    index_contents = {
        test_path: index_text(test).encode("utf-8"),
        subset_path: index_text(subset).encode("utf-8"),
    }
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config_path.name,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "dataset": data["dataset"],
        "candidate_index": data["candidate_index"],
        "candidate_index_sha256": hashlib.sha256(candidate_index.read_bytes()).hexdigest(),
        "candidate_count": len(samples),
        "common_correct_count": len(common),
        "test_index": data["test_index"],
        "test_index_sha256": hashlib.sha256(index_contents[test_path]).hexdigest(),
        "test_count": len(test),
        "slow_attack_index": data["slow_attack_index"],
        "slow_attack_index_sha256": hashlib.sha256(index_contents[subset_path]).hexdigest(),
        "slow_attack_count": len(subset),
        "seed": seed,
        "models": models,
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": version("torchvision"),
            "timm": version("timm"),
            "pillow": version("Pillow"),
            "device": str(device),
            "cuda": torch.version.cuda,
            "batch_size": batch_size,
            "cpu_threads": torch.get_num_threads(),
        },
    }
    if device.type == "cuda":
        record["environment"]["gpu"] = torch.cuda.get_device_name(device)
    write_artifacts({
        **index_contents,
        tables / "clean_baseline.csv": csv_text(
            ("role", "model", "candidate_count", "correct_count", "top1_accuracy"), summaries,
        ).encode("utf-8"),
        tables / "clean_predictions.csv": csv_text(
            (*INDEX_FIELDS, "cnn_top1", "transformer_top1", "in_test", "in_slow_subset"),
            (
                (sample.sample_id, sample.image_path.as_posix(), sample.label, cnn, vit,
                 int(sample.sample_id in test_ids), int(sample.sample_id in subset_ids))
                for sample, cnn, vit in candidate_predictions
            ),
        ).encode("utf-8"),
        logs / "01_clean_baseline.json": (json.dumps(record, indent=2) + "\n").encode("utf-8"),
    }, frozen={test_path, subset_path})
    print(f"Common correct: {len(common)}/{len(samples)}; frozen: {len(test)} + {len(subset)} subset")


def main() -> None:
    description = "01 Clean baseline"
    parser = experiment_parser(description)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cpu-threads", type=int, default=8)
    args = parser.parse_args()
    config = checked_config(parser, args.config)
    if args.check:
        print(f"{description}: configuration and directories OK ({args.config.resolve()})")
        return
    try:
        run(config, args.config, args.device, args.batch_size, args.cpu_threads)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
