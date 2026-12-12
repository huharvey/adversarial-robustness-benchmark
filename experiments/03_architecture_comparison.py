"""Evaluate frozen cohorts and report paired architecture comparisons."""

import csv
import hashlib
import json
import logging
import math
import platform
from collections import defaultdict
from datetime import datetime, timezone
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

from experiments._cli import checked_config, experiment_parser
from src.datasets import read_index
from src.utils import DEFAULT_CONFIG, PROJECT_ROOT
from src.visualization import save_figure


LOGGER = logging.getLogger(__name__)
MODEL_ROLES = ("cnn", "transformer")
SLOW_METHODS = {"cw", "autoattack"}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frozen_samples(config):
    baseline = json.loads((PROJECT_ROOT / "logs/01_clean_baseline.json").read_text(encoding="utf-8"))
    data = config["data"]
    samples, digests = {}, {}
    for key, size_key in (("test_index", "test_size"), ("slow_attack_index", "slow_attack_subset_size")):
        path = PROJECT_ROOT / data[key]
        digest = sha256(path)
        if digest != baseline[f"{key}_sha256"]:
            raise ValueError(f"Index differs from the frozen baseline: {path}")
        records = read_index(path)
        if len(records) != data[size_key]:
            raise ValueError(f"Expected {data[size_key]} samples in {path}")
        samples[key], digests[key] = records, digest
    if not set(samples["slow_attack_index"]).issubset(samples["test_index"]):
        raise ValueError("The slow-method index must be a subset of the test index.")
    return samples, digests


def validate_checkpoint(groups, model, method, budgets, samples):
    expected = {sample.sample_id: sample.label for sample in samples}
    for budget, (summary, rows) in zip(budgets, groups, strict=True):
        epsilon = budget / 255
        if (summary["model"], summary["attack"], summary["epsilon"]) != (model, method, epsilon):
            raise ValueError(f"Unexpected result group for {model}/{method}/{budget}")
        if len(rows) != len(expected) or {row["sample_id"]: row["label"] for row in rows} != expected:
            raise ValueError(f"Sample index mismatch for {model}/{method}/{budget}")
        for row in rows:
            if (
                (row["model"], row["attack"], row["epsilon"]) != (model, method, epsilon)
                or row["clean_correct"] != 1 or row["clean_pred"] != row["label"]
                or row["success"] != (row["adv_pred"] != row["label"])
                or row["adv_correct"] != 1 - row["success"]
                or not 0 <= row["linf"] <= epsilon + 1e-6
                or not math.isfinite(row["l2"]) or row["l2"] < 0
                or (budget == 0 and (row["success"] or row["linf"] or row["l2"]))
            ):
                raise ValueError(f"Inconsistent sample metrics for {model}/{method}/{budget}/{row['sample_id']}")
        successes = sum(row["success"] for row in rows)
        if (summary["num_samples"] != len(rows) or summary["num_success"] != successes
                or not math.isclose(summary["asr"], successes / len(rows))):
            raise ValueError(f"Summary does not match sample metrics for {model}/{method}/{budget}")


def evaluate(config, device_name, batch_size, output, smoke):
    from filelock import FileLock

    wb = import_module("experiments.02_whitebox")
    torch = wb.torch
    device = wb.get_device(device_name)
    if device.type == "cpu":
        torch.set_num_threads(8)
    samples, digests = frozen_samples(config)
    if smoke:
        samples["test_index"] = samples["test_index"][:1]
    roles = ("cnn",) if smoke else MODEL_ROLES
    methods = ("fgsm",) if smoke else config["whitebox"]["methods"]
    budgets = [4] if smoke else config["whitebox"]["epsilon_levels_255"]
    if (batch_size <= 0 or config["epsilon_scale"] != 255 or config["norm"].lower() != "linf"
            or any(not config["attacks"][method].get("enabled", True) for method in methods)):
        raise ValueError("Stage 3 evaluation requires L∞, epsilon scale 255, enabled methods and a positive batch size")
    packages = ("torch", "torchvision", "timm", "pillow", "numpy")
    if not smoke:
        packages += ("autoattack", "adversarial-robustness-toolbox")
    image_dir = PROJECT_ROOT / config["data"]["image_dir"]
    source_files = [Path(__file__), Path(wb.__file__), *(PROJECT_ROOT / "src").rglob("*.py")]
    metadata = {
        "config": config, "smoke": smoke, "index_sha256": digests,
        "image_sha256": {sample.sample_id: sha256(image_dir / sample.image_path)
                         for sample in samples["test_index"]},
        "epsilon_levels_255": budgets, "batch_size": batch_size,
        "device": str(device), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "python": platform.python_version(),
        "packages": {package: version(package) for package in packages},
        "code_sha256": {path.relative_to(PROJECT_ROOT).as_posix(): sha256(path) for path in source_files},
    }
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / ".evaluation.lock", timeout=0):
        manifest = output / "run_config.json"
        if manifest.is_file():
            if json.loads(manifest.read_text(encoding="utf-8")) != metadata:
                raise ValueError(f"Run settings differ from {manifest}; choose another output directory")
        else:
            wb.save_json(manifest, metadata)
        evaluate_groups(wb, config, device, output, batch_size, samples, roles, methods, budgets, smoke)


def evaluate_groups(wb, config, device, output, batch_size, samples, roles, methods, budgets, smoke):
    summaries, all_rows = [], []
    for role in roles:
        name = config["models"][role]["name"]
        classifier = model = loader = None
        for method in methods:
            split = "slow_attack_index" if method in SLOW_METHODS else "test_index"
            loader = None
            budget_groups = [budgets] if method == "cw" else [[budget] for budget in budgets]
            for group in budget_groups:
                suffix = "thresholds" if method == "cw" else str(group[0])
                checkpoint = output / "groups" / f"{role}_{method}_{suffix}.json"
                if checkpoint.is_file():
                    results = json.loads(checkpoint.read_text(encoding="utf-8"))
                    validate_checkpoint(results, name, method, group, samples[split])
                    LOGGER.info("Reused checkpoint %s", checkpoint.name)
                else:
                    if model is None:
                        classifier, model = wb.create_model(role, config, device)
                    if loader is None:
                        loader = wb.create_loader(config, classifier, samples[split], batch_size)
                    if method == "cw":
                        results = wb.run_cw_threshold_experiments(
                            model, name, loader, [budget / 255 for budget in group], config, device, output,
                        )
                    else:
                        results = [wb.run_single_experiment(
                            model, name, loader, method, group[0] / 255, config, device,
                        )]
                    validate_checkpoint(results, name, method, group, samples[split])
                    wb.save_json(checkpoint, results)
                    LOGGER.info("Saved checkpoint %s", checkpoint.name)
                for summary, rows in results:
                    summaries.append({**summary, "sample_index": config["data"][split]})
                    all_rows.extend(rows)
        del loader, model, classifier
        if device.type == "cuda":
            wb.torch.cuda.empty_cache()

    per_sample_path = output / "per_sample_results.csv"
    wb.save_csv(output / "attack_summary.csv", summaries)
    wb.save_csv(per_sample_path, all_rows)
    if not smoke:
        write_report(compare([per_sample_path], config), output)


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def frozen_labels(path, expected_size):
    rows = read_rows(path)
    labels = {row["sample_id"]: int(row["label"]) for row in rows}
    if len(labels) != len(rows) or len(labels) != expected_size:
        raise ValueError(f"Invalid frozen index: {path}")
    return labels


def compare(paths, config):
    data = config["data"]
    full = frozen_labels(PROJECT_ROOT / data["test_index"], data["test_size"])
    subset = frozen_labels(
        PROJECT_ROOT / data["slow_attack_index"], data["slow_attack_subset_size"]
    )
    if not subset.items() <= full.items():
        raise ValueError("The slow-method index must be a subset of the test index.")

    models = [config["models"][role]["name"] for role in ("cnn", "transformer")]
    if len(set(models)) != 2:
        raise ValueError("The configured model names must be distinct.")
    methods = config["whitebox"]["methods"]
    budgets = config["whitebox"]["epsilon_levels_255"]
    groups = {}
    for method in methods:
        for budget in budgets:
            for model in models:
                groups[method, budget, model] = {}

    required = {
        "attack", "epsilon_255", "model", "sample_id", "label",
        "clean_correct", "adv_correct", "success", "linf", "l2",
    }
    for path in paths:
        records = read_rows(path)
        if not records:
            raise ValueError(f"No per-image records in {path}.")
        missing = required - records[0].keys()
        if missing:
            raise ValueError(f"{path}: missing per-image columns: {', '.join(sorted(missing))}")
        for row in records:
            method = row["attack"]
            # Remove round-off from conversion back to 8-bit units.
            budget = round(float(row["epsilon_255"]), 10)
            model = row["model"]
            key = (method, budget, model)
            if key not in groups:
                raise ValueError(f"Unexpected method, budget or model in {path}: {key}")
            sample = row["sample_id"]
            expected = subset if method in {"cw", "autoattack"} else full
            if sample not in expected or int(row["label"]) != expected[sample]:
                raise ValueError(f"Sample or label outside the frozen cohort: {key}, {sample}")
            if sample in groups[key]:
                raise ValueError(f"Duplicate sample: {key}, {sample}")
            success = int(row["success"])
            linf, l2 = float(row["linf"]), float(row["l2"])
            if (
                int(row["clean_correct"]) != 1
                or success not in (0, 1)
                or int(row["adv_correct"]) != 1 - success
                or not 0 <= linf <= budget / 255 + 1e-6
                or not math.isfinite(l2)
                or l2 < 0
                or (budget == 0 and (success or linf or l2))
            ):
                raise ValueError(f"Inconsistent metrics: {key}, {sample}")
            groups[key][sample] = (success, linf, l2)

    comparisons = []
    for method in methods:
        expected = subset if method in {"cw", "autoattack"} else full
        for budget in budgets:
            paired = [groups[method, budget, model] for model in models]
            if any(rows.keys() != expected.keys() for rows in paired):
                raise ValueError(f"Incomplete frozen cohort for {method} at {budget}/255.")
            cohorts = [("frozen_subset", subset)]
            if expected is full:
                cohorts.insert(0, ("frozen_test", full))
            for name, cohort in cohorts:
                result = {
                    "attack": method, "epsilon_255": budget, "cohort": name,
                    "num_samples": len(cohort),
                }
                for role, model, rows in zip(("cnn", "transformer"), models, paired):
                    success, linf, l2 = zip(*(rows[sample] for sample in cohort))
                    result[f"{role}_model"] = model
                    result[f"{role}_asr"] = sum(success) / len(cohort)
                    result[f"{role}_linf_mean"] = sum(linf) / len(cohort)
                    result[f"{role}_l2_mean"] = sum(l2) / len(cohort)
                result["transformer_minus_cnn_pp"] = (
                    result["transformer_asr"] - result["cnn_asr"]
                ) * 100
                comparisons.append(result)
    return comparisons


def write_gap_summary(by_method, path):
    fields = (
        "attack", "num_samples", "num_positive_budgets", "mean_absolute_gap_pp",
        "max_absolute_gap_pp", "budgets_at_max_gap_255",
        "min_absolute_gap_pp", "budgets_at_min_gap_255",
    )
    summaries = []
    for method, points in by_method.items():
        positive = [row for row in points if row["epsilon_255"] > 0]
        if not positive:
            continue
        gaps = [round(abs(row["transformer_minus_cnn_pp"]), 10) for row in positive]
        smallest, largest = min(gaps), max(gaps)
        summaries.append({
            "attack": method,
            "num_samples": positive[0]["num_samples"],
            "num_positive_budgets": len(positive),
            "mean_absolute_gap_pp": sum(gaps) / len(gaps),
            "max_absolute_gap_pp": largest,
            "budgets_at_max_gap_255": ", ".join(
                str(row["epsilon_255"]) for row, gap in zip(positive, gaps) if gap == largest
            ),
            "min_absolute_gap_pp": smallest,
            "budgets_at_min_gap_255": ", ".join(
                str(row["epsilon_255"]) for row, gap in zip(positive, gaps) if gap == smallest
            ),
        })
    summaries.sort(key=lambda row: (-row["mean_absolute_gap_pp"], row["attack"]))
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)


def write_report(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    by_method = defaultdict(list)
    for row in rows:
        if row["cohort"] == "frozen_subset":
            by_method[row["attack"]].append(row)

    figure, axes = plt.subplots(
        len(by_method), 2, squeeze=False, figsize=(10, 3 * len(by_method)),
        constrained_layout=True,
    )
    for (method, points), (budget_axis, distance_axis) in zip(by_method.items(), axes):
        points.sort(key=lambda row: row["epsilon_255"])
        for role in ("cnn", "transformer"):
            asr = [100 * row[f"{role}_asr"] for row in points]
            name = points[0][f"{role}_model"]
            budget_axis.plot([row["epsilon_255"] for row in points], asr, "o-", label=name)
            distance_axis.plot([row[f"{role}_linf_mean"] for row in points], asr, "o-")
        budget_axis.set(xlabel="Budget (epsilon × 255)", ylabel="Success rate (%)")
        budget_axis.set_title(f'{method.upper()} · {points[0]["num_samples"]} samples')
        budget_axis.legend(fontsize="small")
        distance_axis.set(xlabel="Mean measured L-infinity distance", ylabel="Success rate (%)")
        for axis in (budget_axis, distance_axis):
            axis.set_ylim(-2, 102)
            axis.grid(alpha=0.25)

    output.mkdir(parents=True, exist_ok=True)
    save_figure(figure, output / "architecture_comparison.png")
    plt.close(figure)
    write_gap_summary(by_method, output / "architecture_gaps.csv")
    with (output / "architecture_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = experiment_parser(__doc__)
    parser.set_defaults(config=None)
    parser.epilog = (
        "Use formal per-image results, including the CW distance-threshold run. "
        "The CSV includes full-cohort rows where available and shared-subset rows "
        "for all methods. The figure uses the shared subset."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--input", nargs="+", type=Path, help="Report on existing formal per-sample CSV files")
    mode.add_argument("--evaluate", action="store_true", help="Evaluate both frozen cohorts and generate the report")
    mode.add_argument("--smoke", action="store_true", help="Evaluate the first frozen image with ResNet-50 and FGSM")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--output-dir", type=Path, help="Reuse an evaluation directory to resume its saved groups")
    args = parser.parse_args()
    evaluating = args.evaluate or args.smoke
    config_path = args.config or (PROJECT_ROOT / "configs/attack.yaml" if evaluating else DEFAULT_CONFIG)
    config = checked_config(parser, config_path)
    if args.check:
        print("03 Architecture comparison: configuration and directories OK")
        return
    if not (evaluating or args.input):
        parser.error("Specify --input, --evaluate or --smoke")
    try:
        if evaluating:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            mode_name = "smoke" if args.smoke else "full"
            output = args.output_dir or PROJECT_ROOT / "results/stage3" / f"{mode_name}_{timestamp}"
            logging.basicConfig(level=logging.INFO, format="%(message)s")
            evaluate(config, args.device, args.batch_size, output, args.smoke)
        else:
            output = args.output_dir or Path("results/architecture_comparison")
            write_report(compare(args.input, config), output)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Stage 3 failed: {error}\n")


if __name__ == "__main__":
    main()
