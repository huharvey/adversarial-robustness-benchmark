"""Compare existing per-image benchmark records on the frozen cohorts."""

import csv
import math
from collections import defaultdict
from pathlib import Path

from experiments._cli import checked_config, experiment_parser
from src.utils import PROJECT_ROOT
from src.visualization import save_figure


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
    parser.epilog = (
        "Use formal per-image results, including the CW distance-threshold run. "
        "The CSV includes full-cohort rows where available and shared-subset rows "
        "for all methods. The figure uses the shared subset."
    )
    parser.add_argument("--input", nargs="+", type=Path, help="Per-sample result CSV files")
    parser.add_argument("--output-dir", type=Path, default=Path("results/architecture_comparison"))
    args = parser.parse_args()
    config = checked_config(parser, args.config)
    if args.check:
        print("03 Architecture comparison: configuration and directories OK")
        return
    if not args.input:
        parser.error("--input requires the formal per-sample result CSV files")
    try:
        write_report(compare(args.input, config), args.output_dir)
    except (OSError, ValueError, KeyError, ImportError) as error:
        parser.exit(1, f"Stage 3 failed: {error}\n")


if __name__ == "__main__":
    main()
