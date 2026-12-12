"""Reconstruct paired FGSM examples from the frozen Stage 3 benchmark."""

import json
from collections import Counter
from importlib import import_module
from pathlib import Path

from experiments._cli import checked_config, experiment_parser
from src.attacks import build_attack
from src.datasets import csv_text
from src.utils import PROJECT_ROOT, write_artifacts

stage3 = import_module("experiments.03_architecture_comparison")
RUN = PROJECT_ROOT / "results/stage3/full_l4_20261212_054157"
LEVELS = (0, 1, 2, 4, 8, 16, 32)


def select_cases(records, samples, models):
    """Take the lowest frozen ID per paired outcome, before local inference."""
    groups = Counter()
    selected = []
    failures = []
    for sample in sorted(samples, key=lambda item: item.sample_id):
        sid = sample.sample_id
        outcome = []
        for model in models:
            def succeeded(method, k):
                return int(records[model, method, k, sid]["success"])

            hits = [k for k in LEVELS[1:] if succeeded("fgsm", k)]
            outcome.append(32 in hits)
            if 32 not in hits:
                failures.append((sid, sample.label, model, " ".join(map(str, hits)),
                                 succeeded("pgd", 1), succeeded("pgd", 2), succeeded("pgd", 4)))
        pair = tuple(outcome)
        if not groups[pair]:
            selected.append(sample)
        groups[pair] += 1
    if len(groups) != 4:
        raise ValueError("Expected all four paired FGSM outcomes at 32/255")
    print("FGSM at 32/255 (CNN success, ViT success):", dict(groups))
    return selected, failures


def load_cases(config, run):
    manifest = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    indices, digests = stage3.frozen_samples(config)
    specs = [config["models"][role] for role in stage3.MODEL_ROLES]
    if (digests != manifest["index_sha256"] or manifest["epsilon_levels_255"] != list(LEVELS)
            or any(config["models"][role] != manifest["config"]["models"][role]
                   for role in stage3.MODEL_ROLES)):
        raise ValueError("Stage 3 indices, budgets or models do not match")

    path = run / "per_sample_results.csv"
    stage3.compare([path], config)  # Check complete groups, labels, flags and distances.
    records = {}
    for row in stage3.read_rows(path):
        k = round(float(row["epsilon_255"]), 10)
        if (row["label"] != row["clean_pred"]
                or int(row["success"]) != (row["adv_pred"] != row["label"])):
            raise ValueError(f"Inconsistent predictions for {row['sample_id']}")
        records[row["model"], row["attack"], k, row["sample_id"]] = row
    selected, failures = select_cases(records, indices["test_index"], [s["name"] for s in specs])
    for sample in selected:
        path = PROJECT_ROOT / config["data"]["image_dir"] / sample.image_path
        if stage3.sha256(path) != manifest["image_sha256"][sample.sample_id]:
            raise ValueError(f"Image differs from Stage 3: {path}")
    return selected, failures, records


def true_margin(logits, labels):
    """True-class logit minus the largest logit among all other classes."""
    index = labels[:, None]
    competitor = logits.scatter(1, index, float("-inf")).amax(1)
    return logits.gather(1, index).squeeze(1) - competitor


def replay(config, role, samples, records):
    import torch
    from timm.data import ImageNetInfo

    wb = import_module("experiments.02_whitebox")
    spec = config["models"][role]
    classifier, model = wb.create_model(role, config, torch.device("cpu"))
    clean, labels, _ = next(iter(wb.create_loader(config, classifier, samples, len(samples))))
    names = ImageNetInfo()
    matches = 0
    results = {s.sample_id: {} for s in samples}
    for k in LEVELS:
        x = build_attack("fgsm", eps=k / 255)(model, clean, labels) if k else clean
        with torch.no_grad():
            logits = model(x)
            pred = logits.argmax(1)
            margin = true_margin(logits, labels)
            delta = (x - clean).flatten(1)
            linf = delta.abs().amax(1)
            if (not torch.isfinite(logits).all() or not ((x >= 0) & (x <= 1)).all()
                    or (linf > k / 255 + 1e-6).any()):
                raise ValueError(f"Invalid logits, pixels or distance at k={k}")

        for i, sample in enumerate(samples):
            sid = sample.sample_id
            ref = records[spec["name"], "fgsm", k, sid]
            prediction = pred[i].item()
            if ((k in (0, 32) and (prediction != sample.label) != bool(int(ref["success"])))
                    or abs(linf[i].item() - float(ref["linf"])) > 1e-6):
                raise ValueError(f"Stage 3 mismatch: {spec['name']} {sid} k={k}, "
                                 f"Top-1 {prediction} vs {ref['adv_pred']}, "
                                 f"Linf {linf[i].item()} vs {ref['linf']}")
            if prediction == int(ref["adv_pred"]):
                matches += 1
            else:
                print(f"Top-1 mismatch {spec['name']} {sid} k={k}: "
                      f"CPU {prediction}, Stage 3 {ref['adv_pred']}")
            # Fraction of scalar RGB components whose step falls short of the budget.
            below = (delta[i].abs() < k / 255 - 1e-6).float().mean()
            metrics = dict(sample_id=sid, model=spec["name"], epsilon_255=k, label=sample.label,
                           pred=prediction, pred_name=names.index_to_description(prediction).split(",")[0],
                           success=int(prediction != sample.label), margin=margin[i].item(),
                           linf=linf[i].item(), l2=delta[i].norm().item(),
                           below_budget_fraction=below.item(),
                           stage3_pred=int(ref["adv_pred"]), stage3_linf=float(ref["linf"]))
            results[sid][k] = (metrics, x[i].permute(1, 2, 0).numpy())
    print(f"{spec['name']}: Top-1 matches {matches}/{len(samples) * len(LEVELS)}, Linf OK")
    return results


def main():
    parser = experiment_parser("04 Visualization | paired FGSM replay on an isolated CPU")
    parser.add_argument("--run", type=Path, default=RUN, help="published Stage 3 directory")
    args = parser.parse_args()
    config = checked_config(parser, args.config)
    if args.check:
        print("04 Visualization: configuration and directories OK")
        return

    import torch
    from src.visualization import case_figure

    torch.set_num_threads(8)
    samples, failures, records = load_cases(config, args.run)
    runs = [replay(config, role, samples, records) for role in stage3.MODEL_ROLES]
    rows = [metrics for run in runs for case in run.values() for metrics, _ in case.values()]
    tables = PROJECT_ROOT / config["paths"]["tables"]
    figures = PROJECT_ROOT / config["paths"]["figures"]
    outputs = {
        tables / "stage4_cases.csv": csv_text(rows[0], (r.values() for r in rows)).encode(),
        tables / "stage4_failures.csv": csv_text(
            ("sample_id", "label", "model", "fgsm_success_levels_255",
             "pgd_success_1", "pgd_success_2", "pgd_success_4"), failures).encode(),
    }
    for sample in samples:
        sid = sample.sample_id
        outputs[figures / f"fgsm_{sid}.png"] = case_figure(sid, [run[sid] for run in runs])
    write_artifacts(outputs)
    print(f"Saved {len(samples)} figures, {len(rows)} replay rows and {len(failures)} failures")


if __name__ == "__main__":
    main()
