"""Bidirectional FGSM transfer on two frozen ImageNet classifiers."""

import csv
import json
from importlib import import_module
from time import monotonic

from experiments._cli import checked_config, experiment_parser
from src.datasets import csv_text
from src.utils import PROJECT_ROOT, write_artifacts

stage3 = import_module("experiments.03_architecture_comparison")
MANIFEST = PROJECT_ROOT / "results/stage3/full_l4_20261212_054157/run_config.json"
ROLES = stage3.MODEL_ROLES


def predictions(model, pixels):
    import torch

    with torch.inference_mode():
        logits = model(pixels)
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite classifier output")
        return logits.argmax(1).tolist()


def transfer_batch(models, crop, pixels, labels, ids, levels):
    """The target only scores the identical, unquantized NCHW pixels."""
    import torch
    from src.attacks.fgsm import FGSM

    clean = {role: predictions(models[role], pixels) for role in ROLES}
    for source, target in (ROLES, ROLES[::-1]):
        direction = FGSM.direction(models[source], pixels, labels)
        if not torch.isfinite(direction).all():
            raise ValueError("Invalid source direction")
        for k in levels:
            adv = (pixels + (k / 255) * direction).clamp(0, 1)
            delta = (adv - pixels).flatten(1)
            linf = delta.abs().amax(1)
            if not torch.isfinite(linf).all() or (linf > k / 255 + 1e-6).any():
                raise ValueError(f"Invalid transfer distance at {k}/255")
            l2 = delta.norm(dim=1)
            outputs = ({role: predictions(models[role], adv) for role in ROLES} if k else clean)
            for i, sid in enumerate(ids):
                yield dict(sample_id=sid, label=int(labels[i]), crop=crop, source=source,
                           target=target, epsilon_255=k, source_clean=clean[source][i],
                           target_clean=clean[target][i], source_pred=outputs[source][i],
                           target_pred=outputs[target][i], linf=linf[i].item(), l2=l2[i].item())


def evaluate(config, samples, manifest, levels, batch_size):
    wb = import_module("experiments.02_whitebox")
    torch = wb.torch
    torch.set_num_threads(8)
    wb.set_seed(config["seed"])
    image_dir = PROJECT_ROOT / config["data"]["image_dir"]
    for sample in samples:
        if stage3.sha256(image_dir / sample.image_path) != manifest["image_sha256"][sample.sample_id]:
            raise ValueError(f"Image differs from Stage 3: {sample.sample_id}")
    print(f"Verified {len(samples)} image hashes. CPU, batch size {batch_size}, 8 threads.")
    classifiers, models = {}, {}
    for role in ROLES:
        classifiers[role], models[role] = wb.create_model(role, config, torch.device("cpu"))
        print(role, config["models"][role]["name"], "crop_pct", classifiers[role].data_config["crop_pct"])

    rows = []
    start = monotonic()
    for crop in ROLES:
        loader = wb.create_loader(config, classifiers[crop], samples, batch_size)
        for n, (pixels, labels, ids) in enumerate(loader, 1):
            rows.extend(transfer_batch(models, crop, pixels, labels, ids, levels))
            if n == 1 or n % 5 == 0 or n == len(loader):
                print(f"{crop} crop: batch {n}/{len(loader)}, {len(rows)} rows, {monotonic()-start:.1f}s")
    return rows


def main():
    parser = experiment_parser("05 FGSM transfer | isolated CPU evaluation")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--report-only", action="store_true", help="use archived predictions without models")
    args = parser.parse_args()
    config = checked_config(parser, args.config)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    samples, digests = stage3.frozen_samples(config)
    samples = samples["test_index"]
    levels = config["whitebox"]["epsilon_levels_255"]
    if (args.batch_size < 1 or digests != manifest["index_sha256"]
            or levels != manifest["epsilon_levels_255"]
            or config["image_size"] != manifest["config"]["image_size"]
            or config["whitebox"]["targeted"] or config["whitebox"]["preferred_norm"] != "linf"
            or any(config["models"][r] != manifest["config"]["models"][r] for r in ROLES)):
        parser.error("Expected the frozen Stage 3 configuration and a positive batch size.")
    if args.check:
        print("05 Transfer: configuration, model specifications and indices OK")
        return

    tables = PROJECT_ROOT / config["paths"]["tables"]
    path = tables / "stage5_predictions.csv"
    if args.report_only:
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    else:
        rows = evaluate(config, samples, manifest, levels, args.batch_size)
        write_artifacts({path: csv_text(rows[0], (r.values() for r in rows)).encode()})

    from src.transfer import report
    report(rows, samples, levels, tables, PROJECT_ROOT / config["paths"]["figures"])


if __name__ == "__main__":
    main()
