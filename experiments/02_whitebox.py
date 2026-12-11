from __future__ import annotations

import argparse
import csv
import json
import random
import time
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader

from experiments._cli import checked_config, experiment_parser
from src.datasets import read_index, index_text
from src.utils import PROJECT_ROOT
from src.attacks import build_attack
from src.metrics import evaluate_attack


ROOT = PROJECT_ROOT
MODEL_ROLES = ("cnn", "transformer")
LOGGER = logging.getLogger(__name__)


# ============================================================
# 1. 公共工具
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name="auto"):
    if name == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    return torch.device(name)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def save_csv(path, rows):
    if not rows:
        return

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp = path.with_suffix(".tmp")

    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    temp.replace(path)


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp = path.with_suffix(".tmp")

    with temp.open("w", encoding="utf-8") as f:
        json.dump(
            data, f, indent=2,
            ensure_ascii=False, default=str
        )

    temp.replace(path)


# ============================================================
# 2. 适配阶段一已有模块
# ============================================================

class PixelModel(torch.nn.Module):
    """Adapt the existing dataclass to nn.Module without double normalization."""
    def __init__(self, classifier):
        super().__init__()
        self.model = classifier.model
        self.normalize = classifier.normalize

    def forward(self, images):
        return self.model(self.normalize(images))


def create_model(role, cfg, device):
    from src.models import load_classifier

    spec = cfg["models"][role]
    weights_dir = ROOT / cfg["models"]["weights_dir"]
    checkpoint = weights_dir / spec["name"] / "model.safetensors"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing local weights: {checkpoint}. Prepare weights before isolating the environment.")
    classifier = load_classifier(spec, weights_dir, device, cfg["image_size"])
    model = PixelModel(classifier).to(device).eval()
    model.requires_grad_(False)
    return classifier, model


class IndexedImages(torch.utils.data.Dataset):
    def __init__(self, samples, image_dir, preprocess):
        self.samples = samples
        self.image_dir = image_dir
        self.preprocess = preprocess

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        from PIL import Image
        sample = self.samples[i]
        with Image.open(self.image_dir / sample.image_path) as image:
            pixels = self.preprocess(image.convert("RGB"))
        return pixels, sample.label, sample.sample_id


def select_debug_samples(cfg, count):
    """Choose common-correct development images outside the frozen test set."""
    data = cfg["data"]
    candidates = read_index(ROOT / data["candidate_index"])
    test = read_index(ROOT / data["test_index"])
    test_ids = {s.sample_id for s in test}
    test_paths = {s.image_path for s in test}
    predictions_path = ROOT / cfg["paths"]["tables"] / "clean_predictions.csv"
    with predictions_path.open(encoding="utf-8-sig", newline="") as stream:
        predictions = {}
        for row in csv.DictReader(stream):
            sid = row["sample_id"]
            if sid in predictions:
                raise ValueError(f"Duplicate prediction ID: {sid}")
            predictions[sid] = row
    common = []
    for sample in candidates:
        row = predictions.get(sample.sample_id)
        if row is None or int(row["label"]) != sample.label or row["image_path"] != sample.image_path.as_posix():
            raise ValueError(f"Clean prediction index mismatch: {sample.sample_id}")
        if (sample.sample_id not in test_ids and sample.image_path not in test_paths
                and int(row["cnn_top1"]) == int(row["transformer_top1"]) == sample.label):
            common.append(sample)
    if count <= 0 or len(common) < count:
        raise ValueError(f"Need {count} development images outside test; available {len(common)}")
    return sorted(random.Random(cfg["seed"]).sample(sorted(common, key=lambda s: s.sample_id), count), key=lambda s: s.sample_id)


def create_loader(cfg, classifier, samples, batch_size):
    dataset = IndexedImages(samples, ROOT / cfg["data"]["image_dir"], classifier.preprocess)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)


def unpack_batch(batch):
    """
    统一 DataLoader 的输出格式：
    images, labels, sample_ids
    """

    if isinstance(batch, dict):
        return (
            batch["images"],
            batch["labels"],
            batch["sample_ids"],
        )

    if isinstance(batch, (tuple, list)) and len(batch) == 3:
        return batch

    raise ValueError(
        "Dataset must provide images, labels and sample IDs"
    )


# ============================================================
# 3. 攻击参数处理
# ============================================================

def get_attack_params(name, cfg, eps):
    params = dict(cfg["attacks"][name])

    # 实验调度参数不传给攻击类
    params.pop("enabled", None)

    params["eps"] = eps

    if name == "pgd":
        alpha_ratio = params.pop("alpha_ratio", 0.25)
        params["alpha"] = eps * alpha_ratio

    if name == "autoattack":
        params.setdefault("seed", cfg.get("seed", 42))

    return params


# ============================================================
# 4. 执行单组实验
# ============================================================

def make_result_rows(model_name, attack_name, eps, labels, sample_ids, metrics, elapsed):
    rows = []
    for i in range(len(labels)):

        sample_id = sample_ids[i]

        if torch.is_tensor(sample_id):
            sample_id = sample_id.item()

        label = int(labels[i].item())
        clean_pred = int(metrics["clean_pred"][i])
        adv_pred = int(metrics["adv_pred"][i])

        rows.append({
            "model": model_name,
            "attack": attack_name,
            "epsilon": eps,
            "epsilon_255": eps * 255,

            "sample_id": str(sample_id),
            "label": label,

            "clean_pred": clean_pred,
            "adv_pred": adv_pred,

            "clean_correct": int(clean_pred == label),
            "adv_correct": int(adv_pred == label),
            "success": int(metrics["success"][i]),

            "linf": float(metrics["linf"][i]),
            "l2": float(metrics["l2"][i]),

            "time_per_image": elapsed / len(labels),
        })
    return rows


def summarize_results(model_name, attack_name, eps, params, rows, total_time,
                      peak_memory, method_variant):
    if not rows:
        raise RuntimeError("Empty evaluation dataset")

    # 按实际样本数量汇总，而不是平均各 batch 的 ASR
    n = len(rows)
    n_clean = sum(r["clean_correct"] for r in rows)
    n_success = sum(r["success"] for r in rows)
    n_robust = sum(r["adv_correct"] for r in rows)

    summary = {
        "model": model_name,
        "norm": "Linf",
        "attack_params": json.dumps(params, sort_keys=True),
        "method_variant": method_variant,
        "attack": attack_name,
        "epsilon": eps,
        "epsilon_255": eps * 255,

        "num_samples": n,
        "num_clean_correct": n_clean,
        "num_success": n_success,

        "clean_accuracy": n_clean / n,

        "asr": (
            n_success / n_clean
            if n_clean > 0 else None
        ),

        "robust_accuracy": n_robust / n,

        "linf_mean": sum(r["linf"] for r in rows) / n,
        "linf_max": max(r["linf"] for r in rows),
        "l2_mean": sum(r["l2"] for r in rows) / n,

        "budget_violations": 0,

        "total_time": total_time,
        "time_per_image": total_time / n,
        "peak_memory_mb": peak_memory,
    }

    return summary



def run_single_experiment(
    model,
    model_name,
    loader,
    attack_name,
    eps,
    cfg,
    device,
):
    set_seed(cfg.get("seed", 42))

    params = get_attack_params(
        attack_name, cfg, eps
    )

    attack = build_attack(
        attack_name, **params
    )

    LOGGER.info(
        "Model=%s | Attack=%s | Eps=%.6f",
        model_name, attack_name, eps
    )

    rows = []
    total_time = 0.0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for batch in loader:

        images, labels, sample_ids = unpack_batch(batch)

        images = images.to(device)
        labels = labels.to(device)

        # 保留原始图像，防止攻击模块原地修改输入
        original = images.detach().clone()

        if not torch.isfinite(images).all():
            raise ValueError("Non-finite input")

        if images.min() < 0 or images.max() > 1:
            raise ValueError("Input outside [0,1]")

        # 攻击阶段必须允许输入梯度计算
        synchronize(device)
        start = time.perf_counter()

        with torch.enable_grad():
            x_adv = attack(model, images, labels)

        synchronize(device)
        elapsed = time.perf_counter() - start

        total_time += elapsed

        # 基本正确性检查
        if x_adv.shape != images.shape:
            raise ValueError("Output shape mismatch")

        if not torch.equal(images, original):
            raise ValueError("Original input was modified")

        if not torch.isfinite(x_adv).all():
            raise ValueError("Non-finite attack output")

        if x_adv.min() < 0 or x_adv.max() > 1:
            raise ValueError("Invalid output pixel range")

        if eps == 0 and not torch.equal(x_adv, original):
            raise ValueError("Nonzero perturbation at eps=0")

        # 复用已经修复的统一评价模块
        metrics = evaluate_attack(
            model,
            original,
            x_adv,
            labels,
            eps,
        )

        if not metrics["clean_pred"].eq(labels.detach().cpu()).all():
            raise ValueError("Debug image is no longer correctly classified; check preprocessing and weights")

        rows.extend(make_result_rows(
            model_name, attack_name, eps, labels, sample_ids, metrics, elapsed
        ))

    peak_memory = (
        torch.cuda.max_memory_allocated(device) / 1024**2
        if device.type == "cuda" else None
    )
    summary = summarize_results(
        model_name, attack_name, eps, params, rows, total_time, peak_memory,
        {"cw": "ART CW-Linf + post-projection", "autoattack": "standard"}.get(attack_name, attack_name),
    )
    return summary, rows


CW_VARIANT = "ART CW-Linf + distance-threshold statistics"


def run_cw_threshold_experiments(model, model_name, loader, epsilons, cfg, device, output_dir):
    """Search each image once and evaluate the same candidate at every budget.

    Out-of-budget or unsuccessful candidates are represented by the clean input
    in budget-specific rows, never by a projected adversarial example. Raw search
    distances and predictions are preserved separately. Search time is shared
    across thresholds and charged only to the first positive budget in the CSV.
    """
    set_seed(cfg.get("seed", 42))
    positive = [e for e in epsilons if e > 0]
    params = get_attack_params("cw", cfg, max(positive, default=0.0))
    # eps is a legacy constructor parameter; search() does not use it.
    attack = build_attack("cw", **params) if positive else None
    search_params = {k: v for k, v in params.items() if k != "eps"}
    charged_eps = positive[0] if positive else None
    rows_by_eps = {e: [] for e in epsilons}
    raw_rows = []
    raw_batches = []
    total_time = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    LOGGER.info("Model=%s | Attack=cw | Native search once; thresholds=%s", model_name, epsilons)

    for batch in loader:
        images, labels, sample_ids = unpack_batch(batch)
        images, labels = images.to(device), labels.to(device)
        original = images.detach().clone()
        if not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
            raise ValueError("Invalid input pixel range or non-finite input")
        elapsed = 0.0
        if attack is not None:
            synchronize(device)
            start = time.perf_counter()
            with torch.enable_grad():
                raw = attack.search(model, images, labels)
            synchronize(device)
            elapsed = time.perf_counter() - start
        else:
            raw = original.clone()
        total_time += elapsed
        if raw.shape != original.shape or not torch.equal(images, original):
            raise ValueError("Output shape mismatch or original input was modified")
        if not torch.isfinite(raw).all() or raw.min() < 0 or raw.max() > 1:
            raise ValueError("Invalid CW search output pixel range or non-finite output")
        # Any valid pair of [0,1] pixel images has L-infinity distance <= 1.
        # This validates the search domain, not any requested evaluation budget.
        raw_metrics = evaluate_attack(model, original, raw, labels, 1.0)
        if not raw_metrics["clean_pred"].eq(labels.detach().cpu()).all():
            raise ValueError("Debug image is no longer correctly classified; check preprocessing and weights")
        if attack is not None:
            for i, sid in enumerate(sample_ids):
                raw_rows.append({
                    "model": model_name, "sample_id": str(sid.item() if torch.is_tensor(sid) else sid),
                    "label": int(labels[i]), "clean_pred": int(raw_metrics["clean_pred"][i]),
                    "raw_pred": int(raw_metrics["adv_pred"][i]),
                    "search_success": int(raw_metrics["success"][i]),
                    "raw_linf": float(raw_metrics["linf"][i]),
                    "raw_l2": float(raw_metrics["l2"][i]),
                    "time_per_image": elapsed / len(labels),
                })
            raw_batches.append({
                "sample_ids": [str(sid.item() if torch.is_tensor(sid) else sid) for sid in sample_ids],
                "labels": labels.detach().cpu(), "original": original.cpu(),
                "raw": raw.detach().cpu(),
            })
        for eps in rows_by_eps:
            # A candidate is usable only if the search actually found a
            # misclassification and the measured distance meets the budget.
            # Use the same floating-point tolerance as evaluate_attack.
            eligible = raw_metrics["success"] & (raw_metrics["linf"] <= eps + 1e-6)
            if eps == 0:
                eligible = torch.zeros_like(eligible)
            mask = eligible.to(device).reshape((-1,) + (1,) * (original.ndim - 1))
            selected = torch.where(mask, raw, original)
            metrics = evaluate_attack(model, original, selected, labels, eps)
            if not torch.equal(metrics["success"], eligible):
                raise ValueError("CW threshold result differs from verified candidate eligibility")
            rows_by_eps[eps].extend(make_result_rows(
                model_name, "cw", eps, labels, sample_ids, metrics,
                elapsed if eps == charged_eps else 0.0,
            ))
    peak_memory = (torch.cuda.max_memory_allocated(device) / 1024**2
                   if device.type == "cuda" else None)
    if attack is not None:
        output_dir = Path(output_dir)
        save_csv(output_dir / f"cw_search_{model_name}.csv", raw_rows)
        tensor_path = output_dir / f"cw_search_{model_name}.pt"
        temp_path = tensor_path.with_suffix(".tmp")
        torch.save(raw_batches, temp_path)
        temp_path.replace(tensor_path)
        save_json(output_dir / f"cw_search_{model_name}.json", {
            "method_variant": CW_VARIANT, "search_params": search_params,
            "total_search_time": total_time, "num_samples": len(raw_rows),
            "timing_policy": "Shared native search time charged to first positive epsilon only; other thresholds reuse it.",
            "charged_epsilon": charged_eps,
        })
    return [
        (summarize_results(model_name, "cw", eps, search_params, rows_by_eps[eps],
                           total_time if eps == charged_eps else 0.0, peak_memory, CW_VARIANT),
         rows_by_eps[eps])
        for eps in epsilons
    ]


# ============================================================
# 5. 调度全部实验组合
# ============================================================

def run_experiments(cfg, model_names, device, output_dir,
                    batch_size=8, debug_count=10, attack_names=None, eps_levels=None):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    all_rows = []

    scale = cfg.get("epsilon_scale", 255)

    eps_levels = cfg["epsilon_levels"] if eps_levels is None else eps_levels
    epsilons = [float(v) / scale for v in eps_levels]
    enabled = [name for name, params in cfg["attacks"].items() if params.get("enabled", True)]
    attack_names = enabled if attack_names is None else attack_names
    if not attack_names or any(name not in enabled for name in attack_names):
        raise ValueError(f"Requested method is not enabled: {attack_names}")
    if not epsilons or any(not np.isfinite(e) or not 0 <= e <= 1 for e in epsilons):
        raise ValueError("Invalid epsilon levels")
    if len(set(epsilons)) != len(epsilons):
        raise ValueError("Duplicate epsilon levels")
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")

    total = (
        len(model_names)
        * len(attack_names)
        * len(epsilons)
    )

    completed = 0

    save_json(
        output_dir / "run_config.json",
        {
            "config": cfg,
            "models": model_names,
            "device": str(device),
            "batch_size": batch_size,
            "torch_version": torch.__version__,
            "attacks": attack_names,
            "epsilon_levels": eps_levels,
            "split": "debug_non_test",
            "debug_count": debug_count,
            "cw_evaluation": CW_VARIANT if "cw" in attack_names else None,
        }
    )

    samples = select_debug_samples(cfg, debug_count)
    (output_dir / "debug_index.csv").write_text(index_text(samples), encoding="utf-8")

    for model_name in model_names:
        classifier, model = create_model(model_name, cfg, device)
        loader = create_loader(cfg, classifier, samples, batch_size)

        for attack_name in attack_names:
            if attack_name == "cw":
                groups = run_cw_threshold_experiments(
                    model, model_name, loader, epsilons, cfg, device, output_dir
                )
            else:
                # Keep other methods' existing per-budget execution and saving.
                groups = (run_single_experiment(
                    model=model, model_name=model_name, loader=loader,
                    attack_name=attack_name, eps=eps, cfg=cfg, device=device,
                ) for eps in epsilons)

            for summary, rows in groups:
                summaries.append(summary)
                all_rows.extend(rows)
                completed += 1
                save_csv(output_dir / "attack_summary.csv", summaries)
                save_csv(output_dir / "per_sample_results.csv", all_rows)
                LOGGER.info("[%d/%d] %s / %s / eps=%.6f ASR=%s",
                            completed, total, model_name, attack_name,
                            summary["epsilon"], summary["asr"])

        del model, classifier, loader

        if device.type == "cuda":
            torch.cuda.empty_cache()

    return summaries


# ============================================================
# 6. 绘制初步 Benchmark 曲线
# ============================================================

def plot_results(summaries, output_dir):

    import matplotlib.pyplot as plt

    models = sorted({
        r["model"] for r in summaries
    })

    attacks = sorted({
        r["attack"] for r in summaries
    })

    for model_name in models:

        fig, ax = plt.subplots(figsize=(7, 5))

        for attack_name in attacks:

            subset = [
                r for r in summaries
                if r["model"] == model_name
                and r["attack"] == attack_name
                and r["asr"] is not None
            ]

            subset.sort(
                key=lambda r: r["epsilon_255"]
            )

            if not subset:
                continue

            ax.plot(
                [r["epsilon_255"] for r in subset],
                [r["asr"] * 100 for r in subset],
                marker="o",
                label=attack_name.upper(),
            )

        ax.set_xlabel("Perturbation budget k (epsilon = k/255)")
        ax.set_ylabel("Attack Success Rate (%)")
        ax.set_title(model_name)

        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            Path(output_dir)
            / f"{model_name}_asr.png",
            dpi=200,
        )

        plt.close(fig)


# ============================================================
# 7. 命令行入口
# ============================================================

def main():
    parser = experiment_parser("02 White-box development benchmark")
    parser.set_defaults(config=ROOT / "configs/attack.yaml")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--models", nargs="+", choices=MODEL_ROLES, default=list(MODEL_ROLES))
    parser.add_argument("--attacks", nargs="+", choices=["fgsm", "pgd", "cw", "autoattack"])
    parser.add_argument("--eps-255", nargs="+", type=int)
    parser.add_argument("--debug-count", type=int, default=10)
    args = parser.parse_args()
    cfg = checked_config(parser, args.config)
    if args.check:
        print(f"02 White-box: configuration and directories OK ({args.config.resolve()})")
        if "attacks" not in cfg:
            print("Shared configuration only; use configs/attack.yaml for experiments.")
        return
    try:
        if args.batch_size <= 0 or args.cpu_threads <= 0 or args.debug_count <= 0:
            raise ValueError("batch-size, cpu-threads and debug-count must be positive")
        if cfg.get("epsilon_scale") != 255 or str(cfg.get("norm", "")).lower() != "linf":
            raise ValueError("Stage 2 requires Linf and epsilon_scale=255")
        device = get_device(args.device)
        if device.type == "cpu":
            torch.set_num_threads(args.cpu_threads)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_dir = ROOT / "results" / "stage2" / timestamp
        output_dir.mkdir(parents=True, exist_ok=False)
        logging.basicConfig(level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s",
            handlers=[logging.StreamHandler(), logging.FileHandler(output_dir / "experiment.log", encoding="utf-8")])
        set_seed(cfg.get("seed", 42))
        summaries = run_experiments(cfg, args.models, device, output_dir,
            batch_size=args.batch_size, debug_count=args.debug_count,
            attack_names=args.attacks, eps_levels=args.eps_255)
        plot_results(summaries, output_dir)
        LOGGER.info("Results saved to %s", output_dir)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Stage 2 failed: {error}\n")


if __name__ == "__main__":
    main()
