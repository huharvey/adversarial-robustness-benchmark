"""Metrics shared across experiment entry points."""

import math
from collections.abc import Iterable


def accuracy(predictions: Iterable[int], labels: Iterable[int]) -> float:
    """Return the fraction of correct predictions for a nonempty sample set."""
    correct = 0
    total = 0
    for prediction, label in zip(predictions, labels, strict=True):
        correct += int(prediction == label)
        total += 1
    if total == 0:
        raise ValueError("accuracy requires at least one sample")
    return correct / total


def evaluate_attack(model, x, x_adv, y, eps):
    """Summarize supplied result tensors within the shared L-infinity budget."""
    import torch

    if not math.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and non-negative")

    with torch.no_grad():
        delta = (x_adv - x).flatten(1)
        linf = delta.abs().amax(dim=1)
        valid = torch.isfinite(linf) & (linf <= eps + 1e-6)
        violations = (~valid).sum().item()
        if violations:
            raise ValueError(
                f"{violations} of {linf.numel()} result samples exceed the L-infinity budget "
                f"of {eps:g} or have non-finite perturbations"
            )
        l2 = delta.norm(p=2, dim=1)
        clean_pred = model(x).argmax(dim=1)
        adv_pred = model(x_adv).argmax(dim=1)

    clean_correct = clean_pred.eq(y)
    success = clean_correct & adv_pred.ne(y)
    asr = (
        success.sum().item()
        / clean_correct.sum().item()
        if clean_correct.any()
        else float("nan")
    )

    return {
        "asr": asr,
        "robust_accuracy": adv_pred.eq(y).float().mean().item(),
        "linf_mean": linf.mean().item(),
        "linf_max": linf.max().item(),
        "l2_mean": l2.mean().item(),
        "budget_violations": violations,
        "clean_pred": clean_pred.cpu(),
        "adv_pred": adv_pred.cpu(),
        "success": success.cpu(),
        "linf": linf.cpu(),
        "l2": l2.cpu(),
    }
