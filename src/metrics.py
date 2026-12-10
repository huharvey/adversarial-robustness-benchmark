"""Metrics shared across experiment entry points."""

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
