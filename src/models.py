"""Interfaces for model loading and model-specific preprocessing."""

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from torch import Tensor


class ImageClassifier(Protocol):
    """Map NCHW RGB pixels in [0, 1] to class logits."""

    def __call__(self, images: "Tensor") -> "Tensor":
        """Apply the model's normalization and return one logit row per image."""
        ...
