"""Interface for perturbation methods used in the local benchmark."""

from typing import TYPE_CHECKING, Protocol

from src.models import ImageClassifier

if TYPE_CHECKING:
    from torch import Tensor


class Attack(Protocol):
    """Transform a batch for evaluation with the method's configured budget."""

    def __call__(
        self,
        model: ImageClassifier,
        images: "Tensor",
        labels: "Tensor",
    ) -> "Tensor":
        """Return an image batch in the same pixel space as the input."""
        ...
