"""Interface for attaching defenses to classifiers in the local benchmark."""

from typing import Protocol

from src.models import ImageClassifier


class Defense(Protocol):
    """Adapt a base classifier to expose the defended prediction path."""

    def __call__(self, model: ImageClassifier) -> ImageClassifier:
        """Return a classifier implementing the selected defense."""
        ...
