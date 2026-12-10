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

def build_attack(name: str, **kwargs):
    name = name.lower()

    if name == "fgsm":
        from .fgsm import FGSM
        return FGSM(**kwargs)

    if name == "pgd":
        from .pgd import PGD
        return PGD(**kwargs)

    if name == "cw":
        from .cw import CWLinf
        return CWLinf(**kwargs)

    if name == "cw_l2":
        from .cw import CW
        return CW(**kwargs)

    if name == "autoattack":
        from .autoattack import AutoAttackWrapper
        return AutoAttackWrapper(**kwargs)

    raise ValueError(f"Unknown attack: {name}")