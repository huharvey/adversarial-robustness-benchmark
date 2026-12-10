"""Load fixed ImageNet-1K classifiers with their published preprocessing."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from PIL.Image import Image
    from torch import Tensor, device as TorchDevice, nn


class ImageClassifier(Protocol):
    """Map NCHW RGB pixels in [0, 1] to class logits."""

    def __call__(self, images: Tensor) -> Tensor:
        """Apply the model's normalization and return one logit row per image."""
        ...


@dataclass(frozen=True)
class Classifier:
    model: nn.Module
    preprocess: Callable[[Image], Tensor]
    normalize: Callable[[Tensor], Tensor]
    data_config: dict

    def __call__(self, images: Tensor) -> Tensor:
        return self.model(self.normalize(images))


def load_classifier(spec: dict, weights_dir: Path, device: TorchDevice, image_size: int) -> Classifier:
    import timm
    from huggingface_hub import hf_hub_download
    from torchvision.transforms import Compose, Normalize

    name = spec["name"]
    checkpoint = weights_dir / name / "model.safetensors"
    if not checkpoint.is_file():
        checkpoint = Path(hf_hub_download(
            f"timm/{name}",
            filename="model.safetensors",
            revision=spec["revision"],
            local_dir=checkpoint.parent,
        ))
    with checkpoint.open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    if fingerprint != spec["sha256"]:
        raise ValueError(f"Unexpected weight checksum for {checkpoint}")

    model = timm.create_model(
        name, pretrained=True,
        pretrained_cfg_overlay={"file": str(checkpoint), "custom_load": False},
    ).to(device).eval()
    if model.num_classes != 1000:
        raise ValueError(f"{name} must use the 1000-class ImageNet classifier")
    data_config = timm.data.resolve_model_data_config(model, use_test_size=False)
    if tuple(data_config["input_size"]) != (3, image_size, image_size):
        raise ValueError(f"Unexpected input size for {name}: {data_config['input_size']}")
    transform = timm.data.create_transform(**data_config, is_training=False)
    *pixel_transforms, normalize = transform.transforms
    if not isinstance(normalize, Normalize):
        raise ValueError(f"Expected {name} evaluation transform to end in normalization")
    return Classifier(model, Compose(pixel_transforms), normalize, data_config)
