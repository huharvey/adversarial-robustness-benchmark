import torch
import torch.nn as nn


class CW:
    def __init__(
        self,
        eps: float,
        steps: int = 1000,
        confidence: float = 0.0,
        binary_search_steps: int = 9,
    ):
        self.eps = eps
        self.steps = steps
        self.confidence = confidence
        self.binary_search_steps = binary_search_steps

    @torch.enable_grad()
    def __call__(self, model, images, labels):
        if self.eps == 0:
            return images.detach().clone()

        import foolbox as fb

        fmodel = fb.PyTorchModel(
            model,
            bounds=(0, 1),
            device=images.device,
        )

        attack = fb.attacks.L2CarliniWagnerAttack(
            steps=self.steps,
            confidence=self.confidence,
            binary_search_steps=self.binary_search_steps,
        )

        raw, _, _ = attack(
            fmodel,
            images,
            labels,
            epsilons=None,
        )

        # 投影到统一的 L∞ 预算范围
        delta = (raw - images).clamp(
            -self.eps, self.eps
        )

        return (images + delta).clamp(0, 1).detach()


class CWLinf:
    def __init__(
        self,
        eps,
        steps=100,
        confidence=0.0,
    ):
        self.eps = eps
        self.steps = steps
        self.confidence = confidence

    @torch.enable_grad()
    def __call__(self, model, images, labels):
        if self.eps == 0:
            return images.detach().clone()

        # Legacy fixed-budget interface; the white-box benchmark uses search()
        # and threshold statistics instead of this post-projection.
        raw = self.search(model, images, labels)
        delta = (raw - images).clamp(-self.eps, self.eps)
        return (images + delta).clamp(0, 1).detach()

    @torch.enable_grad()
    def search(self, model, images, labels):
        """Return the native ART search result, without an external budget or projection."""
        from art.attacks.evasion import CarliniLInfMethod
        from art.estimators.classification import PyTorchClassifier

        classifier = PyTorchClassifier(
            model=model,
            loss=nn.CrossEntropyLoss(),
            input_shape=(3, 224, 224),
            nb_classes=1000,
            clip_values=(0, 1),
            device_type=(
                "gpu" if images.is_cuda else "cpu"
            ),
        )

        attack = CarliniLInfMethod(
            classifier=classifier,
            targeted=False,
            confidence=self.confidence,
            max_iter=self.steps,
            batch_size=1,
            verbose=False,
        )

        result = attack.generate(
            x=images.detach().cpu().numpy(),
            y=labels.detach().cpu().numpy(),
        )

        x_adv = torch.as_tensor(
            result,
            device=images.device,
            dtype=images.dtype,
        )

        return x_adv.detach()
