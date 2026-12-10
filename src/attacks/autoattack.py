import torch
from autoattack import AutoAttack


class AutoAttackWrapper:
    def __init__(
        self,
        eps: float,
        batch_size: int = 8,
        seed: int = 42,
    ):
        self.eps = eps
        self.batch_size = batch_size
        self.seed = seed

    @torch.enable_grad()
    def __call__(self, model, images, labels):
        if self.eps == 0:
            return images.detach().clone()

        adversary = AutoAttack(
            model,
            norm="Linf",
            eps=self.eps,
            version="standard",
            device=images.device,
            seed=self.seed,
            verbose=False,
        )

        x_adv = adversary.run_standard_evaluation(
            images,
            labels,
            bs=self.batch_size,
        )

        return x_adv.detach()