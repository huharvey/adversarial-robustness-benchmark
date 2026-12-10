import torch
import torch.nn.functional as F


class PGD:
    def __init__(
        self,
        eps: float,
        alpha: float,
        steps: int = 40,
        random_start: bool = True,
    ):
        self.eps = eps
        self.alpha = alpha
        self.steps = steps
        self.random_start = random_start

    @torch.enable_grad()
    def __call__(self, model, images, labels):
        x = images.detach().clone()

        # 初始化
        if self.random_start:
            delta = torch.empty_like(x).uniform_(
                -self.eps, self.eps
            )
            x_adv = (x + delta).clamp(0, 1)
        else:
            x_adv = x.clone()

        # 迭代更新
        for _ in range(self.steps):
            x_adv = x_adv.detach().requires_grad_(True)

            logits = model(x_adv)
            loss = F.cross_entropy(logits, labels)
            grad = torch.autograd.grad(loss, x_adv)[0]

            with torch.no_grad():
                x_adv = x_adv + self.alpha * grad.sign()

                # 投影回 L∞ 扰动约束范围
                delta = (x_adv - x).clamp(
                    -self.eps, self.eps
                )

                x_adv = (x + delta).clamp(0, 1)

        return x_adv.detach()