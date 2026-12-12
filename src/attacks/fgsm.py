import torch
import torch.nn.functional as F


class FGSM:
    def __init__(self, eps: float):
        self.eps = eps

    @staticmethod
    @torch.enable_grad()
    def direction(model, images, labels):
        """The clean-input sign is independent of the budget in a sweep."""
        x = images.detach().clone()
        x.requires_grad_(True)

        # 前向传播
        logits = model(x)

        # 计算分类损失
        loss = F.cross_entropy(logits, labels)

        # 对输入图像求梯度
        grad = torch.autograd.grad(loss, x)[0]

        return grad.sign().detach()

    def __call__(self, model, images, labels):
        direction = self.direction(model, images, labels)
        return (images.detach() + self.eps * direction).clamp(0, 1)
