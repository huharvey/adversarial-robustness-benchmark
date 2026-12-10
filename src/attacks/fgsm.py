import torch
import torch.nn.functional as F


class FGSM:
    def __init__(self, eps: float):
        self.eps = eps

    @torch.enable_grad()
    def __call__(self, model, images, labels):
        x = images.detach().clone()
        x.requires_grad_(True)

        # 前向传播
        logits = model(x)

        # 计算分类损失
        loss = F.cross_entropy(logits, labels)

        # 对输入图像求梯度
        grad = torch.autograd.grad(loss, x)[0]

        # 更新输入图像
        x_adv = x + self.eps * grad.sign()

        # 保证像素合法
        x_adv = x_adv.clamp(0, 1)

        return x_adv.detach()