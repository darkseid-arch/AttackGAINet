"""Jacobian-based Saliency Map Attack (JSMA) - Eq. (4) in the paper.

An L0-constrained attack that iteratively modifies the most salient pixels.
For efficiency on segmentation maps, saliency is computed per pixel and the
top-ranked pixels are perturbed at each iteration.
"""

import torch
import torch.nn.functional as F

from .base import BaseAttack


class JSMAAttack(BaseAttack):
    """JSMA attack for semantic segmentation (L0 constraint on pixels)."""

    def __init__(self, model, eps=0.04, steps=15, fraction=0.05, device=None):
        super().__init__(model, eps=eps, device=device)
        self.steps = steps
        self.fraction = fraction   # fraction of pixels modified per iteration
        self.step_size = eps / max(steps, 1)

    def generate(self, images, labels=None, targeted=False):
        """Generate JSMA adversarial examples."""
        images, labels = self._parse_input(images, labels)
        self.model.eval()
        adv = images.detach().clone()

        for _ in range(self.steps):
            adv = adv.detach().requires_grad_(True)
            logits = self.model(adv)
            if labels is None:
                labels = logits.argmax(dim=1).detach()

            loss = F.cross_entropy(logits, labels, ignore_index=255)
            self.model.zero_grad()
            loss.backward()
            grad = adv.grad.detach()

            # Saliency per pixel = squared gradient magnitude summed over channels.
            saliency = grad.pow(2).sum(dim=1)                  # (B, H, W)
            b, h, w = saliency.shape
            flat = saliency.view(b, -1)
            k = max(1, int(flat.shape[1] * self.fraction))
            topk_idx = flat.topk(k, dim=1).indices

            mask = torch.zeros_like(flat).scatter_(1, topk_idx, 1.0)
            mask = mask.view(b, 1, h, w)
            sign = -1.0 if targeted else 1.0
            adv = adv.detach() + sign * self.step_size * grad.sign() * mask
            adv = torch.clamp(adv, images - self.eps, images + self.eps)
            adv = torch.clamp(adv, 0, 1)

        return adv.detach()
