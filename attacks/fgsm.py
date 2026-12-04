"""Fast Gradient Sign Method (FGSM) attack - Eq. (2) in the paper.

    x_adv = x + alpha * sign(grad_x L(x, y, theta))
"""

import torch
import torch.nn.functional as F

from .base import BaseAttack


class FGSMAttack(BaseAttack):
    """Untargeted FGSM attack for semantic segmentation."""

    def __init__(self, model, eps=0.04, device=None):
        super().__init__(model, eps=eps, device=device)

    def generate(self, images, labels=None, targeted=False):
        """Generate FGSM adversarial examples.

        Args:
            images: clean images (B, C, H, W) in [0, 1].
            labels: per-pixel ground-truth labels (B, H, W).
            targeted: if True, perform a targeted attack (minimize loss w.r.t.
                labels); otherwise untargeted (maximize loss).
        """
        images, labels = self._parse_input(images, labels)
        self.model.eval()
        images = images.clone().detach().requires_grad_(True)

        logits = self.model(images)
        if labels is None:
            labels = logits.argmax(dim=1)
        loss = F.cross_entropy(logits, labels, ignore_index=255)

        self.model.zero_grad()
        loss.backward()
        grad = images.grad.detach()

        sign = -1.0 if targeted else 1.0
        adv = images.detach() + sign * self.eps * grad.sign()
        adv = torch.clamp(adv, 0, 1)
        return adv.detach()
