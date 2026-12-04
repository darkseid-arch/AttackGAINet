"""DeepFool attack - Eq. (3) in the paper.

An iterative minimal-norm untargeted attack that estimates the distance to the
decision boundary and pushes the sample across it.  Adapted to per-pixel
semantic segmentation by operating on logit differences at every pixel.
"""

import torch
import torch.nn.functional as F

from .base import BaseAttack


class DeepFoolAttack(BaseAttack):
    """DeepFool attack for semantic segmentation."""

    def __init__(self, model, steps=10, overshoot=0.02, device=None):
        super().__init__(model, eps=float("inf"), device=device)
        self.steps = steps
        self.overshoot = overshoot

    def generate(self, images, labels=None, targeted=False):
        """Generate DeepFool adversarial examples."""
        images, labels = self._parse_input(images, labels)
        self.model.eval()
        adv = images.detach().clone()

        for _ in range(self.steps):
            adv = adv.detach().requires_grad_(True)
            logits = self.model(adv)                       # (B, C, H, W)
            if labels is None:
                labels = logits.argmax(dim=1).detach()

            # For each pixel, find the class with the smallest logit gap to the
            # true class (closest decision boundary).
            b, c, h, w = logits.shape
            gt_logit = logits.gather(1, labels.unsqueeze(1))  # (B, 1, H, W)
            diff = gt_logit - logits                            # (B, C, H, W)
            gt_mask = F.one_hot(labels, num_classes=c).permute(0, 3, 1, 2).bool()
            diff = diff.masked_fill(gt_mask, float("inf"))
            # Class index with minimal positive gap per pixel.
            min_gap, target_cls = diff.min(dim=1)              # (B, H, W)
            target_cls = target_cls.detach()

            # Binary attack loss between the true logit and target logit.
            t_logit = logits.gather(1, target_cls.unsqueeze(1))
            loss = (gt_logit - t_logit).mean()

            self.model.zero_grad()
            loss.backward()
            grad = adv.grad.detach()
            grad_flat = grad.view(b, -1)
            norm = grad_flat.norm(dim=1, p=2).view(b, 1, 1, 1).clamp_min(1e-8)

            step = (min_gap.abs().unsqueeze(1) + 1e-8) / norm
            perturbation = (1.0 + self.overshoot) * step * grad.sign()
            adv = torch.clamp(adv.detach() + perturbation, 0, 1)

        return adv.detach()
