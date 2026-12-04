"""Universal Adversarial Perturbation (UAP) attack - Eq. (7) in the paper.

UAP learns a single perturbation that fools the model on the majority of
samples.  For semantic segmentation we maximize the cross-entropy loss over a
surrogate set of images, projecting the perturbation onto the eps L_inf ball
at each iteration.
"""

import torch
import torch.nn.functional as F

from .base import BaseAttack


class UAPAttack(BaseAttack):
    """Universal adversarial perturbation for semantic segmentation."""

    def __init__(self, model, eps=0.04, steps=15, step_size=2 / 255, device=None):
        super().__init__(model, eps=eps, device=device)
        self.steps = steps
        self.step_size = step_size

    def generate(self, images, labels=None):
        """Learn a universal perturbation from a batch of images.

        Args:
            images: surrogate images (B, C, H, W).
            labels: optional per-pixel labels; if omitted, model predictions on
                clean images are used as the target to disrupt.

        Returns:
            The learned universal perturbation (same shape as one image).
        """
        images, labels = self._parse_input(images, labels)
        self.model.eval()

        delta = torch.zeros_like(images[:1], device=self.device)

        for _ in range(self.steps):
            delta = delta.detach().requires_grad_(True)
            adv = torch.clamp(images + delta, 0, 1)
            logits = self.model(adv)
            if labels is None:
                with torch.no_grad():
                    labels = self.model(images).argmax(dim=1)
            loss = -F.cross_entropy(logits, labels, ignore_index=255)  # maximize CE

            self.model.zero_grad()
            loss.backward()
            grad = delta.grad.detach()
            delta = delta.detach() + self.step_size * grad.sign()
            delta = torch.clamp(delta, -self.eps, self.eps)

        return delta.detach()
