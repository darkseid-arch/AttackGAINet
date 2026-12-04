"""Projected Gradient Descent (PGD) attack - Eq. (6) in the paper.

    x_{i+1} = clip_{x, eps}(x_i + mu * sign(grad_x L(x_i, y)))
"""

import torch
import torch.nn.functional as F

from .base import BaseAttack


class PGDAttack(BaseAttack):
    """Iterative untargeted PGD attack for semantic segmentation.

    Args:
        eps: perturbation radius.
        steps: number of iterations T (paper uses 20).
        step_size: attack step size mu (paper uses 2/255).
        rand_init: whether to initialize with random noise in the eps-ball.
    """

    def __init__(self, model, eps=0.01, steps=20, step_size=2 / 255,
                 rand_init=True, device=None):
        super().__init__(model, eps=eps, device=device)
        self.steps = steps
        self.step_size = step_size
        self.rand_init = rand_init

    def generate(self, images, labels=None, targeted=False):
        """Generate PGD adversarial examples."""
        images, labels = self._parse_input(images, labels)
        self.model.eval()

        adv = images.detach().clone()
        if self.rand_init:
            adv = adv + torch.empty_like(adv).uniform_(-self.eps, self.eps)
            adv = self._clamp(adv, images)

        for _ in range(self.steps):
            adv = adv.detach().requires_grad_(True)
            logits = self.model(adv)
            if labels is None:
                labels = logits.argmax(dim=1).detach()
            loss = F.cross_entropy(logits, labels, ignore_index=255)

            self.model.zero_grad()
            loss.backward()
            grad = adv.grad.detach()

            sign = -1.0 if targeted else 1.0
            adv = adv.detach() + sign * self.step_size * grad.sign()
            adv = self._clamp(adv, images)
            adv = torch.clamp(adv, 0, 1)

        return adv.detach()
