"""Carlini-Wagner (C&W) attack - Eq. (5) in the paper.

We implement the L_infinity / L2 variant with the standard change of variables:
    x = 0.5 * (tanh(w) + 1)
and optimize the objective
    ||x - x0||_p + c * f(x)
where f is the segmentation (cross-entropy) loss, minimized for targeted
attacks and maximized (i.e. its negative minimized) for untargeted attacks.
"""

import torch
import torch.nn.functional as F

from .base import BaseAttack


class CWAttack(BaseAttack):
    """C&W attack for semantic segmentation.

    Args:
        eps: perturbation constraint (upper bound on the norm of the noise).
        steps: number of optimization iterations T (paper uses 10).
        c: trade-off coefficient between attack success and distortion.
        lr: Adam learning rate for the optimization variable w.
        norm: 'l2' or 'linf' constraint.
    """

    def __init__(self, model, eps=0.04, steps=10, c=0.1, lr=0.01,
                 norm="linf", device=None):
        super().__init__(model, eps=eps, device=device)
        self.steps = steps
        self.c = c
        self.lr = lr
        self.norm = norm.lower()

    def generate(self, images, labels=None, targeted=False):
        """Generate C&W adversarial examples."""
        images, labels = self._parse_input(images, labels)
        self.model.eval()

        # Inverse tanh transform of the clean image.
        x0 = images.detach().clamp(0, 1)
        w = torch.atanh(2 * x0 - 1 + 1e-6).detach().requires_grad_(True)
        optimizer = torch.optim.Adam([w], lr=self.lr)

        for _ in range(self.steps):
            adv = 0.5 * (torch.tanh(w) + 1)
            logits = self.model(adv)
            if labels is None:
                labels = logits.argmax(dim=1).detach()

            ce = F.cross_entropy(logits, labels, ignore_index=255)
            # Untargeted attack: maximize CE -> minimize -CE.
            attack_loss = ce if targeted else -ce

            if self.norm == "l2":
                distortion = (adv - x0).flatten(1).norm(dim=2).mean()
            else:  # linf
                distortion = (adv - x0).abs().amax(dim=1).mean()

            loss = distortion + self.c * attack_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            adv = 0.5 * (torch.tanh(w) + 1)
            if self.norm == "linf":
                adv = torch.clamp(adv, x0 - self.eps, x0 + self.eps)
            adv = torch.clamp(adv, 0, 1)
        return adv.detach()
