"""Base class for adversarial attacks on semantic segmentation models."""

import torch


class BaseAttack:
    """Common utilities for adversarial attacks.

    Args:
        model: the segmentation model (callable returning per-pixel logits).
        eps: perturbation magnitude (L_infinity ball radius).
        device: torch device.
    """

    def __init__(self, model, eps=0.04, device=None):
        self.model = model
        self.eps = eps
        self.device = device or torch.device("cpu")

    def _parse_input(self, images, labels):
        """Move tensors to the configured device."""
        images = images.to(self.device)
        if labels is not None:
            labels = labels.to(self.device)
        return images, labels

    def _clamp(self, adv, images):
        """Project the adversarial image into the eps-ball around images."""
        return torch.clamp(adv, images - self.eps, images + self.eps).detach()

    def generate(self, images, labels):
        """Generate adversarial examples. Subclasses must override this."""
        raise NotImplementedError

    @torch.no_grad()
    def predict(self, images):
        """Convenience: predicted class map for a batch of images."""
        self.model.eval()
        return self.model(images).argmax(dim=1)
