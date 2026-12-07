"""Universal Adversarial Training (UAT) - Algorithm 1 in the paper.

The strategy combines two ideas to improve robustness against diverse
adversarial attacks:
    1. Gaussian noise is added to the clean image and clipped to the eps-ball,
       providing a random, model-agnostic perturbation initialization.
    2. StepLL (signed-gradient) iterations craft adversarial examples that are
       then used to update the model parameters.

The inner maximization uses the target label y_target (untargeted attacks use
the least-likely / true label), and the outer minimization uses the true label
y_true.
"""

import torch
import torch.nn.functional as F


class UniversalAdversarialTraining:
    """Universal adversarial training with Gaussian noise.

    Args:
        model: segmentation model.
        eps: perturbation magnitude.
        alpha: StepLL step size (iteration perturbation stride).
        iterations: number of inner attack iterations I.
        sigma: standard deviation of the Gaussian noise (sigma^2 variance).
        mu: mean of the Gaussian noise.
        ignore_index: label index to ignore in the loss.
    """

    def __init__(self, model, eps=0.04, alpha=2 / 255, iterations=7,
                 mu=0.0, sigma=0.05, ignore_index=255, device=None):
        self.model = model
        self.eps = eps
        self.alpha = alpha
        self.iterations = iterations
        self.mu = mu
        self.sigma = sigma
        self.ignore_index = ignore_index
        self.device = device or torch.device("cpu")

    def craft(self, images, labels, y_target=None):
        """Craft adversarial examples with UAT (Algorithm 1, steps 3-8)."""
        images = images.to(self.device)
        labels = labels.to(self.device)
        self.model.eval()

        with torch.no_grad():
            if y_target is None:
                # Untargeted: use the model's least-likely class per pixel.
                logits = self.model(images)
                y_target = logits.argmin(dim=1)

        # Step 3: x_adv = x + clip(N(mu, sigma^2) / 255, -eps, eps)
        noise = torch.randn_like(images) * self.sigma + self.mu
        noise = noise / 255.0
        noise = torch.clamp(noise, -self.eps, self.eps)
        adv = torch.clamp(images + noise, 0, 1).detach()

        y_target = y_target.to(self.device)
        for _ in range(self.iterations):
            adv = adv.detach().requires_grad_(True)
            logits = self.model(adv)
            loss = F.cross_entropy(logits, y_target, ignore_index=self.ignore_index)

            self.model.zero_grad()
            loss.backward()
            # Step 5-6: sign(grad_x L(h(x_adv), y_target))
            adv = adv.detach() - self.alpha * adv.grad.detach().sign()
            # Step 7: project back into the eps-ball around the clean image.
            adv = torch.clamp(adv, images - self.eps, images + self.eps)
            adv = torch.clamp(adv, 0, 1)

        return adv.detach()

    def training_step(self, images, labels, optimizer, y_target=None):
        """Run one UAT training step (Algorithm 1, steps 9).

        Returns:
            The adversarial loss value.
        """
        self.model.train()
        adv = self.craft(images, labels, y_target)

        self.model.train()
        logits = self.model(adv)
        loss = F.cross_entropy(logits, labels, ignore_index=self.ignore_index)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.item()
