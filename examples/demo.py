"""Quick demo: attack a GFANet model with synthetic data.

This script does not require any dataset to be downloaded.  It builds a small
GFANet, generates random images, launches adversarial attacks and reports how
the segmentation predictions change -- useful to sanity-check an installation.

Usage:
    python examples/demo.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from models import GFANet
from attacks import FGSMAttack, PGDAttack
from defense import UniversalAdversarialTraining


def accuracy(model, images, labels):
    with torch.no_grad():
        preds = model(images).argmax(dim=1)
    return (preds == labels).float().mean().item()


def main():
    torch.manual_seed(42)
    device = torch.device("cpu")

    print("Building GFANet (8 classes) ...")
    model = GFANet(num_classes=8).to(device).eval()

    # Synthetic batch (in [0,1]); in practice normalize as in data/augmentations.py.
    images = torch.rand(2, 3, 256, 256, device=device)
    labels = torch.randint(0, 8, (2, 256, 256), device=device)

    clean_acc = accuracy(model, images, labels)
    print(f"Clean pixel accuracy: {clean_acc * 100:.2f}%")

    for name, attack in [
        ("FGSM", FGSMAttack(model, eps=0.04, device=device)),
        ("PGD", PGDAttack(model, eps=0.04, steps=10, device=device)),
    ]:
        adv = attack.generate(images, labels)
        adv_acc = accuracy(model, adv, labels)
        max_pert = (adv - images).abs().max().item()
        print(f"{name:5s} -> adversarial accuracy: {adv_acc * 100:.2f}% "
              f"(max perturbation {max_pert:.4f})")

    print("Running one UAT training step ...")
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)
    uat = UniversalAdversarialTraining(model, eps=0.04, iterations=3, device=device)
    loss = uat.training_step(images, labels, optimizer)
    print(f"UAT loss: {loss:.4f}")
    print("Demo finished successfully.")


if __name__ == "__main__":
    main()
