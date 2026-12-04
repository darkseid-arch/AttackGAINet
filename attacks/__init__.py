"""Adversarial attack methods evaluated in the GFANet paper."""

from .base import BaseAttack
from .fgsm import FGSMAttack
from .pgd import PGDAttack
from .cw import CWAttack
from .jsma import JSMAAttack
from .deepfool import DeepFoolAttack
from .uap import UAPAttack

__all__ = [
    "BaseAttack",
    "FGSMAttack",
    "PGDAttack",
    "CWAttack",
    "JSMAAttack",
    "DeepFoolAttack",
    "UAPAttack",
]


def build_attack(name, model, **kwargs):
    """Factory function to build an attack by name.

    Args:
        name: one of 'fgsm', 'pgd', 'cw', 'jsma', 'deepfool', 'uap'.
        model: the segmentation model.
        **kwargs: passed to the attack constructor.
    """
    registry = {
        "fgsm": FGSMAttack,
        "pgd": PGDAttack,
        "cw": CWAttack,
        "jsma": JSMAAttack,
        "deepfool": DeepFoolAttack,
        "uap": UAPAttack,
    }
    key = name.lower()
    if key not in registry:
        raise ValueError(f"Unknown attack '{name}'. Choose from {list(registry)}")
    return registry[key](model, **kwargs)
