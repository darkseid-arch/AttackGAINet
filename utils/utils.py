"""General utilities: configuration, seeding and checkpoint helpers."""

import os
import random
import yaml
import torch
import numpy as np


def load_config(path):
    """Load a YAML configuration file into a namespace-like dict."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def set_seed(seed=42):
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def save_checkpoint(state, path):
    """Save a training checkpoint, creating the parent directory if needed."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path, map_location="cpu"):
    """Load a checkpoint tensor/dict."""
    return torch.load(path, map_location=map_location, weights_only=False)


class AverageMeter:
    """Track the running average of a scalar value."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


def colorize(mask, palette=None):
    """Map a class-index mask to an RGB image using a color palette.

    Args:
        mask: 2D array of class indices.
        palette: list of RGB triples. A default palette is generated if None.

    Returns:
        uint8 RGB array of shape (H, W, 3).
    """
    mask = np.asarray(mask).astype(int)
    if palette is None:
        rng = np.random.default_rng(0)
        palette = rng.integers(0, 256, size=(256, 3), dtype=np.uint8)
    palette = np.asarray(palette, dtype=np.uint8)
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for cls in np.unique(mask):
        if 0 <= cls < len(palette):
            out[mask == cls] = palette[cls]
    return out
