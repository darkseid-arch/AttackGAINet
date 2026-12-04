"""Loss functions for semantic segmentation and adversarial training."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SegmentationLoss(nn.Module):
    """Cross-entropy loss for semantic segmentation (Eq. 24 in the paper).

    Args:
        ignore_index: label value to ignore (typically 255 for unlabeled pixels).
        weight: optional per-class weights tensor.
    """

    def __init__(self, ignore_index=255, weight=None):
        super().__init__()
        self.ignore_index = ignore_index
        self.weight = weight

    def forward(self, logits, target):
        return F.cross_entropy(
            logits, target, weight=self.weight, ignore_index=self.ignore_index
        )


class DiceLoss(nn.Module):
    """Multiclass soft Dice loss, useful for small-object aerial scenes."""

    def __init__(self, num_classes, ignore_index=255, smooth=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits, target):
        probs = F.softmax(logits, dim=1)
        valid = target != self.ignore_index
        total_loss = 0.0
        for cls in range(self.num_classes):
            p = probs[:, cls][valid]
            t = (target[valid] == cls).float()
            intersection = (p * t).sum()
            union = p.sum() + t.sum()
            total_loss += 1.0 - (2.0 * intersection + self.smooth) / (union + self.smooth)
        return total_loss / self.num_classes


class FocalLoss(nn.Module):
    """Focal loss to focus training on hard pixel classes."""

    def __init__(self, ignore_index=255, gamma=2.0, weight=None):
        super().__init__()
        self.ignore_index = ignore_index
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits, target):
        log_probs = F.log_softmax(logits, dim=1)
        mask = target != self.ignore_index
        target = target.masked_fill(~mask, 0)
        nll = -log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
        probs = log_probs.exp()
        pt = probs.gather(1, target.unsqueeze(1)).squeeze(1)
        loss = (1.0 - pt) ** self.gamma * nll
        if self.weight is not None:
            w = self.weight[target]
            loss = loss * w
        return loss[mask].mean() if mask.any() else loss.mean() * 0.0
