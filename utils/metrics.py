"""Semantic segmentation evaluation metrics (Section 4.3 of the paper).

Implements PA, mPA, mF1 (mean F1-score) and mIoU from a confusion matrix.
"""

import numpy as np


class SegMetrics:
    """Accumulate confusion matrices and compute segmentation metrics.

    Args:
        num_classes: number of semantic classes.
        ignore_index: label value excluded from the evaluation.
    """

    def __init__(self, num_classes, ignore_index=255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    def reset(self):
        self.confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, preds, targets):
        """Update the confusion matrix with a batch of predictions.

        Args:
            preds: predicted class indices (any shape, int).
            targets: ground-truth class indices (same shape as preds).
        """
        preds = np.asarray(preds).reshape(-1)
        targets = np.asarray(targets).reshape(-1)
        mask = targets != self.ignore_index
        preds = preds[mask]
        targets = targets[mask]
        valid = targets < self.num_classes
        preds = preds[valid]
        targets = targets[valid]

        indices = self.num_classes * targets + preds
        np.add.at(self.confusion, (targets, preds), 1)

    def _fast_hist(self):
        return self.confusion

    def per_class_iou(self):
        hist = self.confusion
        intersection = np.diag(hist)
        union = hist.sum(axis=1) + hist.sum(axis=0) - intersection
        iou = intersection / np.maximum(union, 1)
        return iou

    def per_class_pa(self):
        """Per-class pixel accuracy cPA = tp / (tp + fp)."""
        hist = self.confusion
        return np.diag(hist) / np.maximum(hist.sum(axis=0), 1)

    def per_class_recall(self):
        hist = self.confusion
        return np.diag(hist) / np.maximum(hist.sum(axis=1), 1)

    def compute(self):
        """Compute all metrics.

        Returns:
            A dict with 'PA', 'mPA', 'mF1' and 'mIoU' percentages, plus
            per-class IoU.
        """
        hist = self.confusion
        total = hist.sum()

        pa = np.diag(hist).sum() / max(total, 1)
        mpa = np.nanmean(self.per_class_pa())

        precision = self.per_class_pa()
        recall = self.per_class_recall()
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
        mf1 = np.nanmean(f1)

        iou = self.per_class_iou()
        miou = np.nanmean(iou)

        return {
            "PA": float(pa * 100),
            "mPA": float(mpa * 100),
            "mF1": float(mf1 * 100),
            "mIoU": float(miou * 100),
            "per_class_iou": (iou * 100).tolist(),
        }


def fast_hist(pred, target, num_classes, ignore_index=255):
    """Compute a confusion histogram for a single image pair."""
    mask = (target >= 0) & (target < num_classes) & (target != ignore_index)
    return np.bincount(
        num_classes * target[mask].astype(int) + pred[mask].astype(int),
        minlength=num_classes ** 2,
    ).reshape(num_classes, num_classes)
