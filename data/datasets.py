"""Datasets for the three aerial-image benchmarks used in the paper:

    - UAVid              (8 classes)
    - Semantic Drone     (18 classes)
    - AeroScapes         (11 classes)

Expected directory layout (PASCAL-style)::

    <root>/imgs/<name>.png / .jpg       RGB images
    <root>/masks/<name>.png             grayscale label masks (class indices)

The dataset reads image/mask filename pairs from the corresponding split list
file (train.txt, val.txt, test.txt) containing base names, one per line.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

from .augmentations import get_train_transforms, get_val_transforms


class AerialSegmentationDataset(Dataset):
    """Generic aerial-image semantic segmentation dataset.

    Args:
        root: dataset root directory containing 'imgs', 'masks' and split files.
        split: one of 'train', 'val', 'test'.
        transform: augmentation pipeline applied to (image, mask).
        image_ext / mask_ext: file extensions (with dot).
        ignore_index: label value for ignored pixels.
    """

    def __init__(self, root, split="train", transform=None,
                 image_ext=".png", mask_ext=".png", ignore_index=255,
                 standardize=True, crop_size=512, eval_size=None):
        self.root = root
        self.split = split
        self.ignore_index = ignore_index
        self.transform = transform or (
            get_train_transforms(crop_size=crop_size, standardize=standardize)
            if split == "train"
            else get_val_transforms(standardize=standardize, size=eval_size)
        )

        split_file = os.path.join(root, f"{split}.txt")
        if os.path.exists(split_file):
            with open(split_file, "r", encoding="utf-8") as f:
                self.names = [line.strip() for line in f if line.strip()]
        else:
            raise FileNotFoundError(f"Missing split list: {split_file}; explicit train/val/test lists are required")
        if not self.names or len(self.names) != len(set(self.names)):
            raise ValueError(f"Empty or duplicate image IDs in {split_file}")
        for other in ("train", "val", "test"):
            other_path = os.path.join(root, f"{other}.txt")
            if other != split and os.path.isfile(other_path):
                with open(other_path, encoding="utf-8") as handle:other_names = {line.strip() for line in handle if line.strip()}
                if set(self.names) & other_names:raise ValueError(f"Split leakage between {split} and {other}")

        self.image_dir = os.path.join(root, "imgs")
        self.mask_dir = os.path.join(root, "masks")
        self.image_ext = image_ext
        self.mask_ext = mask_ext

    def __len__(self):
        return len(self.names)

    def _path(self, directory, name, ext):
        path = os.path.join(directory, name + ext)
        if os.path.exists(path):
            return path
        for candidate in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
            alt = os.path.join(directory, name + candidate)
            if os.path.exists(alt):
                return alt
        return path

    def __getitem__(self, index):
        name = self.names[index]
        image = Image.open(self._path(self.image_dir, name, self.image_ext)).convert("RGB")
        mask = Image.open(self._path(self.mask_dir, name, self.mask_ext)).convert("L")

        image = np.array(image, dtype=np.uint8)
        mask = np.array(mask, dtype=np.int64)

        if self.transform is not None:
            image, mask = self.transform(image, mask)

        if not torch.is_tensor(image):
            image = torch.from_numpy(image).float()
        if not torch.is_tensor(mask):
            mask = torch.from_numpy(mask).long()
        return image, mask


# Convenience dataset classes with dataset-specific class counts.
class UAVidDataset(AerialSegmentationDataset):
    NUM_CLASSES = 8


class SemanticDroneDataset(AerialSegmentationDataset):
    NUM_CLASSES = 18


class AeroScapesDataset(AerialSegmentationDataset):
    NUM_CLASSES = 11


DATASET_REGISTRY = {
    "uavid": UAVidDataset,
    "semantic_drone": SemanticDroneDataset,
    "aeroscapes": AeroScapesDataset,
}


def build_dataset(name, root, split="train", **kwargs):
    """Factory function to build a dataset by name."""
    key = name.lower()
    if key not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {list(DATASET_REGISTRY)}")
    return DATASET_REGISTRY[key](root=root, split=split, **kwargs)
