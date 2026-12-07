"""Training-time data augmentation for aerial images.

Augmentations follow the paper: random flipping, random cropping and
brightness transformation.  Implemented with NumPy/PIL plus a lightweight
Torch-style transform interface.
"""

import numpy as np
from PIL import Image


class Compose:
    """Compose several augmentations."""

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, mask):
        for t in self.transforms:
            image, mask = t(image, mask)
        return image, mask


class RandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, image, mask):
        if np.random.rand() < self.p:
            image = image[:, ::-1, :].copy()
            mask = mask[:, ::-1].copy()
        return image, mask


class RandomVerticalFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, image, mask):
        if np.random.rand() < self.p:
            image = image[::-1, :, :].copy()
            mask = mask[::-1, :].copy()
        return image, mask


class RandomCrop:
    """Randomly crop image and mask to a fixed size, padding if necessary."""

    def __init__(self, size, ignore_index=255, pad_value=0):
        self.size = (size, size) if isinstance(size, int) else size
        self.ignore_index = ignore_index
        self.pad_value = pad_value

    def __call__(self, image, mask):
        h, w = mask.shape
        ch, cw = self.size
        if h < ch or w < cw:
            pad_h = max(ch - h, 0)
            pad_w = max(cw - w, 0)
            image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)),
                           mode="constant", constant_values=self.pad_value)
            mask = np.pad(mask, ((0, pad_h), (0, pad_w)),
                          mode="constant", constant_values=self.ignore_index)
            h, w = mask.shape

        top = np.random.randint(0, h - ch + 1)
        left = np.random.randint(0, w - cw + 1)
        image = image[top:top + ch, left:left + cw, :]
        mask = mask[top:top + ch, left:left + cw]
        return image, mask


class RandomBrightness:
    """Randomly scale image brightness."""

    def __init__(self, delta=0.2):
        self.delta = delta

    def __call__(self, image, mask):
        factor = 1.0 + np.random.uniform(-self.delta, self.delta)
        image = np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        return image, mask


class Normalize:
    """Normalize image to [0, 1] and optionally standardize with mean/std."""

    def __init__(self, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
                 to_tensor=True, standardize=True):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.to_tensor = to_tensor
        self.standardize = standardize

    def __call__(self, image, mask):
        image = image.astype(np.float32) / 255.0
        if self.standardize:
            image = (image - self.mean) / self.std
        if self.to_tensor:
            image = image.transpose(2, 0, 1).copy()
        return image, mask.astype(np.int64)


def get_train_transforms(crop_size=512, standardize=True):
    """Default augmentation pipeline for training."""
    return Compose([
        RandomHorizontalFlip(),
        RandomVerticalFlip(),
        RandomCrop(crop_size),
        RandomBrightness(0.2),
        Normalize(standardize=standardize),
    ])


class Resize:
    def __init__(self, size):
        self.size = (size, size) if isinstance(size, int) else tuple(size)
    def __call__(self, image, mask):
        h, w = self.size
        image = np.array(Image.fromarray(image).resize((w,h),Image.Resampling.BILINEAR))
        mask = np.array(Image.fromarray(mask.astype(np.int32),mode="I").resize((w,h),Image.Resampling.NEAREST))
        return image, mask


def get_val_transforms(standardize=True, size=None):
    """Minimal transform pipeline for validation/testing (no augmentation)."""
    return Compose(([Resize(size)] if size else []) + [Normalize(standardize=standardize)])
