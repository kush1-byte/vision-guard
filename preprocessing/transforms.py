"""
Runtime augmentations (Albumentations).

These run every time an image is loaded during training, so the model sees a
slightly different version each epoch. Validation gets only normalization — no
random changes, so results are reproducible.

Normalization uses the ImageNet mean/std because our backbones were pre-trained
on ImageNet and expect inputs in that distribution.
"""
from __future__ import annotations

import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def train_transforms(size: int = 512) -> A.Compose:
    return A.Compose([
        A.Resize(size, size),                       # safety net if not pre-sized
        A.Rotate(limit=25, border_mode=cv2.BORDER_CONSTANT, p=0.7),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.1,
                                   contrast_limit=0.1, p=0.4),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
        ToTensorV2(),                               # HWC uint8 -> CHW float tensor
    ])


def val_transforms(size: int = 512) -> A.Compose:
    return A.Compose([
        A.Resize(size, size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
        ToTensorV2(),
    ])


class RandomDegrade:
    """With probability p, shrink the RAW image to a random size and re-save it
    as a JPEG of random quality (see fundus_preprocess.degrade_quality).

    It runs on the raw photograph, before preprocess_fundus, so a degraded
    training image goes through exactly the path a small uploaded photo takes
    at inference: upscale, CLAHE, resize. A plain class (not a lambda) so
    DataLoader workers on Windows can pickle it. Uses `random`, which PyTorch
    reseeds in every worker.
    """

    def __init__(self, p: float, side_range: tuple, quality_range: tuple):
        self.p, self.side_range, self.quality_range = p, side_range, quality_range

    def __call__(self, image):
        import random
        from preprocessing.fundus_preprocess import degrade_quality
        if random.random() >= self.p:
            return image
        return degrade_quality(image, random.randint(*self.side_range),
                               random.randint(*self.quality_range))


class FixedDegrade:
    """The same degradation for every image: used for the low-quality
    validation pass, where every image is put at one resolution so that
    resolution cannot separate the classes."""

    def __init__(self, long_side: int, jpeg_quality: int):
        self.long_side, self.jpeg_quality = long_side, jpeg_quality

    def __call__(self, image):
        from preprocessing.fundus_preprocess import degrade_quality
        return degrade_quality(image, self.long_side, self.jpeg_quality)
