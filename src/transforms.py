"""Image preprocessing and augmentation transforms.

Guarantees identical deterministic preprocessing for validation, test, and
inference/sorting without stretching (aspect-ratio-preserving square padding).
Augmentations are applied to training images only.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from PIL import Image, ImageOps
from torchvision import transforms


def to_rgb(img: Image.Image) -> Image.Image:
    """Convert any PIL image mode (L, RGBA, P, CMYK, I;16) cleanly to RGB."""
    if img.mode == "RGBA":
        background = Image.new("RGB", img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[-1])
        return background
    if img.mode == "RGB":
        return img
    return img.convert("RGB")


def _compute_pad_color(img: Image.Image, mode: str) -> Tuple[int, int, int]:
    if mode == "white":
        return (255, 255, 255)
    if mode == "black":
        return (0, 0, 0)
    # border_median: natural microscopy background fill without artificial black edges
    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        return (240, 240, 240)
    top = arr[0, :, :]
    bottom = arr[-1, :, :]
    left = arr[:, 0, :]
    right = arr[:, -1, :]
    border = np.concatenate([top, bottom, left, right], axis=0)
    med = np.median(border, axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


class SquarePad:
    """Pad an image to a square without distorting its aspect ratio."""

    def __init__(self, fill_mode: str = "border_median") -> None:
        self.fill_mode = fill_mode

    def __call__(self, img: Image.Image) -> Image.Image:
        img = to_rgb(img)
        w, h = img.size
        if w == h:
            return img
        max_side = max(w, h)
        pad_left = (max_side - w) // 2
        pad_top = (max_side - h) // 2
        pad_right = max_side - w - pad_left
        pad_bottom = max_side - h - pad_top
        fill_color = _compute_pad_color(img, self.fill_mode)
        return ImageOps.expand(img, border=(pad_left, pad_top, pad_right, pad_bottom), fill=fill_color)


def build_transforms(cfg: Dict, is_train: bool = False) -> transforms.Compose:
    """Build deterministic eval/inference or augmented train transform pipeline."""
    prep = cfg["preprocessing"]
    image_size = int(prep["image_size"])
    pad_fill = prep.get("pad_fill", "border_median")
    mean = prep.get("mean", [0.485, 0.456, 0.406])
    std = prep.get("std", [0.229, 0.224, 0.225])

    ops = [
        transforms.Lambda(to_rgb),
        SquarePad(fill_mode=pad_fill),
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
    ]

    if is_train:
        aug = cfg["augmentation"]
        ops.extend([
            transforms.RandomHorizontalFlip(p=float(aug.get("horizontal_flip_p", 0.5))),
            transforms.RandomVerticalFlip(p=float(aug.get("vertical_flip_p", 0.5))),
            transforms.RandomRotation(degrees=float(aug.get("rotation_degrees", 20))),
            transforms.ColorJitter(
                brightness=float(aug.get("brightness", 0.12)),
                contrast=float(aug.get("contrast", 0.12)),
                saturation=float(aug.get("saturation", 0.10)),
                hue=float(aug.get("hue", 0.02)),
            ),
        ])

    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return transforms.Compose(ops)


def preprocess_pil_for_display(img: Image.Image, image_size: int = 224, pad_fill: str = "border_median") -> Image.Image:
    """Return the padded & resized RGB image (before normalization) for Grad-CAM overlay."""
    img = to_rgb(img)
    img = SquarePad(fill_mode=pad_fill)(img)
    return img.resize((image_size, image_size), resample=Image.BICUBIC)
