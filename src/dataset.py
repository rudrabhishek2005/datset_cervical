"""PyTorch Dataset and imbalance-handling utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler


class CytologyDataset(Dataset):
    """Dataset backed by a manifest CSV with columns: image_path, target_label."""

    def __init__(
        self,
        df: pd.DataFrame,
        class_to_idx: Dict[str, int],
        transform=None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.transform = transform

        self.paths: List[str] = self.df["image_path"].tolist()
        self.labels: List[int] = [self.class_to_idx[c] for c in self.df["target_label"].tolist()]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path = Path(self.paths[idx])
        with Image.open(path) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


def compute_class_weights(
    labels: List[int],
    num_classes: int,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Inverse-frequency balanced class weights, skipping absent classes gracefully."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    present_mask = counts > 0
    total = counts.sum()
    n_present = present_mask.sum()

    weights = np.zeros(num_classes, dtype=np.float64)
    if n_present > 0:
        weights[present_mask] = total / (n_present * counts[present_mask])
        # Clip extreme weights to avoid unstable gradients on tiny classes
        weights[present_mask] = np.clip(weights[present_mask], 0.25, 10.0)
        # Normalize mean weight of present classes to 1.0
        weights[present_mask] /= weights[present_mask].mean()

    tensor = torch.tensor(weights, dtype=torch.float32)
    if device is not None:
        tensor = tensor.to(device)
    return tensor


def build_weighted_sampler(labels: List[int], num_classes: int) -> WeightedRandomSampler:
    """Build a WeightedRandomSampler that oversamples minority classes."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    class_weights = np.zeros(num_classes, dtype=np.float64)
    present = counts > 0
    class_weights[present] = 1.0 / counts[present]
    sample_weights = [class_weights[y] for y in labels]
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )
