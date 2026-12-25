"""Multi-cell detection & cropping wrapper with safe fallback to 'Needs_cropping'.

When a trained segmentation/detection model (e.g., trained on Cx22/APACS23) is
configured and available, it can be plugged in here. Otherwise, images that
appear to be multi-cell clusters or full-slide tiles are safely routed to
'Needs_cropping' instead of being forced through the single-cell classifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass
class CellDetectionResult:
    is_single_cell: bool
    needs_cropping: bool
    reason: str
    crops: List[Tuple[Image.Image, Tuple[int, int, int, int]]]  # (pil_crop, (x1, y1, x2, y2))


def estimate_single_vs_multicell(
    image: Image.Image,
    max_single_dim: int = 1200,
    min_cell_area_ratio: float = 0.02,
    seg_model: Optional[object] = None,
) -> CellDetectionResult:
    """Determine whether an image is a single cell, croppable multi-cell, or Needs_cropping."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    max_dim = max(w, h)
    aspect = max(w / max(h, 1), h / max(w, 1))

    # Very large tile / WSI patch or extreme strip -> cannot safely treat as single cell
    if max_dim > max_single_dim or aspect > 3.5:
        if seg_model is not None:
            # Hook for future Cx22/APACS23 trained segmentation model
            raise NotImplementedError("Custom segmentation model inference hook is ready to be plugged in.")
        return CellDetectionResult(
            is_single_cell=False,
            needs_cropping=True,
            reason=f"Image dimensions ({w}x{h}) exceed single-cell limits; routed to Needs_cropping.",
            crops=[],
        )

    # Lightweight computer-vision heuristic to flag obvious multi-cell fields
    # Counts well-separated dark nuclear-like blobs using Otsu thresholding on grayscale.
    gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    img_area = float(w * h)

    large_components = 0
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area / img_area >= min_cell_area_ratio and area / img_area <= 0.75:
            large_components += 1

    # If many distinct large cell-like blobs appear in a high-res frame, flag Needs_cropping
    if max_dim >= 640 and large_components >= 5:
        return CellDetectionResult(
            is_single_cell=False,
            needs_cropping=True,
            reason=f"Detected {large_components} distinct cell-like regions in {w}x{h} frame; routed to Needs_cropping.",
            crops=[],
        )

    return CellDetectionResult(
        is_single_cell=True,
        needs_cropping=False,
        reason="Single-cell image",
        crops=[(rgb, (0, 0, w, h))],
    )
