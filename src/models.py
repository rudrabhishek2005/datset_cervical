"""PyTorch transfer learning model factory comparing EfficientNet, ResNet, ConvNeXt."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from torchvision import models


def build_model(
    model_name: str,
    num_classes: int,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> Tuple[nn.Module, str]:
    """Instantiate a transfer learning backbone and replace its classification head.

    Returns:
        (model, target_gradcam_layer_name)
    """
    key = model_name.lower().strip()

    if key in ("efficientnet_b0", "efficientnet"):
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        gradcam_layer = "features.8"

    elif key in ("resnet50", "resnet"):
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        gradcam_layer = "layer4"

    elif key in ("convnext_tiny", "convnext"):
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        gradcam_layer = "features.7"

    else:
        raise ValueError(
            f"Unsupported model_name='{model_name}'. "
            "Supported: 'efficientnet_b0', 'resnet50', 'convnext_tiny'."
        )

    return model, gradcam_layer


def get_module_by_name(model: nn.Module, dotted_name: str) -> nn.Module:
    """Resolve a submodule from a dotted attribute path like 'features.8'."""
    curr = model
    for part in dotted_name.split("."):
        if part.isdigit():
            curr = curr[int(part)]
        else:
            curr = getattr(curr, part)
    return curr


def load_checkpoint(
    checkpoint_path: str,
    device: torch.device,
):
    """Load a trained model checkpoint along with its metadata dict."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model, gradcam_layer = build_model(
        model_name=ckpt["model_name"],
        num_classes=len(ckpt["class_names"]),
        pretrained=False,
        dropout=ckpt.get("dropout", 0.3),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    ckpt["gradcam_layer"] = ckpt.get("gradcam_layer", gradcam_layer)
    return model, ckpt
