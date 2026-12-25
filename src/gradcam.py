"""Native PyTorch Grad-CAM heatmap generator for interpretability."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .models import get_module_by_name


class GradCAM:
    """Lightweight Grad-CAM supporting EfficientNet, ResNet, and ConvNeXt."""

    def __init__(self, model: nn.Module, target_layer_name: str) -> None:
        self.model = model
        self.model.eval()
        self.target_layer = get_module_by_name(model, target_layer_name)
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output) -> None:
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, np.ndarray]:
        """Compute normalized Grad-CAM heatmap in [0, 1].

        Returns:
            (heatmap_hw, predicted_class_idx, probs_array)
        """
        self.model.zero_grad(set_to_none=True)
        input_tensor = input_tensor.requires_grad_(True)
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy()

        pred_idx = int(np.argmax(probs)) if target_class is None else int(target_class)
        score = logits[0, pred_idx]
        score.backward()

        acts = self.activations  # (1, C, H, W)
        grads = self.gradients   # (1, C, H, W)
        if acts is None or grads is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * acts).sum(dim=1, keepdim=False)  # (1, H, W)
        cam = F.relu(cam)[0].cpu().numpy()

        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam, dtype=np.float32)

        return cam.astype(np.float32), pred_idx, probs


def overlay_gradcam(
    display_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> Image.Image:
    """Blend a [0, 1] Grad-CAM heatmap over a square RGB PIL image."""
    img_np = np.asarray(display_image.convert("RGB"), dtype=np.uint8)
    h, w = img_np.shape[:2]
    hm_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    hm_uint8 = np.uint8(np.clip(hm_resized * 255, 0, 255))
    colored = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    blended = np.uint8(np.clip((1.0 - alpha) * img_np + alpha * colored_rgb, 0, 255))
    return Image.fromarray(blended)
