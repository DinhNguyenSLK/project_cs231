from typing import Optional

import cv2
import numpy as np
from PIL import Image
import matplotlib.cm as cm

import torch
import torch.nn as nn
import torch.nn.functional as F

import streamlit as st

from configs.config import MODEL_INPUT_SIZE
from inference.inference import preprocess_image


class GradCAM:
    def __init__(self, model: nn.Module, target_layer_name: str):
        self.model = model
        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None
        self._hook_layer(target_layer_name)

    def _hook_layer(self, name: str):
        layer = self.model
        for part in name.split("."):
            layer = getattr(layer, part, None)
            if layer is None:
                raise AttributeError(f"Không tìm thấy layer: {name}")
        layer.register_forward_hook(self._save_activation)
        layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        device = next(self.model.parameters()).device
        inp = input_tensor.to(device).requires_grad_(True)

        self.model.zero_grad()
        logits = self.model(inp)
        score = logits[0, class_idx]
        score.backward()

        grads = self.gradients
        acts = self.activations

        if grads is None or acts is None:
            return np.zeros((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE))

        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam.squeeze().cpu().numpy()

        h, w = MODEL_INPUT_SIZE, MODEL_INPUT_SIZE
        cam = cv2.resize(cam, (w, h))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def generate_gradcam(
    model: nn.Module,
    target_layer_name: str,
    face_pil: Image.Image,
    class_idx: int,
) -> Optional[np.ndarray]:
    try:
        gcam = GradCAM(model, target_layer_name)
        tensor = preprocess_image(face_pil)
        heatmap = gcam(tensor, class_idx)

        cmap_img = cm.jet(heatmap)[:, :, :3]
        cmap_img = (cmap_img * 255).astype(np.uint8)

        face_np = np.array(face_pil.resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)).convert("RGB"))
        overlay = (0.55 * face_np + 0.45 * cmap_img).astype(np.uint8)
        return overlay
    except Exception as e:
        st.warning(f"Grad-CAM không khả dụng: {e}")
        return None