import os
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import streamlit as st


class BinaryClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, feat_dim: int = 2048):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, feat_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(feat_dim // 2, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        if feats.ndim == 4:
            feats = F.adaptive_avg_pool2d(feats, 1).flatten(1)
        return self.head(feats)


@st.cache_resource(show_spinner=False)
def load_model(checkpoint_path: str, num_classes: int) -> Tuple[nn.Module, str]:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    import timm
    backbone = timm.create_model("xception", pretrained=True, num_classes=0, global_pool="")
    model = BinaryClassifier(backbone, feat_dim=2048)
    target_layer_name = "backbone.conv4"
    print("Loaded Xception backbone from timm.")

    if os.path.isfile(checkpoint_path):
        state = torch.load(checkpoint_path, map_location=device)
        if isinstance(state, dict):
            for key in ("state_dict", "model", "model_state_dict"):
                if key in state:
                    state = state[key]
                    break
        model.load_state_dict(state, strict=False)
    else:
        st.warning(f"Không tìm thấy checkpoint: `{checkpoint_path}`. Chạy với random weights.")

    model.to(device).eval()
    return model, target_layer_name