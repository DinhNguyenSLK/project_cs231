import io
from typing import List, Dict

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from configs.config import MODEL_INPUT_SIZE


def get_transform(input_size: int = MODEL_INPUT_SIZE) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def preprocess_image(pil_img: Image.Image) -> torch.Tensor:
    tf = get_transform()
    return tf(pil_img.convert("RGB")).unsqueeze(0)


def predict_one_image(
    model: nn.Module,
    face_pil: Image.Image,
    class_names: List[str],
) -> Dict:
    device = next(model.parameters()).device
    tensor = preprocess_image(face_pil).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()

    result = {name: float(probs[i]) for i, name in enumerate(class_names)}
    pred_idx = int(probs.argmax())
    result["predicted"] = class_names[pred_idx]
    result["confidence"] = float(probs[pred_idx])
    return result


def compute_video_level_prediction(
    frame_results: List[Dict],
    class_names: List[str],
    pooling: str = "mean",
    topk: int = 5,
) -> Dict:
    valid = [r for r in frame_results if r.get("face_found")]
    if not valid:
        return {}

    prob_matrix = np.array([[r[c] for c in class_names] for r in valid])

    if pooling == "mean":
        agg = prob_matrix.mean(axis=0)
    elif pooling == "max":
        agg = prob_matrix.max(axis=0)
    elif pooling == "topk_mean":
        k = min(topk, len(prob_matrix))
        fake_col = min(1, len(class_names) - 1)
        top_idx = np.argsort(prob_matrix[:, fake_col])[-k:]
        agg = prob_matrix[top_idx].mean(axis=0)
    else:
        agg = prob_matrix.mean(axis=0)

    pred_idx = int(agg.argmax())
    return {
        **{c: float(agg[i]) for i, c in enumerate(class_names)},
        "predicted": class_names[pred_idx],
        "confidence": float(agg[pred_idx]),
        "pooling": pooling,
        "n_frames": len(valid),
    }


def pil_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def np_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(arr.astype(np.uint8))