from typing import List, Tuple, Optional

import cv2
import numpy as np
from PIL import Image

import torch
import streamlit as st

from configs.config import MODEL_INPUT_SIZE, MTCNN_MIN_FACE, MTCNN_CONF_THRESH


@st.cache_resource(show_spinner=False)
def load_mtcnn(min_face_size: int = MTCNN_MIN_FACE, conf_thresh: float = MTCNN_CONF_THRESH):
    try:
        from facenet_pytorch import MTCNN as _MTCNN
        device = "cuda" if torch.cuda.is_available() else "cpu"
        detector = _MTCNN(
            image_size=MODEL_INPUT_SIZE,
            margin=20,
            min_face_size=min_face_size,
            thresholds=[0.6, 0.7, conf_thresh],
            factor=0.709,
            post_process=False,
            keep_all=True,
            device=device,
        )
        return detector
    except ImportError:
        st.error("Thiếu thư viện `facenet-pytorch`. Chạy: `pip install facenet-pytorch`")
        return None


def enlarge_bbox(box, scale, width, height):
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w / 2
    cy = y1 + h / 2
    w *= scale
    h *= scale
    x1 = max(0, cx - w / 2)
    y1 = max(0, cy - h / 2)
    x2 = min(width, cx + w / 2)
    y2 = min(height, cy + h / 2)
    return [x1, y1, x2, y2]


def detect_and_crop_face(
    bgr_frame: np.ndarray,
    detector,
    keep_largest: bool = True,
) -> Optional[Image.Image]:
    if detector is None:
        return None

    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)

    try:
        boxes, probs = detector.detect(pil)
    except Exception:
        return None

    if boxes is None or len(boxes) == 0:
        return None

    valid = [(b, p) for b, p in zip(boxes, probs) if p is not None and p >= MTCNN_CONF_THRESH]
    if not valid:
        return None

    if keep_largest:
        valid.sort(key=lambda x: (x[0][2] - x[0][0]) * (x[0][3] - x[0][1]), reverse=True)

    box = valid[0][0]
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = bgr_frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    if x2 <= x1 or y2 <= y1:
        return None

    crop = rgb[y1:y2, x1:x2]
    return Image.fromarray(crop)


def scan_video_for_faces(
    video_path: str,
    detector,
    max_scan_frames: int = 500,
    keep_largest: bool = True,
) -> Optional[Image.Image]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total // max_scan_frames)

    for fi in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ret, frame = cap.read()
        if not ret:
            continue
        face = detect_and_crop_face(frame, detector, keep_largest)
        if face is not None:
            cap.release()
            return face

    cap.release()
    return None


def extract_frames_from_video(
    video_path: str,
    n_frames: int,
) -> List[Tuple[int, float, np.ndarray]]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Không mở được video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = max(total, 1)
    n_frames = min(n_frames, total)

    indices = np.linspace(0, total - 1, n_frames, dtype=int).tolist()
    results = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            ts = idx / fps
            results.append((idx, round(ts, 2), frame))

    cap.release()
    return results