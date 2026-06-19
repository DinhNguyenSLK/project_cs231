import os
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Any, Set

import cv2
import torch
from PIL import Image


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


@dataclass(frozen=True)
class VideoTask:
    video_path: str
    out_dir: str
    num_frames: int
    face_scale: float
    img_size: int


_GLOBAL_MTCNN = None


def _init_worker(device: str) -> None:
    global _GLOBAL_MTCNN
    from facenet_pytorch import MTCNN

    _GLOBAL_MTCNN = MTCNN(keep_all=False, select_largest=True, device=device)


def _process_video_to_faces(task: VideoTask) -> Dict[str, Any]:
    global _GLOBAL_MTCNN
    video_path = Path(task.video_path)
    out_dir = Path(task.out_dir)

    if out_dir.exists():
        existing = list(out_dir.glob("frame_*.jpg"))
        if len(existing) != task.num_frames:
            print('Number of image is: ', len(existing))
            for file_path in existing:
                file_path.unlink()
        else:
            return {"ok": True, "frames_saved": 0, "reason": "already procesing"}

    frames_saved = 0
    try:
        if not video_path.exists():
            return {"ok": False, "frames_saved": 0, "reason": "missing_video"}

        out_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {"ok": False, "frames_saved": 0, "reason": "cannot_open_video"}

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            return {"ok": False, "frames_saved": 0, "reason": "invalid_frame_count"}

        steps = min(int(task.num_frames), total_frames)
        if steps <= 0:
            cap.release()
            return {"ok": False, "frames_saved": 0, "reason": "no_frame_indices"}

        lin = torch.linspace(0, total_frames - 1, steps=steps).long().tolist()
        indices = sorted(set(int(x) for x in lin))
        if not indices:
            cap.release()
            return {"ok": False, "frames_saved": 0, "reason": "no_frame_indices"}

        index_to_slot = {idx: slot for slot, idx in enumerate(indices, start=1)}
        wanted: Set[int] = set(index_to_slot.keys())

        fr_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if fr_count in wanted:
                slot = index_to_slot[fr_count]

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(frame_rgb)

                boxes, _ = _GLOBAL_MTCNN.detect(img_pil)
                if boxes is None:
                    fr_count += 1
                    continue

                if isinstance(boxes, torch.Tensor):
                    boxes_np = boxes.detach().cpu().numpy()
                else:
                    boxes_np = boxes

                if len(boxes_np) < 1:
                    fr_count += 1
                    continue

                if getattr(boxes_np, "shape", None) is not None and len(boxes_np.shape) == 2 and boxes_np.shape[0] > 1:
                    areas = (boxes_np[:, 2] - boxes_np[:, 0]) * (boxes_np[:, 3] - boxes_np[:, 1])
                    best_idx = int(areas.argmax())
                    box = boxes_np[best_idx].tolist()
                else:
                    box = boxes_np[0].tolist()

                width, height = img_pil.size
                enlarged = enlarge_bbox(box, float(task.face_scale), width, height)
                x1, y1, x2, y2 = map(int, enlarged)

                if x2 <= x1 or y2 <= y1:
                    fr_count += 1
                    continue

                face_img = img_pil.crop((x1, y1, x2, y2))
                out_path = out_dir / f"frame_{slot:04d}.jpg"
                face_img.save(str(out_path), quality=95)
                frames_saved += 1

            fr_count += 1

        cap.release()
        return {
            "ok": frames_saved > 0,
            "frames_saved": frames_saved,
            "reason": None if frames_saved > 0 else "no_faces_saved",
        }
    except Exception as e:
        try:
            cap = locals().get("cap", None)
            if cap is not None:
                cap.release()
        except Exception:
            pass
        return {"ok": False, "frames_saved": 0, "reason": f"exception: {type(e).__name__}: {e}"}