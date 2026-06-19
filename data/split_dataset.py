import os
import json
import shutil
import argparse
from pathlib import Path
import multiprocessing as mp
from typing import List, Tuple, Optional, Dict, Any, Iterable, Set

import torch
from tqdm import tqdm

from detect_face import VideoTask, _init_worker, _process_video_to_faces

METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "FaceShifter", "NeuralTextures"]


def _strip_id(x: Any) -> str:
    return str(x).strip()


def infer_split_dir(ff_root: Path, split_dir_arg: Optional[str]) -> Path:
    if split_dir_arg:
        p = Path(split_dir_arg)
        if p.exists():
            return p
        raise FileNotFoundError(f"split_dir not found: {p}")

    p1 = ff_root / "splits"
    p2 = ff_root / "split"
    if p1.exists():
        return p1
    if p2.exists():
        return p2
    raise FileNotFoundError(f"Cannot find split dir under {ff_root}. Expected 'splits/' or 'split/'.")


def load_split_pairs(json_path: Path) -> List[Tuple[str, str]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Unsupported JSON format (expected list): {json_path}")

    pairs: List[Tuple[str, str]] = []
    for item in data:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"Invalid pair item in {json_path}: {item!r}")
        a = _strip_id(item[0])
        b = _strip_id(item[1])
        pairs.append((a, b))
    return pairs


def copy_video_file(src: Path, dst: Path) -> bool:
    try:
        if not src.exists():
            return False
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(src), str(dst))
        return True
    except Exception:
        return False


def iter_fake_video_ids_from_split_pairs(pairs: Iterable[Tuple[str, str]]) -> Set[str]:
    fake_ids: Set[str] = set()
    for a, b in pairs:
        if a == b:
            fake_ids.add(f"{a}_{b}")
        else:
            fake_ids.add(f"{a}_{b}")
            fake_ids.add(f"{b}_{a}")
    return fake_ids


def main():
    parser = argparse.ArgumentParser(
        description="FaceForensics++ (C23) strict split by JSON + face crop for train/val."
    )
    parser.add_argument("--ff_root", type=str, default='FaceForensics++_C23', help="Path to FaceForensics++_C23 root folder.")
    parser.add_argument("--out_dir", type=str, default="dataset", help="Output dataset root folder.")
    parser.add_argument("--split_dir", type=str, default=None, help="Path to splits directory (optional).")

    parser.add_argument("--num_frames", type=int, default=5, help="Number of uniform frames to extract for train/val.")
    parser.add_argument("--face_scale", type=float, default=1.2, help="Scale factor to enlarge detected face bbox.")
    parser.add_argument("--img_size", type=int, default=299, help="Resize cropped face to this size.")

    parser.add_argument(
        "--methods",
        type=str,
        default=",".join(METHODS),
        help="Comma-separated method folders (subfolders inside ff_root).",
    )
    parser.add_argument("--num_workers", type=int, default=0, help="Number of workers for multiprocessing (0 => auto).")
    parser.add_argument("--device", type=str, default="auto", help="MTCNN device: auto/cpu/cuda/cuda:0 ...")
    args = parser.parse_args()

    ff_root = Path(args.ff_root)
    if not ff_root.exists():
        raise FileNotFoundError(f"--ff_root not found: {ff_root}")

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if not methods:
        raise ValueError("No methods provided via --methods")

    split_dir = infer_split_dir(ff_root, args.split_dir)
    train_json = split_dir / "train.json"
    val_json = split_dir / "val.json"
    test_json = split_dir / "test.json"
    for p in [train_json, val_json, test_json]:
        if not p.exists():
            raise FileNotFoundError(f"Missing split file: {p}")

    train_pairs = load_split_pairs(train_json)
    val_pairs = load_split_pairs(val_json)
    test_pairs = load_split_pairs(test_json)

    def ids_from_pairs(pairs: List[Tuple[str, str]]) -> Set[str]:
        s: Set[str] = set()
        for a, b in pairs:
            s.add(a)
            s.add(b)
        return s

    train_ids = ids_from_pairs(train_pairs)
    val_ids = ids_from_pairs(val_pairs)
    test_ids = ids_from_pairs(test_pairs)

    inter_train_val = train_ids.intersection(val_ids)
    inter_train_test = train_ids.intersection(test_ids)
    inter_val_test = val_ids.intersection(test_ids)
    if inter_train_val or inter_train_test or inter_val_test:
        msgs = []
        if inter_train_val:
            msgs.append(f"train∩val={len(inter_train_val)} ids")
        if inter_train_test:
            msgs.append(f"train∩test={len(inter_train_test)} ids")
        if inter_val_test:
            msgs.append(f"val∩test={len(inter_val_test)} ids")
        raise RuntimeError("Data leakage detected between splits: " + "; ".join(msgs))

    device = args.device.strip().lower()
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda:0"
        else:
            device = "cpu"

    if device.startswith("cuda") and args.num_workers > 1:
        n_workers = 1
    else:
        n_workers = int(args.num_workers)
        if n_workers <= 0:
            cpu_count = os.cpu_count() or 2
            n_workers = min(4, max(1, cpu_count - 1)) if device.startswith("cpu") or device == "cpu" else 1

    img_size = int(args.img_size)
    num_frames = int(args.num_frames)
    face_scale = float(args.face_scale)

    print("Preparing dataset from FaceForensics++...")
    print(f"Split dir: {split_dir}")
    print(f"Train pairs={len(train_pairs)}, Val pairs={len(val_pairs)}, Test pairs={len(test_pairs)}")
    print(f"Methods: {methods}")
    print(f"face: num_frames={num_frames}, face_scale={face_scale}, img_size={img_size}, device={device}, workers={n_workers}")

    split_summaries: Dict[str, Dict[str, int]] = {
        "train": {"videos_processed": 0, "frames_extracted": 0, "skipped_videos": 0},
        "val": {"videos_processed": 0, "frames_extracted": 0, "skipped_videos": 0},
        "test": {"videos_processed": 0, "frames_extracted": 0, "skipped_videos": 0},
    }

    def build_train_val_tasks(split_name: str, pairs: List[Tuple[str, str]]) -> Tuple[List[VideoTask], int]:
        real_ids: Set[str] = ids_from_pairs(pairs)
        fake_video_ids: Set[str] = iter_fake_video_ids_from_split_pairs(pairs)

        tasks: List[VideoTask] = []
        missing_videos = 0

        for vid in sorted(real_ids):
            src = ff_root / "original" / f"{vid}.mp4"
            dst_dir = out_root / split_name / "real" / vid
            if not src.exists():
                print(f"[WARN] Missing real video: {src}")
                missing_videos += 1
                continue
            tasks.append(
                VideoTask(
                    video_path=str(src),
                    out_dir=str(dst_dir),
                    num_frames=num_frames,
                    face_scale=face_scale,
                    img_size=img_size,
                )
            )

        for fake_video_id in sorted(fake_video_ids):
            for method in methods:
                src = ff_root / method / f"{fake_video_id}.mp4"
                dst_dir = out_root / split_name / "fake" / method / fake_video_id
                if not src.exists():
                    print(f"[WARN] Missing fake video: {src}")
                    missing_videos += 1
                    continue
                tasks.append(
                    VideoTask(
                        video_path=str(src),
                        out_dir=str(dst_dir),
                        num_frames=num_frames,
                        face_scale=face_scale,
                        img_size=img_size,
                    )
                )

        return tasks, missing_videos

    for split_name, pairs in [("test", test_pairs), ("train", train_pairs), ("val", val_pairs)]:
        tasks, missing_videos = build_train_val_tasks(split_name, pairs)
        if not tasks:
            print(f"[WARN] No tasks to process for split={split_name}.")
            split_summaries[split_name]["skipped_videos"] += missing_videos
            continue

        print(f"Processing {split_name}: total_videos={len(tasks)} (missing_checked={missing_videos})")

        mp_ctx = mp.get_context("spawn")
        pool = mp_ctx.Pool(processes=n_workers, initializer=_init_worker, initargs=(device,))

        processed_videos = 0
        skipped_videos = 0
        frames_extracted = 0

        try:
            for res in tqdm(
                pool.imap_unordered(_process_video_to_faces, tasks, chunksize=1),
                total=len(tasks),
                desc=f"Extract faces ({split_name})",
                dynamic_ncols=True,
            ):
                if res.get("ok"):
                    processed_videos += 1
                    frames_extracted += int(res.get("frames_saved", 0))
                else:
                    skipped_videos += 1
        finally:
            pool.close()
            pool.join()

        split_summaries[split_name]["videos_processed"] += processed_videos
        split_summaries[split_name]["frames_extracted"] += frames_extracted
        split_summaries[split_name]["skipped_videos"] += skipped_videos + missing_videos

    print("\n=== Summary ===")
    for split_name in ["train", "val", "test"]:
        s = split_summaries[split_name]
        print(
            f"{split_name}: videos_processed={s['videos_processed']}, "
            f"frames_extracted={s['frames_extracted']}, skipped_videos={s['skipped_videos']}"
        )


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()