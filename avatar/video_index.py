"""Whole-video index: every frame of a clip is decoded once and scored; frames for structure-from-motion are written
to disk together with person masks (so that SfM can be run on the static background only).

Output folder (`work/<id>/<group>_<clip>/video/`):
  all/<frame:05d>.jpg        every `step`-th frame of the video (full resolution)
  sfm_masks/<name>.png       COLMAP masks for those frames: 0 = person (dilated, ignored by SfM), 255 = background
  index.npz                  per decoded frame: sharpness, MediaPipe pose (33 px points + visibility), person box
  index.json                 video meta + parameters (cache key)
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

INDEX_VERSION = 1


def _sharpness(gray: np.ndarray, box=None) -> float:
    if box is not None:
        x0, y0, x1, y1 = [int(v) for v in box]
        if x1 - x0 > 16 and y1 - y0 > 16:
            gray = gray[y0:y1, x0:x1]
    small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(small, cv2.CV_32F).var())


def index_video(video: str | Path, out_dir: Path, pose_model: str | Path, step: int = 2,
                mask_dilate: float = 0.03, log=print) -> dict:
    """Decode the whole video once. Returns the index dict (cached on disk)."""
    import mediapipe as mp
    out_dir = Path(out_dir)
    meta_path = out_dir / "index.json"
    key = {"video": str(video), "step": step, "version": INDEX_VERSION, "pose_model": Path(pose_model).name,
           "mask_dilate": mask_dilate}
    if meta_path.exists() and (out_dir / "index.npz").exists():
        meta = json.loads(meta_path.read_text())
        if all(meta.get(k) == v for k, v in key.items()):
            return load_index(out_dir)
    (out_dir / "all").mkdir(parents=True, exist_ok=True)
    (out_dir / "sfm_masks").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Не удалось открыть видео: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vision = mp.tasks.vision
    opts = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=Path(pose_model).read_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_poses=1, min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3, min_tracking_confidence=0.3, output_segmentation_masks=True)
    sharp, sharp_full, kps, kp_ok, boxes, saved = [], [], [], [], [], []
    W = H = 0
    with vision.PoseLandmarker.create_from_options(opts) as det:
        i = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            H, W = bgr.shape[:2]
            rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            res = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(round(i * 1000.0 / fps)))
            kp = np.zeros((33, 3), np.float32)
            box = None
            seg = None
            if res.pose_landmarks:
                for k, lm in enumerate(res.pose_landmarks[0]):
                    kp[k] = (lm.x * W, lm.y * H, lm.visibility if lm.visibility is not None else 1.0)
                if res.segmentation_masks:
                    seg = res.segmentation_masks[0].numpy_view().astype(np.float32)
                    if seg.ndim == 3:
                        seg = seg[..., 0]
                    ys, xs = np.where(seg > 0.5)
                    if len(xs) > 50:
                        box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            sharp.append(_sharpness(gray, box))
            sharp_full.append(_sharpness(gray))
            kps.append(kp)
            kp_ok.append(bool(res.pose_landmarks))
            boxes.append(box if box is not None else (0, 0, 0, 0))
            if i % step == 0:
                name = f"{i:05d}.jpg"
                cv2.imwrite(str(out_dir / "all" / name), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                m = np.full((H, W), 255, np.uint8)
                if seg is not None:
                    person = (seg > 0.3).astype(np.uint8)
                    r = max(3, int(mask_dilate * max(H, W)))
                    person = cv2.dilate(person, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
                    m[person > 0] = 0
                cv2.imwrite(str(out_dir / "sfm_masks" / (name + ".png")), m)
                saved.append(i)
            i += 1
    cap.release()
    np.savez_compressed(out_dir / "index.npz", sharp=np.array(sharp, np.float32), sharp_full=np.array(sharp_full, np.float32),
                        kp=np.stack(kps), kp_ok=np.array(kp_ok), box=np.array(boxes, np.float32), saved=np.array(saved, np.int32))
    meta = {**key, "fps": fps, "total_frames_header": total, "frames": len(sharp), "size": [W, H]}
    meta_path.write_text(json.dumps(meta, indent=1))
    log(f"  видео {Path(video).name}: {len(sharp)} кадров, для SfM сохранено {len(saved)}, поза найдена на "
        f"{int(np.sum(kp_ok))}")
    return load_index(out_dir)


def load_index(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "index.json").read_text())
    z = np.load(out_dir / "index.npz")
    return {"meta": meta, "dir": out_dir, **{k: z[k] for k in z.files}}


def frame_name(i: int) -> str:
    return f"{i:05d}.jpg"
