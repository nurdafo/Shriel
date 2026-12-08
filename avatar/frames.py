"""Frame extraction, person mattes (BiRefNet) and 2D keypoints (MediaPipe) with on-disk caching."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


# ----------------------------------------------------------------------------- frames
def extract_frames(video: str | Path, out_dir: Path, count: int, holdout_every: int = 0,
                   trim: tuple[float, float] = (0.02, 0.98)) -> dict:
    """Pick `count` evenly spaced, locally sharpest frames. Returns the clip meta (also cached)."""
    out_dir = Path(out_dir)
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("video") == str(video) and meta.get("count") == count and meta.get("holdout_every") == holdout_every:
            return meta
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Не удалось открыть видео: {video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    lo, hi = int(total * trim[0]), int(total * trim[1])
    edges = np.linspace(lo, hi, count + 1)
    best: list[tuple[float, int, np.ndarray] | None] = [None] * count
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if lo <= idx < hi:
            slot = min(count - 1, int(np.searchsorted(edges, idx, side="right") - 1))
            a, b = edges[slot], edges[slot + 1]
            if a + 0.2 * (b - a) <= idx <= b - 0.2 * (b - a) or b - a < 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                sharp = float(cv2.Laplacian(cv2.resize(gray, None, fx=0.5, fy=0.5), cv2.CV_32F).var())
                if best[slot] is None or sharp > best[slot][0]:
                    best[slot] = (sharp, idx, frame)
        idx += 1
    cap.release()
    frames = []
    for slot, item in enumerate(best):
        if item is None:
            continue
        name = f"{len(frames):04d}.jpg"
        cv2.imwrite(str(out_dir / "frames" / name), item[2], [cv2.IMWRITE_JPEG_QUALITY, 95])
        frames.append({"name": name, "video_frame": item[1], "sharpness": round(item[0], 1),
                       "holdout": bool(holdout_every and (len(frames) % holdout_every == holdout_every // 2))})
    h, w = best[0][2].shape[:2] if best[0] is not None else (0, 0)
    meta = {"video": str(video), "count": count, "holdout_every": holdout_every, "fps": fps,
            "total_frames": total, "size": [w, h], "frames": frames}
    meta_path.write_text(json.dumps(meta, indent=1))
    return meta


# ----------------------------------------------------------------------------- mattes
class Matter:
    def __init__(self, model_path: str | Path):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.enable_mem_pattern = False
        avail = ort.get_available_providers()
        providers = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self.session = ort.InferenceSession(str(model_path), opts, providers=providers)
        self.inp = self.session.get_inputs()[0].name
        self.out = self.session.get_outputs()[-1].name
        self.size = 1024

    def _run(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        small = cv2.resize(rgb, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        x = ((small.astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
        a = self.session.run([self.out], {self.inp: np.ascontiguousarray(x)})[0].squeeze()
        if a.min() < 0 or a.max() > 1:
            a = 1 / (1 + np.exp(-np.clip(a, -45, 45)))
        return cv2.resize(a.astype(np.float32), (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)

    def matte(self, bgr: np.ndarray, refine: bool = True) -> np.ndarray:
        """Alpha in [0,1] at image resolution. Second pass on the person crop keeps thin gaps."""
        h, w = bgr.shape[:2]
        a = self._run(bgr)
        if not refine:
            return a
        ys, xs = np.where(a > 0.5)
        if len(xs) < 100:
            return a
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        pad = int(0.06 * max(x1 - x0, y1 - y0)) + 8
        x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        if (x1 - x0) * (y1 - y0) > 0.85 * w * h:
            return a
        out = np.zeros_like(a)
        out[y0:y1, x0:x1] = self._run(bgr[y0:y1, x0:x1])
        return out


def clean_mask(alpha: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """Binary mask of the main person; holes (arm/torso, thigh gaps) are preserved."""
    m = (alpha > thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (lab == keep).astype(np.uint8)


def compute_mattes(clip_dir: Path, matter: Matter) -> None:
    clip_dir = Path(clip_dir)
    (clip_dir / "masks").mkdir(exist_ok=True)
    meta = json.loads((clip_dir / "meta.json").read_text())
    for fr in meta["frames"]:
        out = clip_dir / "masks" / (Path(fr["name"]).stem + ".png")
        if out.exists():
            continue
        bgr = cv2.imread(str(clip_dir / "frames" / fr["name"]))
        a = matter.matte(bgr)
        cv2.imwrite(str(out), np.clip(a * 255, 0, 255).astype(np.uint8))


# ----------------------------------------------------------------------------- keypoints
def compute_keypoints(clip_dir: Path, model_path: str | Path) -> None:
    """MediaPipe PoseLandmarker: image landmarks (px, visibility) and metric world landmarks per frame."""
    clip_dir = Path(clip_dir)
    out = clip_dir / "keypoints.npz"
    if out.exists():
        return
    import mediapipe as mp
    vision = mp.tasks.vision
    meta = json.loads((clip_dir / "meta.json").read_text())
    w, h = meta["size"]
    n = len(meta["frames"])
    kp = np.zeros((n, 33, 3), np.float32)
    world = np.zeros((n, 33, 3), np.float32)
    ok = np.zeros(n, bool)
    opts = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=Path(model_path).read_bytes()),
        num_poses=1, min_pose_detection_confidence=0.3, min_pose_presence_confidence=0.3)
    with vision.PoseLandmarker.create_from_options(opts) as det:
        for i, fr in enumerate(meta["frames"]):
            bgr = cv2.imread(str(clip_dir / "frames" / fr["name"]))
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            res = det.detect(img)
            if not res.pose_landmarks:
                continue
            ok[i] = True
            for k, lm in enumerate(res.pose_landmarks[0]):
                kp[i, k] = (lm.x * w, lm.y * h, lm.visibility if lm.visibility is not None else 1.0)
            for k, lm in enumerate(res.pose_world_landmarks[0]):
                world[i, k] = (lm.x, lm.y, lm.z)
    np.savez(out, kp=kp, world=world, ok=ok)


def compute_face_landmarks(clip_dir: Path, model_path: str | Path) -> None:
    """MediaPipe FaceLandmarker (478 landmarks, px + relative depth) per frame; frames without a face get ok=False."""
    clip_dir = Path(clip_dir)
    out = clip_dir / "face.npz"
    if out.exists():
        return
    import mediapipe as mp
    vision = mp.tasks.vision
    meta = json.loads((clip_dir / "meta.json").read_text())
    w, h = meta["size"]
    n = len(meta["frames"])
    lm = np.zeros((n, 478, 3), np.float32)
    ok = np.zeros(n, bool)
    opts = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=Path(model_path).read_bytes()),
        num_faces=1, min_face_detection_confidence=0.4)
    with vision.FaceLandmarker.create_from_options(opts) as det:
        for i, fr in enumerate(meta["frames"]):
            bgr = cv2.imread(str(clip_dir / "frames" / fr["name"]))
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            res = det.detect(img)
            if not res.face_landmarks:
                continue
            ok[i] = True
            pts = res.face_landmarks[0]
            for k, p_ in enumerate(pts[:478]):
                lm[i, k] = (p_.x * w, p_.y * h, p_.z * w)
    np.savez(out, lm=lm, ok=ok)


def load_clip(clip_dir: Path) -> dict:
    clip_dir = Path(clip_dir)
    meta = json.loads((clip_dir / "meta.json").read_text())
    data = {"meta": meta, "dir": clip_dir, "names": [f["name"] for f in meta["frames"]],
            "holdout": np.array([f["holdout"] for f in meta["frames"]], bool)}
    kp = clip_dir / "keypoints.npz"
    if kp.exists():
        z = np.load(kp)
        data.update(kp=z["kp"], world=z["world"], kp_ok=z["ok"])
    fc = clip_dir / "face.npz"
    if fc.exists():
        z = np.load(fc)
        data.update(face=z["lm"], face_ok=z["ok"])
    return data


def read_mask(clip_dir: Path, name: str, thr: float = 0.5) -> np.ndarray:
    a = cv2.imread(str(Path(clip_dir) / "masks" / (Path(name).stem + ".png")), cv2.IMREAD_GRAYSCALE)
    return clean_mask(a.astype(np.float32) / 255, thr)
