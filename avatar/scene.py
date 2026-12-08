"""Scene contract of one clip (`work/<id>/<clip>/scene/`):

  scene.npz   per SfM frame: frame_idx (video frame), role (train/val/test/guard/bad), key (keyframe), az (deg),
              quality, R, t (world->camera in the canonical metric frame), registered; plus K (pinhole, undistorted
              images), dist (SIMPLE_RADIAL k of the original video), size (W, H), kp (33 MediaPipe pose points,
              undistorted px + visibility), canonical similarity (s, Q, o) from the SfM frame
  scene.json  statistics: SfM, canonical frame, role counts
  img/NNNNN.jpg   undistorted keyframes;  mask/NNNNN.png   person alpha (0..255) on undistorted keyframes

Everything downstream (fitting, evaluation) reads only this contract, so camera sources (COLMAP, VGGT, ...) are
interchangeable.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .cams import align
from .cams.colmap import load_cams
from .eval.metrics import undistort, undistort_K_params
from .keyframes import assign_roles, frame_quality
from .video_index import load_index


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items() if not isinstance(v, np.ndarray) or v.size <= 16}
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def build_scene(clip_dir: Path, cams: dict, model_ref_m: float, kind: str = "body", matter=None,
                roles_kw: dict | None = None, force: bool = False, log=print) -> dict:
    """kind 'body' (model_ref_m = eye-to-heel height of the model) or 'head' (model_ref_m = eye distance)."""
    clip_dir = Path(clip_dir)
    vdir = clip_dir / "video"
    out = clip_dir / "scene"
    idx = load_index(vdir)
    W, H = idx["meta"]["size"]
    if kind == "head":
        canon = align.canonical_head(cams, idx["kp"], model_ref_m, log=log)
    else:
        canon = align.canonical_from_sfm(cams, idx["kp"], model_ref_m, log=log)
    T = canon["T"]
    Rc, tc = align.cams_to_canonical(T, cams["R"], cams["t"])
    az = align.azimuth(Rc, tc)
    fidx = cams["frame_idx"]
    q = frame_quality(idx, fidx, cams, (W, H), require_inside=(kind != "head"))
    roles = assign_roles(az, fidx, q, **(roles_kw or {}))
    K, d = undistort_K_params(cams["params"])
    kp = idx["kp"][fidx].copy()
    kp[:, :, :2] = align.undistort_px(kp[:, :, :2], cams["params"])
    (out / "img").mkdir(parents=True, exist_ok=True)
    (out / "mask").mkdir(parents=True, exist_ok=True)
    key = np.where(roles["key"])[0]
    for i in key:
        name = f"{fidx[i]:05d}"
        ip, mp = out / "img" / f"{name}.jpg", out / "mask" / f"{name}.png"
        if ip.exists() and mp.exists() and not force:
            continue
        img = cv2.imread(str(vdir / "all" / f"{name}.jpg"))
        u = undistort(img, cams["params"])
        cv2.imwrite(str(ip), u, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if matter is not None:
            a = matter.matte(u)
            cv2.imwrite(str(mp), np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8))
    np.savez_compressed(out / "scene.npz", frame_idx=fidx, role=roles["role"], key=roles["key"], az=az, quality=q,
                        R=Rc, t=tc, registered=cams["registered"], K=K, dist=d, size=np.array([W, H]), kp=kp,
                        s=T["s"], Q=T["Q"], o=T["o"], kp3d=canon["info"]["kp_canon"])
    meta = {"sfm": _jsonable(cams.get("meta", {})), "canonical": _jsonable(canon["info"]), "roles": roles["counts"],
            "az_range": [float(az[cams["registered"]].min()), float(az[cams["registered"]].max())]}
    (out / "scene.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    c = roles["counts"]
    log(f"  сцена {clip_dir.name}: train {c['key_train']}/{c['train']}, val {c['key_val']}/{c['val']}, "
        f"test {c['key_test']}/{c['test']}, охват {meta['az_range'][0]:.0f}–{meta['az_range'][1]:.0f}°")
    return load_scene(clip_dir)


def load_scene(clip_dir: Path) -> dict:
    out = Path(clip_dir) / "scene"
    z = np.load(out / "scene.npz", allow_pickle=False)
    s = {k: z[k] for k in z.files}
    s["dir"] = out
    s["meta"] = json.loads((out / "scene.json").read_text(encoding="utf-8"))
    return s


def keyframes(scene: dict, role: str) -> np.ndarray:
    return np.where(scene["key"] & (scene["role"] == role))[0]


def read_mask(scene: dict, i: int, thr: float = 0.5) -> np.ndarray:
    a = cv2.imread(str(scene["dir"] / "mask" / f"{scene['frame_idx'][i]:05d}.png"), cv2.IMREAD_GRAYSCALE)
    return a >= thr * 255


def add_classes(scene: dict, segmenter, force: bool = False, log=print) -> int:
    """Class masks (avatar.segment labels) for every keyframe of a built scene -> scene/cls/NNNNN.png."""
    out = scene["dir"] / "cls"
    out.mkdir(exist_ok=True)
    n = 0
    for i in np.where(scene["key"])[0]:
        p = out / f"{scene['frame_idx'][i]:05d}.png"
        if p.exists() and not force:
            continue
        lab = segmenter.classes(read_img(scene, i), read_mask(scene, i), scene["kp"][i])
        cv2.imwrite(str(p), lab)
        n += 1
    log(f"  классы {scene['dir'].parent.name}: {n} кадров")
    return n


def read_classes(scene: dict, i: int) -> np.ndarray | None:
    p = scene["dir"] / "cls" / f"{scene['frame_idx'][i]:05d}.png"
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.exists() else None


def read_img(scene: dict, i: int) -> np.ndarray:
    return cv2.imread(str(scene["dir"] / "img" / f"{scene['frame_idx'][i]:05d}.jpg"))
