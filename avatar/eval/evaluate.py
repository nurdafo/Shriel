"""Scoring a posed mesh of one clip against the clip's scene, method-agnostic.

1. `align_sim3`: a similarity (rotation, translation, scale) from the method's frame into the scene's canonical frame,
   fitted ONLY on train keyframes by silhouettes (derivative-free, renders at reduced resolution).
2. `score`: silhouette metrics on the requested held-out keyframes (val or test) at full resolution, per frame and by
   view (front / left / back / right by camera azimuth), with mm from the mesh depth.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from ..scene import keyframes, read_classes, read_mask
from ..segment import HAIR
from . import metrics as M


def _apply(p: np.ndarray, v: np.ndarray, c: np.ndarray) -> np.ndarray:
    """p = (rotvec 3, translation 3, log-scale 1); rotation and scale about the mesh centre c."""
    R = Rotation.from_rotvec(p[:3]).as_matrix()
    return np.exp(p[6]) * (v - c) @ R.T + c + p[3:6]


def initial_placement(verts: np.ndarray) -> np.ndarray:
    """Method frames are Y-up, facing +Z; put the lowest point on the floor and centre x/z like the scene origin."""
    v = verts.copy()
    lo = v[:, 1].min()
    feet = v[v[:, 1] < lo + 0.05]
    v[:, 1] -= lo
    v[:, [0, 2]] -= feet[:, [0, 2]].mean(0)
    return v


def view_of(az: float) -> str:
    a = az % 360
    return "front" if a < 45 or a >= 315 else "left" if a < 135 else "back" if a < 225 else "right"


def align_sim3(verts: np.ndarray, faces: np.ndarray, scene: dict, role: str = "train", max_frames: int = 24,
               scale_res: float = 0.25, free_scale: bool = True, log=print) -> dict:
    W, H = scene["size"]
    K = scene["K"]
    fr = keyframes(scene, role)
    if len(fr) > max_frames:
        fr = fr[np.linspace(0, len(fr) - 1, max_frames).round().astype(int)]
    Hs, Ws = int(round(H * scale_res)), int(round(W * scale_res))
    masks = [cv2.resize(read_mask(scene, i).astype(np.uint8), (Ws, Hs), interpolation=cv2.INTER_AREA) > 0 for i in fr]
    dts = [cv2.distanceTransform((~M.edge(m)).astype(np.uint8), cv2.DIST_L2, 3) for m in masks]
    # hair pixels are ignored (meshes without hair must not be pulled into the hair volume)
    keep = []
    for i in fr:
        lab = read_classes(scene, i)
        hair = np.zeros((H, W), np.uint8) if lab is None else cv2.dilate((lab == HAIR).astype(np.uint8), np.ones((5, 5), np.uint8))
        keep.append(cv2.resize(hair, (Ws, Hs), interpolation=cv2.INTER_NEAREST) == 0)
    v0 = initial_placement(verts)
    c = v0.mean(0)

    def cost(p):
        if not free_scale:
            p = np.r_[p[:6], 0.0]
        v = _apply(p, v0, c)
        tot = 0.0
        for i, m, dt, kp in zip(fr, masks, dts, keep):
            sil, _, _ = M.render(v, faces, K, scene["R"][i], scene["t"][i], H, W, scale=scale_res)
            inter = (sil & m & kp).sum()
            uni = ((sil | m) & kp).sum()
            e = M.edge(sil) & kp
            cd = dt[e].mean() if e.any() else 50.0
            tot += (1.0 - inter / max(uni, 1)) * 10.0 + cd * 0.2
        return tot / len(fr)

    p0 = np.zeros(7 if free_scale else 6)
    best = None
    for rot_y in (0.0,):  # canonical facing is known for every method (Y-up, +Z front)
        p_init = p0.copy()
        p_init[1] = rot_y
        r = minimize(cost, p_init, method="Powell", options={"xtol": 1e-4, "ftol": 1e-5, "maxfev": 3000})
        if best is None or r.fun < best.fun:
            best = r
    p = best.x if free_scale else np.r_[best.x, 0.0]
    v = _apply(p, v0, c)
    log(f"    Sim(3) по {len(fr)} train-кадрам: поворот {np.degrees(np.linalg.norm(p[:3])):.1f}°, "
        f"сдвиг {np.linalg.norm(p[3:6]) * 1000:.0f} мм, масштаб {np.exp(p[6]):.4f}, цель {best.fun:.3f}")
    return {"params": p, "verts": v, "cost": float(best.fun), "frames": fr.tolist()}


def score(verts: np.ndarray, faces: np.ndarray, scene: dict, role: str = "test", ignore_above_row=None,
          ignore_hair: bool = False) -> dict:
    """ignore_hair: hair pixels (scene class masks) count neither for nor against a mesh without hair."""
    W, H = scene["size"]
    K = scene["K"]
    rows = []
    for i in keyframes(scene, role):
        sil, depth, _ = M.render(verts, faces, K, scene["R"][i], scene["t"][i], H, W)
        ref = read_mask(scene, i)
        mmpp = M.mm_per_px(verts, K, scene["R"][i], scene["t"][i])
        ign = None
        if ignore_above_row is not None:
            ign = np.zeros((H, W), bool)
            ign[: int(ignore_above_row(i))] = True
        if ignore_hair:
            lab = read_classes(scene, i)
            if lab is not None:
                hair = cv2.dilate((lab == HAIR).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                ign = hair if ign is None else (ign | hair)
        r = M.silhouette_metrics(sil, ref, mmpp, ignore=ign)
        r.update(frame=int(scene["frame_idx"][i]), az=float(scene["az"][i]), view=view_of(scene["az"][i]),
                 mm_per_px=mmpp)
        rows.append(r)
    out = {"all": M.summarize(rows), "rows": rows}
    for vw in ("front", "left", "back", "right"):
        sub = [r for r in rows if r["view"] == vw]
        if sub:
            out[vw] = M.summarize(sub)
    return out
