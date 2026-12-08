"""Camera-method comparison without ground truth: MediaPipe points are triangulated from train frames only and
reprojected into val frames (the person stands still, so a good camera set predicts where the points appear in
frames it was not triangulated from). Reported in pixels and as a fraction of the person's height in the image.

A camera set: {"frame_idx", "K" (F,3,3) or params, "R", "t", "registered", optional "dist" k1 (pixels are undistorted
with it before use)}.
"""
from __future__ import annotations

import numpy as np

from ..cams.align import undistort_px
from .metrics import project, triangulate


def _px(kp: np.ndarray, cams: dict, j: int) -> np.ndarray:
    p = kp[:, :2].astype(np.float64)
    if "params" in cams:  # COLMAP SIMPLE_RADIAL: undistort, then pinhole
        return undistort_px(p, cams["params"])
    return p


def _K(cams: dict, j: int) -> np.ndarray:
    if "params" in cams:
        f, cx, cy = cams["params"][:3]
        return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    return cams["K"][j]


def reprojection_check(cams: dict, kp_video: np.ndarray, train_frames: np.ndarray, val_frames: np.ndarray,
                       points=tuple(range(33)), min_vis: float = 0.8) -> dict:
    """train_frames / val_frames: video frame indices. Returns median / p90 px error on val and the coverage."""
    pos = {int(f): j for j, f in enumerate(cams["frame_idx"])}
    reg = cams.get("registered", np.ones(len(cams["frame_idx"]), bool))
    tr = [pos[f] for f in train_frames if f in pos and reg[pos[f]]]
    va = [pos[f] for f in val_frames if f in pos and reg[pos[f]]]
    if len(tr) < 3 or not va:
        return {"ok": False, "train": len(tr), "val": len(va)}
    pts, conf, Ks, Rs, ts = [], [], [], [], []
    for j in tr:
        f = int(cams["frame_idx"][j])
        pts.append(_px(kp_video[f], cams, j))
        conf.append(kp_video[f, :, 2])
        Ks.append(_K(cams, j))
        Rs.append(cams["R"][j])
        ts.append(cams["t"][j])
    X, rms = triangulate(pts, Ks, Rs, ts, conf, min_views=3, max_err_px=8.0)
    errs, rel = [], []
    for j in va:
        f = int(cams["frame_idx"][j])
        p = _px(kp_video[f], cams, j)
        v = kp_video[f, :, 2]
        ok = np.array([i in points for i in range(33)]) & (v > min_vis) & np.isfinite(X).all(1)
        if not ok.any():
            continue
        q = project(X[ok], _K(cams, j), cams["R"][j], cams["t"][j])[:, :2]
        e = np.linalg.norm(q - p[ok], axis=1)
        hpx = np.ptp(p[v > 0.5, 1]) if (v > 0.5).sum() > 4 else np.nan
        errs.append(e)
        rel.append(e / hpx)
    if not errs:
        return {"ok": False, "train": len(tr), "val": len(va)}
    e = np.concatenate(errs)
    r = np.concatenate(rel)
    return {"ok": True, "train": len(tr), "val": len(va), "median_px": float(np.median(e)), "p90_px": float(np.percentile(e, 90)),
            "median_rel_height": float(np.nanmedian(r)), "triangulation_rms_px": float(np.nanmedian(rms))}


def compare_to_reference(cams: dict, ref: dict) -> dict:
    """Sim(3)-align camera centres of `cams` to `ref` on common registered frames; rotation and centre errors."""
    from ..cams.vggt import umeyama
    pa = {int(f): j for j, f in enumerate(cams["frame_idx"])}
    pb = {int(f): j for j, f in enumerate(ref["frame_idx"])}
    rega = cams.get("registered", np.ones(len(cams["frame_idx"]), bool))
    regb = ref.get("registered", np.ones(len(ref["frame_idx"]), bool))
    common = [f for f in pa if f in pb and rega[pa[f]] and regb[pb[f]]]
    if len(common) < 3:
        return {"ok": False, "common": len(common)}
    ia = np.array([pa[f] for f in common])
    ib = np.array([pb[f] for f in common])
    Ca = -np.einsum("fji,fj->fi", cams["R"][ia], cams["t"][ia])
    Cb = -np.einsum("fji,fj->fi", ref["R"][ib], ref["t"][ib])
    s, Rs, ts = umeyama(Ca, Cb)
    Ca2 = s * Ca @ Rs.T + ts
    radius = np.median(np.linalg.norm(Cb - Cb.mean(0), axis=1))
    dc = np.linalg.norm(Ca2 - Cb, axis=1) / max(radius, 1e-9)
    # rotation: R_a' = R_a Rs^T should equal R_b
    dR = np.einsum("fij,fkj->fik", cams["R"][ia] @ Rs.T, ref["R"][ib])
    ang = np.degrees(np.arccos(np.clip((np.trace(dR, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    return {"ok": True, "common": len(common), "centre_err_rel_median": float(np.median(dc)),
            "centre_err_rel_p90": float(np.percentile(dc, 90)), "rot_err_deg_median": float(np.median(ang)),
            "rot_err_deg_p90": float(np.percentile(ang, 90))}
