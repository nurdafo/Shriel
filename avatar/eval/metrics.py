"""Method-agnostic geometry metrics: a mesh + calibrated pinhole cameras (undistorted frames) against reference masks
and points. Nothing here knows which method produced the mesh.

Conventions: X_cam = R X + t (OpenCV: x right, y down, z forward), K = [[f,0,cx],[0,f,cy],[0,0,1]], metres.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..raster import rasterize


def undistort_K_params(params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """COLMAP SIMPLE_RADIAL (f, cx, cy, k) -> OpenCV K and distortion (k1 = k)."""
    f, cx, cy, k = params[:4]
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    return K, np.array([k, 0, 0, 0], np.float64)


def undistort(img: np.ndarray, params: np.ndarray, interp=cv2.INTER_LINEAR) -> np.ndarray:
    """Undistorted image with the same K (pinhole). Use INTER_NEAREST for masks."""
    K, d = undistort_K_params(params)
    h, w = img.shape[:2]
    m1, m2 = cv2.initUndistortRectifyMap(K, d, None, K, (w, h), cv2.CV_32FC1)
    return cv2.remap(img, m1, m2, interp)


def project(X: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(N,3) -> (N,3): pixel x, y and camera depth."""
    c = X @ R.T + t
    z = np.maximum(c[:, 2], 1e-9)
    return np.stack([K[0, 0] * c[:, 0] / z + K[0, 2], K[1, 1] * c[:, 1] / z + K[1, 2], c[:, 2]], 1)


def render(verts: np.ndarray, faces: np.ndarray, K, R, t, H: int, W: int, scale: float = 1.0):
    """Silhouette (bool), depth (m, inf outside), face id. `scale` < 1 renders at reduced resolution."""
    Ks = K.copy()
    Ks[:2] *= scale
    p = project(verts, Ks, R, t)
    Hs, Ws = int(round(H * scale)), int(round(W * scale))
    fid, depth, _ = rasterize(p, faces, Hs, Ws)
    return fid >= 0, depth, fid


def edge(m: np.ndarray, border: int = 2) -> np.ndarray:
    m = m.astype(bool)
    e = m & ~cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    e[:border] = e[-border:] = False
    e[:, :border] = e[:, -border:] = False
    return e


def contour_distances(pred: np.ndarray, ref: np.ndarray, ignore: np.ndarray | None = None):
    """Symmetric boundary distances in pixels: pred-edge -> ref-edge and ref-edge -> pred-edge.
    `ignore` (bool) removes pixels (e.g. image border, rows above the neck) from both edges."""
    ea, eb = edge(pred), edge(ref)
    if ignore is not None:
        ea &= ~ignore
        eb &= ~ignore
    if not ea.any() or not eb.any():
        return None, None, ea, eb
    da = cv2.distanceTransform((~edge(pred)).astype(np.uint8), cv2.DIST_L2, 5)
    db = cv2.distanceTransform((~edge(ref)).astype(np.uint8), cv2.DIST_L2, 5)
    return db[ea], da[eb], ea, eb


def silhouette_metrics(pred: np.ndarray, ref: np.ndarray, mm_per_px: float, ignore: np.ndarray | None = None,
                       valid: np.ndarray | None = None) -> dict:
    """IoU (inside `valid`, default everything) and symmetric contour distance in mm (mean, median, p90)."""
    a, b = pred.astype(bool), ref.astype(bool)
    if valid is not None:
        a, b = a & valid, b & valid
    if ignore is not None:
        a, b = a & ~ignore, b & ~ignore
    out = {"iou": float((a & b).sum() / max((a | b).sum(), 1))}
    d1, d2, _, _ = contour_distances(a, b, ignore)
    if d1 is not None:
        d = np.concatenate([d1, d2]) * mm_per_px
        out.update(contour_mean_mm=float(d.mean()), contour_median_mm=float(np.median(d)),
                   contour_p90_mm=float(np.percentile(d, 90)), n_edge=int(len(d)))
    return out


def mm_per_px(verts: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray, scale: float = 1.0) -> float:
    """Metric size of one pixel at the mesh's median depth (mesh in metres)."""
    z = np.median((verts @ R.T + t)[:, 2])
    return 1000.0 * z / (K[0, 0] * scale)


def point_errors_2d(pred_px: np.ndarray, ref_px: np.ndarray, conf: np.ndarray | None, mmpp: float) -> dict:
    d = np.linalg.norm(pred_px - ref_px, axis=1) * mmpp
    if conf is not None:
        d = d[conf > 0.5]
    if not len(d):
        return {}
    return {"mean_mm": float(d.mean()), "median_mm": float(np.median(d)), "p90_mm": float(np.percentile(d, 90)), "n": int(len(d))}


def summarize(rows: list[dict], keys=("iou", "contour_mean_mm", "contour_median_mm", "contour_p90_mm")) -> dict:
    out = {"frames": len(rows)}
    for k in keys:
        v = np.array([r[k] for r in rows if r.get(k) is not None], np.float64)
        if len(v):
            out[k] = float(v.mean())
            out[k + "_worst"] = float(v.min() if k == "iou" else v.max())
    return out


def triangulate(points: list[np.ndarray], Ks: list[np.ndarray], Rs: list[np.ndarray], ts: list[np.ndarray],
                conf: list[np.ndarray] | None = None, min_views: int = 3, max_err_px: float = 4.0):
    """Linear (DLT) triangulation of N points seen in V views, then RANSAC-free outlier trimming by reprojection.
    points[v]: (N,2) pixels (NaN = missing). Returns X (N,3) with NaN where < min_views, and per-point RMS px."""
    V, N = len(points), points[0].shape[0]
    P = [K @ np.hstack([R, t[:, None]]) for K, R, t in zip(Ks, Rs, ts)]
    X = np.full((N, 3), np.nan)
    rms = np.full(N, np.nan)
    def dlt(use, i):
        A = []
        for v in use:
            x, y = points[v][i]
            A.append(x * P[v][2] - P[v][0])
            A.append(y * P[v][2] - P[v][1])
        _, _, Vt = np.linalg.svd(np.asarray(A))
        Xh = Vt[-1]
        return Xh[:3] / Xh[3]

    def errs(Xi, use, i):
        return np.array([np.linalg.norm(project(Xi[None], Ks[v], Rs[v], ts[v])[0, :2] - points[v][i]) for v in use])

    for i in range(N):
        use = np.array([v for v in range(V) if np.isfinite(points[v][i]).all() and (conf is None or conf[v][i] > 0.5)])
        if len(use) < min_views:
            continue
        # progressive trimming of the worst views, then a final fit on the inliers only
        for _ in range(6):
            Xi = dlt(use, i)
            e = errs(Xi, use, i)
            keep = e <= max(max_err_px, np.percentile(e, 75))
            if keep.all() or keep.sum() < min_views:
                break
            use = use[keep]
        Xi = dlt(use, i)
        e = errs(Xi, use, i)
        inl = use[e <= max_err_px]
        if len(inl) >= min_views:
            Xi = dlt(inl, i)
            e = errs(Xi, inl, i)
            X[i], rms[i] = Xi, float(np.sqrt((e ** 2).mean()))
    return X, rms
