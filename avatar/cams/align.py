"""From an SfM reconstruction (arbitrary similarity frame) to the person's canonical metric frame:
Y up, +X = person's left, +Z = person's front, origin on the floor between the heels, metres.

Inputs: SfM cameras (R, t, SIMPLE_RADIAL params) and MediaPipe pose points of the indexed video. The up axis comes
from the camera orbit (plane of camera centres, sign from the cameras' own up vectors), the facing from the triangulated
shoulders/hips, the scale from the triangulated eye-to-heel height compared with the same points on the body model at
the tape height. The scale is only an initial value: the fitter keeps a per-clip Sim(3) as a variable.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..eval.metrics import triangulate, undistort_K_params

# MediaPipe pose indices
NOSE, L_EYE, R_EYE, L_SH, R_SH, L_HIP, R_HIP, L_ANK, R_ANK, L_HEEL, R_HEEL, L_TOE, R_TOE = 0, 2, 5, 11, 12, 23, 24, 27, 28, 29, 30, 31, 32


def centres(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return -np.einsum("fji,fj->fi", R, t)


def undistort_px(px: np.ndarray, params: np.ndarray) -> np.ndarray:
    K, d = undistort_K_params(params)
    shp = px.shape
    out = cv2.undistortPoints(px.reshape(-1, 1, 2).astype(np.float64), K, d, P=K)
    return out.reshape(shp)


def up_axis(R: np.ndarray, t: np.ndarray, reg: np.ndarray) -> tuple[np.ndarray, dict]:
    """Normal of the plane through the camera centres (handheld orbit at roughly constant height), oriented like the
    cameras' up vectors; falls back to the mean camera up for short or non-planar arcs."""
    C = centres(R[reg], t[reg])
    cam_up = -R[reg][:, 1, :]  # camera -y axis in world coordinates
    mean_up = cam_up.mean(0)
    mean_up /= np.linalg.norm(mean_up)
    c = C - C.mean(0)
    _, s, Vt = np.linalg.svd(c, full_matrices=False)
    n = Vt[2]
    if n @ mean_up < 0:
        n = -n
    planar = float(s[2] / max(s[1], 1e-12))  # small = flat orbit
    spread = float(s[1] / max(s[0], 1e-12))  # small = almost a line (short arc)
    use_plane = planar < 0.25 and spread > 0.15
    up = n if use_plane else mean_up
    ang = float(np.degrees(np.arccos(np.clip(n @ mean_up, -1, 1))))
    return up, {"source": "orbit_plane" if use_plane else "camera_up", "planarity": planar, "spread": spread,
                "plane_vs_camera_up_deg": ang}


def triangulate_pose(kp: np.ndarray, frame_ids: np.ndarray, cams: dict, min_vis: float = 0.7, min_views: int = 4):
    """kp: (F_video,33,3) MediaPipe px + visibility for every decoded frame. Uses registered SfM frames only."""
    reg = cams["registered"]
    fidx = cams["frame_idx"][reg]
    Rs, ts = cams["R"][reg], cams["t"][reg]
    K, _ = undistort_K_params(cams["params"])
    pts, conf = [], []
    for f in fidx:
        p = kp[f, :, :2].astype(np.float64)
        v = kp[f, :, 2].astype(np.float64)
        pu = undistort_px(p, cams["params"])
        pu[v < min_vis] = np.nan
        pts.append(pu)
        conf.append(v)
    # strict first; points that fail (MediaPipe hips/ankles move between views) get a looser inlier threshold
    X, rms = triangulate(pts, [K] * len(pts), list(Rs), list(ts), conf, min_views=min_views, max_err_px=6.0)
    for thr in (10.0, 15.0):
        miss = ~np.isfinite(X).all(1)
        if not miss.any():
            break
        X2, r2 = triangulate([p[miss] for p in pts], [K] * len(pts), list(Rs), list(ts), [c[miss] for c in conf],
                             min_views=min_views, max_err_px=thr)
        X[miss], rms[miss] = X2, r2
    return X, rms


L_EAR, R_EAR = 7, 8


def canonical_head(cams: dict, kp: np.ndarray, model_eye_dist_m: float, log=print) -> dict:
    """Head close-up: origin at the ear midpoint, +X towards the left ear, scale from the eye distance (a rough start:
    the head clip's Sim(3) stays a variable, its absolute scale comes from the body clips)."""
    reg = cams["registered"]
    up, up_info = up_axis(cams["R"], cams["t"], reg)
    X, rms = triangulate_pose(kp, cams["frame_idx"], cams, min_vis=0.6)
    need = [L_EYE, R_EYE, L_EAR, R_EAR, NOSE]
    if not np.isfinite(X[need]).all():
        missing = [i for i in need if not np.isfinite(X[i]).all()]
        raise RuntimeError(f"не удалось триангулировать точки головы {missing}")
    left = (X[L_EAR] - X[R_EAR]) + (X[L_EYE] - X[R_EYE])
    left -= (left @ up) * up
    left /= np.linalg.norm(left)
    fwd = np.cross(left, up)
    if (X[NOSE] - 0.5 * (X[L_EAR] + X[R_EAR])) @ fwd < 0:  # nose must be in front of the ears
        log("  внимание: нос позади ушей по оси лица — проверьте точки")
    Q = np.stack([left, up, fwd])
    s = model_eye_dist_m / float(np.linalg.norm(X[L_EYE] - X[R_EYE]))
    o = 0.5 * (X[L_EAR] + X[R_EAR])
    T = {"s": float(s), "Q": Q, "o": o}
    Xc = apply(T, X)
    info = {"up": up_info, "scale": s, "kp_rms_px": float(np.nanmedian(rms[need])), "kp_canon": Xc, "kp_rms": rms,
            "ear_width_m": float(np.linalg.norm(Xc[L_EAR] - Xc[R_EAR]))}
    log(f"  канон. система головы: up по {up_info['source']} (расхождение с камерами "
        f"{up_info['plane_vs_camera_up_deg']:.1f}°), масштаб {s:.4f}, между ушами {info['ear_width_m'] * 100:.1f} см")
    return {"T": T, "info": info}


def floor_plane(points: np.ndarray, up_guess: np.ndarray, feet: np.ndarray, eye: np.ndarray, iters: int = 3000,
                seed: int = 0) -> dict | None:
    """RANSAC floor among the SfM points: normal within 30 deg of the body axis, the feet on it, the eyes well above.
    Returns {"n": unit normal (up), "d": offset (n.x + d = height above the floor), "inliers", "tilt_deg"}."""
    if points is None or len(points) < 100:
        return None
    body = float((eye - feet) @ up_guess)
    thr = 0.008 * body
    rng = np.random.default_rng(seed)
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        if n @ up_guess < 0:
            n = -n
        if n @ up_guess < np.cos(np.radians(30)):
            continue
        d = -n @ a
        if abs(n @ feet + d) > 0.08 * body or (n @ eye + d) < 0.7 * body:
            continue
        cnt = int((np.abs(points @ n + d) < thr).sum())
        if cnt > best_n:
            best, best_n = (n, d), cnt
    if best is None or best_n < 50:
        return None
    n, d = best
    inl = points[np.abs(points @ n + d) < thr]
    c = inl.mean(0)
    _, _, Vt = np.linalg.svd(inl - c, full_matrices=False)
    n = Vt[2] if Vt[2] @ up_guess > 0 else -Vt[2]
    d = -n @ c
    return {"n": n, "d": float(d), "inliers": int(len(inl)),
            "tilt_deg": float(np.degrees(np.arccos(np.clip(n @ up_guess, -1, 1))))}


def canonical_from_sfm(cams: dict, kp: np.ndarray, model_eye_height_m: float, log=print) -> dict:
    """Similarity T (scale s, rotation Q, translation o) with X_canon = s * Q @ (X_sfm - o).
    Up and floor from the floor plane in the SfM points (fallback: camera orbit); scale from the eye height above the
    floor against the body model's eye height at the tape height (model_eye_height_m)."""
    reg = cams["registered"]
    X, rms = triangulate_pose(kp, cams["frame_idx"], cams)
    ok = np.isfinite(X).all(1)
    need = [L_SH, R_SH, L_EYE, R_EYE]
    if not ok[need].all():
        raise RuntimeError(f"не удалось триангулировать точки позы {[i for i in need if not ok[i]]}")
    eye = 0.5 * (X[L_EYE] + X[R_EYE])
    foot_ids = [i for i in (L_ANK, R_ANK, L_HEEL, R_HEEL, L_TOE, R_TOE) if ok[i]]
    if not foot_ids:
        raise RuntimeError("не удалось триангулировать ни одной точки стоп")
    feet = X[foot_ids].mean(0)
    up_body = (eye - feet) / np.linalg.norm(eye - feet)
    pts = cams.get("points")
    if pts is not None and "point_err" in cams and len(pts):
        pts = pts[cams["point_err"] < 1.5]
    fl = floor_plane(pts, up_body, feet, eye)
    up_orbit, orbit_info = up_axis(cams["R"], cams["t"], reg)
    if fl is not None:
        up, d = fl["n"], fl["d"]
        up_info = {"source": "floor_plane", "inliers": fl["inliers"], "body_tilt_deg": fl["tilt_deg"],
                   "vs_orbit_deg": float(np.degrees(np.arccos(np.clip(up @ up_orbit, -1, 1)))), "orbit": orbit_info}
    else:
        up = up_orbit
        d = -min(float(X[i] @ up) for i in foot_ids)
        up_info = {"source": "orbit_" + orbit_info["source"], "orbit": orbit_info}
    left = X[L_SH] - X[R_SH]
    if ok[L_HIP] and ok[R_HIP]:
        left = left + (X[L_HIP] - X[R_HIP])
    left = left - (left @ up) * up
    left /= np.linalg.norm(left)
    fwd = np.cross(left, up)
    Q = np.stack([left, up, fwd])  # rows: canonical axes in SfM coordinates
    eye_h = float(up @ eye + d)
    s = model_eye_height_m / eye_h
    o = feet - (up @ feet + d) * up  # the feet centre dropped onto the floor
    T = {"s": float(s), "Q": Q, "o": o}
    Xc = apply(T, X)
    info = {"up": up_info, "scale": s, "eye_height_sfm": eye_h, "kp_rms_px": float(np.nanmedian(rms[ok])),
            "kp_canon": Xc, "kp_rms": rms, "missing_points": [int(i) for i in np.where(~ok)[0]],
            "shoulder_width_m": float(np.linalg.norm(Xc[L_SH] - Xc[R_SH])),
            "hip_width_m": float(np.linalg.norm(Xc[L_HIP] - Xc[R_HIP])) if ok[L_HIP] and ok[R_HIP] else None}
    extra = (f"пол: {fl['inliers']} точек, наклон тела {fl['tilt_deg']:.1f}°, против орбиты {up_info['vs_orbit_deg']:.1f}°"
             if fl is not None else f"пол не найден, up по орбите ({orbit_info['source']})")
    hw = f"{info['hip_width_m'] * 100:.1f} см" if info["hip_width_m"] else "—"
    log(f"  канон. система: {extra}; масштаб {s:.4f}, плечи {info['shoulder_width_m'] * 100:.1f} см, таз {hw}, "
        f"ошибка точек {info['kp_rms_px']:.1f} px")
    return {"T": T, "info": info}


def apply(T: dict, X: np.ndarray) -> np.ndarray:
    return T["s"] * (X - T["o"]) @ T["Q"].T


def cams_to_canonical(T: dict, R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World->camera for canonical points: X_sfm = Q^T X_c / s + o, so X_cam = R Q^T X_c / s + R o + t.
    A camera is only defined up to scale of its translation, so scale the whole camera frame by s."""
    Rc = R @ T["Q"].T
    tc = T["s"] * (np.einsum("fij,j->fi", R, T["o"]) + t)
    return Rc, tc


def azimuth(Rc: np.ndarray, tc: np.ndarray) -> np.ndarray:
    """Viewing azimuth in the canonical frame: 0 = front, 90 = the person's left, 180 = back, 270 = right."""
    C = centres(Rc, tc)
    return np.degrees(np.arctan2(C[:, 0], C[:, 2])) % 360
