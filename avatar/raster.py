"""Small z-buffer triangle rasteriser (numba) used for renders, visibility and UV baking."""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _raster(px, faces, H, W):
    face_id = np.full((H, W), -1, np.int32)
    depth = np.full((H, W), np.inf, np.float32)
    bary = np.zeros((H, W, 3), np.float32)
    for f in range(faces.shape[0]):
        a, b, c = faces[f, 0], faces[f, 1], faces[f, 2]
        x0, y0, z0 = px[a, 0], px[a, 1], px[a, 2]
        x1, y1, z1 = px[b, 0], px[b, 1], px[b, 2]
        x2, y2, z2 = px[c, 0], px[c, 1], px[c, 2]
        if z0 <= 1e-6 or z1 <= 1e-6 or z2 <= 1e-6:
            continue
        xmin = int(np.floor(min(x0, x1, x2)))
        xmax = int(np.ceil(max(x0, x1, x2)))
        ymin = int(np.floor(min(y0, y1, y2)))
        ymax = int(np.ceil(max(y0, y1, y2)))
        if xmax < 0 or ymax < 0 or xmin >= W or ymin >= H:
            continue
        xmin = max(xmin, 0)
        ymin = max(ymin, 0)
        xmax = min(xmax, W - 1)
        ymax = min(ymax, H - 1)
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-12:
            continue
        inv = 1.0 / area
        for y in range(ymin, ymax + 1):
            py = y + 0.5
            for x in range(xmin, xmax + 1):
                pxx = x + 0.5
                w0 = ((x1 - pxx) * (y2 - py) - (x2 - pxx) * (y1 - py)) * inv
                w1 = ((x2 - pxx) * (y0 - py) - (x0 - pxx) * (y2 - py)) * inv
                w2 = 1.0 - w0 - w1
                if w0 < -1e-5 or w1 < -1e-5 or w2 < -1e-5:
                    continue
                # perspective-correct depth
                iz = w0 / z0 + w1 / z1 + w2 / z2
                z = 1.0 / iz
                if z < depth[y, x]:
                    depth[y, x] = z
                    face_id[y, x] = f
                    bary[y, x, 0] = w0 / z0 * z
                    bary[y, x, 1] = w1 / z1 * z
                    bary[y, x, 2] = w2 / z2 * z
    return face_id, depth, bary


def rasterize(px: np.ndarray, faces: np.ndarray, H: int, W: int):
    """px: (N,3) pixel x, y and positive camera depth. Returns face_id (H,W), depth (H,W), bary (H,W,3)."""
    return _raster(np.ascontiguousarray(px, np.float64), np.ascontiguousarray(faces, np.int64), int(H), int(W))


def vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def look_at_camera(yaw_deg: float, target: np.ndarray, distance: float, pitch_deg: float = 0.0):
    """Camera orbiting the +Y axis. yaw 0 looks at the person's front. Returns R (3x3), t (3) with X_cam = R X + t
    in the OpenCV convention (x right, y down, z forward)."""
    yaw, pitch = np.deg2rad(yaw_deg), np.deg2rad(pitch_deg)
    eye = target + distance * np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    return R, -R @ eye


def project(v: np.ndarray, R: np.ndarray, t: np.ndarray, focal: float, cx: float, cy: float) -> np.ndarray:
    c = v @ R.T + t
    z = np.maximum(c[:, 2], 1e-6)
    return np.stack([focal * c[:, 0] / z + cx, focal * c[:, 1] / z + cy, c[:, 2]], 1)


def render_shaded(v, f, R, t, focal, H, W, color=(0.78, 0.76, 0.74), bg=(1, 1, 1),
                  uv=None, uv_faces=None, texture=None, vertex_colors=None):
    """Lambert + soft fill light render. Optional texture (uv per wedge) or per-vertex colours. Returns uint8 RGB."""
    px = project(v, R, t, focal, W / 2, H / 2)
    fid, depth, bary = rasterize(px, f, H, W)
    img = np.ones((H, W, 3), np.float32) * np.array(bg, np.float32)
    m = fid >= 0
    if not m.any():
        return (img * 255).astype(np.uint8), m, depth
    n = vertex_normals(v, f) @ R.T
    tri = f[fid[m]]
    b = bary[m]
    nn = (n[tri] * b[..., None]).sum(1)
    nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
    key = np.clip(-(nn @ np.array([0.25, -0.35, 0.9]) / np.linalg.norm([0.25, -0.35, 0.9])), 0, 1)
    fill = np.clip(-nn[:, 2], 0, 1)
    shade = 0.35 + 0.5 * key + 0.25 * fill
    if texture is not None and uv is not None:
        tuv = (uv[uv_faces[fid[m]]] * b[..., None]).sum(1)
        th, tw = texture.shape[:2]
        tx = np.clip(tuv[:, 0] * tw, 0, tw - 1).astype(np.int32)
        ty = np.clip((1 - tuv[:, 1]) * th, 0, th - 1).astype(np.int32)
        base = texture[ty, tx, :3].astype(np.float32) / 255
        shade = 0.55 + 0.45 * np.clip(shade, 0, 1.1)
    elif vertex_colors is not None:
        base = (vertex_colors[tri] * b[..., None]).sum(1)
    else:
        base = np.array(color, np.float32)[None]
    img[m] = np.clip(base * shade[:, None], 0, 1)
    return (img * 255).astype(np.uint8), m, depth


def render_parts(parts: list[dict], R, t, focal, H, W, bg=(1, 1, 1)) -> np.ndarray:
    """Depth-composited render of several meshes. part: vertices, faces, optional uvs/uv_faces/texture_image (BGR)
    or color. Returns BGR uint8."""
    out = np.full((H, W, 3), 255, np.uint8)
    out[:] = (np.array(bg) * 255).astype(np.uint8)
    zbest = np.full((H, W), np.inf, np.float32)
    for p in parts:
        tex = p.get("texture_image")
        rgb, m, depth = render_shaded(p["vertices"], p["faces"], R, t, focal, H, W, color=p.get("color", (0.78, 0.76, 0.74)),
                                      uv=p.get("uvs") if tex is not None else None, uv_faces=p.get("uv_faces"),
                                      texture=None if tex is None else tex[..., ::-1],
                                      vertex_colors=p.get("vertex_colors"))
        win = m & (depth < zbest)
        out[win] = rgb[win][:, ::-1]
        zbest[win] = depth[win]
    return out
