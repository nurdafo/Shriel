"""UV atlas (xatlas) and multi-view texture baking with visibility tests."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .raster import project, rasterize, vertex_normals


def _uv_area(uvs: np.ndarray, uv_faces: np.ndarray) -> np.ndarray:
    a, b, c = uvs[uv_faces[:, 0]], uvs[uv_faces[:, 1]], uvs[uv_faces[:, 2]]
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])


def make_atlas(vertices: np.ndarray, faces: np.ndarray, cache: Path | None = None, resolution: int = 2048,
               padding: int = 4):
    """Returns uvs (K,2) in [0,1] (v up, OBJ convention) and uv_faces (M,3) aligned with `faces`."""
    if cache is not None and Path(cache).exists():
        z = np.load(cache)
        if z["uv_faces"].shape[0] == faces.shape[0]:
            return z["uvs"], z["uv_faces"]
    import xatlas
    atlas = xatlas.Atlas()
    atlas.add_mesh(vertices.astype(np.float32), faces.astype(np.uint32))
    po = xatlas.PackOptions()
    po.resolution = resolution
    po.padding = padding
    # xatlas "rotates" charts while packing by swapping u and v, which mirrors them; mirrored charts would make
    # text or prints painted on the texture unreadable, so the charts keep their orientation
    po.rotate_charts_to_axis = False
    po.rotate_charts = False
    atlas.generate(pack_options=po)
    vmapping, indices, uvs = atlas[0]
    assert np.array_equal(vmapping[indices], faces), "xatlas reordered faces"
    uvs = uvs.astype(np.float32)
    uv_faces = indices.astype(np.int64)
    if (_uv_area(uvs, uv_faces) > 0).mean() < 0.5:
        uvs[:, 0] = 1.0 - uvs[:, 0]
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, uvs=uvs, uv_faces=uv_faces)
    return uvs, uv_faces


def _bilinear(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bilinear lookup of img (H,W,3) at float pixel coordinates -> (K,3) float32."""
    H, W = img.shape[:2]
    x = np.clip(u - 0.5, 0, W - 1.001)
    y = np.clip(v - 0.5, 0, H - 1.001)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    fx, fy = (x - x0)[:, None].astype(np.float32), (y - y0)[:, None].astype(np.float32)
    im = img.astype(np.float32)
    return (im[y0, x0] * (1 - fx) + im[y0, x0 + 1] * fx) * (1 - fy) + (im[y0 + 1, x0] * (1 - fx) + im[y0 + 1, x0 + 1] * fx) * fy


def depth_buffer(view: dict, faces: np.ndarray, H: int, W: int) -> np.ndarray:
    """Z-buffer of the view's mesh plus its optional `occluders` [(verts, faces), ...] (hair in front of skin)."""
    R, t, focal = view["R"], view["t"], view["focal"]
    _, zbuf, _ = rasterize(project(np.asarray(view["verts"], np.float64), R, t, focal, W / 2, H / 2), faces, H, W)
    for ov, of in view.get("occluders") or []:
        _, zo, _ = rasterize(project(np.asarray(ov, np.float64), R, t, focal, W / 2, H / 2), of, H, W)
        zbuf = np.minimum(zbuf, zo)
    return zbuf


def texel_values(values: np.ndarray, faces: np.ndarray, uvs: np.ndarray, uv_faces: np.ndarray, size: int) -> np.ndarray:
    """Per-vertex scalar -> (size,size) float32 map over the atlas (0 outside charts)."""
    fid, bary = uv_raster(uvs, uv_faces, size)
    out = np.zeros((size, size), np.float32)
    ok = fid >= 0
    out[ok] = (np.asarray(values, np.float32)[faces[fid[ok]]] * bary[ok]).sum(1)
    return out


def uv_raster(uvs: np.ndarray, uv_faces: np.ndarray, size: int, face_mask: np.ndarray | None = None):
    """Texel -> (face id, barycentric). Image row 0 is v=1."""
    px = np.column_stack([uvs[:, 0] * size, (1 - uvs[:, 1]) * size, np.ones(len(uvs))])
    f = uv_faces if face_mask is None else uv_faces[face_mask]
    fid, _, bary = rasterize(px, f, size, size)
    if face_mask is not None:
        idx = np.where(face_mask)[0]
        fid = np.where(fid >= 0, idx[np.clip(fid, 0, None)], -1)
    return fid, bary


def landmark_warp(proj: np.ndarray, seen: np.ndarray, found: np.ndarray, max_shift_px: float = 60.0) -> dict | None:
    """2D correction of one view: where the model's facial landmarks project (`proj`, K x 2 px) versus where the
    detector found them in the frame (`found`). A similarity transform takes out the camera error; what is left
    at each landmark is kept as a local displacement. Only landmarks that face the camera (`seen`) are used.
    Returns {"A": 2x3, "pts": M x 2, "res": M x 2, "sigma": px} or None when the view cannot be trusted."""
    idx = np.where(seen)[0]
    if len(idx) < 12:
        return None
    a, b = proj[idx].astype(np.float64), found[idx].astype(np.float64)
    w = np.ones(len(idx))
    for _ in range(4):  # robust similarity (rotation, scale, shift)
        ca, cb = (a * w[:, None]).sum(0) / w.sum(), (b * w[:, None]).sum(0) / w.sum()
        x, y = a - ca, b - cb
        den = (w * (x ** 2).sum(1)).sum()
        c = (w * (x * y).sum(1)).sum() / den
        s_ = (w * (x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0])).sum() / den
        M = np.array([[c, -s_], [s_, c]])
        t = cb - M @ ca
        r = b - (a @ M.T + t)
        e = np.linalg.norm(r, axis=1)
        w = 1.0 / np.maximum(e / max(np.median(e) * 2.0, 1e-3), 1.0)
    scale = float(np.hypot(c, s_))
    if abs(scale - 1.0) > 0.08 or np.linalg.norm(a.mean(0) @ M.T + t - a.mean(0)) > max_shift_px:
        return None
    r = r * np.minimum(1.0, max_shift_px * 0.3 / np.maximum(e, 1e-6))[:, None]  # a wild landmark must not tear the texture
    extent = float(np.ptp(a[:, 1]))
    return {"A": np.hstack([M, t[:, None]]), "pts": a, "res": r, "sigma": max(0.15 * extent, 4.0)}


def _apply_warp(warp: dict, u: np.ndarray, v: np.ndarray):
    """Frame coordinates to sample for texels that project to (u, v)."""
    A = warp["A"]
    us = A[0, 0] * u + A[0, 1] * v + A[0, 2]
    vs = A[1, 0] * u + A[1, 1] * v + A[1, 2]
    pts, res, sig = warp["pts"], warp["res"], warp["sigma"]
    lo, hi = pts.min(0) - 3 * sig, pts.max(0) + 3 * sig
    near = np.where((u > lo[0]) & (u < hi[0]) & (v > lo[1]) & (v < hi[1]))[0]
    for i in range(0, len(near), 200000):
        k = near[i:i + 200000]
        d2 = (u[k, None] - pts[None, :, 0]) ** 2 + (v[k, None] - pts[None, :, 1]) ** 2
        g = np.exp(-d2 / (2 * sig * sig))
        den = g.sum(1) + 0.3
        us[k] += (g @ res[:, 0]) / den
        vs[k] += (g @ res[:, 1]) / den
    return us.astype(np.float32), vs.astype(np.float32)


def bake(views: list[dict], faces: np.ndarray, uvs: np.ndarray, uv_faces: np.ndarray, size: int = 2048,
         face_mask: np.ndarray | None = None, sharpness: float = 4.0, min_cos: float = 0.2,
         depth_eps: float = 0.012, fill_color=None):
    """views: dicts with `verts` (N,3), `R`, `t`, `focal`, `image` (BGR uint8), optional `mask` (uint8),
    optional `weight` (float) and optional `vertex_weight` (N,) to favour/disable regions per view.
    Returns texture (size,size,3 BGR uint8), observed (size,size bool), valid (size,size bool)."""
    fid, bary = uv_raster(uvs, uv_faces, size, face_mask)
    valid = fid >= 0
    tri = faces[fid[valid]]
    b = bary[valid].astype(np.float32)
    acc = np.zeros((int(valid.sum()), 3), np.float32)
    wsum = np.zeros(int(valid.sum()), np.float32)
    cache_key, P, N = None, None, None
    for view in views:
        V = np.asarray(view["verts"], np.float32)
        img = view["image"]
        H, W = img.shape[:2]
        R, t, focal = np.asarray(view["R"], np.float32), np.asarray(view["t"], np.float32), float(view["focal"])
        zbuf = depth_buffer(view, faces, H, W)
        if cache_key != id(view["verts"]):  # texel positions / normals are shared by all frames of a clip
            cache_key = id(view["verts"])
            n = vertex_normals(V, faces).astype(np.float32)
            P = np.einsum("tkc,tk->tc", V[tri], b)
            N = np.einsum("tkc,tk->tc", n[tri], b)
        cam = P @ R.T + t
        z = cam[:, 2]
        u = focal * cam[:, 0] / np.maximum(z, 1e-6) + W / 2
        v = focal * cam[:, 1] / np.maximum(z, 1e-6) + H / 2
        ok = (z > 0.1) & (u >= 1) & (u < W - 2) & (v >= 1) & (v < H - 2)
        ui = np.clip(u.astype(np.int32), 0, W - 1)
        vi = np.clip(v.astype(np.int32), 0, H - 1)
        ok &= z < zbuf[vi, ui] + depth_eps
        cosv = -((N @ R.T) * cam).sum(1) / np.maximum(np.linalg.norm(cam, axis=1), 1e-9)
        ok &= cosv > min_cos
        w = np.where(ok, np.clip(cosv, 0, 1) ** view.get("sharpness", sharpness), 0.0).astype(np.float32)
        us, vs = u, v
        if view.get("warp") is not None:  # sample the frame where its own facial landmarks are
            us, vs = _apply_warp(view["warp"], u.astype(np.float64), v.astype(np.float64))
            w = np.where((us >= 1) & (us < W - 2) & (vs >= 1) & (vs < H - 2), w, 0.0).astype(np.float32)
            ui = np.clip(us.astype(np.int32), 0, W - 1)
            vi = np.clip(vs.astype(np.int32), 0, H - 1)
        if view.get("mask") is not None:
            m = view["mask"].astype(np.uint8)
            dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)
            w *= np.clip(dist[vi, ui] / 8.0, 0, 1)
        if view.get("vertex_weight") is not None:
            w *= (np.asarray(view["vertex_weight"], np.float32)[tri] * b).sum(1)
        w *= view.get("weight", 1.0)
        sel = w > 1e-6
        if not sel.any():
            continue
        col = _bilinear(img, us[sel], vs[sel])
        acc[sel] += col.astype(np.float32) * w[sel, None]
        wsum[sel] += w[sel]
    tex = np.zeros((size, size, 3), np.uint8)
    seen = wsum > 1e-6
    colors = np.zeros((len(wsum), 3), np.uint8)
    colors[seen] = np.clip(acc[seen] / wsum[seen, None], 0, 255).astype(np.uint8)
    tex[valid] = colors
    observed = np.zeros((size, size), bool)
    observed[valid] = seen
    # unseen texels inside charts: diffuse from seen neighbours; outside charts: bleed for mip-safe seams
    tex = bleed(fill_holes(tex, observed & valid, fill_color), valid)
    return tex, observed, valid


def bleed(tex: np.ndarray, valid: np.ndarray, reach: int = 24) -> np.ndarray:
    """Texels outside the charts take the colour of the nearest chart texel, so that filtering at chart borders
    never mixes in a neighbouring chart (dark cracks along seams)."""
    from scipy import ndimage as ndi
    dist, idx = ndi.distance_transform_edt(~valid, return_indices=True)
    out = tex.copy()
    m = (~valid) & (dist <= reach)
    out[m] = tex[idx[0][m], idx[1][m]]
    return out


def fill_holes(tex: np.ndarray, known: np.ndarray, fill_color=None) -> np.ndarray:
    """Push-pull style fill of unknown texels from known ones."""
    if not known.any():
        if fill_color is not None:
            tex[:] = fill_color
        return tex
    out = tex.astype(np.float32)
    w = known.astype(np.float32)
    levels = [(out * w[..., None], w)]
    while min(levels[-1][0].shape[:2]) > 1:
        c, ww = levels[-1]
        c2 = cv2.resize(c, (max(1, c.shape[1] // 2), max(1, c.shape[0] // 2)), interpolation=cv2.INTER_AREA)
        w2 = cv2.resize(ww, (max(1, ww.shape[1] // 2), max(1, ww.shape[0] // 2)), interpolation=cv2.INTER_AREA)
        levels.append((c2, w2))
    c, ww = levels[-1]
    cur = c / np.maximum(ww[..., None], 1e-6)
    for c, ww in reversed(levels[:-1]):
        up = cv2.resize(cur, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
        if up.ndim == 2:
            up = up[..., None]
        a = np.clip(ww, 0, 1)[..., None]
        own = c / np.maximum(ww[..., None], 1e-6)
        cur = np.where(ww[..., None] > 1e-3, own * a + up * (1 - a), up)
    res = tex.copy()
    res[~known] = np.clip(cur[~known], 0, 255).astype(np.uint8)
    return res


def vertex_observation(views: list[dict], faces: np.ndarray, n_verts: int, min_cos: float = 0.25,
                       depth_eps: float = 0.012) -> np.ndarray:
    """How many views see each vertex (front-facing, unoccluded, inside the image)."""
    count = np.zeros(n_verts, np.int32)
    for view in views:
        V = view["verts"]
        H, W = view["image"].shape[:2] if "image" in view else view["size"][::-1]
        R, t, focal = view["R"], view["t"], view["focal"]
        pv = project(V, R, t, focal, W / 2, H / 2)
        zbuf = depth_buffer(view, faces, H, W)
        n = vertex_normals(V, faces) @ R.T
        cam = V @ R.T + t
        vd = -cam / np.linalg.norm(cam, axis=1, keepdims=True)
        ui = np.clip(pv[:, 0].astype(np.int32), 0, W - 1)
        vi = np.clip(pv[:, 1].astype(np.int32), 0, H - 1)
        ok = (pv[:, 0] >= 0) & (pv[:, 0] < W) & (pv[:, 1] >= 0) & (pv[:, 1] < H)
        ok &= pv[:, 2] < zbuf[vi, ui] + depth_eps
        ok &= (n * vd).sum(1) > min_cos
        count += ok
    return count
