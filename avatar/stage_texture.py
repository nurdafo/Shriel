"""Stage 4: UV atlas, skin / hair textures baked from the footage, coverage ("completed from the template") map."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from . import overlay as O
from . import texture as T
from .fit import Fitter
from .raster import look_at_camera, render_parts
from .smplx_model import J
from .stage_head import hair_in_frame

REGIONS = {
    "голова и лицо": ["head", "jaw", "l_eye", "r_eye"],
    "шея": ["neck"],
    "торс": ["pelvis", "spine1", "spine2", "spine3", "l_collar", "r_collar"],
    "руки": ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow"],
    "ноги": ["l_hip", "r_hip", "l_knee", "r_knee"],
    "стопы": ["l_ankle", "r_ankle", "l_foot", "r_foot"],
}


def head_weight(fitter: Fitter, rings: int = 10) -> np.ndarray:
    """1 on the head, smooth fall-off over the neck, 0 elsewhere."""
    from .smplx_model import vertex_adjacency
    lab = fitter.labels
    w = torch.as_tensor(np.isin(lab, [J["head"], J["jaw"], J["l_eye"], J["r_eye"]]).astype(np.float32), device=fitter.dev)[:, None]
    L = vertex_adjacency(fitter.faces_np, fitter.m.n_verts).to(fitter.dev)
    core = w.clone()
    for _ in range(rings):
        w = torch.maximum(core, w - 0.5 * torch.sparse.mm(L, w))
    return w[:, 0].clamp(0, 1).cpu().numpy()


def _pick(n_total: int, ok: np.ndarray, count: int) -> list[int]:
    idx = np.where(ok)[0]
    if len(idx) <= count:
        return idx.tolist()
    return idx[np.linspace(0, len(idx) - 1, count).round().astype(int)].tolist()


def clip_views(ft: Fitter, ci: int, count: int, min_iou: float, occluder=None, vertex_weight=None, images: bool = True) -> list[dict]:
    clip = ft.clips[ci]
    W, H = clip.size
    with torch.no_grad():
        V = ft.body(ci)[0][0].cpu().numpy()
        R, t = ft.cam(ci)
        R, t = R.cpu().numpy(), t.cpu().numpy()
    focal = float(ft.focal) * H / ft.cfg["focal_ref_height"]
    iou = ft.frame_iou(ci)
    ok = np.isfinite(iou) & (iou >= min(min_iou, np.nanmedian(iou) - 0.03))
    views = []
    for f in _pick(clip.n, ok, count):
        v = {"verts": V, "R": R[f], "t": t[f], "focal": focal, "mask": clip.masks[f], "size": (W, H),
             "occluders": [occluder] if occluder is not None else None, "vertex_weight": vertex_weight,
             "clip": clip.name, "frame": clip.names[f], "index": int(f),
             "face": bool(clip.face_ok[f]) if clip.face_ok is not None else False}
        if images:
            v["image"] = cv2.imread(str(clip.dir / "frames" / clip.names[f]))
        views.append(v)
    return views


def face_warp(ft: Fitter, view: dict) -> dict | None:
    """Per-view 2D alignment of a close-up frame to the model by the facial landmarks (see texture.landmark_warp)."""
    from .fit import MP51
    from .raster import vertex_normals
    clip = ft.clips[0]
    V = np.asarray(view["verts"], np.float64)
    R, t, focal = np.asarray(view["R"], np.float64), np.asarray(view["t"], np.float64), float(view["focal"])
    W, H = view["size"]
    tri = ft.faces_np[ft.m.lmk_faces_idx.cpu().numpy()]
    bary = ft.m.lmk_bary.cpu().numpy().astype(np.float64)
    P = (V[tri] * bary[:, :, None]).sum(1)
    N = (vertex_normals(V, ft.faces_np)[tri] * bary[:, :, None]).sum(1)
    cam = P @ R.T + t
    proj = np.stack([focal * cam[:, 0] / cam[:, 2] + W / 2, focal * cam[:, 1] / cam[:, 2] + H / 2], 1)
    cosv = -((N @ R.T) * cam).sum(1) / np.linalg.norm(cam, axis=1) / np.maximum(np.linalg.norm(N, axis=1), 1e-9)
    found = np.asarray(clip.face[view["index"]])[MP51, :2]
    return T.landmark_warp(proj, cosv > 0.25, found)


def run_texture(ctx: dict, fitter: Fitter, extras: dict, parts: list[dict], report: dict) -> None:
    cfg, log = ctx["cfg"], ctx["log"]
    tc = cfg["texture"]
    log("== Этап 4. Текстура кожи и волос")
    size = int(tc["size"])
    faces = fitter.faces_np
    labels = fitter.labels
    work = ctx["root"] / "work"
    tex_dir = work / ctx["subject"]["id"] / "texture"
    tex_dir.mkdir(parents=True, exist_ok=True)
    hw = head_weight(fitter)
    scale = float(tc.get("head_scale_in_atlas", 2.0))
    vt = fitter.m.v_template.cpu().numpy().astype(np.float64)
    c = vt[hw > 0.99].mean(0)
    v_atlas = vt + (scale - 1.0) * hw[:, None] * (vt - c)  # the face gets more texels than its area share
    uvs, uv_faces = T.make_atlas(v_atlas, faces, cache=work / "_cache" / f"atlas_smplx_w_head{scale:g}.npz", resolution=size)
    log(f"   развёртка: {len(uvs)} uv-вершин")

    ft_h: Fitter | None = extras.get("head_fitter")
    n_views = int(tc.get("views_per_clip", 14))
    views = []
    for ci in range(len(fitter.clips)):
        with torch.no_grad():
            Vc = fitter.body(ci)[0][0].cpu().numpy()
        views += clip_views(fitter, ci, n_views, 0.88, occluder=hair_in_frame(extras, Vc, labels))
    tex, obs, valid = T.bake(views, faces, uvs, uv_faces, size, sharpness=float(tc.get("body_sharpness", 6.0)))
    n_body_views = len(views)
    count = T.vertex_observation(views, faces, fitter.m.n_verts)
    for v in views:
        v.pop("image", None)
    info = {"size": size, "body_views": n_body_views, "head_views": 0}

    if ft_h is not None:
        hv = clip_views(ft_h, 0, int(tc.get("head_views", 24)), 0.85, occluder=extras.get("hair_headclip"), vertex_weight=hw)
        hair_maps = extras.get("hair_maps")
        for v in hv:
            v["sharpness"] = float(tc.get("head_sharpness", 60.0))  # a face blurs quickly: the most frontal view dominates each texel
            v["weight"] = 3.0 if v["face"] else 1.0  # frames with a detected face have the best cameras
            if hair_maps is not None:              # skin never takes colour from hair pixels
                v["mask"] = (v["mask"] > 0).astype(np.uint8) * (cv2.dilate(hair_maps[v["index"]], np.ones((9, 9), np.uint8)) == 0)
            if v["face"] and tc.get("face_align", True):
                v["warp"] = face_warp(ft_h, v)
        info["head_views_aligned"] = int(sum(v.get("warp") is not None for v in hv))
        face_mask = (hw[faces] > 0).any(1)
        tex_h, obs_h, _ = T.bake(hv, faces, uvs, uv_faces, size, face_mask=face_mask)
        count_h = T.vertex_observation(hv, faces, fitter.m.n_verts)
        wt = T.texel_values(hw, faces, uvs, uv_faces, size)
        both = obs & obs_h & (wt > 0.05)
        gain = np.ones(3, np.float32)
        if both.sum() > 500:  # the close-up is exposed differently: match its skin tone to the full-body footage
            a = tex[both].astype(np.float32).mean(0)
            b = tex_h[both].astype(np.float32).mean(0)
            gain = np.clip(a / np.maximum(b, 1.0), 0.6, 1.6)
        alpha = np.where(obs_h, np.where(obs, wt, 1.0), 0.0).astype(np.float32)[..., None]
        mix = tex.astype(np.float32) * (1 - alpha) + np.clip(tex_h.astype(np.float32) * gain, 0, 255) * alpha
        obs = obs | obs_h
        tex = T.fill_holes(mix.astype(np.uint8), obs)
        count = count + np.where(hw > 0.5, count_h, 0)
        info.update(head_views=len(hv), head_gain_bgr=[float(g) for g in gain])
        del hv
    body_file = tex_dir / "body.jpg"
    cv2.imencode(".jpg", tex, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tofile(str(body_file))
    parts[0].update(uvs=uvs, uv_faces=uv_faces, texture=str(body_file), texture_image=tex)
    info["texels_observed"] = float(obs[valid].mean())

    # ---- hair texture ------------------------------------------------------
    if len(parts) > 1 and extras.get("hair_headclip") is not None:
        hv_, hf_ = extras["hair_headclip"]
        huv, huvf = T.make_atlas(hv_, hf_, resolution=1024)
        with torch.no_grad():
            body_h = ft_h.body(0)[0][0].cpu().numpy()
        vv = clip_views(ft_h, 0, int(tc.get("head_views", 24)), 0.85, occluder=(body_h, faces))
        hair_maps = extras.get("hair_maps")
        for v in vv:
            v["verts"] = hv_
            v["sharpness"] = 8.0
            if hair_maps is not None:              # and hair only from hair pixels
                v["mask"] = hair_maps[v["index"]]
        hair_col = np.array(parts[1].get("color", (0.16, 0.12, 0.10)))[::-1] * 255
        htex, hobs, hvalid = T.bake(vv, hf_, huv, huvf, 1024, fill_color=hair_col, min_cos=0.1)
        hair_file = tex_dir / "hair.jpg"
        cv2.imencode(".jpg", htex, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(hair_file))
        parts[1].update(uvs=huv, uv_faces=huvf, texture=str(hair_file), texture_image=htex)
        info["hair_texels_observed"] = float(hobs[hvalid].mean())

    # ---- which parts of the surface were never seen (completed from the template) ----------
    scalp = extras.get("scalp")
    scalp = np.zeros(len(labels), bool) if scalp is None else scalp
    cov = {}
    for name, joints in REGIONS.items():
        sel = np.isin(labels, [J[j] for j in joints])
        cov[name] = {"vertices": int(sel.sum()), "unseen": float((count[sel] == 0).mean()),
                     "seen_once": float((count[sel] == 1).mean())}
    hands = np.isin(labels, [J["l_wrist"], J["r_wrist"]] + list(range(25, 55)))
    cov["кисти"] = {"vertices": int(hands.sum()), "unseen": float((count[hands] == 0).mean()),
                    "seen_once": float((count[hands] == 1).mean())}
    info["coverage"] = cov
    info["scalp_share_of_head"] = float(scalp.sum() / max(np.isin(labels, [J["head"]]).sum(), 1))
    col = np.tile(np.array([[0.74, 0.74, 0.74]], np.float32), (len(labels), 1))
    col[count == 1] = (0.95, 0.80, 0.25)
    col[count == 0] = (0.90, 0.25, 0.20)
    col[scalp] = (0.25, 0.45, 0.90)
    body_v = parts[0]["vertices"]
    Hh, Ww = 720, 400
    height = body_v[:, 1].max()
    focal = 1.9 * Hh
    dist = focal * height / (0.9 * Hh)
    tiles = []
    for yaw in (0, 90, 180, 270):
        R, t = look_at_camera(yaw, np.array([0.0, height * 0.5, 0.0]), dist)
        tiles.append(render_parts([{"vertices": body_v, "faces": faces, "vertex_colors": col}], R, t, focal, Hh, Ww))
    rdir = ctx["out"] / "report"
    rdir.mkdir(parents=True, exist_ok=True)
    O.save(rdir / "coverage.jpg", np.hstack(tiles))
    info["coverage_image"] = "coverage.jpg"
    report["texture"] = info
    log(f"   текстура {size}px: увидено {info['texels_observed'] * 100:.0f}% текселей, кадров тела {n_body_views}, "
        f"головы {info['head_views']}")
