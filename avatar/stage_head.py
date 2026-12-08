"""Stage 3 glue: head / face / hair from the close-up clip, merged into the body avatar."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from . import overlay as O
from .fit import MP51, Fitter
from .headfit import build_hair, ear_vertices, fit_head
from .raster import rasterize, render_parts
from .smplx_model import J


def kabsch(A: np.ndarray, B: np.ndarray):
    """Rigid transform with B ~ A @ R.T + t."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cb - ca @ R.T


VIEW_GROUPS = (("front", 0.0, 45.0), ("side", 90.0, 45.0), ("back", 180.0, 45.0), ("side", 270.0, 45.0))


def _view_group(yaw: float) -> str:
    for name, c, half in VIEW_GROUPS:
        if min(abs(yaw - c), 360 - abs(yaw - c)) < half:
            return name
    return "front"


@torch.no_grad()
def hair_metrics(ft: Fitter, hair, hair_maps) -> dict:
    """Head + hair against the close-up, per frame and per view group (front / side / back):
    width_mm — how much wider (+) or narrower (-) the avatar's head with hair is than the person, averaged over the
    rows from the crown down to the ear lobes; iou — overlap of the two silhouettes, head and upper neck;
    ear_cover — share of the ear surface the hair mesh hides; ear_cover_src — share of the same ear points that fall
    on hair in the frame (what the person's hair actually hides)."""
    clip = ft.clips[0]
    W, H = clip.size
    focal = float(ft.focal) * H / ft.cfg["focal_ref_height"]
    V = ft.body(0)[0][0].cpu().numpy()
    R, t = ft.cam(0)
    R, t = R.cpu().numpy(), t.cpu().numpy()
    faces = ft.faces_np
    ears = np.where(ear_vertices(ft))[0]
    _ = ft.pose_prior_w  # sets ft.head_rows
    head_rows = np.asarray(ft.head_rows)
    centre = V[ft.head_verts.cpu().numpy()].mean(0)
    below = 0.25  # head and upper neck only: the shoulders are the body stage's business
    yaw = ft.yaw_deg(0)

    def proj(P, f):
        c = P @ R[f].T + t[f]
        z = np.maximum(c[:, 2], 1e-6)
        return np.column_stack([focal * c[:, 0] / z + W / 2, focal * c[:, 1] / z + H / 2, c[:, 2]])

    rows = []
    for f in range(clip.n):
        pb = proj(V, f)
        fid_b, zb, _ = rasterize(pb, faces, H, W)
        sil = fid_b >= 0
        zh = np.full((H, W), np.inf, np.float32)
        if hair is not None:
            fid_h, zh, _ = rasterize(proj(hair[0], f), hair[1], H, W)
            sil |= fid_h >= 0
        hy = pb[head_rows, 1]
        cut = float(hy.max() + below * (hy.max() - hy.min()))
        ci = int(np.clip(cut, 0, H))
        src = clip.masks[f] > 0
        inter = (src[:ci] & sil[:ci]).sum()
        union = (src[:ci] | sil[:ci]).sum()
        mm_px = float((centre @ R[f].T + t[f])[2]) / focal * 1000.0
        # width from the crown to the ear lobes, row by row
        pe = pb[ears]
        r1 = int(np.clip(pe[:, 1].max(), 0, H - 1))
        both = src[:r1 + 1].any(1) & sil[:r1 + 1].any(1)
        widths = []
        for r in np.where(both)[0]:
            xs, xr = np.where(src[r])[0], np.where(sil[r])[0]
            widths.append((xr[-1] - xr[0]) - (xs[-1] - xs[0]))
        # ears: visible on the bare head -> hidden by the hair mesh? on hair in the frame?
        ui = np.clip(pe[:, 0].astype(int), 0, W - 1)
        vi = np.clip(pe[:, 1].astype(int), 0, H - 1)
        inimg = (pe[:, 0] >= 0) & (pe[:, 0] < W) & (pe[:, 1] >= 0) & (pe[:, 1] < H)
        vis = inimg & (pe[:, 2] <= zb[vi, ui] + 0.004)
        covered = vis & (zh[vi, ui] < pe[:, 2] - 0.002)
        on_hair = vis & (hair_maps[f][vi, ui] > 0) if hair_maps is not None else np.zeros_like(vis)
        nv = int(vis.sum())
        rows.append({"frame": f, "yaw": float(yaw[f]), "group": _view_group(float(yaw[f])), "holdout": bool(clip.holdout[f]),
                     "iou": float(inter / max(union, 1)), "width_mm": float(np.mean(widths)) * mm_px if widths else 0.0,
                     "ear_points": nv, "ear_cover": float(covered.sum() / nv) if nv else float("nan"),
                     "ear_cover_src": float(on_hair.sum() / nv) if nv else float("nan"), "_sil": sil, "_cut": cut})
    out = {"frames": rows}
    for g in ("front", "side", "back"):
        sel = [r for r in rows if r["group"] == g]
        if not sel:
            continue
        ev = [r for r in sel if r["ear_points"] >= 20]
        out[g] = {"frames": len(sel), "iou": round(float(np.mean([r["iou"] for r in sel])), 3),
                  "width_mm": round(float(np.mean([r["width_mm"] for r in sel])), 1),
                  "ear_cover": round(float(np.mean([r["ear_cover"] for r in ev])), 2) if ev else None,
                  "ear_cover_src": round(float(np.mean([r["ear_cover_src"] for r in ev])), 2) if ev else None}
    return out


def head_metrics(ft: Fitter, frames: np.ndarray) -> dict:
    """Face landmark reprojection error and skin-contour distance on the given frames (mm at the head depth)."""
    clip = ft.clips[0]
    W, H = clip.size
    focal = float(ft.focal) * H / ft.cfg["focal_ref_height"]
    with torch.no_grad():
        v, _ = ft.body(0)
        lm = ft.m.face_landmarks(v)[0]
        p, z = ft.project(0, lm)
        p, z = p.cpu().numpy(), z.cpu().numpy()
    lm_mm, lm_px, cont = [], [], []
    masks = ft.render_masks(0, np.where(frames)[0])
    neck = ft.neck_row(0)
    for f in np.where(frames)[0]:
        mm = float(np.median(z[f])) / focal * 1000.0
        if clip.face_ok is not None and clip.face_ok[f]:
            e = np.linalg.norm(p[f] - clip.face[f][MP51, :2], axis=1)
            lm_px.append(float(e.mean()))
            lm_mm.append(float(e.mean()) * mm)
        mc = clip.contours[f]
        keep = mc[:, 1] < neck[f]  # the head and the upper neck only: shoulders and arms belong to the body check
        if clip.contour_skin is not None and len(mc):
            keep &= clip.contour_skin[f]
        mc = mc[keep]
        if len(mc):
            m = masks[int(f)]
            edge = m & ~cv2.erode(m, np.ones((3, 3), np.uint8))
            if edge.any():
                dt = cv2.distanceTransform((1 - edge).astype(np.uint8), cv2.DIST_L2, 5)
                cont.append(float(dt[mc[:, 1].astype(int), mc[:, 0].astype(int)].mean()) * mm)
    return {"frames": int(frames.sum()), "frames_with_face": len(lm_mm),
            "landmark_mm": float(np.mean(lm_mm)) if lm_mm else None,
            "landmark_px": float(np.mean(lm_px)) if lm_px else None,
            "skin_contour_mm": float(np.mean(cont)) if cont else None}


def run_head(ctx: dict, fitter: Fitter, state: dict, report: dict) -> dict:
    cfg, log, dev = ctx["cfg"], ctx["log"], ctx["device"]
    log("== Этап 3. Голова, лицо, волосы")
    from .pipeline import canonical
    clip_dir = ctx["clips"]["head"][0]
    ft, hair_maps, info = fit_head(ctx["root"] / cfg["models"]["smplx"], state, clip_dir, cfg, dev, log)
    clip = ft.clips[0]

    # ---- merge the head relief into the body shape; the crown keeps its height (it is under the hair anyway)
    with torch.no_grad():
        rest = ft.m.shaped(ft.betas)[0]
        top = rest[:, 1].max()
        keep = ((top - rest[:, 1]) / 0.03).clamp(0, 1)[:, None]
        fixed = torch.zeros_like(rest) if ft.fixed_offsets is None else ft.fixed_offsets
        new = (ft.offsets()[0] - fixed) * keep   # identity directions + free relief of the head stage
        total = fixed + new
        if fitter.symmetric:
            total = fitter.m.mirror_avg(total)
    ft.fixed_offsets, ft.offsets_raw, ft.id_coef = total, None, None
    h_before = float(fitter.measure_mesh()[:, 1].max() - fitter.measure_mesh()[:, 1].min())
    fitter.fixed_offsets, fitter.offsets_raw = total.clone(), None
    fitter.expr, fitter.jaw = ft.expr.detach().clone(), ft.jaw.detach().clone()
    with torch.no_grad():
        raw = fitter.measure_mesh().cpu().numpy()
    body_v = canonical(raw)
    shift = body_v[0] - raw[0]
    h_after = float(body_v[:, 1].max())
    info.update(height_before_cm=h_before * 100, height_after_cm=h_after * 100,
                head_offset_max_mm=float(new.norm(dim=1).max() * 1000),
                expr_abs_max=float(ft.expr.detach().abs().max()), jaw_deg=float(np.rad2deg(ft.jaw.detach().norm().cpu())))
    info["train"] = head_metrics(ft, ~clip.holdout)
    info["holdout"] = head_metrics(ft, clip.holdout)
    yaw = ft.yaw_deg(0)
    info["yaw_range"] = [float(yaw.min()), float(yaw.max())]
    info["frames_with_face"] = int(clip.face_ok.sum()) if clip.face_ok is not None else 0
    lh = info["holdout"]
    log(f"   голова: точки лица на проверочных кадрах {lh['landmark_mm'] and round(lh['landmark_mm'], 1)} мм, "
        f"контур кожи {lh['skin_contour_mm'] and round(lh['skin_contour_mm'], 1)} мм, "
        f"рельеф до {info['head_offset_max_mm']:.1f} мм, рост {h_after * 100:.2f} см")

    extras = {"body_vertices": body_v, "head_fitter": ft, "hair": None, "hair_headclip": None, "scalp": ft.scalp,
              "shift": shift, "hair_maps": hair_maps}
    # ---- hair: separate mesh, moved rigidly with the head into the export pose
    hair = None
    if hair_maps is not None:
        try:
            hair = build_hair(ft, hair_maps, cfg, log)
        except Exception as e:  # the avatar stays usable without the hair mesh
            log(f"   волосы: не удалось построить сетку ({e})")
    if hair is not None:
        hv, hf = hair
        with torch.no_grad():
            src = ft.body(0)[0][0].cpu().numpy()
        skull = np.where(ft.labels == J["head"])[0]
        R, t = kabsch(src[skull], raw[skull])
        hv_exp = hv @ R.T + t + shift
        extras["hair"] = (hv_exp, hf)
        extras["hair_headclip"] = (hv, hf)
        info["hair"] = {"vertices": int(len(hv)), "faces": int(len(hf)),
                        "top_above_head_cm": float((hv_exp[:, 1].max() - h_after) * 100),
                        "lowest_cm": float(hv_exp[:, 1].min() * 100), **getattr(ft, "hair_stats", {})}
        # head + hair against the close-up: width per view group and how much of the ears the hair hides
        hm = hair_metrics(ft, hair, hair_maps)
        info["hair_fit"] = {g: hm[g] for g in ("front", "side", "back") if g in hm}
        b = info["hair_fit"].get("back")
        if b:
            log(f"   голова с волосами сзади: шире человека на {b['width_mm']:+.1f} мм, совпадение силуэта {b['iou']:.3f}, "
                f"уши закрыты волосами на {b['ear_cover'] or 0:.0%} (на видео {b['ear_cover_src'] or 0:.0%})")
    else:
        info["hair"] = None
    report["head"] = info
    return extras


def hair_in_frame(extras: dict, target_vertices: np.ndarray, labels: np.ndarray):
    """Hair mesh moved rigidly with the head into another posed frame of the same body (e.g. a body clip)."""
    if extras.get("hair_headclip") is None:
        return None
    hv, hf = extras["hair_headclip"]
    ft = extras["head_fitter"]
    with torch.no_grad():
        src = ft.body(0)[0][0].cpu().numpy()
    skull = np.where(labels == J["head"])[0]
    R, t = kabsch(src[skull], target_vertices[skull])
    return hv @ R.T + t, hf


def face_closeups(extras: dict, parts: list[dict], path: Path, yaws=(0, 45, 90, 180, 270, 315), tile=(420, 520)) -> dict | None:
    """Source close-up frames next to the avatar rendered through the very same cameras."""
    ft: Fitter | None = extras.get("head_fitter")
    if ft is None:
        return None
    clip = ft.clips[0]
    W, H = clip.size
    focal = float(ft.focal) * H / ft.cfg["focal_ref_height"]
    with torch.no_grad():
        V = ft.body(0)[0][0].cpu().numpy()
        R, t = ft.cam(0)
        R, t = R.cpu().numpy(), t.cpu().numpy()
        p, _ = ft.project(0, torch.as_tensor(V, device=ft.dev))
        p = p.cpu().numpy()
    yaw = ft.yaw_deg(0)
    from .export import capped_part
    body = dict(parts[0])
    body["vertices"] = V
    rp = [capped_part(body)]  # the mouth is closed exactly as in the exported file
    if extras.get("hair_headclip") is not None and len(parts) > 1:
        hair = dict(parts[1])
        hair["vertices"] = extras["hair_headclip"][0]
        rp.append(hair)
    head = np.where(np.isin(ft.labels, [J["head"], J["jaw"], J["neck"]]))[0]
    cols, used = [], []
    for target in yaws:
        d = np.minimum(np.abs(yaw - target), 360 - np.abs(yaw - target))
        f = int(d.argmin())
        if d[f] > 30:
            continue
        img = cv2.imread(str(clip.dir / "frames" / clip.names[f]))
        ren = render_parts(rp, R[f], t[f], focal, H, W)
        x0, y0 = p[f, head].min(0)
        x1, y1 = p[f, head].max(0)
        cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, 0.75 * max(x1 - x0, (y1 - y0) * tile[0] / tile[1])
        hh = half * tile[1] / tile[0]
        M = np.array([[tile[0] / (2 * half), 0, tile[0] / 2 - cx * tile[0] / (2 * half)],
                      [0, tile[1] / (2 * hh), tile[1] / 2 - cy * tile[1] / (2 * hh)]], np.float32)
        a = cv2.warpAffine(img, M, tile, flags=cv2.INTER_AREA, borderValue=(255, 255, 255))
        b = cv2.warpAffine(ren, M, tile, flags=cv2.INTER_AREA, borderValue=(255, 255, 255))
        cv2.putText(a, f"video {yaw[f]:.0f} deg{' (hold-out)' if clip.holdout[f] else ''}", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(a, f"video {yaw[f]:.0f} deg{' (hold-out)' if clip.holdout[f] else ''}", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
        cols.append(np.vstack([a, b]))
        used.append({"yaw": float(yaw[f]), "frame": clip.names[f], "holdout": bool(clip.holdout[f])})
    if not cols:
        return None
    O.save(path, np.hstack(cols))
    return {"file": path.name, "views": used}
