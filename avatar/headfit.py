"""Stage 3: head and face from the close-up clip, hair as a separate mesh.

The body shape (betas + body offsets) stays frozen. Only head pose, expression, smooth head offsets and the
close-up cameras are solved here.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from .fit import MP51, R0, Fitter, _rx, _ry, _solve_t, a_pose, load_clip_data
from .hairblob import cell_view, fit_blobs
from .raster import project, rasterize, vertex_normals
from .smplx_model import SMPLX, J

SKIN_PATCH_LM = [151, 9, 50, 280, 205, 425, 6, 197, 199, 101, 330, 108, 337]


# ----------------------------------------------------------------------------- hair / skin colour models
def _lab(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)


class HairSkin:
    """Linear discriminant between hair and skin colours (Lab, shared covariance).

    A shared covariance matters: with one Gaussian per class the broad hair class swallows every skin pixel that
    is a little darker or lighter than the face patches it was trained on."""

    def __init__(self, skin: np.ndarray, hair: np.ndarray):
        ms, mh = skin.mean(0), hair.mean(0)
        cov = 0.5 * (np.cov(skin.T) + np.cov(hair.T)) + np.eye(3) * 9.0
        self.w = np.linalg.solve(cov, mh - ms).astype(np.float32)
        self.b = float(-self.w @ (0.5 * (mh + ms)))
        self.margin = 0.15 * float(self.w @ (mh - ms))  # doubtful pixels stay skin
        self.skin_lab, self.hair_lab = ms, mh

    def hair(self, img: np.ndarray, mask: np.ndarray, top: float, centre: float, cut: float) -> np.ndarray:
        """uint8 hair map: hair-coloured person pixels connected to the upper half of the head, above row `cut`."""
        score = _lab(img) @ self.w + self.b
        h = ((score > self.margin) & (mask > 0)).astype(np.uint8)
        h[int(max(0, cut)):] = 0
        h = cv2.morphologyEx(h, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        h = cv2.morphologyEx(h, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(h)
        if n <= 1:
            return h
        r0, r1 = int(max(0, top)), int(max(top + 4, centre))
        seeds = np.unique(lab[r0:r1])
        seeds = seeds[seeds > 0]
        if not len(seeds):
            return np.zeros_like(h)
        area = stats[:, cv2.CC_STAT_AREA]
        big = area[seeds].max()
        keep = np.zeros(n, bool)
        keep[seeds[area[seeds] >= 0.25 * big]] = True  # eyes and eyebrows are dark too, but small
        h = keep[lab].astype(np.uint8)
        # highlights on shiny hair look like skin: person pixels that hair and background cut off from the
        # face and neck (they never reach down to the cut row) are hair as well
        rest = ((mask > 0) & (h == 0)).astype(np.uint8)
        rest[int(max(0, cut)):] = 0
        n2, lab2, st2, _ = cv2.connectedComponentsWithStats(rest, connectivity=4)
        bottom = st2[:, cv2.CC_STAT_TOP] + st2[:, cv2.CC_STAT_HEIGHT]
        chin = centre + 0.6 * (centre - top)
        island = (bottom < min(chin, cut - 2)) & (st2[:, cv2.CC_STAT_AREA] < 0.5 * h.sum())
        island[0] = False
        h[island[lab2]] = 1
        return h


def colour_models(clip, yaw, head_px):
    """Skin samples from face patches (frames with a detected face), hair samples from the upper head in back views."""
    skin, hair = [], []
    for f, name in enumerate(clip.names):
        if clip.holdout[f]:
            continue
        img = cv2.imread(str(clip.dir / "frames" / name))
        lab = _lab(img)
        m = clip.masks[f]
        if clip.face_ok is not None and clip.face_ok[f]:
            lm = clip.face[f]
            r = max(4, int(0.05 * np.linalg.norm(lm[234, :2] - lm[454, :2])))
            for k in SKIN_PATCH_LM:
                x, y = int(lm[k, 0]), int(lm[k, 1])
                patch = lab[max(0, y - r):y + r, max(0, x - r):x + r].reshape(-1, 3)
                if len(patch):
                    skin.append(patch[::3])
        back = min(abs(yaw[f] - 180), 360 - abs(yaw[f] - 180)) < 50
        if back and head_px[f] is not None:
            top, centre = head_px[f]
            er = cv2.erode(m, np.ones((15, 15), np.uint8))
            rows = slice(int(max(0, top)), int(max(top + 4, centre)))
            px = lab[rows][er[rows] > 0]
            if len(px):
                hair.append(px[::7])
    if not skin or not hair:
        return None
    return HairSkin(np.concatenate(skin), np.concatenate(hair))


# ----------------------------------------------------------------------------- cameras of the close-up
def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def init_head_cameras(ft: Fitter, log=print) -> dict:
    """Cameras of an orbit around the head.

    Frames with a detected face: grid search over yaw / pitch on the 51 face landmarks.
    Frames without one (back of the head): the pose detector hallucinates a face there, so the yaw is carried
    along the direction of the orbit between the neighbouring face frames, and the position is taken from the mask.
    """
    clip = ft.clips[0]
    W, H = clip.size
    focal = ft.focal0 * H / ft.cfg["focal_ref_height"]
    with torch.no_grad():
        v, j = ft.body(0)
        X = ft.m.face_landmarks(v)[0].cpu().numpy()
        V = v[0].cpu().numpy()
    head = ft.head_verts.cpu().numpy()
    top_pt = V[head][V[head][:, 1].argmax()]
    Fn = clip.n
    ok = clip.face_ok.astype(bool) if clip.face_ok is not None else np.zeros(Fn, bool)
    yaw, pitch, ts = np.full(Fn, np.nan), np.full(Fn, np.nan), np.full((Fn, 3), np.nan)
    ones = np.ones(len(X))
    for f in np.where(ok)[0]:
        uv = clip.face[f][MP51, :2]
        best = (1e9, 0.0, 0.0, None)
        for step, ys, ps in ((5.0, np.arange(0, 360, 5.0), (-10.0, 0.0, 10.0, 20.0)), (1.0, None, None)):
            if ys is None:  # local refinement around the coarse optimum
                ys = best[1] + np.arange(-4.0, 4.1, 1.0)
                ps = best[2] + np.arange(-4.0, 4.1, 2.0)
            for y in ys:
                for pt in ps:
                    R = _rx(np.deg2rad(pt)) @ R0 @ _ry(np.deg2rad(y))
                    t, err = _solve_t(R, X, uv, ones, focal, W / 2, H / 2)
                    e = float(np.minimum(err, 80).mean())
                    if e < best[0]:
                        best = (e, float(y) % 360, float(pt), t)
        if best[0] < 25.0:
            yaw[f], pitch[f], ts[f] = best[1], best[2], best[3]
    good = np.where(~np.isnan(yaw))[0]
    if len(good) < 4:
        raise RuntimeError("лицо найдено меньше чем на четырёх кадрах видео головы")
    steps = [_wrap(yaw[b] - yaw[a]) / (b - a) for a, b in zip(good[:-1], good[1:]) if b - a <= 2]
    direction = 1.0 if np.median(steps) >= 0 else -1.0
    mean_step = 360.0 / Fn * direction
    for a, b in zip(good[:-1], good[1:]):
        if b - a == 1:
            continue
        d = _wrap(yaw[b] - yaw[a])
        if b - a > 3:  # a long gap is the back of the head: keep going the way the camera was moving
            d = (yaw[b] - yaw[a]) % 360.0 if direction > 0 else -((yaw[a] - yaw[b]) % 360.0)
        for f in range(a + 1, b):
            k = (f - a) / (b - a)
            yaw[f] = (yaw[a] + k * d) % 360.0
            pitch[f] = pitch[a] + k * (pitch[b] - pitch[a])
            ts[f] = ts[a] + k * (ts[b] - ts[a])
    for f in range(good[0] - 1, -1, -1):
        yaw[f], pitch[f], ts[f] = (yaw[f + 1] - mean_step) % 360.0, pitch[f + 1], ts[f + 1]
    for f in range(good[-1] + 1, Fn):
        yaw[f], pitch[f], ts[f] = (yaw[f - 1] + mean_step) % 360.0, pitch[f - 1], ts[f - 1]
    Rs = np.stack([_rx(np.deg2rad(pitch[f])) @ R0 @ _ry(np.deg2rad(yaw[f])) for f in range(Fn)])
    for f in np.where(~ok | np.isnan(ts[:, 0]))[0]:
        # depth from the neighbours, image position from the top of the head in the mask
        m = clip.masks[f]
        rows = np.where(m.any(1))[0]
        if not len(rows):
            continue
        r0 = int(rows[0])
        z = (Rs[f] @ top_pt)[2] + ts[f, 2]
        band = m[r0:r0 + max(8, int(0.10 * focal / max(z, 0.2)))]
        cols = np.where(band.any(0))[0]
        u, vv = (cols[0] + cols[-1]) / 2.0, r0 + 0.02 * focal / max(z, 0.2)  # ~2 cm of hair above the skull
        c = Rs[f] @ top_pt
        ts[f, 0] = (u - W / 2) * z / focal - c[0]
        ts[f, 1] = (vv - H / 2) * z / focal - c[1]
    ft.cam_R0.append(torch.as_tensor(Rs, dtype=torch.float32, device=ft.dev))
    ft.cam_t.append(torch.as_tensor(ts, dtype=torch.float32, device=ft.dev).requires_grad_(True))
    ft.cam_d.append(torch.zeros(Fn, 3, device=ft.dev, requires_grad=True))
    # body keypoints of a close-up: only the shoulders are trustworthy
    conf = clip.kp[:, :, 2].copy()
    keep = np.zeros(conf.shape[1], bool)
    keep[[11, 12]] = True
    conf[:, ~keep] = 0.0
    conf[~ok] = 0.0  # from behind the detector may swap left and right
    clip.kp = clip.kp.copy()
    clip.kp[:, :, 2] = conf
    log(f"  {clip.name}: лицо найдено на {int(ok.sum())} из {Fn} кадров; остальные камеры расставлены по ходу обхода")
    return {"face_frames": int(ok.sum()), "direction": direction}


# ----------------------------------------------------------------------------- head fit
def head_region_weight(ft: Fitter, rings: int = 6) -> torch.Tensor:
    """(N,1) weight: 1 on the head (eyeballs included), feathered over the neck, 0 on the body."""
    from .smplx_model import vertex_adjacency
    L = vertex_adjacency(ft.faces_np, ft.m.n_verts).to(ft.dev)
    inside = np.isin(ft.labels, [J["head"], J["jaw"], J["l_eye"], J["r_eye"], J["neck"]])
    w = torch.as_tensor(inside.astype(np.float32), device=ft.dev)[:, None]
    for _ in range(rings):
        w = torch.minimum(w, w - 0.5 * torch.sparse.mm(L, w))
    return w.clamp(0, 1)


def _ring(sel: np.ndarray, edges: np.ndarray) -> np.ndarray:
    out = sel.copy()
    out[edges[sel[edges[:, 0]], 1]] = True
    out[edges[sel[edges[:, 1]], 0]] = True
    return out


def _close_scalp(scalp: np.ndarray, head: np.ndarray, edges: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Fills holes of the voted scalp: small gaps (closing over two vertex rings) and every island of 'skin'
    that is not connected to the face."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from .smplx_model import VERT
    s = scalp.copy()
    for _ in range(2):
        s = _ring(s, edges) & head
    for _ in range(2):
        s = ~_ring(~s, edges)
    s = (s | scalp) & head
    skin = head & ~s
    e = edges[skin[edges[:, 0]] & skin[edges[:, 1]]]
    n = len(scalp)
    _, comp = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    face = comp[VERT["nose"]]
    islands = skin & (comp != face) & ~np.isin(labels, [J["l_eye"], J["r_eye"]])
    return s | islands


def classify_hair(ft: Fitter, info: dict, log=print):
    """Hair maps for every frame, the scalp (head vertices under hair) and the skin part of the mask outline."""
    clip = ft.clips[0]
    W, H = clip.size
    yaw = ft.yaw_deg(0)
    with torch.no_grad():
        v, j = ft.body(0)
        p, z = ft.project(0, v[0])
        p, z = p.cpu().numpy(), z.cpu().numpy()
        pj, _ = ft.project(0, j[0, [J["head"]]])
        pj = pj.cpu().numpy()[:, 0]
        Rc = ft.cam(0)[0].detach().cpu().numpy()
    head = ft.head_verts.cpu().numpy()
    head_idx = np.where(head)[0]
    head_px = [(float(p[f, head_idx, 1].min()), float(pj[f, 1])) for f in range(clip.n)]
    neck = ft.neck_row(0)
    colours = colour_models(clip, yaw, head_px)
    info["hair_model"] = colours is not None
    n_verts = ft.m.n_verts
    if colours is None:
        ft.scalp = np.zeros(n_verts, bool)
        return None
    info["skin_lab"], info["hair_lab"] = colours.skin_lab.tolist(), colours.hair_lab.tolist()
    V = v[0].cpu().numpy()
    normals = vertex_normals(V, ft.faces_np)
    votes, seen = np.zeros(n_verts), np.zeros(n_verts)
    hair_maps, clip.hair_near, clip.contour_skin = [], [], []
    for f, name in enumerate(clip.names):
        img = cv2.imread(str(clip.dir / "frames" / name))
        top, centre = head_px[f]
        # hair only counts above the shoulders
        hm = colours.hair(img, clip.masks[f], top, centre, min(H, neck[f] + 0.25 * abs(neck[f] - top)))
        hair_maps.append(hm)
        px = np.column_stack([p[f], z[f]])
        _, zbuf, _ = rasterize(px, ft.faces_np, H, W)
        ui = np.clip(px[:, 0].astype(int), 0, W - 1)
        vi = np.clip(px[:, 1].astype(int), 0, H - 1)
        n = normals @ Rc[f].T
        vis = (px[:, 2] < zbuf[vi, ui] + 0.01) & (n[:, 2] < -0.3) & (px[:, 0] > 0) & (px[:, 0] < W) & (px[:, 1] > 0) & (px[:, 1] < H)
        if not clip.holdout[f]:
            votes[vis] += hm[vi[vis], ui[vis]]
            seen[vis] += 1
        near = cv2.dilate(hm, np.ones((13, 13), np.uint8))
        clip.hair_near.append(near)
        mc = clip.contours[f]
        clip.contour_skin.append(near[mc[:, 1].astype(int), mc[:, 0].astype(int)] == 0)
    if ft.symmetric:  # the hairline is voted by both halves of the head together
        mir = ft.m.mirror.cpu().numpy()
        votes, seen = votes + votes[mir], seen + seen[mir]
    scalp = (votes / np.maximum(seen, 1) > 0.5) & (seen >= 2) & head
    # the crown is never seen by a camera at eye level: unseen head vertices next to the scalp belong to it
    unseen = head & (seen < 2)
    edges = np.concatenate([ft.faces_np[:, [0, 1]], ft.faces_np[:, [1, 2]], ft.faces_np[:, [2, 0]]])
    for _ in range(40):
        grow = np.zeros(n_verts, bool)
        grow[edges[scalp[edges[:, 0]], 1]] = True
        grow[edges[scalp[edges[:, 1]], 0]] = True
        grow &= unseen & ~scalp
        if not grow.any():
            break
        scalp |= grow
    scalp = _close_scalp(scalp, head, edges, ft.labels)
    ft.scalp_debug = (seen, votes / np.maximum(seen, 1))
    info["scalp_vertices"] = int(scalp.sum())
    ft.scalp = scalp
    excl = torch.zeros_like(ft.rim_excluded)
    excl[torch.as_tensor(np.where(scalp)[0], device=ft.dev)] = True
    ft.rim_excluded = excl
    return hair_maps


def fit_head(model_path: Path, body_state: dict, clip_dir: Path, cfg: dict, device, log=print):
    """Stages: face points -> cameras of the back views -> silhouette (pose, cameras) -> hair / skin ->
    head shape inside the template's shape space -> small free relief.
    Held-out frames only ever get a camera."""
    hc = cfg["head"]
    fc = {**cfg["fit"], **hc.get("fit_overrides", {}), "focal_ref_height": cfg["camera"]["ref_height"],
          "offset_max_m": hc.get("offset_max_m", 0.004)}
    nb = body_state["betas"].shape[1]
    model = SMPLX(model_path, num_betas=nb, num_expr=10, symmetric=cfg["fit"].get("symmetric", True)).to(device)
    clip = load_clip_data(clip_dir, device)
    ft = Fitter(model, [clip], body_state["focal"], fc, device, log)
    ft.betas = torch.as_tensor(body_state["betas"], device=device)
    if body_state.get("offsets") is not None:
        ft.fixed_offsets = torch.as_tensor(body_state["offsets"], device=device, dtype=torch.float32)
    ft.focal = torch.tensor(float(body_state["focal"]), device=device)
    ft.expr = torch.zeros(1, 10, device=device, requires_grad=True)
    ft.jaw = torch.zeros(3, device=device, requires_grad=True)
    ft.tape_targets.clear()
    ft.sil_cut = float(hc.get("silhouette_below_chin", 0.9))
    # identity of the head: the template's own shape directions, cut out around the head and neck
    k = int(hc.get("shape_dirs", 100))
    dirs = np.load(model_path)["shapedirs"][:, :, :k].astype(np.float32)
    hw = head_region_weight(ft)
    dirs = torch.as_tensor(dirs, device=device)
    if ft.symmetric:  # mirror-symmetric identity directions: the face is refined, never skewed
        hw = torch.minimum(hw, hw[model.mirror])
        dirs = 0.5 * (dirs + dirs[model.mirror] * model.flip_x[None, :, None])
    ft.id_dirs = dirs * hw[:, :, None]
    ft.id_coef = torch.zeros(1, k, device=device, requires_grad=True)
    init_head_cameras(ft, log)
    w = {**cfg["fit"]["weights"], **hc["weights"], "tape": 0.0, "beta": 0.0, "focal": 0.0}
    it = hc["iters"]
    train, hold, every = [~clip.holdout], [clip.holdout.copy()], [np.ones(clip.n, bool)]
    w_cam = {**w, "pose": 0.0, "expr": 0.0, "id": 0.0, "camsm": 0.0}

    def register_holdout(iters):
        """Held-out frames only get a camera (kept on the orbit of their neighbours): pose, expression and shape
        never see them."""
        if hold[0].any():
            ft.run_stage("голова: камеры проверки", iters, w_cam, ["cam"], {"cam_r": 0.006, "cam_t": 0.015},
                         frames_sel=every, cam_frames=hold, rim_every=10)

    lr = {"pose": 0.02, "cam_r": 0.01, "cam_t": 0.02, "expr": 0.01, "id": 0.02}
    ft.run_stage("голова: точки лица", it["keypoints"], {**w, "sil": 0}, ["cam", "pose", "expr", "id"], lr, frames_sel=train)
    # frames without a face only have the silhouette: settle their cameras before anything else moves
    ft.run_stage("голова: камеры", max(60, it["silhouette"] // 3), w_cam, ["cam"], {"cam_r": 0.004, "cam_t": 0.012},
                 frames_sel=every, cam_frames=train, rim_every=10)
    ft.run_stage("голова: силуэт", it["silhouette"], w, ["cam", "pose", "expr"],
                 {"pose": 0.008, "cam_r": 0.004, "cam_t": 0.01, "expr": 0.01}, frames_sel=train)
    register_holdout(max(40, it["keypoints"] // 2))

    info = {}
    hair_maps = classify_hair(ft, info, log)
    # now the outline of the face (where no hair is next to it) shapes the head as well
    ft.run_stage("голова: форма", it["shape"], w, ["cam", "pose", "expr", "id"],
                 {"pose": 0.005, "cam_r": 0.003, "cam_t": 0.006, "expr": 0.005, "id": 0.01}, frames_sel=train)
    if it.get("offsets", 0) > 0:
        ft.enable_offsets("head", smooth_iters=hc.get("offset_smooth_iters", 6))
        sil_only = {**w, "face": 0.0, "kp": 0.0, "pose": 0.0, "expr": 0.0, "id": 0.0, "camsm": 0.0, "camrotsm": 0.0,
                    **hc["offset_weights"]}
        ft.run_stage("голова: рельеф", it["offsets"], sil_only, ["offsets"], {"offsets": hc.get("offset_lr", 0.0005)},
                     frames_sel=train)
    register_holdout(max(40, it["keypoints"] // 2))
    if hair_maps is not None:  # the cameras moved a little: refresh the maps that depend on them
        hair_maps = classify_hair(ft, info, log)
    info["id_abs_max"] = float(ft.id_coef.detach().abs().max())
    info["id_rms"] = float(ft.id_coef.detach().pow(2).mean().sqrt())
    return ft, hair_maps, info


# ----------------------------------------------------------------------------- hair mesh
def ear_vertices(ft: Fitter) -> np.ndarray:
    """(N,) bool: the outer ears of the template — the flaps that stick out beside the skull between the eye and the
    mouth levels (template coordinates, metres)."""
    vt = ft.m.v_template.cpu().numpy()
    head = np.isin(ft.labels, [J["head"], J["jaw"]])
    return head & (vt[:, 1] > 0.245) & (vt[:, 1] < 0.33) & (vt[:, 2] > -0.075) & (vt[:, 2] < 0.01) & (np.abs(vt[:, 0]) > 0.07)


def _hair_volume(ft: Fitter, hair_maps: list[np.ndarray], hc: dict, Rc: np.ndarray, tc: np.ndarray, strict: bool,
                 log=print):
    """Hair as voxels -> mesh for the given close-up cameras. strict=False: the loose first guess (a point may leave
    the silhouette in a share of the views, no skin test) used only to register the cameras; strict=True: the final
    hair. Returns (vertices, faces, stats) in the head clip's posed frame, or None."""
    from skimage import measure as skm
    from scipy import ndimage as ndi
    clip = ft.clips[0]
    W, H = clip.size
    with torch.no_grad():
        v, j = ft.body(0)
    V = v[0].cpu().numpy()
    focal = float(ft.focal) * H / ft.cfg["focal_ref_height"]
    head = ft.head_verts.cpu().numpy()
    hv = V[head]
    lo, hi = hv.min(0) - np.array([0.10, 0.03, 0.16]), hv.max(0) + np.array([0.10, 0.10, 0.03])
    step = hc.get("hair_voxel_m", 0.003)
    gx, gy, gz = [np.arange(lo[k], hi[k], step) for k in range(3)]
    G = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), -1).reshape(-1, 3)
    far = np.zeros(len(G), np.int16)      # views in which the point lies clearly outside the person's silhouette
    seen = np.zeros(len(G), np.int16)
    hairv = np.zeros(len(G), np.float32)
    skin_hits = np.zeros(len(G), np.int16)  # views in which the point would hide skin the camera actually sees
    ear_idx = np.where(ear_vertices(ft))[0]
    ear_seen = np.zeros(len(ear_idx), np.int16)  # views in which each ear point is in sight ...
    ear_hair = np.zeros(len(ear_idx), np.int16)  # ... and lies on hair in the frame
    tol_mm = float(hc.get("hair_hull_tol_mm", 6.0))
    margin = float(hc.get("hair_skin_margin_m", 0.004))
    skin_on = strict and int(hc.get("hair_skin_carve", 2)) > 0
    ear_block = np.zeros(len(G), np.int16)  # views in which the point stands between the camera and an uncovered ear
    ear_ray_r = float(hc.get("hair_ear_ray_m", 0.004))
    blobs_n = int(hc.get("hair_blobs", 1)) if skin_on else 0
    views = []                              # cell maps of the frames, for fitting the bun
    k_hair = np.ones((7, 7), np.uint8)
    k_skin = np.ones((5, 5), np.uint8)
    iou = ft.frame_iou(0)
    used = 0
    for f in range(clip.n):
        if clip.holdout[f] or not np.isfinite(iou[f]) or iou[f] < hc.get("hair_min_iou", 0.85):
            continue
        used += 1
        c = G @ Rc[f].T + tc[f]
        z = np.maximum(c[:, 2], 1e-6)
        u = (focal * c[:, 0] / z + W / 2).astype(np.int32)
        vv = (focal * c[:, 1] / z + H / 2).astype(np.int32)
        ok = (u >= 0) & (u < W) & (vv >= 0) & (vv < H) & (c[:, 2] > 0.05)
        mask = clip.masks[f] > 0
        # distance outside the silhouette, in mm at the point's depth; a point that leaves the picture is outside too
        # (the head never touches the frame edge in the close-up)
        out_px = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
        out_mm = np.full(len(G), 1e4, np.float32)
        out_mm[ok] = out_px[vv[ok], u[ok]] * z[ok] / focal * 1000.0
        far += out_mm > tol_mm
        seen += ok
        hairv[ok] += hair_maps[f][vv[ok], u[ok]]
        if skin_on:
            # skin seen in the frame (ears, nape, temples) cannot have hair in front of it: such a point would hide it
            cb = V @ Rc[f].T + tc[f]
            pb = np.column_stack([focal * cb[:, 0] / cb[:, 2] + W / 2, focal * cb[:, 1] / cb[:, 2] + H / 2, cb[:, 2]])
            _, zb, _ = rasterize(pb, ft.faces_np, H, W)
            skin = (mask & (cv2.dilate(hair_maps[f], k_hair) == 0)).astype(np.uint8)
            skin = cv2.erode(skin, k_skin) > 0
            hit = np.zeros(len(G), bool)
            hit[ok] = skin[vv[ok], u[ok]] & (c[ok, 2] < zb[vv[ok], u[ok]] - margin)
            skin_hits += hit
            pe = cb[ear_idx]
            ue, ve = pb[ear_idx, 0].astype(np.int32), pb[ear_idx, 1].astype(np.int32)
            inim = (ue >= 0) & (ue < W) & (ve >= 0) & (ve < H) & (pe[:, 2] > 0.05)
            vis = np.zeros(len(ear_idx), bool)
            vis[inim] = pe[inim, 2] <= zb[ve[inim], ue[inim]] + 0.004
            ear_seen += vis
            ear_hair[vis] += hair_maps[f][ve[vis], ue[vis]] > 0
            # an ear the frame shows uncovered: nothing may stand between the camera and it (from behind, the hair
            # next to the skull must stay narrower than the ears)
            free_pt = vis.copy()
            free_pt[vis] = (hair_maps[f][ve[vis], ue[vis]] == 0) & mask[ve[vis], ue[vis]]
            if ear_ray_r > 0 and free_pt.any():
                em = np.zeros((H, W), np.uint8)
                em[ve[free_pt], ue[free_pt]] = 1
                rp = max(1, int(round(focal * ear_ray_r / float(np.median(pe[free_pt, 2])))))
                em = cv2.dilate(em, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rp + 1, 2 * rp + 1)))
                hit = np.zeros(len(G), bool)
                hit[ok] = (em[vv[ok], u[ok]] > 0) & (c[ok, 2] < zb[vv[ok], u[ok]] - margin)
                ear_block += hit
            if blobs_n > 0:
                views.append(cell_view(Rc[f], tc[f], focal, W, H, hv, step, mask, hair_maps[f], np.isfinite(zb)))
    if used < 8:
        log("  волосы: слишком мало надёжно привязанных кадров, сетка волос не построена")
        return None
    shape = (len(gx), len(gy), len(gz))
    # cameras of the back views are only known to a few millimetres, so a point may stick out of the silhouette by
    # up to hair_hull_tol_mm in any view, and by more in at most hair_hull_max_out views
    max_out = int(hc.get("hair_hull_max_out", 1)) if strict else max(1, int(round(hc.get("hair_miss_share", 0.2) * used)))
    hull = (far <= max_out).reshape(shape)
    carved = (skin_hits >= max(int(hc.get("hair_skin_carve", 2)), 1)).reshape(shape) if skin_on else np.zeros(shape, bool)
    hair_ratio = (hairv / np.maximum(seen, 1)).reshape(shape)
    # signed distance to the fitted head (positive outside)
    n = vertex_normals(V, ft.faces_np)
    body_idx = np.where(head | (ft.labels == J["neck"]))[0]
    tree = cKDTree(V[body_idx])
    d, i = tree.query(G)
    nn = body_idx[i]
    sign = np.sign(((G - V[nn]) * n[nn]).sum(1))
    sd = (d * np.where(sign == 0, 1, sign)).reshape(shape)
    scalp_near = ft.scalp[nn].reshape(shape)
    # the inside of the scalp is never carved: highlights on the crown look like skin to the colour model.
    # Carving works only along the hairline (ears, nape, temples), within hair_core_rings vertex rings of it
    core = ft.scalp.copy()
    edges = np.concatenate([ft.faces_np[:, [0, 1]], ft.faces_np[:, [1, 2]], ft.faces_np[:, [2, 0]]])
    for _ in range(int(hc.get("hair_core_rings", 3))):
        core &= ~_ring(~core, edges)
    carved &= ~core[nn].reshape(shape)
    # ears: where the frames show an ear point uncovered, the hair keeps hair_ear_clear_m away from it
    free_ears = 0
    ear_zone = np.zeros(shape, bool)
    if skin_on and len(ear_idx):
        free = ear_idx[(ear_seen >= 2) & (ear_hair < 0.5 * np.maximum(ear_seen, 1))]
        free_ears = len(free)
        if len(free):
            clear = float(hc.get("hair_ear_clear_m", 0.006))
            de, _ = cKDTree(V[free]).query(G, distance_upper_bound=clear)
            ear_zone = (de < clear).reshape(shape) & (sd > 0)
            carved |= ear_zone
    ear_ray = (ear_block >= max(int(hc.get("hair_skin_carve", 2)), 1)).reshape(shape) & (sd > 0.001)
    ear_zone |= ear_ray
    carved |= ear_ray
    # a solid cap, not a thin shell: its inner wall sits deep inside the skull, so smoothing and decimation of the
    # hair mesh can never let the scalp show through
    # the layer over the scalp follows the scalp found in the head stage and is only cut around uncovered ears;
    # the volume above it (bun, ponytail) must also not hide skin seen in the frames
    shell = scalp_near & (sd > -hc.get("hair_root_m", 0.025)) & (sd < hc.get("hair_shell_m", 0.006))
    excess = hull & (sd > hc.get("hair_shell_m", 0.006)) & (hair_ratio > hc.get("hair_ratio", 0.35)) & ~carved
    excess = ndi.binary_opening(excess, iterations=1)  # stray strands and slivers along the neck
    # views all around the head but none from above: in each horizontal slice the hull is the convex outline of skull
    # and bun, with straight "wings" from the bun to the sides of the head — a shelf from ear to ear when seen from
    # behind. Real hair lies on the scalp (a layer up to hair_layer_m) or gathers in a bun / ponytail: above the layer
    # only the blobs fitted to the frames are kept (see hairblob.py)
    pruned, blobs = 0.0, []
    if blobs_n > 0 and views and excess.any():
        layer = excess & (sd < hc.get("hair_layer_m", 0.012))
        cand = excess & ~layer
        mi = ft.m.mirror.cpu().numpy()[head]
        hv_m = V[mi]
        d_lr = hv - hv_m
        nrm = d_lr[np.abs(d_lr[:, 0]) > 0.01]
        nrm = (nrm * np.sign(nrm[:, :1])).mean(0)  # left-right axis of the posed head
        ins, blobs = fit_blobs(G[cand.ravel()], G[(shell | layer).ravel()], views, step,
                               plane=(0.5 * (hv + hv_m).mean(0), nrm), max_blobs=blobs_n,
                               lam=float(hc.get("hair_blob_lambda", 0.3)))
        keep = layer.copy()
        keep[cand] = ins
        pruned = float((excess & ~keep).sum()) * step ** 3 * 1e6
        excess = keep
    occ = shell | excess
    # keep the component attached to the scalp, close small gaps
    occ = ndi.binary_closing(occ, iterations=2)
    # what must stay free survives the closing and the smoothing too (they would fill it back in)
    keep_out = (ear_zone | (carved & ~scalp_near)) & (sd > 0.001)
    occ &= ~keep_out
    lab, nlab = ndi.label(occ)
    if nlab == 0:
        return None
    sizes = ndi.sum(occ, lab, range(1, nlab + 1))
    occ = lab == (1 + int(np.argmax(sizes)))
    vol = ndi.gaussian_filter(occ.astype(np.float32), float(hc.get("hair_smooth_vox", 1.5)))
    vol[keep_out] = np.minimum(vol[keep_out], 0.25)
    verts, faces, _, _ = skm.marching_cubes(vol, 0.5, spacing=(step, step, step))
    verts = verts + lo
    faces = faces[:, ::-1].astype(np.int64)
    import trimesh
    mesh = trimesh.Trimesh(verts, faces, process=True)
    trimesh.smoothing.filter_taubin(mesh, iterations=int(hc.get("hair_taubin_iters", 20)))
    target = hc.get("hair_faces", 12000)
    if len(mesh.faces) > target:
        try:
            import fast_simplification
            vs, fs = fast_simplification.simplify(mesh.vertices, mesh.faces, target_count=target)
            mesh = trimesh.Trimesh(vs, fs, process=True)
        except Exception:
            pass
    if mesh.volume < 0:
        mesh.invert()
    would_be = (scalp_near & (sd > 0.001) & (sd < hc.get("hair_shell_m", 0.006))) | \
        (hull & (sd > hc.get("hair_shell_m", 0.006)) & (hair_ratio > hc.get("hair_ratio", 0.35)))
    stats = {"frames": used, "faces": int(len(mesh.faces)), "volume_cm3": float(excess.sum()) * step ** 3 * 1e6,
             "carved_cm3": float((would_be & carved).sum()) * step ** 3 * 1e6, "pruned_cm3": pruned, "blobs": blobs,
             "ear_ray_cm3": float((ear_ray & hull).sum()) * step ** 3 * 1e6,
             "ear_points_free": int(free_ears), "ear_points": int(len(ear_idx))}
    return np.asarray(mesh.vertices), np.asarray(mesh.faces), stats


def _rot(yaw: float, pitch: float, roll: float) -> np.ndarray:
    y, p, r = np.deg2rad([yaw, pitch, roll])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def register_head_views(ft: Fitter, hair, Rc: np.ndarray, tc: np.ndarray, frames: np.ndarray, hc: dict):
    """Per-frame rigid correction of the close-up cameras on the head alone: head + neck + hair above the upper neck
    against the person's silhouette. The body cameras were set by the shoulders too, and during a head orbit the
    head moves a little relative to the shoulders; without this the views disagree by centimetres at the back of
    the head and the hair comes out bulky. Returns new (R, t) and the IoU before/after per frame."""
    clip = ft.clips[0]
    W, H = clip.size
    sc = float(hc.get("hair_register_scale", 0.25))
    w, h = int(W * sc), int(H * sc)
    focal = float(ft.focal) * H / ft.cfg["focal_ref_height"] * sc
    with torch.no_grad():
        V = ft.body(0)[0][0].cpu().numpy().astype(np.float64)
    keep = np.isin(ft.labels, [J["head"], J["jaw"], J["l_eye"], J["r_eye"], J["neck"]])
    hf = ft.faces_np[keep[ft.faces_np].all(1)]
    used = np.unique(hf)
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    P = np.vstack([V[used], np.asarray(hair[0], np.float64)])
    F = np.vstack([remap[hf], np.asarray(hair[1], np.int64) + len(used)])
    headv = np.where(np.isin(ft.labels, [J["head"], J["jaw"]]))[0]
    c = V[headv].mean(0)
    below = float(hc.get("hair_register_below_chin", 0.25))
    steps0 = np.array([4.0, 4.0, 3.0, 0.008, 0.008, 0.02])
    prior = np.array([8.0, 8.0, 6.0, 0.02, 0.02, 0.05])  # a correction beyond this is unlikely: mild penalty
    R_out, t_out, before, after = Rc.copy(), tc.copy(), {}, {}
    for f in frames:
        src = cv2.resize((clip.masks[f] > 0).astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_AREA) > 127
        R0, t0 = Rc[f].astype(np.float64), tc[f].astype(np.float64)
        ch = V[headv] @ R0.T + t0
        hy = focal * ch[:, 1] / ch[:, 2] + h / 2
        cut = int(np.clip(hy.max() + below * (hy.max() - hy.min()), 1, h))
        s_src = src[:cut]

        def pose(q):
            dR = _rot(*q[:3])
            return R0 @ dR, R0 @ (c - dR @ c) + t0 + q[3:]

        def score(q):
            Rq, tq = pose(q)
            cam = P @ Rq.T + tq
            px = np.column_stack([focal * cam[:, 0] / cam[:, 2] + w / 2, focal * cam[:, 1] / cam[:, 2] + h / 2, cam[:, 2]])
            sil = rasterize(px, F, h, w)[0][:cut] >= 0
            iou = (sil & s_src).sum() / max((sil | s_src).sum(), 1)
            return float(iou) - 0.002 * float(((q / prior) ** 2).sum())

        q = np.zeros(6)
        best = score(q)
        before[int(f)] = best
        steps = steps0.copy()
        for _ in range(5):
            moved = True
            while moved:
                moved = False
                for k in range(6):
                    for sgn in (1.0, -1.0):
                        cand = q.copy()
                        cand[k] += sgn * steps[k]
                        sc_ = score(cand)
                        if sc_ > best + 1e-5:
                            q, best, moved = cand, sc_, True
                            break
            steps *= 0.5
        after[int(f)] = best
        R_out[f], t_out[f] = pose(q)
    return R_out, t_out, before, after


def build_hair(ft: Fitter, hair_maps: list[np.ndarray], cfg: dict, log=print):
    """Hair as a separate mesh in the head clip's posed frame: (vertices, faces) or None.

    1. A loose first guess from the silhouettes (a point may leave the silhouette in a share of the views).
    2. Every frame's camera is re-registered on head + hair alone (hair_register_rounds times, rebuilding in between).
    3. The final hair keeps only points inside every silhouette up to hair_hull_tol_mm (hair_hull_max_out views may
       disagree) and removes every point that would hide skin seen in the frames (ears, nape) — so the hair is not
       wider than the head on the video and the ears stay visible. The registered cameras are written back into ft:
       the texture of the head and hair is baked through them."""
    hc = cfg["head"]
    clip = ft.clips[0]
    with torch.no_grad():
        Rc, tc = ft.cam(0)
    Rc, tc = Rc.detach().cpu().numpy().astype(np.float64), tc.detach().cpu().numpy().astype(np.float64)
    res = _hair_volume(ft, hair_maps, hc, Rc, tc, strict=False, log=log)
    if res is None:
        return None
    rounds =int(hc.get("hair_register_rounds", 2))
    frames = np.arange(clip.n)
    if clip.face_ok is not None and hc.get("hair_register_keep_face_cameras", True):
        frames = frames[~clip.face_ok]  # cameras of frames with a detected face come from the landmarks: kept
    gain = None
    for r in range(rounds):
        Rn, tn, before, after = register_head_views(ft, res, Rc, tc, frames, hc)
        if gain is None:
            gain = (float(np.mean(list(before.values()))), 0.0)
        Rc, tc = Rn, tn
        gain = (gain[0], float(np.mean(list(after.values()))))
        res = _hair_volume(ft, hair_maps, hc, Rc, tc, strict=True, log=log) or res
    if rounds and len(frames):
        with torch.no_grad():
            for f in frames:
                ft.cam_R0[0][f] = torch.as_tensor(Rc[f], dtype=torch.float32, device=ft.dev)
                ft.cam_d[0][f] = 0.0
                ft.cam_t[0][f] = torch.as_tensor(tc[f], dtype=torch.float32, device=ft.dev)
        log(f"  волосы: камеры {len(frames)} кадров без лица привязаны по голове с волосами, "
            f"совпадение силуэта головы {gain[0]:.3f} -> {gain[1]:.3f}")
    elif not rounds:
        res = _hair_volume(ft, hair_maps, hc, Rc, tc, strict=True, log=log) or res
    vs, fs, st = res
    log(f"  волосы: {len(vs)} вершин, {st['faces']} граней, кадров {st['frames']}, объём над кожей {st['volume_cm3']:.0f} см³, "
        f"убрано там, где на кадрах видна кожа (уши, затылок): {st['carved_cm3']:.0f} см³; "
        f"открытых точек ушей по кадрам {st.get('ear_points_free', 0)} из {st.get('ear_points', 0)}")
    ft.hair_stats = {**st, "registered_frames": int(len(frames)) if rounds else 0,
                     "head_iou_before": gain[0] if gain else None, "head_iou_after": gain[1] if gain else None}
    return vs, fs
