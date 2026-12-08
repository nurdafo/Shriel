"""Multi-clip SMPL-X fitting: one shared shape, one pose per clip, one camera per frame.

Terms: 2D keypoints, silhouette (inside / contour both ways, hole contours included so that arm-torso and
thigh gaps stay open), tape targets (height + girths, differentiable), priors.
Optional stage: smooth per-vertex offsets on top of the shape space.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as TF
from scipy.spatial import cKDTree

from . import frames as F
from .raster import rasterize
from .smplx_model import SMPLX, J, VERT, rodrigues, vertex_adjacency

# MediaPipe pose landmark -> SMPL-X joint ('j') or vertex ('v'), weight
MP_MAP = {
    0: ("v", VERT["nose"], 0.6), 2: ("v", VERT["l_eye"], 0.3), 5: ("v", VERT["r_eye"], 0.3),
    7: ("v", VERT["l_ear"], 0.3), 8: ("v", VERT["r_ear"], 0.3),
    11: ("j", J["l_shoulder"], 1.0), 12: ("j", J["r_shoulder"], 1.0),
    13: ("j", J["l_elbow"], 1.0), 14: ("j", J["r_elbow"], 1.0),
    15: ("j", J["l_wrist"], 1.0), 16: ("j", J["r_wrist"], 1.0),
    23: ("j", J["l_hip"], 0.6), 24: ("j", J["r_hip"], 0.6),
    25: ("j", J["l_knee"], 1.0), 26: ("j", J["r_knee"], 1.0),
    27: ("j", J["l_ankle"], 1.0), 28: ("j", J["r_ankle"], 1.0),
    29: ("v", VERT["l_heel"], 0.6), 30: ("v", VERT["r_heel"], 0.6),
    31: ("v", VERT["l_bigtoe"], 0.6), 32: ("v", VERT["r_bigtoe"], 0.6),
}
MP_IDS = sorted(MP_MAP)
# MediaPipe FaceMesh index for each of the 68 iBUG landmarks; SMPL-X carries landmarks 17..67 (51 points).
MP68 = [162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389,
        71, 63, 105, 66, 107, 336, 296, 334, 293, 301, 168, 197, 5, 4, 75, 97, 2, 326, 305,
        33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
        61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87]
MP51 = MP68[17:]
R0 = np.diag([1.0, -1.0, -1.0])  # canonical (Y up, facing +Z) -> camera (y down, z forward), person facing the camera


def a_pose(arm_down_deg: float = 55.0, leg_out_deg: float = 0.0, device="cpu") -> torch.Tensor:
    """Body pose (1,63): arms lowered from the T-pose by `arm_down_deg`, legs spread by `leg_out_deg` each."""
    p = torch.zeros(21, 3)
    a = np.deg2rad(arm_down_deg)
    # split the rotation between collar and shoulder for a natural shoulder line
    p[J["l_collar"] - 1, 2] = -0.15 * a
    p[J["r_collar"] - 1, 2] = 0.15 * a
    p[J["l_shoulder"] - 1, 2] = -0.85 * a
    p[J["r_shoulder"] - 1, 2] = 0.85 * a
    lg = np.deg2rad(leg_out_deg)
    p[J["l_hip"] - 1, 2] = lg
    p[J["r_hip"] - 1, 2] = -lg
    return p.reshape(1, 63).to(device)


def huber(x: torch.Tensor, delta: float) -> torch.Tensor:
    ax = x.abs()
    return torch.where(ax < delta, 0.5 * ax * ax / delta, ax - 0.5 * delta)


# ----------------------------------------------------------------------------- data
@dataclass
class Clip:
    name: str
    dir: Path
    names: list
    holdout: np.ndarray
    size: tuple  # (W,H)
    kp: np.ndarray
    kp_ok: np.ndarray
    masks: list = field(default_factory=list)          # full-res uint8
    contours: list = field(default_factory=list)       # per frame (K,2) float32 full-res px (holes included)
    dt_out: torch.Tensor | None = None                  # (F,1,h,w) distance outside the mask, full-res px units
    dt_edge: torch.Tensor | None = None                 # (F,1,h,w) distance to the mask contour
    border: list = field(default_factory=list)          # per frame: mask touches the image border (l,t,r,b)
    face: np.ndarray | None = None                      # (F,478,3) MediaPipe face landmarks (px)
    face_ok: np.ndarray | None = None
    contour_skin: list | None = None                    # per frame bool per contour point: not hair (head stage)
    hair_near: list | None = None                       # per frame uint8 map: pixels in or next to hair (head stage)

    @property
    def n(self):
        return len(self.names)


def load_clip_data(clip_dir: Path, device, dt_scale: int = 2, contour_step: int = 3) -> Clip:
    d = F.load_clip(clip_dir)
    W, H = d["meta"]["size"]
    c = Clip(name=Path(clip_dir).name, dir=Path(clip_dir), names=d["names"], holdout=d["holdout"], size=(W, H),
             kp=d["kp"], kp_ok=d["kp_ok"], face=d.get("face"), face_ok=d.get("face_ok"))
    outs, edges = [], []
    for name in c.names:
        m = F.read_mask(clip_dir, name)
        c.masks.append(m)
        cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        pts = [k.reshape(-1, 2) for k in cs if len(k) >= 12]
        pts = np.concatenate(pts, 0).astype(np.float32) if pts else np.zeros((0, 2), np.float32)
        # drop contour points produced by the image border
        keep = (pts[:, 0] > 2) & (pts[:, 0] < W - 3) & (pts[:, 1] > 2) & (pts[:, 1] < H - 3)
        c.contours.append(pts[keep][::contour_step])
        c.border.append((m[:, :2].any(), m[:2].any(), m[:, -2:].any(), m[-2:].any()))
        edge = np.zeros_like(m)
        if len(pts):
            edge[pts[keep][:, 1].astype(int), pts[keep][:, 0].astype(int)] = 1
        do = cv2.distanceTransform((1 - m).astype(np.uint8), cv2.DIST_L2, 5)
        de = cv2.distanceTransform((1 - edge).astype(np.uint8), cv2.DIST_L2, 5)
        outs.append(cv2.resize(do, (W // dt_scale, H // dt_scale), interpolation=cv2.INTER_AREA))
        edges.append(cv2.resize(de, (W // dt_scale, H // dt_scale), interpolation=cv2.INTER_AREA))
    c.dt_out = torch.as_tensor(np.stack(outs))[:, None].to(device)
    c.dt_edge = torch.as_tensor(np.stack(edges))[:, None].to(device)
    return c


# ----------------------------------------------------------------------------- camera init
def _ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _solve_t(R, X, uv, w, focal, cx, cy):
    """Least-squares translation for a fixed rotation. Returns t, per-point reprojection error (px)."""
    Y = X @ R.T
    a = (uv[:, 0] - cx) / focal
    b = (uv[:, 1] - cy) / focal
    A = np.zeros((2 * len(X), 3))
    rhs = np.zeros(2 * len(X))
    A[0::2, 0] = 1
    A[0::2, 2] = -a
    rhs[0::2] = a * Y[:, 2] - Y[:, 0]
    A[1::2, 1] = 1
    A[1::2, 2] = -b
    rhs[1::2] = b * Y[:, 2] - Y[:, 1]
    ww = np.repeat(w, 2)
    t = np.linalg.lstsq(A * ww[:, None], rhs * ww, rcond=None)[0]
    c = Y + t
    if t[2] <= 0.3:
        return t, np.full(len(X), 1e4)
    p = np.stack([focal * c[:, 0] / c[:, 2] + cx, focal * c[:, 1] / c[:, 2] + cy], 1)
    return t, np.linalg.norm(p - uv, axis=1)


def init_cameras(clip: Clip, X: np.ndarray, focal: float, yaw_step: float = 5.0, smooth: float = 0.02,
                 pitches=(-5.0, 5.0, 15.0)):
    """Per-frame yaw by grid search on keypoint reprojection + Viterbi smoothing along the clip.
    X: (len(MP_IDS),3) model keypoints in the canonical frame. Returns R (F,3,3), t (F,3), yaw_deg (F,)."""
    W, H = clip.size
    cx, cy = W / 2, H / 2
    yaws = np.deg2rad(np.arange(0, 360, yaw_step))
    wbase = np.array([MP_MAP[i][2] for i in MP_IDS])
    Fn, K = clip.n, len(yaws)
    E = np.full((Fn, K), 60.0)
    best = {}
    for f in range(Fn):
        if not clip.kp_ok[f]:
            continue
        uv = clip.kp[f, MP_IDS, :2]
        w = wbase * np.clip(clip.kp[f, MP_IDS, 2], 0.05, 1)
        for k, yaw in enumerate(yaws):
            for pitch in pitches:
                R = _rx(np.deg2rad(pitch)) @ R0 @ _ry(yaw)
                t, err = _solve_t(R, X, uv, w, focal, cx, cy)
                e = float((np.minimum(err, 80) * w).sum() / w.sum())
                if e < E[f, k]:
                    E[f, k] = e
                    best[(f, k)] = (R, t)
    # Viterbi over the yaw grid
    d = np.abs(np.arange(K)[:, None] - np.arange(K)[None])
    d = np.minimum(d, K - d) * yaw_step
    trans = smooth * np.minimum(d, 90.0) ** 2
    cost = E[0].copy()
    back = np.zeros((Fn, K), int)
    for f in range(1, Fn):
        tot = cost[:, None] + trans
        back[f] = tot.argmin(0)
        cost = tot.min(0) + E[f]
    path = np.zeros(Fn, int)
    path[-1] = cost.argmin()
    for f in range(Fn - 1, 0, -1):
        path[f - 1] = back[f, path[f]]
    Rs, ts = np.zeros((Fn, 3, 3)), np.zeros((Fn, 3))
    for f in range(Fn):
        k = path[f]
        if (f, k) in best:
            Rs[f], ts[f] = best[(f, k)]
        else:
            Rs[f] = _rx(np.deg2rad(5.0)) @ R0 @ _ry(yaws[k])
            ts[f] = np.nan
    # fill frames without keypoints from neighbours
    good = ~np.isnan(ts[:, 0])
    if good.any():
        for k in range(3):
            ts[:, k] = np.interp(np.arange(Fn), np.where(good)[0], ts[good, k])
    else:
        ts[:] = (0, 0, 2.5)
    return Rs, ts, np.rad2deg(yaws[path])


# ----------------------------------------------------------------------------- tape (differentiable)
class Tape:
    """Differentiable tape measures on the measurement-pose mesh.

    Girth = perimeter of the 2D convex hull of the plane/torso intersection at a given height
    (same definition as avatar.measure). Levels are given as heights above the floor (metres) and stay fixed
    between refreshes.
    """

    def __init__(self, faces: np.ndarray, labels: np.ndarray, device):
        arm = {J["l_shoulder"], J["r_shoulder"], J["l_elbow"], J["r_elbow"], J["l_wrist"], J["r_wrist"]} | set(range(25, 55))
        is_arm = np.isin(labels, list(arm))
        f_ok = ~is_arm[faces].any(1)
        e = np.concatenate([faces[f_ok][:, [0, 1]], faces[f_ok][:, [1, 2]], faces[f_ok][:, [2, 0]]], 0)
        e = np.unique(np.sort(e, 1), axis=0)
        self.edges = torch.as_tensor(e, device=device)
        self.device = device

    def girth(self, v: torch.Tensor, y: float | torch.Tensor) -> torch.Tensor:
        """v: (N,3) with the floor at v[:,1].min(). y: height above the floor in metres."""
        from scipy.spatial import ConvexHull
        yy = v[:, 1] - v[:, 1].min().detach()
        a, b = yy[self.edges[:, 0]], yy[self.edges[:, 1]]
        cross = ((a - y) * (b - y)) < 0
        i, j = self.edges[cross, 0], self.edges[cross, 1]
        t = ((y - yy[i]) / (yy[j] - yy[i])).unsqueeze(1)
        p = v[i] + t * (v[j] - v[i])
        xz = p[:, [0, 2]]
        if xz.shape[0] < 3:
            return v.new_zeros(())
        hull = ConvexHull(xz.detach().cpu().numpy()).vertices
        h = xz[torch.as_tensor(hull, device=v.device)]
        return (h - torch.roll(h, -1, 0)).norm(dim=1).sum()

    @staticmethod
    def height(v: torch.Tensor) -> torch.Tensor:
        return v[:, 1].max() - v[:, 1].min()


# ----------------------------------------------------------------------------- fitter
class Fitter:
    def __init__(self, model: SMPLX, clips: list[Clip], focal: float, cfg: dict, device, log=print):
        self.m, self.clips, self.cfg, self.dev, self.log = model, clips, cfg, device, log
        self.faces_np = model.faces.cpu().numpy()
        self.labels = model.part_labels()
        nb = model.num_betas
        self.betas = torch.zeros(1, nb, device=device, requires_grad=True)
        self.focal = torch.tensor(float(focal), device=device, requires_grad=True)
        self.focal0 = float(focal)
        self.pose = [a_pose(cfg.get("init_arm_down_deg", 50.0), 3.0, device).clone().requires_grad_(True) for _ in clips]
        self.cam_R0: list[torch.Tensor] = []
        self.cam_d: list[torch.Tensor] = []
        self.cam_t: list[torch.Tensor] = []
        self.offsets_raw: torch.Tensor | None = None
        self.fixed_offsets: torch.Tensor | None = None   # (N,3) frozen offsets from an earlier stage
        self.expr: torch.Tensor | None = None             # (1,ne) facial expression (head stage)
        self.jaw: torch.Tensor | None = None
        self.id_dirs: torch.Tensor | None = None          # (N,3,K) shape directions limited to a region (head stage)
        self.id_coef: torch.Tensor | None = None          # (1,K) their coefficients
        self.L = None
        self.offset_mask = None
        self.symmetric = bool(cfg.get("symmetric", True)) and bool(getattr(model, "symmetric", True))
        self.rim: list[list] = [[None] * c.n for c in clips]
        self.cov_nn: list[list] = [[None] * c.n for c in clips]
        self.rim_cat: list = [None] * len(clips)
        self.cov_cat: list = [None] * len(clips)
        self.tape = Tape(self.faces_np, self.labels, device)
        self.tape_levels: dict[str, float] = {}
        self.tape_targets: dict[str, float] = {}
        self.tape_bias: dict[str, float] = {}
        self.measure_pose = a_pose(cfg.get("export_arm_down_deg", 50.0), cfg.get("export_leg_out_deg", 4.0), device)
        self.kp_j = torch.as_tensor([MP_MAP[i][1] for i in MP_IDS if MP_MAP[i][0] == "j"], device=device)
        self.kp_v = torch.as_tensor([MP_MAP[i][1] for i in MP_IDS if MP_MAP[i][0] == "v"], device=device)
        self.kp_order = [i for i in MP_IDS if MP_MAP[i][0] == "j"] + [i for i in MP_IDS if MP_MAP[i][0] == "v"]
        self.kp_w = torch.as_tensor([MP_MAP[i][2] for i in self.kp_order], device=device, dtype=torch.float32)
        self.head_verts = torch.as_tensor(np.isin(self.labels, [J["head"], J["jaw"], J["l_eye"], J["r_eye"]]), device=device)
        self.rim_excluded = self.head_verts.clone()       # vertices never pulled to the mask contour (hair region)
        self.sil_cut: float | None = None                 # close-ups: use the silhouette only down to this many head
        self.cut_rows: list = [None] * len(clips)         # heights below the chin (arms move during a head orbit)
        self.history: list[dict] = []

    # ---- model -----------------------------------------------------------
    def trainable_offsets(self):
        if self.offsets_raw is None:
            return None
        o = self.offsets_raw
        for _ in range(self.offset_smooth_iters):
            o = o - 0.5 * torch.sparse.mm(self.L, o)
        o = o * self.offset_mask
        lim = self.offset_limit  # soft cap: the relief refines the template, it must never replace it
        n = o.norm(dim=1, keepdim=True).clamp(min=1e-9)
        o = o * (lim * torch.tanh(n / lim) / n)
        return self.m.mirror_avg(o) if self.symmetric else o

    def offsets(self):
        o = self.trainable_offsets()
        if self.id_coef is not None:
            d = torch.einsum("nkb,b->nk", self.id_dirs, self.id_coef[0])
            o = d if o is None else o + d
        if self.fixed_offsets is not None:
            o = self.fixed_offsets if o is None else o + self.fixed_offsets
        return None if o is None else o[None]

    def enable_offsets(self, region: str = "body", smooth_iters: int | None = None):
        """Smooth per-vertex offsets. region 'body': everything except head, hands and feet; 'head': head only."""
        n = self.m.n_verts
        self.L = vertex_adjacency(self.faces_np, n).to(self.dev)
        head = [J["head"], J["jaw"], J["l_eye"], J["r_eye"]]
        if region == "body":
            frozen = np.isin(self.labels, head + [J["l_wrist"], J["r_wrist"], J["l_foot"], J["r_foot"]] + list(range(25, 55)))
        else:
            frozen = ~np.isin(self.labels, head + [J["neck"]])
            eyeballs = np.isin(self.labels, [J["l_eye"], J["r_eye"]])
            frozen |= eyeballs
        w = torch.as_tensor(1.0 - frozen.astype(np.float32), device=self.dev)[:, None]
        if region == "body":
            w = w * torch.as_tensor(self._contact_weight(), device=self.dev)[:, None]
        for _ in range(6):  # feather the boundary of the frozen region
            w = torch.minimum(w, w - 0.5 * torch.sparse.mm(self.L, w))
        self.offset_mask = w.clamp(0, 1)
        if self.symmetric:
            self.offset_mask = torch.minimum(self.offset_mask, self.offset_mask[self.m.mirror])
        self.offset_smooth_iters = smooth_iters if smooth_iters is not None else self.cfg.get("offset_smooth_iters", 8)
        self.offset_limit = float(self.cfg.get("offset_max_m", 0.04))
        self.offsets_raw = torch.zeros(n, 3, device=self.dev, requires_grad=True)

    def _contact_weight(self, near: float = 0.012, far: float = 0.045) -> np.ndarray:
        """(N,) 0..1: fades the relief out where two surfaces face each other closely in the export pose (armpits,
        inner thighs at the crotch, between the buttocks). No camera sees those places, and a relief invented
        there makes the surfaces run into each other."""
        from .raster import vertex_normals
        with torch.no_grad():
            v = self.measure_mesh().cpu().numpy().astype(np.float64)
        n = vertex_normals(v, self.faces_np)
        dist, idx = cKDTree(v).query(v, k=128, distance_upper_bound=far)
        ok = np.isfinite(dist)
        idx = np.where(ok, idx, 0)
        facing = ok & ((n[:, None, :] * n[idx]).sum(-1) < -0.4)
        dmin = np.where(facing, dist, np.inf).min(1)
        return np.clip((dmin - near) / (far - near), 0.0, 1.0).astype(np.float32)

    def freeze_offsets(self):
        """Bake the trainable offsets into the fixed ones (before starting another offset stage)."""
        if self.offsets_raw is not None:
            with torch.no_grad():
                cur = self.offsets()[0].clone()
            self.fixed_offsets = cur
            self.offsets_raw = None

    def body(self, ci: int):
        return self.m(self.betas, self.pose[ci], offsets=self.offsets(), expr=self.expr,
                      jaw=self.jaw)

    def measure_mesh(self, pose: torch.Tensor | None = None) -> torch.Tensor:
        """(N,3) vertices in the measurement / export pose."""
        jaw = self.jaw
        if self.symmetric and jaw is not None:  # the jaw may only open, not shift sideways
            jaw = jaw * torch.tensor([1.0, 0.0, 0.0], device=jaw.device)
        v, _ = self.m(self.betas, self.measure_pose if pose is None else pose, offsets=self.offsets(),
                      expr=self.expr, jaw=jaw)
        # the export pose is mirror-symmetric, so is the rest shape; this removes what the skinning leaves (< 1 mm)
        return self.m.mirror_mesh(v[0]) if self.symmetric else v[0]

    def cam(self, ci: int):
        R = rodrigues(self.cam_d[ci]) @ self.cam_R0[ci]
        return R, self.cam_t[ci]

    def project(self, ci: int, pts: torch.Tensor, sel=None):
        """pts (P,3) canonical -> (F,P,2) px and depth (F,P)."""
        R, t = self.cam(ci)
        if sel is not None:
            R, t = R[sel], t[sel]
        c = torch.einsum("frk,pk->fpr", R, pts) + t[:, None]
        z = c[..., 2].clamp(min=0.2)
        W, H = self.clips[ci].size
        f = self.focal * (H / self.cfg["focal_ref_height"])
        return torch.stack([f * c[..., 0] / z + W / 2, f * c[..., 1] / z + H / 2], -1), c[..., 2]

    # ---- init ------------------------------------------------------------
    def init(self, height_m: float):
        with torch.no_grad():
            v, j = self.m(self.betas, self.pose[0])
            s = height_m / float(Tape.height(self.measure_mesh()))
        for ci, clip in enumerate(self.clips):
            with torch.no_grad():
                v, j = self.body(ci)
                X = torch.cat([j[0, self.kp_j], v[0, self.kp_v]], 0).cpu().numpy() * s
            order = [self.kp_order.index(i) for i in MP_IDS]
            W, H = clip.size
            Rs, ts, yaw = init_cameras(clip, X[order], self.focal0 * H / self.cfg["focal_ref_height"])
            self.cam_R0.append(torch.as_tensor(Rs, dtype=torch.float32, device=self.dev))
            self.cam_t.append(torch.as_tensor(ts / s, dtype=torch.float32, device=self.dev).requires_grad_(True))
            self.cam_d.append(torch.zeros(clip.n, 3, device=self.dev, requires_grad=True))
            self.log(f"  {clip.name}: начальный угол обхода {yaw.min():.0f}°…{yaw.max():.0f}° "
                     f"(кадров {clip.n}, без точек {int((~clip.kp_ok).sum())})")

    # ---- silhouette correspondences --------------------------------------
    @torch.no_grad()
    def refresh_rims(self, frames_sel: list[np.ndarray]):
        for ci, clip in enumerate(self.clips):
            v, _ = self.body(ci)
            p, z = self.project(ci, v[0])
            p = p.cpu().numpy()
            z = z.cpu().numpy()
            W, H = clip.size
            rf, rv, rw, cf, cv_, cp_, cw = [], [], [], [], [], [], []
            excl = self.rim_excluded.cpu().numpy()
            cut_rows = np.full(clip.n, 1e9, np.float32)
            if self.sil_cut is not None:
                _ = self.pose_prior_w
                hy = p[:, self.head_rows, 1]
                cut_rows = (hy.max(1) + self.sil_cut * (hy.max(1) - hy.min(1))).astype(np.float32)
            self.cut_rows[ci] = torch.as_tensor(cut_rows, device=self.dev)
            for f in np.where(frames_sel[ci])[0]:
                pf = p[f]
                img = (rasterize(np.column_stack([pf, z[f]]), self.faces_np, H, W)[0] >= 0).astype(np.uint8)
                cs, _ = cv2.findContours(img, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
                cp = [k.reshape(-1, 2) for k in cs if len(k) >= 12]
                if not cp:
                    self.rim[ci][f] = None
                    continue
                cp = np.concatenate(cp, 0).astype(np.float32)
                tree = cKDTree(pf)
                d, idx = tree.query(cp)
                rim = np.unique(idx[d < 4.0])
                self.rim[ci][f] = torch.as_tensor(rim, device=self.dev)
                inimg = (pf[rim, 0] > 1) & (pf[rim, 0] < W - 2) & (pf[rim, 1] > 1) & (pf[rim, 1] < H - 2)
                use = inimg & ~excl[rim] & (pf[rim, 1] < cut_rows[f])
                if clip.hair_near is not None:  # the outline next to hair says nothing about the skin under it
                    ui = np.clip(pf[rim, 0].astype(int), 0, W - 1)
                    vi = np.clip(pf[rim, 1].astype(int), 0, H - 1)
                    use &= clip.hair_near[f][vi, ui] == 0
                use = rim[use]
                if len(use):
                    rf.append(np.full(len(use), f)); rv.append(use); rw.append(np.full(len(use), 1.0 / len(use)))
                # mask contour -> nearest rim vertex (ignore the hair/head region of the mask)
                mc = clip.contours[f]
                if len(mc) and len(rim):
                    neck_y = float(pf[self.head_rows].max()) if hasattr(self, "head_rows") else -1
                    keep = mc[:, 1] > neck_y
                    if clip.contour_skin is not None:
                        keep |= clip.contour_skin[f]
                    keep &= mc[:, 1] < cut_rows[f]
                    mc = mc[keep]
                    d2, i2 = cKDTree(pf[rim]).query(mc)
                    ok = d2 < self.cfg.get("cov_max_px", 80.0)
                    self.cov_nn[ci][f] = (torch.as_tensor(mc[ok], device=self.dev),
                                          torch.as_tensor(rim[i2[ok]], device=self.dev))
                    if ok.any():
                        k = int(ok.sum())
                        cf.append(np.full(k, f)); cv_.append(rim[i2[ok]]); cp_.append(mc[ok]); cw.append(np.full(k, 1.0 / k))
                else:
                    self.cov_nn[ci][f] = None
            cat = lambda a, dt: torch.as_tensor(np.concatenate(a) if a else np.zeros(0), dtype=dt, device=self.dev)
            self.rim_cat[ci] = (cat(rf, torch.long), cat(rv, torch.long), cat(rw, torch.float32))
            self.cov_cat[ci] = (cat(cf, torch.long), cat(cv_, torch.long),
                                torch.as_tensor(np.concatenate(cp_) if cp_ else np.zeros((0, 2)), dtype=torch.float32, device=self.dev),
                                cat(cw, torch.float32))

    def _sample_flat(self, grid: torch.Tensor, frame: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Bilinear lookup of grid[frame] at normalised coords g (K,2) -> (K,)."""
        _, _, h, w = grid.shape
        x = ((g[:, 0] + 1) * w - 1) / 2
        y = ((g[:, 1] + 1) * h - 1) / 2
        x = x.clamp(0, w - 1.001)
        y = y.clamp(0, h - 1.001)
        x0, y0 = x.floor().long(), y.floor().long()
        fx, fy = x - x0, y - y0
        G = grid[:, 0]
        v00, v01 = G[frame, y0, x0], G[frame, y0, x0 + 1]
        v10, v11 = G[frame, y0 + 1, x0], G[frame, y0 + 1, x0 + 1]
        return (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy

    def _sample(self, grid: torch.Tensor, p: torch.Tensor, size):
        """grid (F,1,h,w), p (F,P,2) px full-res -> (F,P)."""
        W, H = size
        g = torch.stack([p[..., 0] / W * 2 - 1, p[..., 1] / H * 2 - 1], -1)[:, :, None]
        return TF.grid_sample(grid, g, mode="bilinear", padding_mode="border", align_corners=False)[:, 0, :, 0]

    # ---- losses ----------------------------------------------------------
    def loss(self, w: dict, frames_sel: list[np.ndarray]) -> tuple[torch.Tensor, dict]:
        terms: dict[str, torch.Tensor] = {}
        tot_kp = tot_in = tot_rim = tot_cov = 0.0
        nfr = 0
        for ci, clip in enumerate(self.clips):
            sel = np.where(frames_sel[ci])[0]
            if len(sel) == 0:
                continue
            nfr += len(sel)
            v, j = self.body(ci)
            W, H = clip.size
            norm = 1280.0 / H  # express pixel errors at the reference resolution
            sel_t = torch.as_tensor(sel, device=self.dev)
            if w.get("kp", 0) > 0:
                X = torch.cat([j[0, self.kp_j], v[0, self.kp_v]], 0)
                p, _ = self.project(ci, X, sel_t)
                tgt = torch.as_tensor(clip.kp[sel][:, self.kp_order], device=self.dev)
                conf = tgt[..., 2].clamp(0, 1) * self.kp_w[None] * torch.as_tensor(clip.kp_ok[sel], device=self.dev)[:, None]
                e = (p - tgt[..., :2]).norm(dim=-1) * norm
                tot_kp = tot_kp + (huber(e, 25.0) * conf).sum() / conf.sum().clamp(min=1) * len(sel)
            if w.get("sil", 0) > 0:
                p, z = self.project(ci, v[0], sel_t)
                inside = (p[..., 0] > 1) & (p[..., 0] < W - 2) & (p[..., 1] > 1) & (p[..., 1] < H - 2)
                if self.sil_cut is not None and self.cut_rows[ci] is not None:
                    inside &= p[..., 1] < self.cut_rows[ci][sel_t][:, None]
                d_out = self._sample(clip.dt_out[sel_t], p, clip.size) * norm
                tot_in = tot_in + (huber(d_out, 10.0) * inside).sum() / inside.sum().clamp(min=1) * len(sel)
                pos = torch.full((clip.n,), -1, dtype=torch.long, device=self.dev)
                pos[sel_t] = torch.arange(len(sel), device=self.dev)
                if self.rim_cat[ci] is not None:
                    rf, rv, rw = self.rim_cat[ci]
                    k = pos[rf]
                    good = k >= 0
                    if good.any():
                        pr = p[k[good], rv[good]]
                        g = torch.stack([pr[:, 0] / W * 2 - 1, pr[:, 1] / H * 2 - 1], -1)
                        # sample the edge distance map of the right frame for every rim vertex
                        de = self._sample_flat(clip.dt_edge, rf[good], g) * norm
                        tot_rim = tot_rim + (huber(de, 10.0) * rw[good]).sum()
                    cf, cv_, cp_, cw = self.cov_cat[ci]
                    k = pos[cf]
                    good = k >= 0
                    if good.any():
                        e = (p[k[good], cv_[good]] - cp_[good]).norm(dim=-1) * norm
                        tot_cov = tot_cov + (huber(e, 10.0) * cw[good]).sum()
        if w.get("face", 0) > 0:
            tot_face, nface = 0.0, 0
            mp51 = torch.as_tensor(MP51, device=self.dev)
            for ci, clip in enumerate(self.clips):
                if clip.face is None:
                    continue
                sel = np.where(frames_sel[ci] & clip.face_ok)[0]
                if len(sel) == 0:
                    continue
                v, _ = self.body(ci)
                lm = self.m.face_landmarks(v)[0]
                sel_t = torch.as_tensor(sel, device=self.dev)
                p, _ = self.project(ci, lm, sel_t)
                tgt = torch.as_tensor(clip.face[sel][:, MP51, :2], device=self.dev)
                e = (p - tgt).norm(dim=-1) * (1280.0 / clip.size[1])
                tot_face = tot_face + huber(e, 12.0).mean(1).sum()
                nface += len(sel)
            if nface:
                terms["face"] = w["face"] * tot_face / nface
        nfr = max(nfr, 1)
        if w.get("kp", 0) > 0:
            terms["kp"] = w["kp"] * tot_kp / nfr
        if w.get("sil", 0) > 0:
            terms["in"] = w["sil"] * w.get("in", 1.0) * tot_in / nfr
            terms["rim"] = w["sil"] * w.get("rim", 1.0) * tot_rim / nfr
            terms["cov"] = w["sil"] * w.get("cov", 1.0) * tot_cov / nfr
        # tape targets on the measurement-pose mesh
        if w.get("tape", 0) > 0 and self.tape_targets:
            vm = self.measure_mesh()
            t = 0.0
            for name, target in self.tape_targets.items():
                if name == "height":
                    val = Tape.height(vm)
                else:
                    if name not in self.tape_levels:
                        continue
                    val = self.tape.girth(vm, self.tape_levels[name])
                t = t + ((val + self.tape_bias.get(name, 0.0) - target) / target) ** 2
            terms["tape"] = w["tape"] * t
        # priors
        terms["beta"] = w.get("beta", 0.0) * (self.betas ** 2).mean()
        if self.expr is not None and w.get("expr", 0) > 0:
            terms["expr"] = w["expr"] * ((self.expr ** 2).mean() + 4.0 * (self.jaw ** 2).sum())
        if self.id_coef is not None and w.get("id", 0) > 0:
            terms["id"] = w["id"] * (self.id_coef ** 2).mean()
        pp = 0.0
        ref = a_pose(self.cfg.get("init_arm_down_deg", 50.0), 3.0, self.dev).reshape(21, 3)
        pw = self.pose_prior_w
        for ci in range(len(self.clips)):
            pp = pp + (((self.pose[ci].reshape(21, 3) - ref) ** 2) * pw).sum()
        terms["pose"] = w.get("pose", 0.0) * pp / len(self.clips)
        if self.offsets_raw is not None and w.get("off", 0) > 0:
            o = self.trainable_offsets()
            terms["off"] = w["off"] * (o ** 2).sum(1).mean() * 1e4
            terms["offlap"] = w.get("offlap", 0.0) * (torch.sparse.mm(self.L, o) ** 2).sum(1).mean() * 1e6
            if w.get("thigh", 0) > 0:
                vm = self.measure_mesh()
                gap = self.cfg.get("thigh_gap_m", 0.004)
                l = torch.relu(gap - vm[self.thigh_l, 0])
                r = torch.relu(gap + vm[self.thigh_r, 0])
                terms["thigh"] = w["thigh"] * ((l ** 2).sum() + (r ** 2).sum()) * 1e4
        if w.get("focal", 0) > 0:
            terms["focal"] = w["focal"] * ((self.focal - self.focal0) / self.focal0) ** 2
        smooth = 0.0
        for ci in range(len(self.clips)):
            t = self.cam_t[ci][torch.as_tensor(np.where(frames_sel[ci])[0], device=self.dev)]
            if t.shape[0] > 2:
                smooth = smooth + ((t[2:] - 2 * t[1:-1] + t[:-2]) ** 2).sum(1).mean()
        terms["camsm"] = w.get("camsm", 0.0) * smooth
        if w.get("camrotsm", 0) > 0:  # an orbit turns steadily: no jitter of the viewing direction between neighbours
            rs = 0.0
            for ci in range(len(self.clips)):
                R = self.cam(ci)[0][torch.as_tensor(np.where(frames_sel[ci])[0], device=self.dev)]
                if R.shape[0] > 2:
                    a = R[:, [0, 2], :]
                    rs = rs + ((a[2:] - 2 * a[1:-1] + a[:-2]) ** 2).sum((1, 2)).mean()
            terms["camrotsm"] = w["camrotsm"] * rs
        total = sum(terms.values())
        return total, {k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in terms.items()}

    @property
    def pose_prior_w(self):
        if not hasattr(self, "_ppw"):
            w = torch.ones(21, 3, device=self.dev)
            strong = [J["spine1"], J["spine2"], J["spine3"], J["neck"], J["head"], J["l_wrist"], J["r_wrist"],
                      J["l_foot"], J["r_foot"], J["l_collar"], J["r_collar"]]
            for jn in strong:
                w[jn - 1] = 8.0
            for jn in (J["l_ankle"], J["r_ankle"]):
                w[jn - 1] = 3.0
            for jn in (J["l_shoulder"], J["r_shoulder"], J["l_elbow"], J["r_elbow"]):
                w[jn - 1] = 0.15
            self._ppw = w
            self.head_rows = np.where(np.isin(self.labels, [J["head"], J["jaw"], J["l_eye"], J["r_eye"]]))[0]
            lab = self.labels
            vt = self.m.v_template.cpu().numpy()
            self.thigh_l = torch.as_tensor(np.where(np.isin(lab, [J["l_hip"], J["l_knee"]]) & (vt[:, 0] < 0.11))[0], device=self.dev)
            self.thigh_r = torch.as_tensor(np.where(np.isin(lab, [J["r_hip"], J["r_knee"]]) & (vt[:, 0] > -0.11))[0], device=self.dev)
        return self._ppw

    # ---- optimisation ----------------------------------------------------
    def run_stage(self, name: str, iters: int, w: dict, params: list[str], lr: dict, frames_sel=None,
                  rim_every: int = 15, tape_refresh=None, tape_every: int = 40, cam_frames=None):
        """cam_frames: frames whose cameras may move (default: the frames of the loss, `frames_sel`)."""
        _ = self.pose_prior_w
        if frames_sel is None:
            frames_sel = [~c.holdout for c in self.clips]
        groups = []
        if "betas" in params:
            groups.append({"params": [self.betas], "lr": lr.get("betas", 0.02)})
        if "pose" in params:
            groups.append({"params": self.pose, "lr": lr.get("pose", 0.01)})
        if "cam" in params:
            groups.append({"params": self.cam_d, "lr": lr.get("cam_r", 0.004)})
            groups.append({"params": self.cam_t, "lr": lr.get("cam_t", 0.01)})
        if "focal" in params:
            groups.append({"params": [self.focal], "lr": lr.get("focal", 2.0)})
        if "expr" in params and self.expr is not None:
            groups.append({"params": [self.expr, self.jaw], "lr": lr.get("expr", 0.01)})
        if "id" in params and self.id_coef is not None:
            groups.append({"params": [self.id_coef], "lr": lr.get("id", 0.01)})
        if "offsets" in params and self.offsets_raw is not None:
            groups.append({"params": [self.offsets_raw], "lr": lr.get("offsets", 0.002)})
        opt = torch.optim.Adam(groups)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=0.0)
        t0 = time.time()
        for it in range(iters):
            if w.get("sil", 0) > 0 and it % rim_every == 0:
                self.refresh_rims(frames_sel)
            if tape_refresh is not None and w.get("tape", 0) > 0 and it % tape_every == 0:
                tape_refresh()
            opt.zero_grad()
            total, terms = self.loss(w, frames_sel)
            total.backward()
            if "cam" in params:  # frames outside the selection must not move (Adam would amplify stray gradients)
                for ci in range(len(self.clips)):
                    off = torch.as_tensor(~(frames_sel if cam_frames is None else cam_frames)[ci], device=self.dev)
                    for prm in (self.cam_d[ci], self.cam_t[ci]):
                        if prm.grad is not None:
                            prm.grad[off] = 0.0
            opt.step()
            sched.step()
            if it % 50 == 0 or it == iters - 1:
                self.log(f"  [{name}] {it:4d} loss {float(total):8.3f} " + " ".join(f"{k}={v:.3f}" for k, v in terms.items() if v))
        self.history.append({"stage": name, "iters": iters, "seconds": round(time.time() - t0, 1), "loss": float(total)})

    # ---- camera repair ---------------------------------------------------
    @torch.no_grad()
    def frame_iou(self, ci: int, frames=None) -> np.ndarray:
        clip = self.clips[ci]
        masks = self.render_masks(ci, frames)
        neck = self.neck_row(ci)
        out = np.full(clip.n, np.nan)
        for f, mm in masks.items():
            r = int(np.clip(neck[f], 0, mm.shape[0]))
            a, b = mm[r:].astype(bool), clip.masks[f][r:].astype(bool)
            out[f] = (a & b).sum() / max((a | b).sum(), 1)
        return out

    def repair_cameras(self, w: dict, frames_sel=None, thr: float = 0.8, passes: int = 4, iters: int = 80):
        """Frames whose silhouette disagrees badly get the camera of the nearest well-registered frame of the
        same clip (the camera path is continuous) and are re-registered with shape and pose frozen."""
        if frames_sel is None:
            frames_sel = [np.ones(c.n, bool) for c in self.clips]
        fixed = 0
        for _ in range(passes):
            todo = [np.zeros(c.n, bool) for c in self.clips]
            for ci, clip in enumerate(self.clips):
                sel = np.where(frames_sel[ci])[0]
                iou = self.frame_iou(ci, sel)
                all_iou = self.frame_iou(ci)
                limit = min(thr, np.nanmedian(all_iou) - 0.08)
                bad = [f for f in sel if iou[f] < limit]
                good = np.where(all_iou >= limit)[0]
                if not len(bad) or not len(good):
                    continue
                R, t = self.cam(ci)
                with torch.no_grad():
                    for f in bad:
                        g = int(good[np.abs(good - f).argmin()])
                        if abs(g - f) > 3:
                            continue
                        self.cam_R0[ci][f] = R[g].detach()
                        self.cam_d[ci][f] = 0.0
                        self.cam_t[ci][f] = t[g].detach()
                        todo[ci][f] = True
            n = sum(int(x.sum()) for x in todo)
            if n == 0:
                break
            fixed += n
            self.run_stage("камеры", iters, {**w, "kp": 0.0, "tape": 0, "beta": 0, "pose": 0, "camsm": 0}, ["cam"],
                           {"cam_r": 0.006, "cam_t": 0.015}, frames_sel=todo, rim_every=8)
        return fixed

    # ---- evaluation ------------------------------------------------------
    @torch.no_grad()
    def render_masks(self, ci: int, frames: np.ndarray | None = None) -> dict[int, np.ndarray]:
        clip = self.clips[ci]
        v, _ = self.body(ci)
        p, z = self.project(ci, v[0])
        p = p.cpu().numpy()
        z = z.cpu().numpy()
        W, H = clip.size
        out = {}
        for f in (range(clip.n) if frames is None else frames):
            out[int(f)] = (rasterize(np.column_stack([p[f], z[f]]), self.faces_np, H, W)[0] >= 0).astype(np.uint8)
        return out

    @torch.no_grad()
    def yaw_deg(self, ci: int) -> np.ndarray:
        """Viewing azimuth of every frame: 0 = front, 90 = the person's left side, 180 = back, 270 = right side."""
        R, t = self.cam(ci)
        centre = -torch.einsum("fkr,fk->fr", R, t)  # camera centre in the canonical frame
        return np.rad2deg(np.arctan2(centre[:, 0].cpu().numpy(), centre[:, 2].cpu().numpy())) % 360

    @torch.no_grad()
    def neck_row(self, ci: int) -> np.ndarray:
        v, j = self.body(ci)
        p, _ = self.project(ci, j[0, [J["neck"]]])
        return p[:, 0, 1].cpu().numpy()

    def state(self) -> dict:
        return {
            "betas": self.betas.detach().cpu().numpy(), "focal": float(self.focal),
            "pose": [p.detach().cpu().numpy() for p in self.pose],
            "cam_R": [self.cam(ci)[0].detach().cpu().numpy() for ci in range(len(self.clips))],
            "cam_t": [t.detach().cpu().numpy() for t in self.cam_t],
            "offsets": None if self.offsets() is None else self.offsets()[0].detach().cpu().numpy(),
            "expr": None if self.expr is None else self.expr.detach().cpu().numpy(),
            "jaw": None if self.jaw is None else self.jaw.detach().cpu().numpy(),
        }


def silhouette_metrics(model_mask: np.ndarray, mask: np.ndarray, neck_row: float | None, mm_per_px: float) -> dict:
    """IoU and symmetric contour distance (mm). With neck_row, rows above the neck (head + hair) are ignored."""
    a, b = model_mask.astype(bool).copy(), mask.astype(bool).copy()
    if neck_row is not None:
        r = int(np.clip(neck_row, 0, a.shape[0]))
        a[:r] = False
        b[:r] = False
    inter, union = (a & b).sum(), (a | b).sum()

    def edge(m):
        e = m & ~cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        e[:2] = e[-2:] = False
        e[:, :2] = e[:, -2:] = False
        if neck_row is not None:
            e[: int(np.clip(neck_row, 0, a.shape[0])) + 3] = False
        return e

    ea, eb = edge(a), edge(b)
    out = {"iou": float(inter / max(union, 1))}
    if ea.any() and eb.any():
        da = cv2.distanceTransform((~ea).astype(np.uint8), cv2.DIST_L2, 5)
        db = cv2.distanceTransform((~eb).astype(np.uint8), cv2.DIST_L2, 5)
        d = np.concatenate([db[ea], da[eb]]) * mm_per_px
        out.update(contour_mean_mm=float(d.mean()), contour_p90_mm=float(np.percentile(d, 90)))
    return out
