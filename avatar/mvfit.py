"""Multi-view body fit on MHR with calibrated cameras (method B1).

Inputs: the scenes of the body clips (cameras in each clip's canonical metric frame, train keyframes, person masks,
MediaPipe pose points), the tape targets. Unknowns: one MHR body shape (identity + bone lengths, mirror-symmetric
by construction) and optional symmetric per-vertex offsets; per clip the body pose, a rigid placement and a scale
(the SfM scale of each clip is only approximately metric). Cameras are fixed.

Losses: robust 2D pose points, soft silhouette IoU (PyTorch3D), differentiable tape girths and height on the
measurement pose (MHR zero pose, an A-pose) against the tape, priors on pose and shape, floor contact.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .bodymodel.mhr import MP_MAP, MHRBody
from .scene import keyframes, read_classes, read_mask
from .segment import HAIR


def _rotvec_to_matrix(r: torch.Tensor) -> torch.Tensor:
    th = r.norm().clamp_min(1e-12)
    k = r / th
    Kx = torch.zeros(3, 3, device=r.device, dtype=r.dtype)
    Kx[0, 1], Kx[0, 2], Kx[1, 0], Kx[1, 2], Kx[2, 0], Kx[2, 1] = -k[2], k[1], k[2], -k[0], -k[1], k[0]
    return torch.eye(3, device=r.device) + torch.sin(th) * Kx + (1 - torch.cos(th)) * (Kx @ Kx)


def huber(x: torch.Tensor, d: float) -> torch.Tensor:
    a = x.abs()
    return torch.where(a < d, 0.5 * a ** 2, d * (a - 0.5 * d))


@dataclass
class ClipViews:
    name: str
    idx: np.ndarray          # scene indices of the frames
    K: torch.Tensor          # (3,3) full-resolution pinhole
    R: torch.Tensor          # (F,3,3)
    t: torch.Tensor          # (F,3)
    mask: torch.Tensor       # (F,h,w) float 0/1 at render resolution
    valid: torch.Tensor      # (F,h,w) float: 0 on hair (the bald model must neither fill nor avoid it)
    sdf: torch.Tensor        # (F,h,w) signed distance to the mask edge in render pixels (+ outside, - inside)
    kp: torch.Tensor         # (F,33,3) undistorted px + visibility (full resolution)
    size: tuple              # full (W, H)
    res: float               # render scale


def load_views(scene: dict, name: str, role: str = "train", res: float = 0.4, device="cuda", max_frames: int = 0) -> ClipViews:
    fr = keyframes(scene, role)
    if max_frames and len(fr) > max_frames:
        fr = fr[np.linspace(0, len(fr) - 1, max_frames).round().astype(int)]
    W, H = [int(x) for x in scene["size"]]
    w, h = int(round(W * res)), int(round(H * res))
    masks = np.stack([cv2.resize(read_mask(scene, i).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) for i in fr])
    valid = []
    for i in fr:
        lab = read_classes(scene, i)
        hair = np.zeros((H, W), np.float32) if lab is None else (lab == HAIR).astype(np.float32)
        hair = cv2.dilate(hair, np.ones((5, 5), np.uint8))
        valid.append(1.0 - cv2.resize(hair, (w, h), interpolation=cv2.INTER_AREA))
    valid = np.stack(valid)
    sdf = []
    for mk in masks:
        b = (mk > 0.5).astype(np.uint8)
        sdf.append(cv2.distanceTransform(1 - b, cv2.DIST_L2, 5) - cv2.distanceTransform(b, cv2.DIST_L2, 5))
    sdf = np.stack(sdf)
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)  # noqa: E731
    return ClipViews(name, fr, T(scene["K"]), T(scene["R"][fr]), T(scene["t"][fr]), T(masks), T(valid), T(sdf), T(scene["kp"][fr]),
                     (W, H), res)


class SilRenderer:
    """Soft silhouettes with PyTorch3D for a batch of OpenCV cameras at reduced resolution."""

    def __init__(self, faces: torch.Tensor, h: int, w: int, sigma: float = 1e-5, fpp: int = 24):
        from pytorch3d.renderer import (BlendParams, MeshRasterizer, MeshRenderer, RasterizationSettings,
                                        SoftSilhouetteShader)
        self.faces = faces
        self.h, self.w = h, w
        self.blend = BlendParams(sigma=sigma, gamma=1e-4)
        self.settings = RasterizationSettings(image_size=(h, w), blur_radius=math.log(1.0 / 1e-4 - 1.0) * sigma,
                                              faces_per_pixel=fpp, bin_size=None, max_faces_per_bin=60000)
        self._MeshRenderer, self._MeshRasterizer, self._Shader = MeshRenderer, MeshRasterizer, SoftSilhouetteShader

    def __call__(self, verts: torch.Tensor, K: torch.Tensor, R: torch.Tensor, t: torch.Tensor, res: float) -> torch.Tensor:
        """verts (N,3) world, K (3,3) full res, R (B,3,3), t (B,3) -> (B,h,w) alpha."""
        from pytorch3d.structures import Meshes
        from pytorch3d.utils import cameras_from_opencv_projection
        B = R.shape[0]
        Ks = K.clone()
        Ks[:2] *= res
        Ks[0, 2] -= 0.5  # continuous pixel coordinates (MediaPipe / COLMAP) -> OpenCV integer pixel centres
        Ks[1, 2] -= 0.5
        cams = cameras_from_opencv_projection(R, t, Ks.expand(B, 3, 3),
                                              torch.tensor([[self.h, self.w]], device=R.device).expand(B, 2))
        r = self._MeshRenderer(rasterizer=self._MeshRasterizer(cameras=cams, raster_settings=self.settings),
                               shader=self._Shader(blend_params=self.blend))
        mesh = Meshes(verts=[verts] * B, faces=[self.faces] * B)
        return r(mesh)[..., 3]


def uniform_laplacian(faces: np.ndarray, n: int, device) -> torch.Tensor:
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    i = np.r_[e[:, 0], e[:, 1]]
    j = np.r_[e[:, 1], e[:, 0]]
    deg = np.bincount(i, minlength=n).astype(np.float32)
    vals = -1.0 / deg[i]
    idx = np.r_[np.c_[i, j], np.c_[np.arange(n), np.arange(n)]].T
    v = np.r_[vals, np.ones(n, np.float32)]
    return torch.sparse_coo_tensor(torch.as_tensor(idx), torch.as_tensor(v), (n, n)).coalesce().to(device)


class MVBodyFit:
    def __init__(self, model: MHRBody, clips: list[ClipViews], targets_cm: dict, sex: str, cfg: dict | None = None,
                 log=print):
        self.m, self.clips, self.log = model, clips, log
        self.cfg = cfg or {}
        self.sex = sex
        self.dev = model.v_template.device
        self.targets = {k: v / 100.0 for k, v in targets_cm.items()}
        C = len(clips)
        self.shape = torch.zeros(1, model.num_betas, device=self.dev, requires_grad=True)
        self.pose = [torch.zeros(1, model.num_pose, device=self.dev, requires_grad=True) for _ in range(C)]
        self.rot = [torch.zeros(3, device=self.dev, requires_grad=True) for _ in range(C)]
        self.trans = [torch.tensor([0.0, 0.0, 0.10], device=self.dev, requires_grad=True) for _ in range(C)]
        self.logs = [torch.zeros(1, device=self.dev, requires_grad=True) for _ in range(C)]
        self.offsets_raw = None
        self.mp_ids = sorted(MP_MAP)
        self.faces_np = model.faces_np
        self.renderers = {}
        is_arm = model.regions["arm_all"]
        f_ok = ~is_arm[self.faces_np].any(1)
        e = np.concatenate([self.faces_np[f_ok][:, [0, 1]], self.faces_np[f_ok][:, [1, 2]], self.faces_np[f_ok][:, [2, 0]]])
        self.tape_edges = torch.as_tensor(np.unique(np.sort(e, 1), axis=0), device=self.dev)
        self.tape_levels, self.tape_bias = {}, {}
        self.lap = uniform_laplacian(self.faces_np, model.n_verts, self.dev)
        self.history = []
        self.w_dist = float(self.cfg.get("w_dist", 0.02))

    # ------------------------------------------------------------------ geometry
    def offsets(self):
        if self.offsets_raw is None:
            return None
        o = self.m.mirror_avg(self.offsets_raw[None])[0] if self.m.symmetric else self.offsets_raw
        return o[None]

    def rest_measure(self) -> torch.Tensor:
        """Measurement pose (MHR zero pose = A-pose), floor at y = 0."""
        v, _ = self.m(self.shape, self.m.zero_pose(), offsets=self.offsets())
        v = v[0]
        return v - torch.stack([torch.zeros((), device=self.dev), v[:, 1].min(), torch.zeros((), device=self.dev)])

    def posed(self, c: int):
        v, j = self.m(self.shape, self.pose[c], offsets=self.offsets())
        R = _rotvec_to_matrix(self.rot[c])
        s = torch.exp(self.logs[c])
        tr = lambda x: s * (x @ R.T + self.trans[c])  # noqa: E731
        return tr(v[0]), tr(j[0])

    # ------------------------------------------------------------------ losses
    def girth(self, v: torch.Tensor, y: float) -> torch.Tensor:
        from scipy.spatial import ConvexHull
        yy = v[:, 1]
        a, b = yy[self.tape_edges[:, 0]], yy[self.tape_edges[:, 1]]
        cross = ((a - y) * (b - y)) < 0
        i, j = self.tape_edges[cross, 0], self.tape_edges[cross, 1]
        tt = ((y - yy[i]) / (yy[j] - yy[i])).unsqueeze(1)
        p = (v[i] + tt * (v[j] - v[i]))[:, [0, 2]]
        if p.shape[0] < 3:
            return v.new_zeros(())
        # torso loop only: keep the connected band around the body axis (drop separate arm loops by x range)
        hull = ConvexHull(p.detach().cpu().numpy()).vertices
        h = p[torch.as_tensor(hull, device=v.device)]
        return (h - torch.roll(h, -1, 0)).norm(dim=1).sum()

    def refresh_tape(self):
        from . import measure as Mz
        with torch.no_grad():
            vm = self.rest_measure()
        v = vm.cpu().numpy().astype(np.float64)
        res = Mz.measure_body(v, self.faces_np, sex=self.sex)
        for name in ("bust", "waist", "hip"):
            if name not in self.targets:
                continue
            lvl = float(Mz.level_of(res, name))
            self.tape_levels[name] = lvl
            with torch.no_grad():
                g = float(self.girth(vm, lvl))
            self.tape_bias[name] = res[name] / 100.0 - g
        return res

    def loss_tape(self) -> tuple[torch.Tensor, dict]:
        vm = self.rest_measure()
        terms = {}
        if "height" in self.targets:
            terms["height"] = vm[:, 1].max() - self.targets["height"]
        for name, lvl in self.tape_levels.items():
            terms[name] = self.girth(vm, lvl) + self.tape_bias[name] - self.targets[name]
        loss = sum(((d / 0.002) ** 2) for d in terms.values())
        return loss, {k: float(v) * 100 for k, v in terms.items()}

    def loss_kp(self, c: int, sel: torch.Tensor, verts, joints) -> torch.Tensor:
        cv = self.clips[c]
        P, w, ids = self.m.mp_keypoints(verts[None], joints[None], self.mp_ids)
        X = P[0]  # (K,3)
        R, t = cv.R[sel], cv.t[sel]
        xc = torch.einsum("bij,kj->bki", R, X) + t[:, None]
        z = xc[..., 2].clamp_min(1e-3)
        u = cv.K[0, 0] * xc[..., 0] / z + cv.K[0, 2]
        v = cv.K[1, 1] * xc[..., 1] / z + cv.K[1, 2]
        obs = cv.kp[sel][:, ids]
        vis = obs[..., 2]
        wt = w[None] * (vis > 0.6).float() * vis
        d = torch.sqrt((u - obs[..., 0]) ** 2 + (v - obs[..., 1]) ** 2 + 1e-6)
        H = cv.size[1]
        return (wt * huber(d / (0.01 * H), 1.0)).sum() / wt.sum().clamp_min(1.0)

    def loss_sil(self, c: int, sel: torch.Tensor, verts) -> torch.Tensor:
        cv = self.clips[c]
        h, w = cv.mask.shape[1:]
        key = (h, w)
        if key not in self.renderers:
            self.renderers[key] = SilRenderer(self.m.faces, h, w)
        a = self.renderers[key](verts, cv.K, cv.R[sel], cv.t[sel], cv.res)
        m = cv.mask[sel]
        val = cv.valid[sel]
        inter = (a * m * val).sum((1, 2))
        union = ((a + m - a * m) * val).sum((1, 2)).clamp_min(1.0)
        iou = (1.0 - inter / union).mean()
        # distance-weighted: model pixels outside the person cost their distance to the outline, uncovered person
        # pixels their depth inside it (pixels of the render resolution, normalised by the outline length)
        d = cv.sdf[sel]
        per = (m * val).sum((1, 2)).sqrt().clamp_min(1.0)
        dist = ((a * torch.relu(d) + (1 - a) * m * torch.relu(-d)) * val).sum((1, 2)) / per
        self._last_dist = float(dist.mean())
        return iou + self.w_dist * dist.mean()

    def loss_prior(self, c: int) -> torch.Tensor:
        return (self.m.pose_prior_w * self.pose[c][0] ** 2).sum()

    def loss_limits(self) -> torch.Tensor:
        """MHR joint / scale limits, (excess in radians)^2 * 1e4: 0.01 rad over the limit costs 1."""
        out = self.m.limit_penalty(shape=self.shape)
        for p in self.pose:
            out = out + self.m.limit_penalty(pose=p)
        return out * 1e4

    def loss_floor(self, verts) -> torch.Tensor:
        return (verts[:, 1].min() / 0.01) ** 2

    def loss_offsets(self) -> torch.Tensor:
        o = self.offsets()[0]
        lap = torch.sparse.mm(self.lap, o)
        return (lap ** 2).sum() / 1e-6 / o.shape[0] + (o ** 2).sum() / 1e-4 / o.shape[0]

    # ------------------------------------------------------------------ optimisation
    def _batches(self, n_per_clip: int, gen: torch.Generator):
        out = []
        for cv in self.clips:
            F = cv.R.shape[0]
            k = min(n_per_clip, F)
            out.append(torch.randperm(F, generator=gen)[:k].to(self.dev))
        return out

    def stage(self, name: str, iters: int, params: list, lr: float, w: dict, n_per_clip: int = 4, seed: int = 0,
              tape_every: int = 100):
        opt = torch.optim.Adam(params, lr=lr)
        gen = torch.Generator().manual_seed(seed)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr * 0.1)
        t0 = time.time()
        for it in range(iters):
            if w.get("tape", 0) and (it % tape_every == 0):
                self.refresh_tape()
            opt.zero_grad(set_to_none=True)
            sel = self._batches(n_per_clip, gen)
            tot = 0.0
            parts = {"kp": 0.0, "sil": 0.0, "prior": 0.0, "floor": 0.0}
            for c in range(len(self.clips)):
                v, j = self.posed(c)
                lk = self.loss_kp(c, sel[c], v, j)
                tot = tot + w.get("kp", 0) * lk
                parts["kp"] += float(lk)
                if w.get("sil", 0):
                    ls = self.loss_sil(c, sel[c], v)
                    tot = tot + w["sil"] * ls
                    parts["sil"] += float(ls)
                lp = self.loss_prior(c)
                tot = tot + w.get("prior", 1e-3) * lp
                parts["prior"] += float(lp)
                lf = self.loss_floor(v)
                tot = tot + w.get("floor", 0.1) * lf
                parts["floor"] += float(lf)
            tot = tot + w.get("shape", 1e-3) * (self.shape[0, :45] ** 2).sum()
            tot = tot + w.get("limits", 1.0) * self.loss_limits()
            tape = {}
            if w.get("tape", 0):
                lt, tape = self.loss_tape()
                tot = tot + w["tape"] * lt
            if self.offsets_raw is not None and w.get("off_reg", 0):
                tot = tot + w["off_reg"] * self.loss_offsets()
            tot.backward()
            opt.step()
            sched.step()
            if it % 50 == 0 or it == iters - 1:
                C = len(self.clips)
                msg = (f"    {name} {it:4d}: всего {float(tot):.3f}, точки {parts['kp'] / C:.3f}, "
                       f"силуэт {parts['sil'] / C:.4f}")
                if tape:
                    msg += ", лента " + " ".join(f"{k} {v:+.2f}" for k, v in tape.items())
                self.log(msg)
                self.history.append({"stage": name, "it": it, "total": float(tot), **{k: v / C for k, v in parts.items()},
                                     **{f"tape_{k}": v for k, v in tape.items()}})
        self.log(f"    {name}: {time.time() - t0:.0f} с")

    def init_height(self):
        """Bone lengths so that the zero-pose height equals the tape height (spine/legs share the change)."""
        with torch.no_grad():
            h = float(self.rest_measure()[:, 1].max())
            dh = self.targets.get("height", h) - h
            names = self.m.scale_names
            # +0.1 on a length parameter adds ~1 cm (MHR length offsets are in decimetres)
            for n, share in (("scale_spine_length", 0.35), ("scale_uplegs", 0.3), ("scale_lowlegs", 0.3),
                             ("scale_neck_length", 0.05)):
                self.shape[0, 45 + names.index(n)] += share * dh * 10.0

    def fit(self, stages: list[dict] | None = None):
        self.init_height()
        all_pose = self.pose + self.rot + self.trans + self.logs
        stages = stages or [
            {"name": "размещение", "iters": 200, "params": self.rot + self.trans + self.logs, "lr": 0.02,
             "w": {"kp": 1.0}},
            {"name": "поза", "iters": 300, "params": all_pose, "lr": 0.01, "w": {"kp": 1.0, "prior": 1e-3}},
            {"name": "форма", "iters": 500, "params": all_pose + [self.shape], "lr": 0.01,
             "w": {"kp": 0.3, "sil": 10.0, "tape": 1e-3, "prior": 1e-3, "shape": 1e-3}},
        ]
        for st in stages:
            self.stage(st["name"], st["iters"], st["params"], st["lr"], st["w"], n_per_clip=st.get("n", 4))

    def fit_relief(self, iters: int = 400, lr: float = 0.001, w_off: float = 1.0):
        """Symmetric smooth per-vertex offsets so the surface follows the person's outline in every view."""
        self.enable_offsets()
        params = [self.offsets_raw] + self.pose + self.rot + self.trans + self.logs + [self.shape]
        self.stage("рельеф", iters, params, lr, {"kp": 0.3, "sil": 10.0, "tape": 1e-3, "prior": 1e-3, "shape": 1e-3,
                                                 "off_reg": w_off}, n_per_clip=3)

    def enforce_tape(self, tol_cm: float = 0.15, rounds: int = 6, iters: int = 100, w0: float = 0.05,
                     with_offsets: bool = True) -> dict:
        """Hard tape targets: the silhouette/point fit continues while the tape weight grows x4 per round and the
        tape levels are re-measured every 10 iterations, until every target is within tol_cm by the full
        measure.measure_body (the same function that reports the result)."""
        params = [self.shape] + self.pose + self.rot + self.trans + self.logs
        if with_offsets and self.offsets_raw is not None:
            params = [self.offsets_raw] + params
        w, res = w0, self.refresh_tape()
        for r in range(rounds):
            err = {k: res[k] - self.targets[k] * 100 for k in ("height", "bust", "waist", "hip") if k in self.targets}
            self.log("    мерки, раунд %d: " % r + " ".join(f"{k} {v:+.2f}" for k, v in err.items()) + f" (вес {w:g})")
            if max(abs(v) for v in err.values()) <= tol_cm:
                break
            self.stage(f"мерки{r}", iters, params, 0.002, {"kp": 0.3, "sil": 10.0, "tape": w, "prior": 1e-3,
                                                         "shape": 1e-3, "off_reg": 1.0}, n_per_clip=3, tape_every=10,
                       seed=100 + r)
            w *= 4.0
            res = self.refresh_tape()
        err = {k: res[k] - self.targets[k] * 100 for k in ("height", "bust", "waist", "hip") if k in self.targets}
        self.log("    мерки, итог: " + " ".join(f"{k} {v:+.2f}" for k, v in err.items()))
        return res

    def load_state(self, st: dict):
        with torch.no_grad():
            self.shape.copy_(torch.as_tensor(st["shape"], device=self.dev))
            for dst, key in ((self.pose, "pose"), (self.rot, "rot"), (self.trans, "trans"), (self.logs, "logs")):
                for d, x in zip(dst, st[key]):
                    d.copy_(torch.as_tensor(x, device=self.dev))
        if st.get("offsets") is not None:
            self.offsets_raw = torch.as_tensor(st["offsets"], device=self.dev).clone().requires_grad_(True)
        self.history = list(st.get("history", []))

    def enable_offsets(self):
        self.offsets_raw = torch.zeros(self.m.n_verts, 3, device=self.dev, requires_grad=True)

    def state(self) -> dict:
        return {"shape": self.shape.detach().cpu().numpy(), "pose": [p.detach().cpu().numpy() for p in self.pose],
                "rot": [r.detach().cpu().numpy() for r in self.rot], "trans": [t.detach().cpu().numpy() for t in self.trans],
                "logs": [s.detach().cpu().numpy() for s in self.logs],
                "offsets": None if self.offsets_raw is None else self.offsets()[0].detach().cpu().numpy(),
                "clips": [c.name for c in self.clips], "history": self.history}
