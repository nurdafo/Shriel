"""MHR (Meta Momentum Human Rig, Apache-2.0) as the body model of the pipeline.

Pure-PyTorch runtime from `third_party/MHR` (no PyMomentum), converted LOD-1 assets in `models/mhr/assets`.
Conventions of this module (same as the rest of the pipeline): metres, Y up, the person faces +Z, the person's left
is +X. MHR itself works in centimetres; the conversion happens here only.

Parameters
  shape  (1, S)  identity blend shapes (45: 20 body, 20 head, 5 hands) + body proportion scales + the six
                 "flexible" length parameters. Everything that is the same person in every frame.
  pose   (B, P)  joint angles of the body (spine, neck, head, clavicles, arms, wrists, legs, feet). Root and fingers
                 are kept at zero: the camera carries the global placement, the hands stay relaxed.
  expr   (B, 72) facial expression blend shapes (FACS-like, artist sculpted).
  offsets (B|1, N, 3) free per-vertex displacement of the rest shape (metres).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
_MHR_SRC = ROOT / "third_party" / "MHR"

N_IDENTITY = 45
N_EXPR = 72
# body proportion scales used as shape (finger scales stay at zero)
SCALE_PARAMS = ["scale_eye_width", "scale_eye_height", "scale_eye_depth", "scale_spine_length", "scale_neck_length",
                "scale_shoulder_width", "scale_uparms", "scale_lowarms", "scale_r_hands", "scale_l_hands",
                "scale_hip_width", "scale_hip_height", "scale_hip_depth", "scale_uplegs", "scale_lowlegs",
                "scale_knee_knock", "scale_ankle_height", "scale_foot_length"]
FLEX_PARAMS = ["spine_length_flexible", "neck_length_flexible", "shoulder_width_flexible", "arm_length_flexible",
               "hip_width_flexible", "leg_length_flexible"]
FINGERS = ("thumb", "index", "middle", "ring", "pinky")

# MediaPipe pose (33) -> ("j", joint name) or ("v", named surface vertex), weight
MP_MAP = {
    0: ("v", "nose", 1.0), 2: ("j", "l_eye", 1.0), 5: ("j", "r_eye", 1.0), 7: ("v", "l_ear", 0.6), 8: ("v", "r_ear", 0.6),
    11: ("j", "l_uparm", 1.0), 12: ("j", "r_uparm", 1.0), 13: ("j", "l_lowarm", 1.0), 14: ("j", "r_lowarm", 1.0),
    15: ("j", "l_wrist", 1.0), 16: ("j", "r_wrist", 1.0), 23: ("j", "l_upleg", 0.6), 24: ("j", "r_upleg", 0.6),
    25: ("j", "l_lowleg", 1.0), 26: ("j", "r_lowleg", 1.0), 27: ("j", "l_foot", 1.0), 28: ("j", "r_foot", 1.0),
    29: ("v", "l_heel", 0.6), 30: ("v", "r_heel", 0.6), 31: ("v", "l_toe", 0.6), 32: ("v", "r_toe", 0.6),
}


def _import_mhr():
    if str(_MHR_SRC) not in sys.path:
        sys.path.insert(0, str(_MHR_SRC))
    from mhr import MHR  # noqa: WPS433
    return MHR


def _region_of(name: str) -> str:
    n = name
    if any(f in n for f in FINGERS) or "wrist" in n:
        return "hand"
    if "eye" in n:
        return "eye"
    if any(k in n for k in ("jaw", "teeth", "tongue")):
        return "jaw"
    if "head" in n:
        return "head"
    if "neck" in n:
        return "neck"
    if "clavicle" in n:
        return "clavicle"
    if "uparm" in n or "lowarm" in n:
        return "arm"
    if any(k in n for k in ("foot", "talocrural", "subtalar", "transversetarsal", "ball")):
        return "foot"
    if "upleg" in n or "lowleg" in n:
        return "leg"
    if "spine" in n or n in ("root", "body_world"):
        return "torso"
    return "torso"


class MHRBody(torch.nn.Module):
    def __init__(self, assets: str | Path | None = None, device="cuda", symmetric: bool = True,
                 pose_correctives: bool = True):
        super().__init__()
        MHR = _import_mhr()
        assets = Path(assets) if assets else ROOT / "models" / "mhr" / "assets"
        self.mhr = MHR.from_files(folder=assets, device=device, lod=1, wants_pose_correctives=pose_correctives)
        for p in self.mhr.parameters():
            p.requires_grad_(False)
        ch = self.mhr.character_torch
        self.ch = ch
        names = list(ch.parameter_transform.parameter_names)
        self.param_names = names
        idx = {n: i for i, n in enumerate(names)}
        # MHR joint limits; parameters with a zero range are switched off in the standard rig (the "flexible"
        # spine/foot joints, eye/hip-depth/knee-knock scales) and are never optimised here
        lim = ch.parameter_limits
        lo_all = np.full(len(names), -np.inf, np.float32)
        hi_all = np.full(len(names), np.inf, np.float32)
        li = lim.minmax_parameter_index.cpu().numpy()
        lo_all[li] = lim.minmax_min.cpu().numpy()
        hi_all[li] = lim.minmax_max.cpu().numpy()
        active = ~((lo_all == 0) & (hi_all == 0))
        pose_mask = ch.parameter_transform.pose_parameters.cpu().numpy().astype(bool)
        pose_names = [n for n, p in zip(names, pose_mask) if p]
        body_pose = [n for n in pose_names if not n.startswith("root_") and n not in FLEX_PARAMS
                     and not any(f in n for f in FINGERS) and active[idx[n]]]
        self.pose_names = body_pose
        self.scale_names = [n for n in SCALE_PARAMS + FLEX_PARAMS if active[idx[n]]]
        self.register_buffer("pose_lo", torch.as_tensor(lo_all[[idx[n] for n in body_pose]]))
        self.register_buffer("pose_hi", torch.as_tensor(hi_all[[idx[n] for n in body_pose]]))
        self.register_buffer("scale_lo", torch.as_tensor(lo_all[[idx[n] for n in self.scale_names]]))
        self.register_buffer("scale_hi", torch.as_tensor(hi_all[[idx[n] for n in self.scale_names]]))
        self.register_buffer("pose_idx", torch.as_tensor([idx[n] for n in body_pose], dtype=torch.long))
        self.register_buffer("scale_idx", torch.as_tensor([idx[n] for n in self.scale_names], dtype=torch.long))
        self.n_model = 204
        self.n_pad = len(names) - self.n_model
        self.num_betas = N_IDENTITY + len(self.scale_names)
        self.num_pose = len(body_pose)
        self.symmetric = bool(symmetric)
        base = ch.blend_shape.base_shape.detach().cpu().numpy().astype(np.float64) / 100.0
        self.faces_np = ch.mesh.faces.cpu().numpy().astype(np.int64)
        self.register_buffer("faces", torch.as_tensor(self.faces_np))
        self.register_buffer("v_template", torch.as_tensor(base, dtype=torch.float32))
        self.n_verts = base.shape[0]
        self.joint_names = list(ch.skeleton.joint_names)
        self.jidx = {n: i for i, n in enumerate(self.joint_names)}
        # mirror twin of every vertex (the template is symmetric about x = 0 to ~0.5 mm)
        from scipy.spatial import cKDTree
        d, mir = cKDTree(base).query(base * np.array([-1.0, 1.0, 1.0]))
        self.mirror_err_m = float(d.max())
        self.register_buffer("mirror", torch.as_tensor(mir.astype(np.int64)))
        self.register_buffer("flip_x", torch.tensor([-1.0, 1.0, 1.0]))
        # dominant skinning joint -> region label per vertex
        si = ch.linear_blend_skinning.skin_indices.cpu().numpy()
        sw = ch.linear_blend_skinning.skin_weights.cpu().numpy()
        dom = si[np.arange(len(si)), sw.argmax(1)]
        self.dominant_joint = dom
        self.region = np.array([_region_of(self.joint_names[j]) for j in dom])
        self.regions = {r: self.region == r for r in np.unique(self.region)}
        self.regions["head_all"] = np.isin(self.region, ["head", "jaw", "eye"])
        self.regions["arm_all"] = np.isin(self.region, ["arm", "hand"])
        self.named_vertices = self._named_vertices(base)
        self.uv = ch.mesh.texcoords.cpu().numpy()
        self.uv_faces = ch.mesh.texcoord_faces.cpu().numpy().astype(np.int64)
        # pose prior weights: stiff spine/neck/clavicle/wrist/feet, free shoulders/elbows/hips/knees
        w = np.ones(self.num_pose, np.float32)
        for i, n in enumerate(body_pose):
            if n.startswith(("spine", "l_clavicle", "r_clavicle")):
                w[i] = 4.0
            if n.startswith(("neck", "head")):  # head posture comes from the face points, not from silhouettes
                w[i] = 30.0
            if "wrist" in n or "foot" in n or "ball" in n or "subtalar" in n or "talocrural" in n or "twist" in n:
                w[i] = 3.0
        self.register_buffer("pose_prior_w", torch.as_tensor(w))
        self.to(device)

    # ------------------------------------------------------------------ helpers
    def _named_vertices(self, v: np.ndarray) -> dict:
        r = self.region
        out = {}
        head = np.where(np.isin(r, ["head", "jaw"]))[0]
        # joints of the rest skeleton (metres); called before self.to(device), so take the device of the MHR assets
        dev = self.ch.blend_shape.base_shape.device
        with torch.no_grad():
            _, sk = self.mhr(torch.zeros(1, N_IDENTITY, device=dev), torch.zeros(1, 204, device=dev), None)
        J = sk[0, :, :3].cpu().numpy() / 100.0
        self.rest_joints = J
        ey = J[self.jidx["l_eye"], 1]
        hv = v[head]
        near = head[(np.abs(hv[:, 0]) < 0.012) & (hv[:, 1] < ey) & (hv[:, 1] > ey - 0.07)]
        out["nose"] = int(near[np.argmax(v[near, 2])])
        for side, sgn in (("l", 1.0), ("r", -1.0)):
            # MediaPipe's ear point sits at the tragus / concha: about eye height, ~1.5 cm inside the outer helix
            band = head[(np.abs(v[head, 1] - ey) < 0.02) & (np.abs(v[head, 2] - J[self.jidx["c_head"], 2]) < 0.04)]
            xo = float((sgn * v[band, 0]).max())
            target = np.array([sgn * (xo - 0.015), ey, J[self.jidx["c_head"], 2]])
            out[f"{side}_ear"] = int(band[np.argmin(np.linalg.norm(v[band] - target, axis=1))])
            foot = np.where((r == "foot") & (sgn * v[:, 0] > 0))[0]
            low = foot[v[foot, 1] < v[foot, 1].min() + 0.02]
            out[f"{side}_heel"] = int(low[np.argmin(v[low, 2])])
            out[f"{side}_toe"] = int(low[np.argmax(v[low, 2])])
        return out

    def mirror_avg(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * (x + x[..., self.mirror, :] * self.flip_x)

    def mirror_mesh(self, v: torch.Tensor) -> torch.Tensor:
        c = 0.5 * (v[:, 0] + v[self.mirror, 0]).mean()
        shift = torch.stack([c, torch.zeros_like(c), torch.zeros_like(c)])
        w = v - shift
        return 0.5 * (w + w[self.mirror] * self.flip_x) + shift

    def zero_shape(self) -> torch.Tensor:
        return torch.zeros(1, self.num_betas, device=self.v_template.device)

    def zero_pose(self, n: int = 1) -> torch.Tensor:
        return torch.zeros(n, self.num_pose, device=self.v_template.device)

    def limit_penalty(self, shape: torch.Tensor | None = None, pose: torch.Tensor | None = None) -> torch.Tensor:
        """Squared excess over MHR's joint and scale limits (radians / scale units)."""
        out = self.v_template.new_zeros(())
        if pose is not None:
            out = out + (torch.relu(self.pose_lo - pose) ** 2 + torch.relu(pose - self.pose_hi) ** 2).sum()
        if shape is not None:
            sc = shape[:, N_IDENTITY:]
            out = out + (torch.relu(self.scale_lo - sc) ** 2 + torch.relu(sc - self.scale_hi) ** 2).sum()
        return out

    def pose_param(self, pose: torch.Tensor, name: str) -> torch.Tensor:
        return pose[:, self.pose_names.index(name)]

    def set_pose(self, pose: torch.Tensor, **values) -> torch.Tensor:
        pose = pose.clone()
        for k, v in values.items():
            pose[:, self.pose_names.index(k)] = v
        return pose

    # ------------------------------------------------------------------ forward
    def model_params(self, shape: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
        B = pose.shape[0]
        mp = torch.zeros(B, self.n_model + self.n_pad, device=pose.device, dtype=pose.dtype)
        mp = mp.index_copy(1, self.pose_idx, pose)
        sc = shape[:, N_IDENTITY:].expand(B, -1)
        if self.symmetric:  # one hand scale for both hands
            i_r, i_l = self.scale_names.index("scale_r_hands"), self.scale_names.index("scale_l_hands")
            hand = 0.5 * (sc[:, i_r] + sc[:, i_l])
            sc = sc.clone()
            sc[:, i_r] = hand
            sc[:, i_l] = hand
        mp = mp.index_copy(1, self.scale_idx, sc)
        return mp

    def shaped(self, shape: torch.Tensor, expr: torch.Tensor | None = None, offsets: torch.Tensor | None = None):
        """Rest-shape vertices (B,N,3) in metres (zero pose, zero scales)."""
        ident = shape[:, :N_IDENTITY]
        e = expr if expr is not None else torch.zeros(ident.shape[0], N_EXPR, device=ident.device)
        rest = self.ch.blend_shape(torch.cat([ident, e.expand(ident.shape[0], -1)], 1)) / 100.0
        return rest if offsets is None else rest + offsets

    def forward(self, shape: torch.Tensor, pose: torch.Tensor, expr: torch.Tensor | None = None,
                offsets: torch.Tensor | None = None, transl: torch.Tensor | None = None, correctives: bool = True):
        """Returns posed vertices (B,N,3) and joint positions (B,127,3), metres."""
        B = pose.shape[0]
        ident = shape[:, :N_IDENTITY].expand(B, -1)
        e = torch.zeros(B, N_EXPR, device=pose.device) if expr is None else expr.expand(B, -1)
        rest = self.ch.blend_shape(torch.cat([ident, e], 1))  # cm
        if offsets is not None:
            rest = rest + 100.0 * offsets
        jp = self.ch.model_parameters_to_joint_parameters(self.model_params(shape, pose))
        sk = self.ch.joint_parameters_to_skeleton_state(jp)
        if correctives and self.mhr.pose_correctives_model is not None:
            rest = rest + self.mhr.pose_correctives_model(jp)
        v = self.ch.skin_points(skel_state=sk, rest_vertex_positions=rest) / 100.0
        j = sk[..., :3] / 100.0
        if transl is not None:
            v = v + transl[:, None]
            j = j + transl[:, None]
        return v, j

    # ------------------------------------------------------------------ keypoints
    def mp_keypoints(self, verts: torch.Tensor, joints: torch.Tensor, ids=None):
        """3D points matching MediaPipe pose landmarks `ids` (default: all mapped). Returns (B,K,3), weights (K,)."""
        ids = sorted(MP_MAP) if ids is None else ids
        pts, w = [], []
        for i in ids:
            kind, name, wt = MP_MAP[i]
            pts.append(joints[:, self.jidx[name]] if kind == "j" else verts[:, self.named_vertices[name]])
            w.append(wt)
        return torch.stack(pts, 1), torch.as_tensor(w, device=verts.device), ids


def symmetry_report(model: MHRBody) -> dict:
    """How symmetric the identity and expression blend shapes are (max mirror error, metres)."""
    sv = model.ch.blend_shape.shape_vectors.detach().cpu().numpy() / 100.0  # (K,N,3)
    mir = model.mirror.cpu().numpy()
    flip = np.array([-1.0, 1.0, 1.0])
    errs = np.abs(sv - sv[:, mir] * flip).max(axis=(1, 2))
    return {"template_mirror_max_m": model.mirror_err_m, "identity_max_m": float(errs[:N_IDENTITY].max()),
            "identity_per_component_m": errs[:N_IDENTITY].round(5).tolist()}
