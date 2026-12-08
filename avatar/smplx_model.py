"""Minimal SMPL-X forward model in PyTorch (no `smplx` package, no pickle).

Coordinates: metres, Y up, the person faces +Z, the person's left is +X.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

NUM_BODY_JOINTS = 21
NUM_JOINTS = 55
NUM_SHAPE_DIRS = 300

# Joint indices
J = dict(
    pelvis=0, l_hip=1, r_hip=2, spine1=3, l_knee=4, r_knee=5, spine2=6, l_ankle=7, r_ankle=8,
    spine3=9, l_foot=10, r_foot=11, neck=12, l_collar=13, r_collar=14, head=15,
    l_shoulder=16, r_shoulder=17, l_elbow=18, r_elbow=19, l_wrist=20, r_wrist=21,
    jaw=22, l_eye=23, r_eye=24,
)

# Surface vertices used as extra keypoints (same ids as the public smplx vertex table)
VERT = dict(
    nose=9120, r_eye=9929, l_eye=9448, r_ear=616, l_ear=6,
    l_bigtoe=5770, l_smalltoe=5780, l_heel=8846,
    r_bigtoe=8463, r_smalltoe=8474, r_heel=8635,
)


def rodrigues(aa: torch.Tensor) -> torch.Tensor:
    """Axis-angle (...,3) -> rotation matrices (...,3,3)."""
    angle = torch.sqrt((aa * aa).sum(-1, keepdim=True) + 1e-12)
    axis = aa / angle
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    K = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(aa.shape[:-1] + (3, 3))
    eye = torch.eye(3, dtype=aa.dtype, device=aa.device).expand(K.shape)
    s = torch.sin(angle)[..., None]
    c = torch.cos(angle)[..., None]
    return eye + s * K + (1 - c) * (K @ K)


class SMPLX(torch.nn.Module):
    def __init__(self, model_path: str | Path, num_betas: int = 20, num_expr: int = 10, dtype=torch.float32,
                 symmetric: bool = True):
        super().__init__()
        z = np.load(str(model_path), allow_pickle=False)
        self.num_betas = num_betas
        self.num_expr = num_expr
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=dtype)
        self.register_buffer("v_template", t(z["v_template"]))
        sd = z["shapedirs"]
        self.register_buffer("shapedirs", t(sd[:, :, :num_betas]))
        self.register_buffer("exprdirs", t(sd[:, :, NUM_SHAPE_DIRS:NUM_SHAPE_DIRS + num_expr]))
        self.register_buffer("posedirs", t(z["posedirs"]).reshape(-1, 486))  # (N*3, 486)
        self.register_buffer("J_regressor", t(z["J_regressor"]))
        self.register_buffer("weights", t(z["weights"]))
        self.register_buffer("faces", torch.as_tensor(z["f"].astype(np.int64)))
        parents = z["kintree_table"][0].astype(np.int64)
        parents[0] = -1
        self.parents = parents.tolist()
        self.register_buffer("hand_mean_l", t(z["hands_meanl"]))
        self.register_buffer("hand_mean_r", t(z["hands_meanr"]))
        self.register_buffer("lmk_faces_idx", torch.as_tensor(z["lmk_faces_idx"].astype(np.int64)))
        self.register_buffer("lmk_bary", t(z["lmk_bary_coords"]))
        self.n_verts = self.v_template.shape[0]
        # left-right twin of every vertex (the template is mirror-symmetric about x = 0 to within 0.02 mm)
        from scipy.spatial import cKDTree
        vt = np.asarray(z["v_template"], np.float64)
        self.register_buffer("mirror", torch.as_tensor(cKDTree(vt).query(vt * np.array([-1.0, 1.0, 1.0]))[1].astype(np.int64)))
        self.register_buffer("flip_x", t([-1.0, 1.0, 1.0]))
        self.symmetric = bool(symmetric)
        if self.symmetric:  # the learned shape and expression directions are only roughly symmetric: make them exact
            for name in ("shapedirs", "exprdirs"):
                d = getattr(self, name)
                setattr(self, name, 0.5 * (d + d[self.mirror] * self.flip_x[None, :, None]))

    def mirror_avg(self, x: torch.Tensor) -> torch.Tensor:
        """Mirror-symmetric part of a per-vertex vector field (..., N, 3) defined in the rest pose."""
        return 0.5 * (x + x[..., self.mirror, :] * self.flip_x)

    def mirror_mesh(self, v: torch.Tensor) -> torch.Tensor:
        """(N,3) vertices of a mirror-symmetric pose -> the exactly symmetric mesh closest to them."""
        c = 0.5 * (v[:, 0] + v[self.mirror, 0]).mean()
        shift = torch.stack([c, torch.zeros_like(c), torch.zeros_like(c)])
        w = v - shift
        return 0.5 * (w + w[self.mirror] * self.flip_x) + shift

    # ------------------------------------------------------------------
    def shaped(self, betas: torch.Tensor, expr: torch.Tensor | None = None,
               offsets: torch.Tensor | None = None) -> torch.Tensor:
        """Rest-pose vertices for betas (B,nb) -> (B,N,3)."""
        v = self.v_template[None] + torch.einsum("nkb,ib->ink", self.shapedirs, betas)
        if expr is not None:
            v = v + torch.einsum("nkb,ib->ink", self.exprdirs, expr)
        if offsets is not None:
            v = v + offsets
        return v

    def full_pose(self, body_pose: torch.Tensor, global_orient: torch.Tensor | None = None,
                  jaw: torch.Tensor | None = None, hands: torch.Tensor | None = None) -> torch.Tensor:
        """Assemble (B,55,3) axis-angle pose. Hands default to the relaxed mean pose."""
        B = body_pose.shape[0]
        dev, dt = body_pose.device, body_pose.dtype
        go = torch.zeros(B, 1, 3, device=dev, dtype=dt) if global_orient is None else global_orient.reshape(B, 1, 3)
        jw = torch.zeros(B, 3, 3, device=dev, dtype=dt)
        if jaw is not None:
            jw[:, 0] = jaw
        if hands is None:
            lh = self.hand_mean_l.reshape(1, 15, 3).expand(B, -1, -1)
            rh = self.hand_mean_r.reshape(1, 15, 3).expand(B, -1, -1)
        else:
            lh, rh = hands[:, :15], hands[:, 15:]
        return torch.cat([go, body_pose.reshape(B, NUM_BODY_JOINTS, 3), jw, lh, rh], 1)

    def forward(self, betas: torch.Tensor, body_pose: torch.Tensor, global_orient: torch.Tensor | None = None,
                transl: torch.Tensor | None = None, expr: torch.Tensor | None = None,
                offsets: torch.Tensor | None = None, jaw: torch.Tensor | None = None,
                pose_corrective: bool = True):
        """Returns (vertices (B,N,3), joints (B,55,3)). `betas` may be (1,nb) and is broadcast."""
        B = body_pose.shape[0]
        if betas.shape[0] == 1 and B > 1:
            betas = betas.expand(B, -1)
        if expr is not None and expr.shape[0] == 1 and B > 1:
            expr = expr.expand(B, -1)
        v_shaped = self.shaped(betas, expr, offsets)
        joints = torch.einsum("jn,bnk->bjk", self.J_regressor, v_shaped)
        pose = self.full_pose(body_pose, global_orient, jaw)
        R = rodrigues(pose)  # (B,55,3,3)
        if pose_corrective:
            eye = torch.eye(3, device=R.device, dtype=R.dtype)
            feat = (R[:, 1:] - eye).reshape(B, -1)
            v_posed = v_shaped + (feat @ self.posedirs.T).reshape(B, -1, 3)
        else:
            v_posed = v_shaped
        # kinematic chain
        rel = joints.clone()
        par = torch.as_tensor(self.parents[1:], device=joints.device)
        rel[:, 1:] = joints[:, 1:] - joints[:, par]
        T = torch.zeros(B, NUM_JOINTS, 4, 4, device=R.device, dtype=R.dtype)
        T[:, :, :3, :3] = R
        T[:, :, :3, 3] = rel
        T[:, :, 3, 3] = 1.0
        chain = [T[:, 0]]
        for i in range(1, NUM_JOINTS):
            chain.append(chain[self.parents[i]] @ T[:, i])
        G = torch.stack(chain, 1)  # (B,55,4,4)
        posed_joints = G[:, :, :3, 3]
        # remove rest joint location
        jh = torch.cat([joints, torch.zeros_like(joints[..., :1])], -1)[..., None]
        A = G - torch.nn.functional.pad(G @ jh, (3, 0))
        Tv = torch.einsum("nj,bjrc->bnrc", self.weights, A)
        vh = torch.cat([v_posed, torch.ones_like(v_posed[..., :1])], -1)
        verts = torch.einsum("bnrc,bnc->bnr", Tv, vh)[..., :3]
        if transl is not None:
            verts = verts + transl[:, None]
            posed_joints = posed_joints + transl[:, None]
        return verts, posed_joints

    # ------------------------------------------------------------------
    def part_labels(self) -> np.ndarray:
        """Dominant skinning joint per vertex (N,)."""
        return self.weights.argmax(1).cpu().numpy()

    def face_landmarks(self, verts: torch.Tensor) -> torch.Tensor:
        """51 static facial landmarks (the 68-point set without the jaw contour)."""
        tri = self.faces[self.lmk_faces_idx]  # (51,3)
        pts = verts[:, tri]  # (B,51,3,3)
        return (pts * self.lmk_bary[None, :, :, None]).sum(2)


def vertex_adjacency(faces: np.ndarray, n: int):
    """Uniform Laplacian as a sparse torch matrix L = I - D^-1 A."""
    import scipy.sparse as sp
    i = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
    j = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    L = sp.eye(n) - sp.diags(1.0 / np.maximum(deg, 1)) @ A
    L = L.tocoo()
    return torch.sparse_coo_tensor(np.vstack([L.row, L.col]), L.data.astype(np.float32), (n, n)).coalesce()
