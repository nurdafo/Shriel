"""FLAME 2023 Open (MPI-IS, CC-BY-4.0; attribution: Li et al., SIGGRAPH Asia 2017) in plain PyTorch.

Used as a head-shape prior and as the common space for FLAME-based comparison methods (MICA, DECA, VHAP); the avatar
itself stays on the MHR mesh. The .pkl stores chumpy objects only for unused metadata, so it is read without chumpy.

Files: models/flame/flame2023_Open.pkl (5023 vertices, 300 shape + 100 expression components, 5 joints),
       models/flame/FLAME_masks.pkl (face, ears, scalp, neck, lips, eyes, ...),
       models/flame/mp_embedding/mediapipe_landmark_embedding.npz (105 MediaPipe points as barycentric coordinates).
Units: metres, Y up, +Z front (FLAME convention).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "models" / "flame"
N_SHAPE, N_EXPR = 300, 100
JOINTS = ["global", "neck", "jaw", "eye_l", "eye_r"]


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, st):
        self.__dict__.update(st if isinstance(st, dict) else {"state": st})


class _Unpickler(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod.startswith("chumpy"):
            return _Stub
        return super().find_class(mod, name)


def load_pkl(path: Path) -> dict:
    with open(path, "rb") as f:
        return _Unpickler(f, encoding="latin1").load()


def masks(path: Path = DIR / "FLAME_masks.pkl") -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        return {k: np.asarray(v, np.int64) for k, v in pickle.load(f, encoding="latin1").items()}


def mediapipe_embedding(path: Path = DIR / "mp_embedding" / "mediapipe_landmark_embedding.npz") -> dict:
    """MediaPipe landmark index -> FLAME face + barycentric coordinates (105 points)."""
    z = np.load(path)
    return {"mp_idx": z["landmark_indices"].astype(np.int64), "face": z["lmk_face_idx"].astype(np.int64),
            "bary": z["lmk_b_coords"].astype(np.float32)}


def _rodrigues(aa: torch.Tensor) -> torch.Tensor:
    angle = aa.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = aa / angle
    K = torch.zeros(*aa.shape[:-1], 3, 3, dtype=aa.dtype, device=aa.device)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
    s, c = angle.sin()[..., None], angle.cos()[..., None]
    eye = torch.eye(3, dtype=aa.dtype, device=aa.device).expand_as(K)
    return eye + s * K + (1 - c) * (K @ K)


class FLAME(torch.nn.Module):
    def __init__(self, path: Path = DIR / "flame2023_Open.pkl", n_shape: int = N_SHAPE, n_expr: int = N_EXPR,
                 device="cpu"):
        super().__init__()
        d = load_pkl(path)
        f32 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
        sd = np.asarray(d["shapedirs"])
        self.n_shape, self.n_expr = n_shape, n_expr
        self.register_buffer("v_template", f32(d["v_template"]))
        self.register_buffer("shapedirs", f32(sd[:, :, :n_shape]))
        self.register_buffer("exprdirs", f32(sd[:, :, N_SHAPE:N_SHAPE + n_expr]))
        self.register_buffer("posedirs", f32(np.asarray(d["posedirs"]).reshape(-1, 36).T))  # (36, V*3)
        self.register_buffer("J_regressor", f32(d["J_regressor"].toarray()))
        self.register_buffer("weights", f32(d["weights"]))
        self.register_buffer("faces", torch.as_tensor(np.asarray(d["f"], np.int64)))
        self.parents = [-1] + [int(p) for p in np.asarray(d["kintree_table"])[0, 1:]]
        self.to(device)

    @property
    def faces_np(self) -> np.ndarray:
        return self.faces.cpu().numpy()

    def rest(self, shape: torch.Tensor, expr: torch.Tensor | None = None) -> torch.Tensor:
        """(B, n_shape), (B, n_expr) -> rest vertices (B, V, 3)."""
        v = self.v_template + torch.einsum("vck,bk->bvc", self.shapedirs, shape)
        if expr is not None:
            v = v + torch.einsum("vck,bk->bvc", self.exprdirs, expr)
        return v

    def forward(self, shape, expr=None, pose=None):
        """pose: (B, 5, 3) axis-angle per joint (global, neck, jaw, eye_l, eye_r); returns vertices and joints."""
        B = shape.shape[0]
        v = self.rest(shape, expr)
        J = torch.einsum("jv,bvc->bjc", self.J_regressor, v)
        if pose is None:
            return v, J
        R = _rodrigues(pose)                                                          # (B, 5, 3, 3)
        eye = torch.eye(3, dtype=v.dtype, device=v.device)
        v = v + ((R[:, 1:] - eye).reshape(B, 36) @ self.posedirs).reshape(B, -1, 3)
        G = []
        for j, p in enumerate(self.parents):
            T = torch.zeros(B, 4, 4, dtype=v.dtype, device=v.device)
            T[:, :3, :3], T[:, 3, 3] = R[:, j], 1
            T[:, :3, 3] = J[:, j] - (J[:, p] if p >= 0 else 0)
            G.append(T if p < 0 else G[p] @ T)
        G = torch.stack(G, 1)                                                          # (B, 5, 4, 4)
        Jh = torch.cat([J, torch.zeros_like(J[..., :1])], -1)[..., None]
        G = G.clone()
        G[..., :3, 3] -= (G @ Jh)[..., :3, 0]
        A = torch.einsum("vj,bjxy->bvxy", self.weights, G)
        vh = torch.cat([v, torch.ones_like(v[..., :1])], -1)[..., None]
        v = (A @ vh)[..., :3, 0]
        Jp = torch.stack([G[:, j, :3, 3] + (G[:, j, :3, :3] @ J[:, j, :, None])[..., 0] for j in range(len(self.parents))], 1)
        return v, Jp

    def landmarks(self, verts: torch.Tensor, emb: dict) -> torch.Tensor:
        """Barycentric landmark positions (B, L, 3) from an embedding (mediapipe_embedding())."""
        tri = self.faces[torch.as_tensor(emb["face"], device=verts.device)]          # (L, 3)
        b = torch.as_tensor(emb["bary"], device=verts.device)
        return (verts[:, tri] * b[None, :, :, None]).sum(2)
