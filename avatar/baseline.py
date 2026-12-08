"""Evaluation of a previous (fixed) avatar mesh with the same protocol as the new fits.

The old mesh cannot be re-posed, so only the camera of every frame is registered (rigid).
"""
from __future__ import annotations

import numpy as np
import torch

from .fit import Fitter
from .smplx_model import J


class _RigidModel:
    """Looks like SMPLX to the Fitter but always returns the same vertices."""

    def __init__(self, verts: np.ndarray, faces: np.ndarray, device):
        self.v = torch.as_tensor(verts, dtype=torch.float32, device=device)
        self.faces = torch.as_tensor(faces.astype(np.int64), device=device)
        self.n_verts = len(verts)
        self.num_betas = 1
        y = verts[:, 1]
        h = y.max() - y.min()
        self.labels = np.zeros(len(verts), np.int64)
        self.labels[y > y.min() + 0.87 * h] = J["head"]
        joints = torch.zeros(55, 3, device=device)
        joints[J["neck"]] = torch.as_tensor([float(np.median(verts[:, 0])), y.min() + 0.855 * h,
                                             float(np.median(verts[:, 2]))], device=device)
        self.joints = joints
        self.v_template = self.v

    def part_labels(self):
        return self.labels

    def __call__(self, betas, body_pose, **kw):
        return self.v[None], self.joints[None]


def evaluate_rigid_mesh(verts: np.ndarray, faces: np.ndarray, ref: Fitter, frames_sel: list[np.ndarray],
                        weights: dict, iters: int = 200, log=print) -> Fitter:
    """Registers a fixed mesh (metres, Y up, facing +Z, feet at y=0) to the frames of `ref`'s clips, starting
    from `ref`'s cameras. Returns a Fitter that `bodyfit.evaluate` and overlays can use."""
    dev = ref.dev
    v = verts.copy()
    with torch.no_grad():
        floors, centres = [], []
        for ci in range(len(ref.clips)):
            rv, _ = ref.body(ci)
            rv = rv[0].cpu().numpy()
            floors.append(rv[:, 1].min())
            centres.append([(rv[:, 0].min() + rv[:, 0].max()) / 2, (rv[:, 2].min() + rv[:, 2].max()) / 2])
    # put the old mesh where the new body stands in the canonical frame
    v[:, 1] += float(np.mean(floors)) - v[:, 1].min()
    c = np.mean(centres, 0)
    v[:, 0] += c[0] - (v[:, 0].min() + v[:, 0].max()) / 2
    v[:, 2] += c[1] - (v[:, 2].min() + v[:, 2].max()) / 2
    model = _RigidModel(v, faces, dev)
    ft = Fitter(model, ref.clips, float(ref.focal), ref.cfg, dev, log)
    ft.focal = torch.tensor(float(ref.focal), device=dev)
    for ci in range(len(ref.clips)):
        R, t = ref.cam(ci)
        ft.cam_R0.append(R.detach().clone())
        ft.cam_t.append(t.detach().clone().requires_grad_(True))
        ft.cam_d.append(torch.zeros_like(t, requires_grad=True))
    w = {**weights, "kp": 0.0, "tape": 0.0, "beta": 0.0, "pose": 0.0, "camsm": 0.0, "focal": 0.0}
    ft.run_stage("старый аватар: камеры", iters, w, ["cam"], {"cam_r": 0.004, "cam_t": 0.01}, frames_sel=frames_sel,
                 rim_every=10)
    return ft
