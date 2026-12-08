"""SAM 3D Body (Meta, SAM License) as a per-image MHR estimator.

Runs without its own detector and FOV estimator: the person box and mask come from the scene (BiRefNet), the
intrinsics from SfM. MHR comes from the pure-PyTorch package in third_party/MHR (assets: models/mhr/assets), so the
TorchScript `assets/mhr_model.pt` of the HF repo is not needed.

Checkpoints (gated on Hugging Face, SAM License; files checked against the HF SHA-256):
  dinov3 (default) - models/sam3dbody/dinov3/{model.ckpt, model_config.yaml}, backbone code from third_party/dinov3
                     (DINOv3 License; loaded locally instead of torch.hub fetching GitHub at run time);
  vith             - models/SAM 3D body/{model.ckpt, model_config.yaml} (supplied by the user).
Output per image: identity (45), MHR model parameters (204: pose + scales), focal, camera translation, vertices.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CKPTS = {"dinov3": ROOT / "models" / "sam3dbody" / "dinov3" / "model.ckpt",
         "vith": ROOT / "models" / "SAM 3D body" / "model.ckpt"}
DEFAULT = "dinov3"
DINOV3_REPO = ROOT / "third_party" / "dinov3"


def _local_hub():
    """Redirect torch.hub.load('facebookresearch/dinov3', ...) to the vendored copy (no network, fixed code)."""
    hub_load = torch.hub.load
    if getattr(hub_load, "_shriel", False):
        return

    def load(repo_or_dir, model, *args, source="github", **kw):
        if repo_or_dir == "facebookresearch/dinov3":
            # straight to the backbone builders: hubconf.py also imports segmentors/detectors and their extra deps
            if str(DINOV3_REPO) not in sys.path:
                sys.path.insert(0, str(DINOV3_REPO))
            from dinov3.hub import backbones
            return getattr(backbones, model)(*args, **kw)
        return hub_load(repo_or_dir, model, *args, source=source, **kw)
    load._shriel = True
    torch.hub.load = load


def load(device="cuda", variant: str = DEFAULT, ckpt: Path | None = None):
    ckpt = Path(ckpt or CKPTS[variant])
    if not ckpt.exists():
        raise FileNotFoundError(f"нет весов SAM 3D Body ({variant}): {ckpt}")
    _local_hub()
    os.environ.setdefault("MHR_ASSETS_DEST", str(ROOT / "models" / "mhr"))
    for p in (ROOT / "third_party" / "MHR", ROOT / "third_party" / "sam-3d-body"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    # SAM 3D Body looks for `mhr.mhr.MHR` (the PyMomentum build); the pure-PyTorch `mhr.MHR` has the same
    # from_files(device, lod) and forward(identity, model_params, expression) -> (vertices, skeleton state)
    import types

    import mhr as _mhr
    if "mhr.mhr" not in sys.modules or not hasattr(sys.modules["mhr.mhr"], "MHR"):
        shim = types.ModuleType("mhr.mhr")
        shim.MHR = _mhr.MHR
        sys.modules["mhr.mhr"] = shim
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from sam_3d_body.build_models import load_sam_3d_body
        from sam_3d_body.sam_3d_body_estimator import SAM3DBodyEstimator
        model, cfg = load_sam_3d_body(checkpoint_path=str(ckpt), device=device, mhr_path="")
    return SAM3DBodyEstimator(model, cfg)


def _box(mask: np.ndarray, pad: float = 0.05):
    ys, xs = np.where(mask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    p = pad * max(x1 - x0, y1 - y0)
    H, W = mask.shape
    return np.array([[max(x0 - p, 0), max(y0 - p, 0), min(x1 + p, W - 1), min(y1 + p, H - 1)]], np.float32)


@torch.no_grad()
def estimate(est, bgr: np.ndarray, mask: np.ndarray, K: np.ndarray, inference_type: str = "body") -> dict | None:
    import contextlib
    import io
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    box = _box(mask)
    with contextlib.redirect_stdout(io.StringIO()):
        out = est.process_one_image(rgb, bboxes=box, masks=mask[None].astype(np.uint8),
                                    cam_int=torch.as_tensor(K, dtype=torch.float32)[None], inference_type=inference_type)
    if not out:
        return None
    o = out[0]
    return {"identity": np.asarray(o["shape_params"], np.float32), "model_params": np.asarray(o["mhr_model_params"], np.float32),
            "focal": float(np.asarray(o["focal_length"]).ravel()[0]), "cam_t": np.asarray(o["pred_cam_t"], np.float32),
            "verts": np.asarray(o["pred_vertices"], np.float32), "kp2d": np.asarray(o["pred_keypoints_2d"], np.float32)}
