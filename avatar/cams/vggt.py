"""VGGT (feed-forward cameras + depth) on a set of frames of one clip.

Frames are resized to height 518 keeping the aspect ratio (width rounded to a multiple of 14, no padding, no crop).
A pass takes at most `max_frames` images (12 GB: 32 in bf16). For more frames, chunks share `anchors` frames with the
first pass and are mapped into its frame by a Sim(3) fitted on the anchors' camera centres and rotations.

Weights: VGGT-1B-Commercial (default, VGGT License + AUP; models/SAM 3D body/vggt_1B_commercial.pt, SHA-256 as on HF)
or VGGT-1B (CC-BY-NC, comparison only; models/vggt/VGGT-1B/model.pt).
Output convention like COLMAP: world->camera R, t (OpenCV), K for the ORIGINAL image size, depth in the same units.
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
# label -> file; the label goes into the cache key (VGGT-1B kept as before, so old results stay valid)
WEIGHTS = {"VGGT-1B-Commercial": ROOT / "models" / "SAM 3D body" / "vggt_1B_commercial.pt",
           "VGGT-1B": ROOT / "models" / "vggt" / "VGGT-1B" / "model.pt"}
DEFAULT_WEIGHTS = "VGGT-1B-Commercial"


def _load_model(weights: Path, device):
    from vggt.models.vggt import VGGT
    model = VGGT()
    sd = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    return model.eval().to(device)


def _prep(paths: list[Path], H518: int = 518):
    ims = []
    for p in paths:
        bgr = cv2.imread(str(p))
        h, w = bgr.shape[:2]
        nw = int(round(w * H518 / h / 14)) * 14
        rgb = cv2.cvtColor(cv2.resize(bgr, (nw, H518), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        ims.append(torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0)
    return torch.stack(ims), (h, w), (H518, nw)


@torch.no_grad()
def _infer(model, images: torch.Tensor, device):
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    x = images.to(device)[None]
    with torch.autocast("cuda", dtype=dtype):
        agg, ps_idx = model.aggregator(x)
    pose_enc = model.camera_head(agg)[-1]
    extr, intr = pose_encoding_to_extri_intri(pose_enc, x.shape[-2:])
    depth, dconf = model.depth_head(agg, images=x, patch_start_idx=ps_idx)
    out = {"extr": extr[0].float().cpu().numpy(), "intr": intr[0].float().cpu().numpy(),
           "depth": depth[0, ..., 0].float().cpu().numpy(), "conf": dconf[0].float().cpu().numpy()}
    del agg, x
    torch.cuda.empty_cache()
    return out


def umeyama(src: np.ndarray, dst: np.ndarray, w: np.ndarray | None = None):
    """s, R, t minimising sum w |s R src + t - dst|^2."""
    w = np.ones(len(src)) if w is None else w
    w = w / w.sum()
    ms, md = (w[:, None] * src).sum(0), (w[:, None] * dst).sum(0)
    a, b = src - ms, dst - md
    C = (w[:, None] * b).T @ a
    U, S, Vt = np.linalg.svd(C)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    var = (w * (a ** 2).sum(1)).sum()
    s = float(np.trace(np.diag(S) @ D) / var)
    return s, R, md - s * R @ ms


def run_vggt(video_dir: Path, frame_idx: np.ndarray, weights: str | Path | None = None, max_frames: int = 32,
             anchors: int = 8, device="cuda", tag: str = "vggt", force: bool = False, log=print) -> dict:
    """frame_idx: video frames to reconstruct (must exist in video_dir/all). The first pass uses an even subset of at
    most max_frames; remaining frames go in chunks with `anchors` frames of the first pass."""
    video_dir = Path(video_dir)
    out = video_dir / tag
    label = str(weights or DEFAULT_WEIGHTS)
    weights = WEIGHTS.get(label, Path(label))
    label = next((k for k, v in WEIGHTS.items() if v == weights), weights.parent.name)
    key = {"frames": [int(f) for f in frame_idx], "weights": label, "max_frames": max_frames,
           "anchors": anchors, "version": 1}
    if (out / "cams.npz").exists() and not force:
        meta = json.loads((out / "vggt.json").read_text())
        if meta.get("key") == key:
            return load(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    model = _load_model(weights, device)
    t_load = time.time() - t0
    fidx = np.asarray(frame_idx)
    n = len(fidx)
    first = np.unique(np.linspace(0, n - 1, min(n, max_frames)).round().astype(int))
    paths = [video_dir / "all" / f"{f:05d}.jpg" for f in fidx]
    ims, (h, w), (hs, ws) = _prep([paths[i] for i in first])
    res = _infer(model, ims, device)
    E = np.zeros((n, 3, 4))
    Kx = np.zeros((n, 3, 3))
    depth = np.zeros((n, hs, ws), np.float32)
    conf = np.zeros((n, hs, ws), np.float32)
    done = np.zeros(n, bool)
    E[first], Kx[first], depth[first], conf[first] = res["extr"], res["intr"], res["depth"], res["conf"]
    done[first] = True
    rest = np.where(~done)[0]
    per = max_frames - anchors
    for c0 in range(0, len(rest), per):
        chunk = rest[c0:c0 + per]
        # anchors: first-pass frames nearest in time to the chunk
        mid = fidx[chunk].mean()
        anc = first[np.argsort(np.abs(fidx[first] - mid))[:anchors]]
        sel = np.r_[anc, chunk]
        ims_c, _, _ = _prep([paths[i] for i in sel])
        r = _infer(model, ims_c, device)
        # Sim(3) chunk frame -> first-pass frame from anchor camera centres (+ rotation average)
        Rc = r["extr"][:len(anc), :, :3]
        tc = r["extr"][:len(anc), :, 3]
        Cc = -np.einsum("fji,fj->fi", Rc, tc)
        Rf = E[anc, :, :3]
        Cf = -np.einsum("fji,fj->fi", Rf, E[anc, :, 3])
        s, Rs, ts = umeyama(Cc, Cf)
        for j, i in enumerate(chunk):
            Rj = r["extr"][len(anc) + j, :, :3]
            tj = r["extr"][len(anc) + j, :, 3]
            Cj = -Rj.T @ tj
            Rn = Rj @ Rs.T
            Cn = s * Rs @ Cj + ts
            E[i, :, :3] = Rn
            E[i, :, 3] = -Rn @ Cn
            Kx[i] = r["intr"][len(anc) + j]
            depth[i] = r["depth"][len(anc) + j] * s
            conf[i] = r["conf"][len(anc) + j]
        done[chunk] = True
    peak = torch.cuda.max_memory_allocated() / 2**20
    del model
    gc.collect()
    torch.cuda.empty_cache()
    # intrinsics for the original image size
    sx, sy = w / ws, h / hs
    K = Kx.copy()
    K[:, 0] *= sx
    K[:, 1] *= sy
    np.savez_compressed(out / "cams.npz", frame_idx=fidx, R=E[:, :, :3], t=E[:, :, 3], K=K, depth=depth.astype(np.float16),
                        conf=conf.astype(np.float16), first=first, size=np.array([w, h]), depth_size=np.array([ws, hs]))
    meta = {"key": key, "frames": int(n), "first_pass": int(len(first)), "seconds": round(time.time() - t0, 1),
            "load_seconds": round(t_load, 1), "torch_peak_mb": round(peak, 1),
            "f_median": float(np.median(K[:, 0, 0])), "f_spread": float(np.std(K[:, 0, 0]) / np.median(K[:, 0, 0]))}
    (out / "vggt.json").write_text(json.dumps(meta, indent=1))
    log(f"  VGGT {video_dir.parent.name}: {n} кадров ({len(first)} в первом проходе), f={meta['f_median']:.0f}, "
        f"{meta['seconds']:.0f} с, пик {peak / 1024:.1f} ГБ")
    return load(out)


def load(out: Path) -> dict:
    out = Path(out)
    z = np.load(out / "cams.npz")
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads((out / "vggt.json").read_text())
    d["dir"] = out
    return d
