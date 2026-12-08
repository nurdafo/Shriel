"""Frame roles for one clip from its calibrated cameras: train (fitting), val (method / hyper-parameter choice),
test (final report only) and guard (unused).

Every `sector`-degree azimuth sector holds one val band and one test band of `band` degrees, each surrounded by
`guard` degrees that nobody uses; train frames must also be at least `min_gap` video frames away from any val/test
frame, so neighbouring near-duplicates never leak into the held-out sets. Within the train zone, the best frame per
`train_step` degrees is a keyframe; within each val/test band up to `per_band` best frames are kept.
"""
from __future__ import annotations

import numpy as np


def frame_quality(index: dict, frame_idx: np.ndarray, cams: dict, img_size, require_inside: bool = True) -> np.ndarray:
    """Higher is better: person-box sharpness (relative to the clip median), pose confidence, SfM reprojection error,
    and a hard zero when the head, torso or feet leave the picture."""
    W, H = img_size
    sharp = index["sharp"][frame_idx]
    s = sharp / max(np.median(sharp), 1e-6)
    vis = index["kp"][frame_idx, :, 2].mean(1)
    err = np.nan_to_num(cams["err"], nan=9.0)
    # head, torso and feet must be in the picture (hands may be cut: both masks are clipped the same way);
    # the head top is ~0.6 of the nose-to-shoulder distance above the nose
    kp = index["kp"][frame_idx]
    core = kp[:, [0, 11, 12, 23, 24, 27, 28, 29, 30, 31, 32], :2]
    sh_y = 0.5 * (kp[:, 11, 1] + kp[:, 12, 1])
    top = kp[:, 0, 1] - 0.6 * np.abs(sh_y - kp[:, 0, 1])
    inside = ((core[..., 0] > 2).all(1) & (core[..., 0] < W - 2).all(1) & (core[..., 1] < H - 2).all(1) & (top > 2))
    if not require_inside:
        inside = np.ones(len(frame_idx), bool)
    q = np.minimum(s, 1.5) * (0.5 + 0.5 * vis) / (1.0 + 0.5 * np.maximum(err - 0.5, 0))
    return np.where(cams["registered"] & index["kp_ok"][frame_idx] & inside, q, 0.0)


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def assign_roles(az: np.ndarray, frame_idx: np.ndarray, quality: np.ndarray, sector: float = 30.0, band: float = 4.0,
                 guard: float = 2.0, val_at: float = 9.0, test_at: float = 21.0, min_gap: int = 10,
                 train_step: float = 3.0, per_band: int = 3) -> dict:
    """az: azimuth (deg) per SfM frame; frame_idx: video frame index; quality: 0 = unusable."""
    n = len(az)
    pos = az % sector
    d_val = np.abs(_wrap(pos - val_at))
    d_test = np.abs(_wrap(pos - test_at))
    role = np.full(n, "train", dtype=object)
    role[(d_val < band / 2 + guard) | (d_test < band / 2 + guard)] = "guard"
    role[d_val < band / 2] = "val"
    role[d_test < band / 2] = "test"
    role[quality <= 0] = "bad"
    held = frame_idx[(role == "val") | (role == "test")]
    if len(held):
        gap = np.abs(frame_idx[:, None] - held[None, :]).min(1)
        role[(role == "train") & (gap < min_gap)] = "guard"
    # keyframes: best train frame per train_step degrees; best per_band frames per held-out band
    key = np.zeros(n, bool)
    tr = np.where(role == "train")[0]
    bins = np.floor(az[tr] / train_step).astype(int)
    for b in np.unique(bins):
        m = tr[bins == b]
        key[m[np.argmax(quality[m])]] = True
    for r in ("val", "test"):
        idx = np.where(role == r)[0]
        bid = np.floor(az[idx] / sector).astype(int)
        for b in np.unique(bid):
            m = idx[bid == b]
            # spread the picks in time: best frame, then best frames at least min_gap/2 apart
            order = m[np.argsort(-quality[m])]
            chosen = []
            for i in order:
                if all(abs(frame_idx[i] - frame_idx[j]) >= max(min_gap // 2, 1) for j in chosen):
                    chosen.append(i)
                if len(chosen) == per_band:
                    break
            key[chosen] = True
    counts = {r: int((role == r).sum()) for r in ("train", "val", "test", "guard", "bad")}
    counts.update({f"key_{r}": int((key & (role == r)).sum()) for r in ("train", "val", "test")})
    return {"role": role.astype(str), "key": key, "counts": counts}
