"""Build the scene contract of every clip: cameras (COLMAP masked by default, VGGT as fallback or on request),
canonical metric frame, train/val/test roles, undistorted keyframes with person masks (BiRefNet).

tools/build_scenes.py subjects/p01/subject.yaml [--cams colmap_masked|colmap_full|vggt] [clip ...]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from avatar.cams.colmap import load_cams  # noqa: E402
from avatar.frames import Matter  # noqa: E402
from avatar.scene import add_classes, build_scene  # noqa: E402
from avatar.segment import ClassSegmenter  # noqa: E402


def vggt_as_cams(vdir: Path) -> dict:
    from avatar.cams.vggt import load
    r = load(vdir / "vggt")
    f = float(np.median(r["K"][:, 0, 0]))
    W, H = r["size"]
    n = len(r["frame_idx"])
    return {"frame_idx": r["frame_idx"], "R": r["R"], "t": r["t"], "registered": np.ones(n, bool),
            "err": np.zeros(n), "params": np.array([f, W / 2, H / 2, 0.0]), "meta": {"source": "vggt", **r["meta"]}}


def model_refs():
    """Eye height above the floor and eye distance of MHR scaled to the subject's height (initial scene scale only)."""
    import torch
    from avatar.bodymodel.mhr import MHRBody
    m = MHRBody(device="cpu")
    with torch.no_grad():
        v, j = m(m.zero_shape(), m.zero_pose())
    v, j = v[0].numpy(), j[0].numpy()
    height = v[:, 1].max() - v[:, 1].min()
    eye = 0.5 * (j[m.jidx["l_eye"]] + j[m.jidx["r_eye"]])
    heel = 0.5 * (v[m.named_vertices["l_heel"]] + v[m.named_vertices["r_heel"]])
    eye_dist = np.linalg.norm(j[m.jidx["l_eye"]] - j[m.jidx["r_eye"]])
    return float(eye[1] - v[:, 1].min()), float(eye_dist), float(height)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject")
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--cams", default="colmap_masked")
    ap.add_argument("--head-cams", default="colmap_full")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    subject = yaml.safe_load(Path(a.subject).read_text(encoding="utf-8"))
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    eye_h, eye_dist, h_model = model_refs()
    h = subject["measurements_cm"]["height"] / 100.0
    eye_h *= h / h_model
    matter = Matter(ROOT / cfg["models"]["matting"])
    segmenter = ClassSegmenter(ROOT / "models" / "selfie_multiclass.tflite")
    for group, clips in subject["videos"].items():
        for c in clips:
            name = f"{group}_{c['id']}"
            if a.clips and name not in a.clips:
                continue
            cdir = ROOT / "work" / subject["id"] / name
            vdir = cdir / "video"
            cams = None
            src = a.head_cams if group == "head" else a.cams
            if src.startswith("colmap"):
                variant = src.split("_", 1)[1]
                p = vdir / f"sfm_{variant}"
                if (p / "sfm.json").exists():
                    cams = load_cams(p)
                    if cams.get("ok"):
                        frac = cams["registered"].mean()
                        if frac < 0.9:
                            print(f"{name}: COLMAP {variant} зарегистрировал {frac:.0%} < 90 % — беру VGGT")
                            cams = None
                    else:
                        cams = None
            if cams is None:
                cams = vggt_as_cams(vdir)
            kind = "head" if group == "head" else "body"
            sc = build_scene(cdir, cams, eye_dist if kind == "head" else eye_h, kind=kind, matter=matter, force=a.force)
            add_classes(sc, segmenter, force=a.force)


if __name__ == "__main__":
    main()
