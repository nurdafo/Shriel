"""Independent check capture (check360: its own SfM, never used for fitting): every body method is scored with its
shape and pose frozen (pose of the front clip, the subject stands the same way), only a Sim(3) placement is fitted on
the check train keyframes; the score is taken on the check val keyframes (test stays for the final report).

tools/eval_check.py subjects/p01/subject.yaml [--role val] [--methods B0 B-S3D-dinov3 B-S3D-vith B1_tape ...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from avatar.eval.evaluate import align_sim3, score  # noqa: E402
from avatar.scene import load_scene  # noqa: E402
from tools.eval_b0 import neck_row_fn  # noqa: E402


def mesh_b0(sid, cfg, dev):
    from avatar.smplx_model import SMPLX
    st = torch.load(ROOT / "output" / sid / "state.pt", map_location="cpu", weights_only=False)
    m = SMPLX(ROOT / cfg["models"]["smplx"], num_betas=st["betas"].shape[1], symmetric=True).to(dev)
    T = lambda x: None if x is None else torch.as_tensor(x, device=dev)  # noqa: E731
    with torch.no_grad():
        v, _ = m(T(st["betas"]), T(st["pose"][0]), offsets=T(st["offsets"])[None], expr=T(st.get("expr")),
                 jaw=T(st.get("jaw")))
    return v[0].cpu().numpy().astype(np.float64), m.faces.cpu().numpy().astype(np.int64)


def mesh_mhr(sid, tag, dev, clip_index=0):
    from avatar.bodymodel.mhr import MHRBody
    st = torch.load(ROOT / "work" / sid / tag / "state.pt", map_location="cpu", weights_only=False)
    m = MHRBody(device=dev)
    T = lambda x: torch.as_tensor(np.asarray(x), device=dev, dtype=torch.float32)  # noqa: E731
    off = st.get("offsets")
    with torch.no_grad():
        v, _ = m(T(st["shape"]).reshape(1, -1), T(st["pose"][clip_index]).reshape(1, -1),
                 offsets=None if off is None else T(off)[None])
    return v[0].cpu().numpy().astype(np.float64), m.faces_np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject")
    ap.add_argument("--role", default="val")
    ap.add_argument("--methods", nargs="*", default=["B0", "B-S3D-dinov3", "B-S3D-vith", "B1_tape"])
    a = ap.parse_args()
    subject = yaml.safe_load(Path(a.subject).read_text(encoding="utf-8"))
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    sid = subject["id"]
    dev = torch.device("cpu")  # light: one forward pass per method; keeps the GPU free
    name = f"check_{subject['videos']['check'][0]['id']}"
    sc = load_scene(ROOT / "work" / sid / name)
    out_p = ROOT / "work" / sid / f"eval_check_{a.role}.json"
    res = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}
    for meth in a.methods:
        v, f = mesh_b0(sid, cfg, dev) if meth == "B0" else mesh_mhr(sid, meth, dev)
        al = align_sim3(v, f, sc)
        full = score(al["verts"], f, sc, role=a.role, ignore_hair=True)
        body = score(al["verts"], f, sc, role=a.role, ignore_above_row=neck_row_fn(sc))
        res[meth] = {"sim3": al["params"].tolist(), "full": {k: x for k, x in full.items() if k != "rows"},
                     "below_neck": {k: x for k, x in body.items() if k != "rows"}, "rows_full": full["rows"]}
        s, b = full["all"], body["all"]
        views = " ".join(f"{k} {x['iou']:.3f}/{x['contour_mean_mm']:.1f}" for k, x in full.items()
                         if k not in ("all", "rows") and isinstance(x, dict) and "iou" in x)
        print(f"{meth} [{name} {a.role}, {s['frames']} кадров]: без волос IoU {s['iou']:.3f}, контур "
              f"{s['contour_mean_mm']:.1f} мм (p90 {s['contour_p90_mm']:.1f}); ниже шеи IoU {b['iou']:.3f}, "
              f"контур {b['contour_mean_mm']:.1f} мм; по видам {views}", flush=True)
    out_p.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("->", out_p)


if __name__ == "__main__":
    main()
