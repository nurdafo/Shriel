"""Re-score the old SMPL-X body result (B0, output/<id>/state.pt) under the new protocol: per clip, the posed mesh
is placed into the scene by a Sim(3) fitted on train keyframes only, then scored on held-out keyframes.

tools/eval_b0.py subjects/p01/subject.yaml [--role test|val] [clip ...]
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
from avatar.eval.metrics import project  # noqa: E402
from avatar.scene import load_scene  # noqa: E402
from avatar.smplx_model import SMPLX  # noqa: E402


def neck_row_fn(scene):
    """Row of the neck base: 6 cm above the triangulated shoulder midpoint (same for every method)."""
    X = scene["kp3d"]
    neck = 0.5 * (X[11] + X[12]) + np.array([0, 0.06, 0])

    def f(i):
        return project(neck[None], scene["K"], scene["R"][i], scene["t"][i])[0, 1]
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject")
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--role", default="test")
    a = ap.parse_args()
    subject = yaml.safe_load(Path(a.subject).read_text(encoding="utf-8"))
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    sid = subject["id"]
    state = torch.load(ROOT / "output" / sid / "state.pt", map_location="cpu", weights_only=False)
    dev = torch.device("cuda")
    m = SMPLX(ROOT / cfg["models"]["smplx"], num_betas=state["betas"].shape[1], symmetric=True).to(dev)
    faces = m.faces.cpu().numpy().astype(np.int64)
    betas = torch.as_tensor(state["betas"], device=dev)
    off = torch.as_tensor(state["offsets"], device=dev)[None]
    expr = None if state.get("expr") is None else torch.as_tensor(state["expr"], device=dev)
    jaw = None if state.get("jaw") is None else torch.as_tensor(state["jaw"], device=dev)
    body_clips = [f"body_{c['id']}" for c in subject["videos"]["body"]]
    res = {}
    for ci, name in enumerate(body_clips):
        if a.clips and name not in a.clips:
            continue
        cdir = ROOT / "work" / sid / name
        if not (cdir / "scene" / "scene.npz").exists():
            print(f"{name}: нет сцены, пропуск")
            continue
        scene = load_scene(cdir)
        with torch.no_grad():
            v, _ = m(betas, torch.as_tensor(state["pose"][ci], device=dev), offsets=off, expr=expr, jaw=jaw)
        v = v[0].cpu().numpy().astype(np.float64)
        al = align_sim3(v, faces, scene)
        full = score(al["verts"], faces, scene, role=a.role, ignore_hair=True)
        body = score(al["verts"], faces, scene, role=a.role, ignore_above_row=neck_row_fn(scene))
        res[name] = {"sim3": al["params"].tolist(), "full": {k: v for k, v in full.items() if k != "rows"},
                     "below_neck": {k: v for k, v in body.items() if k != "rows"}, "rows_full": full["rows"],
                     "rows_below_neck": body["rows"]}
        s, b = full["all"], body["all"]
        print(f"{name} [{a.role}, {s['frames']} кадров]: силуэт без волос IoU {s.get('iou', float('nan')):.3f}, контур "
              f"{s.get('contour_mean_mm', float('nan')):.1f} мм (p90 {s.get('contour_p90_mm', float('nan')):.1f}); "
              f"ниже шеи IoU {b.get('iou', float('nan')):.3f}, контур {b.get('contour_mean_mm', float('nan')):.1f} мм", flush=True)
    out = ROOT / "work" / sid / f"eval_B0_{a.role}.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
