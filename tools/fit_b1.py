"""B1: multi-view MHR body fit on the clip scenes, then method-agnostic scoring on val (or test) keyframes.

tools/fit_b1.py subjects/p01/subject.yaml [--role val] [--tag B1] [--offsets] [--from TAG] [--soft-tape] [clip ...]

--from TAG continues from work/<id>/TAG/state.pt (same clips) instead of fitting from scratch; the tape targets are
then enforced as hard constraints (|error| <= 0.15 cm by measure_body) unless --soft-tape.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from avatar.bodymodel.mhr import MHRBody  # noqa: E402
from avatar.eval.evaluate import align_sim3, score  # noqa: E402
from avatar.eval.profile import Profiler  # noqa: E402
from avatar.mvfit import MVBodyFit, load_views  # noqa: E402
from avatar.scene import load_scene  # noqa: E402
from tools.eval_b0 import neck_row_fn  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject")
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--role", default="val")
    ap.add_argument("--tag", default="B1")
    ap.add_argument("--res", type=float, default=0.4)
    ap.add_argument("--offsets", action="store_true")
    ap.add_argument("--from", dest="src", default="")
    ap.add_argument("--soft-tape", action="store_true")
    ap.add_argument("--tape-tol", type=float, default=0.15)
    a = ap.parse_args()
    subject = yaml.safe_load(Path(a.subject).read_text(encoding="utf-8"))
    sid = subject["id"]
    meas = subject["measurements_cm"]
    targets = {k: meas[k] for k in subject.get("targets", ["height", "bust", "waist", "hip"])}
    prof = Profiler()
    dev = torch.device("cuda")
    names = [f"body_{c['id']}" for c in subject["videos"]["body"]]
    names = [n for n in names if (not a.clips or n in a.clips) and (ROOT / "work" / sid / n / "scene" / "scene.npz").exists()]
    with prof.stage("загрузка"):
        m = MHRBody(device=dev)
        scenes = {n: load_scene(ROOT / "work" / sid / n) for n in names}
        views = [load_views(scenes[n], n, "train", res=a.res, device=dev) for n in names]
    print("клипы:", names, "train-кадров:", [v.R.shape[0] for v in views])
    fit = MVBodyFit(m, views, targets, subject.get("sex", "female"))
    with prof.stage("подгонка"):
        if a.src:
            st = torch.load(ROOT / "work" / sid / a.src / "state.pt", map_location="cpu", weights_only=False)
            assert st["clips"] == names, (st["clips"], names)
            fit.load_state(st)
        else:
            fit.fit()
            if a.offsets:
                fit.fit_relief()
    with prof.stage("мерки"):
        if a.soft_tape:
            with torch.no_grad():
                res_tape = fit.refresh_tape()
        else:
            res_tape = fit.enforce_tape(tol_cm=a.tape_tol)
    print("мерки (см):", {k: round(float(res_tape[k]), 2) for k in ("height", "bust", "waist", "hip") if k in res_tape})
    out_dir = ROOT / "work" / sid / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(fit.state(), out_dir / "state.pt")
    faces = m.faces_np
    res = {"tape_cm": {k: float(res_tape[k]) for k in ("height", "bust", "waist", "hip") if k in res_tape}}
    with prof.stage("оценка"):
        for c, n in enumerate(names):
            with torch.no_grad():
                v, _ = m(fit.shape, fit.pose[c], offsets=fit.offsets())
            v = v[0].cpu().numpy().astype(np.float64)
            al = align_sim3(v, faces, scenes[n])
            full = score(al["verts"], faces, scenes[n], role=a.role, ignore_hair=True)
            body = score(al["verts"], faces, scenes[n], role=a.role, ignore_above_row=neck_row_fn(scenes[n]))
            res[n] = {"full": {k: x for k, x in full.items() if k != "rows"},
                      "below_neck": {k: x for k, x in body.items() if k != "rows"}}
            s, b = full["all"], body["all"]
            print(f"{n} [{a.role}, {s['frames']} кадров]: без волос IoU {s.get('iou', float('nan')):.3f}, контур "
                  f"{s.get('contour_mean_mm', float('nan')):.1f} мм (p90 {s.get('contour_p90_mm', float('nan')):.1f}); "
                  f"ниже шеи IoU {b.get('iou', float('nan')):.3f}, контур {b.get('contour_mean_mm', float('nan')):.1f} мм",
                  flush=True)
    res["profile"] = prof.summary()
    (out_dir / f"eval_{a.role}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"время {res['profile']['total_seconds']:.0f} с, пик VRAM {res['profile']['torch_peak_mb']:.0f} МБ")


if __name__ == "__main__":
    main()
