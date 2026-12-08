"""SAM 3D Body on every keyframe of the body clips -> work/<id>/<clip>/scene/s3d.npz, then method B-S3D:
robust (median) identity and bone lengths over all train keyframes, median pose per clip, no fitting; scored with the
same protocol as every other method.

tools/run_s3d.py subjects/p01/subject.yaml [--role val] [--variant dinov3|vith]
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
from avatar import s3d  # noqa: E402
from avatar.bodymodel.mhr import N_IDENTITY, MHRBody  # noqa: E402
from avatar.eval.evaluate import align_sim3, score  # noqa: E402
from avatar.eval.profile import Profiler  # noqa: E402
from avatar.scene import load_scene, read_img, read_mask  # noqa: E402
from tools.eval_b0 import neck_row_fn  # noqa: E402


def cached(scene, variant):
    key = np.where(scene["key"])[0]
    for out in [scene["dir"] / f"s3d_{variant}.npz"] + ([scene["dir"] / "s3d.npz"] if variant == "vith" else []):
        if out.exists():
            z = np.load(out)
            if len(z["idx"]) == len(key) and (z["idx"] == key).all():
                return {k: z[k] for k in z.files}
    return None


def run_clip(est, scene, variant) -> dict:
    out = scene["dir"] / f"s3d_{variant}.npz"
    key = np.where(scene["key"])[0]
    ids, mps, ok = [], [], []
    for i in key:
        r = s3d.estimate(est, read_img(scene, i), read_mask(scene, i), scene["K"])
        ok.append(r is not None)
        ids.append(r["identity"] if r else np.zeros(N_IDENTITY, np.float32))
        mps.append(r["model_params"] if r else np.zeros(204, np.float32))
    res = {"idx": key, "identity": np.stack(ids), "model_params": np.stack(mps), "ok": np.array(ok)}
    np.savez_compressed(out, **res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject")
    ap.add_argument("--role", default="val")
    ap.add_argument("--variant", default=s3d.DEFAULT, choices=sorted(s3d.CKPTS))
    a = ap.parse_args()
    subject = yaml.safe_load(Path(a.subject).read_text(encoding="utf-8"))
    sid = subject["id"]
    prof = Profiler()
    names = [f"body_{c['id']}" for c in subject["videos"]["body"]]
    scenes = {n: load_scene(ROOT / "work" / sid / n) for n in names}
    with prof.stage(f"SAM 3D Body ({a.variant})"):
        per = {n: cached(scenes[n], a.variant) for n in names}
        if any(r is None for r in per.values()):
            est = s3d.load(variant=a.variant)
            for n in names:
                if per[n] is None:
                    t = time.time()
                    per[n] = run_clip(est, scenes[n], a.variant)
                    print(f"{n}: {len(per[n]['idx'])} кадров за {time.time() - t:.0f} с", flush=True)
            del est
            torch.cuda.empty_cache()
    m = MHRBody(device="cuda")
    scale_idx = m.scale_idx.cpu().numpy()
    pose_idx = m.pose_idx.cpu().numpy()
    # shape from train keyframes only (the held-out frames never shape anything)
    ID, SC = [], []
    for n in names:
        sc, r = scenes[n], per[n]
        tr = np.isin(r["idx"], np.where(sc["role"] == "train")[0]) & r["ok"]
        ID.append(r["identity"][tr])
        SC.append(r["model_params"][tr][:, scale_idx])
    ID, SC = np.concatenate(ID), np.concatenate(SC)
    shape = np.concatenate([np.median(ID, 0), np.median(SC, 0)])[None].astype(np.float32)
    spread = {"identity_mad": float(np.median(np.abs(ID - np.median(ID, 0)))), "frames": int(len(ID))}
    out_dir = ROOT / "work" / sid / f"B-S3D-{a.variant}"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"variant": a.variant, "spread": spread}
    poses = []
    faces = m.faces_np
    with prof.stage("оценка"):
        T = lambda x: torch.as_tensor(x, device="cuda")  # noqa: E731
        with torch.no_grad():
            vz, _ = m(T(shape), m.zero_pose())
        res["height_cm"] = float((vz[0, :, 1].max() - vz[0, :, 1].min()) * 100)
        for n in names:
            sc, r = scenes[n], per[n]
            tr = np.isin(r["idx"], np.where(sc["role"] == "train")[0]) & r["ok"]
            pose = np.median(r["model_params"][tr][:, pose_idx], 0)[None].astype(np.float32)
            poses.append(pose)
            with torch.no_grad():
                v, _ = m(T(shape), T(pose))
            v = v[0].cpu().numpy().astype(np.float64)
            al = align_sim3(v, faces, sc)
            full = score(al["verts"], faces, sc, role=a.role, ignore_hair=True)
            body = score(al["verts"], faces, sc, role=a.role, ignore_above_row=neck_row_fn(sc))
            res[n] = {"full": {k: x for k, x in full.items() if k != "rows"},
                      "below_neck": {k: x for k, x in body.items() if k != "rows"}}
            s, b = full["all"], body["all"]
            print(f"{n} [{a.role}, {s['frames']} кадров]: без волос IoU {s.get('iou', float('nan')):.3f}, контур "
                  f"{s.get('contour_mean_mm', float('nan')):.1f} мм (p90 {s.get('contour_p90_mm', float('nan')):.1f}); "
                  f"ниже шеи IoU {b.get('iou', float('nan')):.3f}, контур {b.get('contour_mean_mm', float('nan')):.1f} мм",
                  flush=True)
    torch.save({"shape": shape, "pose": poses, "clips": names}, out_dir / "state.pt")
    res["profile"] = prof.summary()
    (out_dir / f"eval_{a.role}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"рост без подгонки {res['height_cm']:.1f} см; время {res['profile']['total_seconds']:.0f} с")


if __name__ == "__main__":
    main()
