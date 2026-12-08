"""Camera poses for a whole clip with COLMAP (pycolmap, CPU SIFT): one shared SIMPLE_RADIAL camera per video,
sequential matching plus loop-closure pairs between key frames, incremental mapping.

Result (`<video_dir>/sfm_<variant>/cams.npz`): for every SfM frame (video frame index) the intrinsics
(f, cx, cy, k1), world->camera rotation R and translation t (OpenCV convention: x right, y down, z forward),
a registered flag, plus the sparse 3D points and per-frame statistics.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np


def _pairs_for(names: list[str], overlap: int, loop_stride: int, loop_min_gap: int) -> list[tuple[str, str]]:
    pairs = set()
    n = len(names)
    for i in range(n):
        for k in range(1, overlap + 1):
            if i + k < n:
                pairs.add((names[i], names[i + k]))
    key = list(range(0, n, loop_stride))
    for a in range(len(key)):
        for b in range(a + 1, len(key)):
            if key[b] - key[a] >= loop_min_gap:
                pairs.add((names[key[a]], names[key[b]]))
    return sorted(pairs)


def run_sfm(video_dir: Path, variant: str = "masked", every: int = 2, overlap: int = 10, loop_stride: int = 6,
            max_features: int = 6000, force: bool = False, log=print) -> dict:
    """variant: 'masked' (person ignored, background only) or 'full' (whole image). `every` subsamples the saved frames."""
    import pycolmap
    video_dir = Path(video_dir)
    out = video_dir / f"sfm_{variant}"
    res_path = out / "cams.npz"
    key = {"variant": variant, "every": every, "overlap": overlap, "loop_stride": loop_stride, "max_features": max_features,
           "version": 1}
    if res_path.exists() and not force:
        meta = json.loads((out / "sfm.json").read_text())
        if meta.get("key") == key:
            return load_cams(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    names_all = sorted(p.name for p in (video_dir / "all").glob("*.jpg"))
    names = names_all[::every]
    t0 = time.time()
    db = out / "database.db"
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "SIMPLE_RADIAL"
    if variant == "masked":
        reader.mask_path = str(video_dir / "sfm_masks")
    ext = pycolmap.FeatureExtractionOptions()
    ext.sift.max_num_features = max_features
    ext.use_gpu = False
    pycolmap.extract_features(db, video_dir / "all", image_names=names, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=ext, device=pycolmap.Device.cpu)
    t_ext = time.time() - t0
    pairs = _pairs_for(names, overlap, loop_stride, loop_min_gap=3 * overlap)
    (out / "pairs.txt").write_text("\n".join(f"{a} {b}" for a, b in pairs))
    mopt = pycolmap.FeatureMatchingOptions()
    mopt.use_gpu = False
    popt = pycolmap.ImportedPairingOptions()
    popt.match_list_path = str(out / "pairs.txt")
    pycolmap.match_image_pairs(db, matching_options=mopt, pairing_options=popt, device=pycolmap.Device.cpu)
    t_match = time.time() - t0 - t_ext
    opts = pycolmap.IncrementalPipelineOptions()
    opts.multiple_models = False
    opts.ba_refine_focal_length = True
    opts.ba_refine_extra_params = True
    opts.random_seed = 0
    recs = pycolmap.incremental_mapping(db, video_dir / "all", out, options=opts)
    t_map = time.time() - t0 - t_ext - t_match
    if not recs:
        meta = {"key": key, "ok": False, "frames": len(names), "registered": 0,
                "seconds": {"extract": t_ext, "match": t_match, "map": t_map}}
        (out / "sfm.json").write_text(json.dumps(meta, indent=1))
        log(f"  SfM {video_dir.parent.name}/{variant}: не собралось ({len(names)} кадров)")
        return {"meta": meta, "ok": False}
    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    rec.write(out)
    frame_idx = np.array([int(Path(n).stem) for n in names], np.int32)
    F = len(names)
    R = np.tile(np.eye(3), (F, 1, 1)).astype(np.float64)
    t = np.zeros((F, 3))
    reg = np.zeros(F, bool)
    nobs = np.zeros(F, np.int32)
    err = np.full(F, np.nan)
    by_name = {img.name: img for img in rec.images.values()}
    cam = next(iter(rec.cameras.values()))
    for i, n in enumerate(names):
        img = by_name.get(n)
        if img is None or not img.has_pose:
            continue
        T = img.cam_from_world()
        R[i] = T.rotation.matrix()
        t[i] = T.translation
        reg[i] = True
        nobs[i] = img.num_points3D
        # per-image reprojection error
        e = []
        for p2 in img.points2D:
            if p2.has_point3D():
                X = rec.points3D[p2.point3D_id].xyz
                uv = cam.img_from_cam(R[i] @ X + t[i])
                e.append(np.linalg.norm(np.asarray(uv).ravel()[:2] - np.asarray(p2.xy)))
        err[i] = float(np.mean(e)) if e else np.nan
    pts = np.array([p.xyz for p in rec.points3D.values()], np.float64) if rec.num_points3D() else np.zeros((0, 3))
    cols = np.array([p.color for p in rec.points3D.values()], np.uint8) if rec.num_points3D() else np.zeros((0, 3), np.uint8)
    perr = np.array([p.error for p in rec.points3D.values()], np.float32) if rec.num_points3D() else np.zeros(0, np.float32)
    params = np.asarray(cam.params, np.float64)  # SIMPLE_RADIAL: f, cx, cy, k
    np.savez_compressed(res_path, frame_idx=frame_idx, R=R, t=t, registered=reg, nobs=nobs, err=err,
                        params=params, size=np.array([cam.width, cam.height]), points=pts, colors=cols, point_err=perr)
    meta = {"key": key, "ok": True, "frames": F, "registered": int(reg.sum()), "points": int(len(pts)),
            "mean_reproj_px": float(rec.compute_mean_reprojection_error()), "camera": cam.model_name,
            "params": params.tolist(), "pairs": len(pairs),
            "seconds": {"extract": round(t_ext, 1), "match": round(t_match, 1), "map": round(t_map, 1)}}
    (out / "sfm.json").write_text(json.dumps(meta, indent=1))
    log(f"  SfM {video_dir.parent.name}/{variant}: зарегистрировано {reg.sum()}/{F}, точек {len(pts)}, "
        f"ошибка {meta['mean_reproj_px']:.2f} px, f={params[0]:.0f}, k={params[3]:+.3f}, "
        f"{sum(meta['seconds'].values()):.0f} с")
    return load_cams(out)


def load_cams(out: Path) -> dict:
    out = Path(out)
    meta = json.loads((out / "sfm.json").read_text())
    if not meta.get("ok"):
        return {"meta": meta, "ok": False}
    z = np.load(out / "cams.npz")
    return {"meta": meta, "ok": True, "dir": out, **{k: z[k] for k in z.files}}


def K_of(params: np.ndarray) -> np.ndarray:
    f, cx, cy = params[:3]
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
