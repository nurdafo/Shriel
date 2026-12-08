"""Stage 2: body fitting variants on the same footage, and their evaluation on held-out frames."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .fit import Clip, Fitter, Tape, load_clip_data, silhouette_metrics
from .smplx_model import SMPLX


VIEW_NAMES = {"front": "спереди", "back": "сзади", "left": "левый бок", "right": "правый бок", "diag": "под углом 45°"}


def view_of(yaw: float) -> str:
    """Bucket a viewing azimuth (0 front, 90 person's left, 180 back, 270 right)."""
    y = yaw % 360
    for name, centre in (("front", 0), ("left", 90), ("back", 180), ("right", 270)):
        d = min(abs(y - centre), 360 - abs(y - centre))
        if d <= 25:
            return name
    return "diag"


def make_tape_refresh(fitter: Fitter, targets_cm: dict, sex: str, log=print):
    """Re-detects the measurement levels with avatar.measure on the current measurement-pose mesh and
    calibrates the differentiable girths against it, so the optimiser chases exactly what the report measures."""
    from . import measure as M

    def refresh():
        with torch.no_grad():
            vm = fitter.measure_mesh()
            v = vm.cpu().numpy().copy()
        v[:, 1] -= v[:, 1].min()
        res = M.measure_body(v, fitter.faces_np, sex=sex)
        for name in ("bust", "waist", "hip"):
            if name not in targets_cm:
                continue
            lvl = M.level_of(res, name)  # metres above the floor
            fitter.tape_levels[name] = float(lvl)
            fitter.tape_targets[name] = targets_cm[name] / 100.0
            with torch.no_grad():
                g = float(fitter.tape.girth(vm, lvl))
            fitter.tape_bias[name] = res[name] / 100.0 - g
        return res

    return refresh


def choose_export_pose(fitter: Fitter, cfg: dict, height_cm: float, log=print) -> dict:
    """Export / measurement pose without self-intersections: the arms are lowered as far as the armpits allow,
    the legs are spread as little as the crotch allows. Runs the same OBJ checker that gates the export."""
    import tempfile
    from .fit import a_pose
    from .pipeline import canonical, mesh_quality
    fc = cfg["fit"]
    search = fc.get("export_pose_search") or {}
    arms = search.get("arm_down_deg") or [fc["export_arm_down_deg"]]
    legs = search.get("leg_out_deg") or [fc["export_leg_out_deg"]]

    def count(arm, leg):
        with torch.no_grad():
            v = canonical(fitter.measure_mesh(a_pose(arm, leg, fitter.dev)).cpu().numpy())
        with tempfile.TemporaryDirectory() as tmp:
            q = mesh_quality(v, fitter.faces_np, Path(tmp) / "pose.obj", height_cm)["checks"]
        get = lambda k: int(q.get(k, {}).get("value") or 0)
        return get("self_intersections_armpit_l") + get("self_intersections_armpit_r"), get("self_intersections_crotch")

    tried = {}
    arm, leg = arms[0], legs[0]
    for a in arms:
        tried[(a, leg)] = count(a, leg)
        arm = a
        if tried[(a, leg)][0] == 0:
            break
    else:
        arm = min(arms, key=lambda a: tried[(a, leg)][0])
    if tried[(arm, leg)][1] > 0:
        for l in legs[1:]:
            tried[(arm, l)] = count(arm, l)
            leg = l
            if tried[(arm, l)][1] == 0:
                break
        else:
            leg = min(legs, key=lambda l: tried[(arm, l)][1])
    fitter.measure_pose = a_pose(arm, leg, fitter.dev)
    res = {"arm_down_deg": arm, "leg_out_deg": leg, "armpit_pairs": tried[(arm, leg)][0], "crotch_pairs": tried[(arm, leg)][1],
           "tried": [{"arm": a, "leg": l, "armpit": c[0], "crotch": c[1]} for (a, l), c in tried.items()]}
    log(f"  поза экспорта: руки опущены на {arm}° от горизонтали, ноги разведены на {leg}°; пересечений в подмышках "
        f"{res['armpit_pairs']}, в шаге {res['crotch_pairs']}")
    return res


def repair_relief(fitter: Fitter, log=print, rounds: int = 12, rings: int = 4, damp: float = 0.6) -> dict:
    """Fades the relief out around self-intersections of the export-pose mesh in the clothing zone (ankles to chin)
    until none is left. The template alone does not intersect there, so the relief is the only possible cause."""
    from . import checks as C
    from .pipeline import canonical
    f = fitter.faces_np
    left, changed, first, best, stall = 0, 0, None, 10 ** 9, 0
    for _ in range(rounds):
        with torch.no_grad():
            v = canonical(fitter.measure_mesh().cpu().numpy().astype(np.float64))
        pairs = C.find_self_intersections(v, f)
        if len(pairs):
            mid = 0.5 * (v[f[pairs[:, 0]]].mean(1) + v[f[pairs[:, 1]]].mean(1))
            rel = mid[:, 1] / v[:, 1].max()
            pairs = pairs[(rel >= 0.05) & (rel <= 0.86)]
        left = int(len(pairs))
        first = left if first is None else first
        stall = 0 if left < best else stall + 1
        best = min(best, left)
        if not left or stall >= 3:   # what does not shrink is caused by the pose, not by the relief
            break
        s = torch.zeros(fitter.m.n_verts, 1, device=fitter.dev)
        s[torch.as_tensor(np.unique(f[pairs.ravel()]), device=fitter.dev)] = 1.0
        for _ in range(rings):
            s = ((s - 0.5 * torch.sparse.mm(fitter.L, s)) > 1e-6).float()
        for _ in range(2):
            s = s - 0.5 * torch.sparse.mm(fitter.L, s)
        fitter.offset_mask = fitter.offset_mask * (1.0 - damp * s.clamp(0, 1))
        if fitter.symmetric:
            fitter.offset_mask = torch.minimum(fitter.offset_mask, fitter.offset_mask[fitter.m.mirror])
        changed += 1
    if first:
        log(f"  рельеф: самопересечений в зоне одежды было {first}, осталось {left} (проходов гашения: {changed})")
    return {"before": first or 0, "left": left, "rounds": changed}


def fit_variant(model_path: Path, clip_dirs: list[Path], subject: dict, cfg: dict, variant: dict, device, log=print):
    """Runs one fitting variant on the training frames. Returns (fitter, info)."""
    fc = cfg["fit"]
    t0 = time.time()
    model = SMPLX(model_path, num_betas=variant.get("num_betas", fc["num_betas"]),
                  symmetric=fc.get("symmetric", True)).to(device)
    clips = [load_clip_data(d, device) for d in clip_dirs]
    fitter = Fitter(model, clips, cfg["camera"]["focal_px"], {**fc, "focal_ref_height": cfg["camera"]["ref_height"]}, device, log)
    tape_cm = subject["measurements_cm"]
    targets = {k: tape_cm[k] for k in subject.get("targets", []) if k in tape_cm}
    height_m = tape_cm["height"] / 100.0
    fitter.tape_targets["height"] = height_m
    fitter.init(height_m)
    use_video = variant.get("video", True)
    use_tape = variant.get("tape", True)
    use_offsets = variant.get("offsets", False)
    refresh = make_tape_refresh(fitter, targets, subject.get("sex", "female"), log)
    w = dict(fc["weights"])
    w_tape = w.pop("tape")
    it = {**fc["iters"], **variant.get("iters", {})}
    focal = ["focal"] if cfg["camera"].get("optimize_focal") else []
    lr_fit = {"betas": 0.03, "pose": 0.01, "cam_r": 0.004, "cam_t": 0.01}

    def snap(params, extra_w):
        """Final rounds: only the shape moves until avatar.measure agrees with every target."""
        for round_ in range(fc["snap_rounds"]):
            res = refresh()
            err = max(abs(res[k] - targets[k]) for k in targets)
            if err <= fc["snap_tol_cm"]:
                break
            fitter.run_stage(f"доводка {round_ + 1}", fc["snap_iters"],
                             {"tape": w_tape * fc["tape_boost"] * 20, **extra_w}, params,
                             {"betas": 0.004, "offsets": fc["offset_lr"] * 0.5}, tape_refresh=refresh, tape_every=15)

    if not use_video:
        # shape from the tape alone; the footage is only used afterwards to register cameras and pose
        fitter.run_stage("мерки", it["tape"], {"tape": w_tape * fc["tape_boost"], "beta": w["beta"] * 4}, ["betas"],
                         {"betas": 0.03}, tape_refresh=refresh)
        export_pose = choose_export_pose(fitter, cfg, tape_cm["height"], log)
        fitter.run_stage("мерки (поза экспорта)", max(it["tape"] // 3, 20), {"tape": w_tape * fc["tape_boost"], "beta": w["beta"] * 4},
                         ["betas"], {"betas": 0.01}, tape_refresh=refresh)
        snap(["betas"], {"beta": w["beta"]})
        fitter.run_stage("точки", it["keypoints"], {**w, "sil": 0, "beta": 0}, ["cam", "pose"],
                         {"pose": 0.02, "cam_r": 0.01, "cam_t": 0.02})
        fitter.run_stage("силуэт", it["silhouette"], {**w, "beta": 0}, ["cam", "pose"] + focal, lr_fit)
    else:
        fitter.run_stage("точки", it["keypoints"], {**w, "sil": 0, "tape": w_tape}, ["cam", "pose", "betas"],
                         {"betas": 0.01, "pose": 0.02, "cam_r": 0.01, "cam_t": 0.02})
        fitter.run_stage("силуэт", it["silhouette"], {**w, "tape": w_tape}, ["cam", "pose", "betas"] + focal, lr_fit)
        fitter.repair_cameras(w, [~c.holdout for c in clips])
        export_pose = choose_export_pose(fitter, cfg, tape_cm["height"], log)
        if use_tape:
            fitter.run_stage("мерки", it["tape"], {**w, "tape": w_tape * fc["tape_boost"]}, ["cam", "pose", "betas"],
                             {"betas": 0.02, "pose": 0.005, "cam_r": 0.002, "cam_t": 0.005}, tape_refresh=refresh)
        if use_offsets:
            fitter.enable_offsets("body")
            stage_w = {**w, "tape": w_tape * (fc["tape_boost"] if use_tape else 1.0), **fc["offset_weights"]}
            fitter.run_stage("рельеф", it["offsets"], stage_w, ["cam", "pose", "betas", "offsets"],
                             {"betas": 0.005, "pose": 0.003, "cam_r": 0.002, "cam_t": 0.004, "offsets": fc["offset_lr"]},
                             tape_refresh=refresh if use_tape else None)
            repair_relief(fitter, log)   # folds of the relief itself first, so that they do not steer the pose choice
            export_pose = choose_export_pose(fitter, cfg, tape_cm["height"], log)  # the relief may have closed a gap
            export_pose["relief_repair"] = repair_relief(fitter, log)
        if use_tape:
            sil = {k: w[k] for k in ("sil", "in", "rim", "cov")}
            for _ in range(4 if use_offsets else 1):
                snap(["betas"] + (["offsets"] if use_offsets else []), {**sil, **(fc["offset_weights"] if use_offsets else {})})
                if not use_offsets:
                    break
                export_pose["relief_repair"] = repair_relief(fitter, log)
                if not export_pose["relief_repair"]["rounds"]:
                    break
            else:
                snap(["betas"], sil)
        else:
            # scale only: the height must still be exact
            fitter.run_stage("рост", 40, {"tape": w_tape * 200}, ["betas"], {"betas": 0.002})
    info = {"seconds": round(time.time() - t0, 1), "stages": fitter.history, "num_betas": model.num_betas,
            "focal_px": float(fitter.focal), "export_pose": export_pose}
    return fitter, info


def fit_cameras_only(fitter: Fitter, frames_sel: list[np.ndarray], iters: int, w: dict):
    """Camera-only registration (used for held-out frames: shape and pose stay frozen)."""
    fitter.run_stage("камеры проверки", iters, {**w, "tape": 0, "beta": 0, "pose": 0, "camsm": 0, "focal": 0}, ["cam"],
                     {"cam_r": 0.004, "cam_t": 0.01}, frames_sel=frames_sel, rim_every=10)
    fitter.repair_cameras(w, frames_sel)


def evaluate(fitter: Fitter, frames_sel: list[np.ndarray]) -> dict:
    """Silhouette metrics on the selected frames (below the neck: hair is not part of the body model)."""
    rows = []
    focal = float(fitter.focal)
    for ci, clip in enumerate(fitter.clips):
        sel = np.where(frames_sel[ci])[0]
        if not len(sel):
            continue
        masks = fitter.render_masks(ci, sel)
        yaw = fitter.yaw_deg(ci)
        neck = fitter.neck_row(ci)
        with torch.no_grad():
            depth = fitter.cam_t[ci][:, 2].cpu().numpy()
        W, H = clip.size
        f = focal * H / fitter.cfg["focal_ref_height"]
        for fr in sel:
            mm = depth[fr] / f * 1000.0
            m = silhouette_metrics(masks[int(fr)], clip.masks[fr], neck[fr], mm)
            m.update(clip=clip.name, frame=clip.names[fr], yaw=float(yaw[fr]), view=view_of(float(yaw[fr])))
            rows.append(m)
    out = {"frames": rows}
    for key in ("iou", "contour_mean_mm", "contour_p90_mm"):
        vals = [r[key] for r in rows if key in r]
        out[key] = float(np.mean(vals)) if vals else None
    out["iou_min"] = float(min(r["iou"] for r in rows)) if rows else None
    by = {}
    for v in ("front", "back", "left", "right", "diag"):
        rr = [r for r in rows if r["view"] == v]
        if rr:
            by[v] = {"frames": len(rr), "iou": float(np.mean([r["iou"] for r in rr])),
                     "contour_mean_mm": float(np.mean([r.get("contour_mean_mm", np.nan) for r in rr]))}
    out["by_view"] = by
    return out


def cross_check(model_path: Path, clip_dirs: list[Path], state: dict, cfg: dict, device, log=print):
    """Independent footage (another session): the finished shape is frozen, only pose and cameras are registered.
    Every frame is a validation frame. Returns (fitter, metrics)."""
    fc = {**cfg["fit"], "focal_ref_height": cfg["camera"]["ref_height"]}
    model = SMPLX(model_path, num_betas=state["betas"].shape[1], symmetric=cfg["fit"].get("symmetric", True)).to(device)
    clips = [load_clip_data(d, device) for d in clip_dirs]
    ft = Fitter(model, clips, state["focal"], fc, device, log)
    ft.betas = torch.as_tensor(state["betas"], device=device)
    if state.get("offsets") is not None:
        ft.fixed_offsets = torch.as_tensor(state["offsets"], device=device, dtype=torch.float32)
    if state.get("expr") is not None:
        ft.expr = torch.as_tensor(state["expr"], device=device)
        ft.jaw = torch.as_tensor(state["jaw"], device=device)
    ft.tape_targets.clear()
    ft.init(float(state["height_m"]))
    w = {**fc["weights"], "tape": 0.0, "beta": 0.0}
    every = [np.ones(c.n, bool) for c in clips]
    it = fc["iters"]
    ft.run_stage("другая съёмка: точки", it["keypoints"], {**w, "sil": 0}, ["cam", "pose"],
                 {"pose": 0.02, "cam_r": 0.01, "cam_t": 0.02}, frames_sel=every)
    ft.run_stage("другая съёмка: силуэт", max(it["silhouette"] // 2, 40), w, ["cam", "pose", "focal"],
                 {"pose": 0.01, "cam_r": 0.004, "cam_t": 0.01}, frames_sel=every)
    ft.repair_cameras(w, every)
    return ft, evaluate(ft, every)
