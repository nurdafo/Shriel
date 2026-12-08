"""End-to-end run: videos + tape -> OBJ for CLO 3D, GLB, measurement report, overlays.

Stages: prepare -> body fit (one or several variants) -> head / hair -> texture -> export -> checks -> report.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from . import bodyfit as BF
from . import measure as M
from . import overlay as O
from .fit import Fitter, a_pose
from .prepare import prepare
from .raster import look_at_camera, render_parts
from .smplx_model import SMPLX, J


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    return o


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(data), ensure_ascii=False, indent=1), encoding="utf-8")


def canonical(v: np.ndarray) -> np.ndarray:
    """Pipeline convention: feet at Y=0, centred on X/Z."""
    v = v.copy()
    v[:, 1] -= v[:, 1].min()
    v[:, 0] -= (v[:, 0].min() + v[:, 0].max()) / 2
    v[:, 2] -= (v[:, 2].min() + v[:, 2].max()) / 2
    return v


def measure_table(mesh_cm: dict, tape: dict, targets: list[str]) -> list[dict]:
    rows = []
    names = list(dict.fromkeys(list(tape) + [n for n in M.MEASURES if n not in tape]))
    for n in names:
        t, m = tape.get(n), mesh_cm.get(n)
        if m is None and t is None:
            continue
        rows.append({"name": n, "tape": t, "mesh": None if m is None else round(float(m), 1),
                     "delta": None if (t is None or m is None) else round(float(m) - float(t), 1),
                     "target": n in targets})
    return rows


def mesh_quality(v: np.ndarray, f: np.ndarray, out_obj: Path, height_cm: float) -> dict:
    """Geometry checks of a body-only mesh through the same OBJ checker that gates the final export."""
    from . import checks as C
    from . import export as E
    out_obj.parent.mkdir(parents=True, exist_ok=True)
    v, f, _, _, _ = E.cap_holes(v, f)
    E.write_obj(out_obj, [{"name": "body", "vertices": v, "faces": f}], unit="cm")
    rep = C.check_avatar_obj(out_obj, height_cm, "cm", require_hair=False, require_uv=False, require_texture=False,
                             require_normals=False)
    pick = {}
    for c in rep["checks"]:
        pick[c["id"]] = {"value": c.get("value"), "status": c.get("status"), "message": c.get("message")}
    return {"passed": rep["passed"], "summary": rep["summary"], "checks": pick}


# ----------------------------------------------------------------------------- overlays
def view_overlays(fitter: Fitter, out_dir: Path, tag: str, prefer_holdout: bool = True) -> dict:
    """One overlay per cardinal view (front, back, left, right) and a sheet of all held-out frames."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cands = []
    for ci, clip in enumerate(fitter.clips):
        yaw = fitter.yaw_deg(ci)
        for f in range(clip.n):
            cands.append((ci, f, float(yaw[f]), bool(clip.holdout[f])))
    files = {}
    for name, centre in (("front", 0), ("left", 90), ("back", 180), ("right", 270)):
        def dist(c):
            d = min(abs(c[2] - centre), 360 - abs(c[2] - centre))
            return d + (0 if (c[3] or not prefer_holdout) else 6)  # prefer held-out frames when they are close
        ci, f, yaw, hold = min(cands, key=dist)
        clip = fitter.clips[ci]
        img = cv2.imread(str(clip.dir / "frames" / clip.names[f]))
        mm = fitter.render_masks(ci, [f])[f]
        label = f"{BF.VIEW_NAMES[name]}: {yaw:.0f} deg, {'проверочный кадр' if hold else 'кадр подгонки'}"
        ov = O.overlay_frame(img, mm, clip.masks[f], "", 1.0)
        path = out_dir / f"{tag}_{name}.jpg"
        O.save(path, ov)
        files[name] = {"file": path.name, "yaw": yaw, "holdout": hold, "clip": clip.name, "frame": clip.names[f], "label": label}
    tiles = []
    for ci, f, yaw, hold in cands:
        if not hold:
            continue
        clip = fitter.clips[ci]
        img = cv2.imread(str(clip.dir / "frames" / clip.names[f]))
        mm = fitter.render_masks(ci, [f])[f]
        tiles.append(O.overlay_frame(img, mm, clip.masks[f], f"{yaw:.0f} deg", 0.35))
    if tiles:
        O.save(out_dir / f"{tag}_holdout.jpg", O.grid(tiles, 7))
        files["holdout_sheet"] = f"{tag}_holdout.jpg"
    return files


# ----------------------------------------------------------------------------- body variants
def run_body_variant(name: str, variant: dict, ctx: dict) -> dict:
    cfg, subject, log, dev = ctx["cfg"], ctx["subject"], ctx["log"], ctx["device"]
    log(f"== Вариант «{name}»: {variant.get('title', '')}")
    fitter, info = BF.fit_variant(ctx["root"] / cfg["models"]["smplx"], ctx["clips"]["body"], subject, cfg, variant, dev, log)
    w = {k: v for k, v in cfg["fit"]["weights"].items()}
    hold = [c.holdout for c in fitter.clips]
    BF.fit_cameras_only(fitter, hold, cfg["fit"].get("holdout_iters", 150), w)
    ev_hold = BF.evaluate(fitter, hold)
    ev_train = BF.evaluate(fitter, [~h for h in hold])
    with torch.no_grad():
        v = canonical(fitter.measure_mesh().cpu().numpy())
    f = fitter.faces_np
    meas = M.measure_body(v, f, sex=subject.get("sex", "female"))
    tape = subject["measurements_cm"]
    targets = subject.get("targets", [])
    vdir = ctx["out"] / "variants" / name
    quality = mesh_quality(v, f, vdir / "body.obj", tape["height"])
    table = measure_table(meas, tape, targets)
    tgt_err = max(abs(r["delta"]) for r in table if r["target"] and r["delta"] is not None)
    chk = [abs(r["delta"]) for r in table if (not r["target"]) and r["delta"] is not None]
    res = {
        "name": name, "title": variant.get("title", name), "seconds": info["seconds"], "info": info,
        "holdout": {k: v_ for k, v_ in ev_hold.items() if k != "frames"}, "holdout_frames": ev_hold["frames"],
        "train": {k: v_ for k, v_ in ev_train.items() if k != "frames"},
        "table": table, "target_max_abs_cm": tgt_err,
        "check_mean_abs_cm": float(np.mean(chk)) if chk else None,
        "quality": quality, "levels": meas["levels"], "methods": meas["method"], "warnings": meas.get("warnings", []),
        "betas_max_abs": float(fitter.betas.detach().abs().max()),
        "offset_max_mm": 0.0 if fitter.offsets() is None else float(fitter.offsets().norm(dim=-1).max() * 1000),
    }
    res["overlays"] = view_overlays(fitter, vdir, "overlay")
    state = fitter.state()
    state["height_m"] = tape["height"] / 100.0
    torch.save(state, vdir / "state.pt")
    write_json(vdir / "result.json", res)
    log(f"   итог: цели ±{tgt_err:.2f} см, проверочные кадры IoU {ev_hold['iou']:.3f}, контур {ev_hold['contour_mean_mm']:.1f} мм, "
        f"{info['seconds']:.0f} с")
    return {"result": res, "fitter": fitter, "state": state, "mesh": (v, f)}


def choose_variant(results: dict[str, dict], cfg: dict, log=print) -> tuple[str, list[str]]:
    """Targets must be met; then the lowest held-out contour error with a clean mesh; ties go to the faster one."""
    sel = cfg["select"]
    notes = []
    ok = {n: r for n, r in results.items() if r["target_max_abs_cm"] <= sel["target_tol_cm"]}
    if not ok:
        notes.append("Ни один вариант не попал в целевые обхваты в пределах допуска; выбран ближайший к целям.")
        best = min(results, key=lambda n: results[n]["target_max_abs_cm"])
        return best, notes
    for n in results:
        if n not in ok:
            notes.append(f"«{results[n]['title']}» отклонён: цели не достигнуты (макс. {results[n]['target_max_abs_cm']:.1f} см).")
    clean = {n: r for n, r in ok.items() if r["quality"]["checks"].get("self_intersections", {}).get("status") != "FAIL"}
    if clean and len(clean) < len(ok):
        for n in ok:
            if n not in clean:
                notes.append(f"«{ok[n]['title']}» отклонён: самопересечения сетки.")
        ok = clean
    score = {n: r["holdout"]["contour_mean_mm"] for n, r in ok.items()}
    best = min(score, key=score.get)
    close = [n for n in ok if score[n] <= score[best] * (1 + sel["tie_fraction"])]
    if len(close) > 1:
        fastest = min(close, key=lambda n: ok[n]["seconds"])
        if fastest != best:
            notes.append(f"«{ok[best]['title']}» и «{ok[fastest]['title']}» сопоставимы по профилю "
                         f"({score[best]:.1f} и {score[fastest]:.1f} мм); выбран более быстрый.")
            best = fastest
    return best, notes


# ----------------------------------------------------------------------------- renders
def turnaround(parts: list[dict], out: Path, fitter: Fitter | None, yaws=(0, 45, 90, 180, 270, 315), size=(540, 960)):
    """Avatar renders next to the nearest source frames for every requested azimuth."""
    W, H = size
    allv = np.concatenate([p["vertices"] for p in parts])
    height = allv[:, 1].max()
    W = int(max(W, H * 1.08 * 2 * np.abs(allv[:, [0, 2]]).max() / height))  # arms must fit into the picture
    target = np.array([0.0, height * 0.5, 0.0])
    focal = 1.9 * H
    dist = focal * height / (0.9 * H)
    names = {0: "спереди", 45: "45° слева", 90: "левый бок", 180: "сзади", 270: "правый бок", 315: "45° справа",
             135: "сзади слева", 225: "сзади справа"}
    cands = []
    if fitter is not None:
        for ci, clip in enumerate(fitter.clips):
            yaw = fitter.yaw_deg(ci)
            for f in range(clip.n):
                cands.append((ci, f, float(yaw[f])))
    cols = []
    for yaw in yaws:
        R, t = look_at_camera(yaw, target, dist)
        img = render_parts(parts, R, t, focal, H, W)
        cv2.rectangle(img, (0, 0), (W, 28), (255, 255, 255), -1)
        cv2.putText(img, f"{yaw} deg", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1, cv2.LINE_AA)
        col = [img]
        if cands:
            ci, f, y = min(cands, key=lambda c: min(abs(c[2] - yaw), 360 - abs(c[2] - yaw)))
            clip = fitter.clips[ci]
            src = cv2.imread(str(clip.dir / "frames" / clip.names[f]))
            sw = int(src.shape[1] * H / src.shape[0])
            src = cv2.resize(src, (sw, H), interpolation=cv2.INTER_AREA)
            pad = max(W - sw, 0)
            src = cv2.copyMakeBorder(src, 0, 0, pad // 2, pad - pad // 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))[:, :W]
            cv2.rectangle(src, (0, 0), (W, 28), (255, 255, 255), -1)
            cv2.putText(src, f"video {y:.0f} deg", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1, cv2.LINE_AA)
            col.insert(0, src)
        cols.append(np.vstack(col))
    sheet = np.hstack(cols)
    O.save(out, sheet)
    return {"file": out.name, "yaws": list(yaws), "labels": [names.get(y, str(y)) for y in yaws]}


# ----------------------------------------------------------------------------- main
def run(subject_path: Path, config_path: Path, out_dir: Path | None = None, compare: bool = False,
        method: str | None = None, skip_head: bool = False, skip_texture: bool = False, fast: bool = False,
        log=print) -> dict:
    t_start = time.time()
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    subject = yaml.safe_load(Path(subject_path).read_text(encoding="utf-8"))
    if fast:  # smoke test: a fraction of the iterations
        for k in cfg["fit"]["iters"]:
            cfg["fit"]["iters"][k] = max(20, cfg["fit"]["iters"][k] // 8)
        for k in cfg["head"]["iters"]:
            cfg["head"]["iters"][k] = max(20, cfg["head"]["iters"][k] // 8)
        cfg["fit"]["snap_rounds"] = 2
    sid = subject["id"]
    work = root / "work" / sid
    out = Path(out_dir) if out_dir else root / "output" / sid
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Аватар «{sid}»: устройство {device}, результат в {out}")

    log("== Этап 1. Кадры, маски, ключевые точки")
    clips = prepare(subject, cfg, work, root, log)
    ctx = {"cfg": cfg, "subject": subject, "log": log, "device": device, "root": root, "clips": clips, "out": out}
    tape = subject["measurements_cm"]
    targets = subject.get("targets", [])

    log("== Этап 2. Подгонка тела")
    variants = cfg["variants"]
    chosen = method or cfg["fit"].get("method", "auto")
    names = list(variants) if (compare or chosen == "auto") else [chosen]
    runs = {}
    for n in names:
        runs[n] = run_body_variant(n, variants[n], ctx)
    results = {n: r["result"] for n, r in runs.items()}
    for n in variants:  # variants compared in an earlier --compare run stay in the report
        cached = out / "variants" / n / "result.json"
        if n not in results and cached.exists() and not fast:
            results[n] = {**json.loads(cached.read_text(encoding="utf-8")), "cached": True}
    notes = []
    if len(results) > 1:  # the selection rule is applied to every known variant, cached ones included
        auto, notes = choose_variant(results, cfg, log)
        best = auto if len(names) > 1 else names[0]
        if best != auto:
            notes.append(f"По правилу отбора лучший вариант — «{auto}»; использован «{best}», заданный в настройках (fit.method).")
        log(f"   выбран вариант «{best}»")
    else:
        best = names[0]
    final = runs.pop(best)
    runs.clear()  # the other fitters are no longer needed
    torch.cuda.empty_cache()
    fitter: Fitter = final["fitter"]
    state = final["state"]
    body_v, faces = final["mesh"]
    report = {"subject": sid, "chosen": best, "selection_notes": notes, "variants": results,
              "final": final["result"], "tape": tape, "targets": targets}

    # ---- previous avatar with the same measures and the same frames -----------------------------
    base = subject.get("baseline")
    if base and Path(base["obj"]).exists():
        log("== Сравнение с предыдущим аватаром")
        from .baseline import evaluate_rigid_mesh
        bv, bf = M.load_mesh(base["obj"], unit=base.get("unit", "m"))
        bv = canonical(bv)
        bm = M.measure_body(bv, bf, sex=subject.get("sex", "female"))
        hold = [c.holdout for c in fitter.clips]
        bft = evaluate_rigid_mesh(bv, bf, fitter, hold, dict(cfg["fit"]["weights"]), log=log)
        bev = BF.evaluate(bft, hold)
        bdir = out / "baseline"
        rep = {"name": base.get("name", "предыдущий аватар"), "table": measure_table(bm, tape, targets),
               "holdout": {k: v for k, v in bev.items() if k != "frames"},
               "quality": mesh_quality(bv, bf, bdir / "body.obj", tape["height"]),
               "overlays": view_overlays(bft, bdir, "overlay"),
               "note": "Старая сетка не меняет позу: к кадрам подгонялась только камера, поэтому расхождение "
                       "в руках частично связано с позой, а не с формой."}
        if base.get("report") and Path(base["report"]).exists():
            old = json.loads(Path(base["report"]).read_text(encoding="utf-8"))
            rep["own_report"] = {k: old.get(k) for k in ("holdoutIoU", "measurements", "tapeErrorMm", "untangle", "lowConfidence")}
        report["baseline"] = rep
        del bft

    parts = [{"name": "body", "vertices": body_v, "faces": faces, "role": "body"}]
    extras = {}
    if not skip_head and clips.get("head"):
        from .stage_head import run_head
        extras = run_head(ctx, fitter, state, report)
        body_v = extras.get("body_vertices", body_v)
        parts[0]["vertices"] = body_v
        if extras.get("hair") is not None:
            parts.append({"name": "hair", "vertices": extras["hair"][0], "faces": extras["hair"][1], "role": "hair",
                          "color": (0.16, 0.12, 0.10)})
        # the head stage must not change the tape targets
        meas = M.measure_body(body_v, faces, sex=subject.get("sex", "female"))
        report["final"]["table"] = measure_table(meas, tape, targets)
        report["final"]["levels"] = meas["levels"]
        state = fitter.state()
        state["height_m"] = tape["height"] / 100.0
        report["final"]["quality"] = mesh_quality(body_v, faces, out / "variants" / best / "body_with_head.obj", tape["height"])
    torch.save(state, out / "state.pt")
    mir = fitter.m.mirror.cpu().numpy()
    centred = body_v - np.array([0.5 * (body_v[:, 0] + body_v[mir, 0]).mean(), 0.0, 0.0])
    gap = np.linalg.norm(centred - centred[mir] * np.array([-1.0, 1.0, 1.0]), axis=1) * 1000.0
    report["symmetry"] = {"enforced": bool(fitter.symmetric), "max_mm": float(gap.max()), "mean_mm": float(gap.mean()),
                          "p95_mm": float(np.percentile(gap, 95))}
    log(f"   симметрия тела: левая и правая половины расходятся в среднем на {gap.mean():.2f} мм, максимум {gap.max():.2f} мм")
    if os.environ.get("AVATAR_DEV_DUMP"):  # development only: lets tools/dev_texture.py rerun the texture stage alone
        keep = fitter.log, getattr(extras.get("head_fitter"), "log", None)
        fitter.log = print
        if extras.get("head_fitter") is not None:
            extras["head_fitter"].log = print
        torch.save({"fitter": fitter, "extras": extras, "parts": parts}, os.environ["AVATAR_DEV_DUMP"])
        fitter.log = keep[0]
        if extras.get("head_fitter") is not None:
            extras["head_fitter"].log = keep[1]
    rdir = out / "report"
    rdir.mkdir(exist_ok=True)
    if not skip_texture:
        from .stage_texture import run_texture
        if fast:
            cfg["texture"]["size"] = 1024
        run_texture(ctx, fitter, extras, parts, report)
    if extras.get("head_fitter") is not None:
        from .stage_head import face_closeups
        report["face_closeups"] = face_closeups(extras, parts, rdir / "face.jpg")

    # ---- independent footage: the same person filmed in another session ---------------------------
    if clips.get("check"):
        log("== Проверка на другой съёмке")
        try:
            cft, cev = BF.cross_check(root / cfg["models"]["smplx"], clips["check"], state, cfg, device, log)
            report["cross_check"] = {**{k: v for k, v in cev.items() if k != "frames"},
                                     "frames_good": int(sum(r["iou"] >= 0.85 for r in cev["frames"])),
                                     "good": {k: float(np.mean([r[k] for r in cev["frames"] if r["iou"] >= 0.85]))
                                              for k in ("iou", "contour_mean_mm") if any(r["iou"] >= 0.85 for r in cev["frames"])},
                                     "frames": len(cev["frames"]), "overlays": view_overlays(cft, rdir, "check", prefer_holdout=False),
                                     "clips": [c.name for c in cft.clips]}
            log(f"   другая съёмка: IoU {cev['iou']:.3f}, контур {cev['contour_mean_mm']:.1f} мм")
            del cft
        except Exception as e:
            report["cross_check"] = {"error": str(e)}
            log(f"   проверка на другой съёмке не выполнена: {e}")
        torch.cuda.empty_cache()

    log("== Экспорт и проверки")
    from . import checks as C
    from . import export as E
    unit = cfg["export"]["unit"]
    for old in ("avatar.obj", "avatar.mtl", "avatar_body.obj", "avatar_hair.obj", "avatar.glb"):
        (out / old).unlink(missing_ok=True)
    exp_parts = []
    for p in parts:
        q = {k: p[k] for k in ("name", "vertices", "faces", "role") if k in p}
        if p.get("uvs") is not None:
            q.update(uvs=p["uvs"], uv_faces=p["uv_faces"], texture=p.get("texture"))
        if p["name"] == "body":  # SMPL-X leaves the mouth open; CLO needs a closed collision surface
            cv_, cf_, cuv, cuvf, _ = E.cap_holes(q["vertices"], q["faces"], q.get("uvs"), q.get("uv_faces"))
            q.update(vertices=cv_, faces=cf_)
            if cuv is not None:
                q.update(uvs=cuv, uv_faces=cuvf)
        q["material"] = {"name": p["name"], "kd": p.get("color", (0.8, 0.8, 0.8))}
        exp_parts.append(q)
    exp = E.export_avatar(out, "avatar", exp_parts, unit=unit, height_cm=tape["height"],
                          max_texture=cfg["export"].get("glb_max_texture", 2048))
    has_tex = any(p.get("texture") is not None for p in parts)
    chk = C.check_avatar_obj(out / "avatar.obj", tape["height"], unit, require_hair=len(parts) > 1,
                             require_uv=has_tex, require_texture=has_tex)
    write_json(out / "checks.json", chk)
    report["export"] = {"unit": unit, "files": exp, "checks": {"passed": chk["passed"], "summary": chk["summary"],
                        "items": [{k: c.get(k) for k in ("id", "title", "value", "threshold", "status", "message")} for c in chk["checks"]]}}
    log("   " + C.format_table(chk).replace("\n", "\n   "))

    log("== Отчёт")
    report["overlays"] = view_overlays(fitter, rdir, "overlay")
    report["turnaround"] = turnaround([E.capped_part(p) if p["name"] == "body" else dict(p) for p in parts],
                                      rdir / "turnaround.jpg", fitter)
    report["fast"] = bool(fast)
    report["config"] = {"fit": cfg["fit"], "head": cfg["head"], "texture": cfg["texture"], "camera": cfg["camera"]}
    report["seconds_total"] = round(time.time() - t_start, 1)
    write_json(out / "report.json", report)
    from .report import write_report
    write_report(out, report, cfg, subject)
    log(f"Готово за {report['seconds_total']:.0f} с. OBJ: {out / 'avatar.obj'}; отчёт: {out / 'report.html'}")
    return report
