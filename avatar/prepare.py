"""Stage 1: frames, mattes and keypoints for every clip of a subject (cached in the work folder)."""
from __future__ import annotations

from pathlib import Path

from . import frames as F


def prepare(subject: dict, cfg: dict, work: Path, root: Path, log=print) -> dict:
    """Returns {group: [clip_dir, ...]} for groups body / head / check."""
    pc = cfg["prepare"]
    matter = None
    out: dict[str, list[Path]] = {}
    for group, key in (("body", "body"), ("head", "head"), ("check", "check")):
        out[group] = []
        for clip in (subject.get("videos", {}).get(group) or []):
            d = work / f"{group}_{clip['id']}"
            video = Path(clip["path"])
            if not video.is_absolute():
                video = root / video
            meta = F.extract_frames(video, d, pc[f"{key}_frames"], pc.get(f"{key}_holdout_every", 0))
            missing = [f for f in meta["frames"] if not (d / "masks" / (Path(f["name"]).stem + ".png")).exists()]
            if missing:
                if matter is None:
                    matter = F.Matter(root / cfg["models"]["matting"])
                log(f"  маски: {d.name} ({len(missing)} кадров)")
                F.compute_mattes(d, matter)
            if not (d / "keypoints.npz").exists():
                log(f"  ключевые точки: {d.name}")
                F.compute_keypoints(d, root / cfg["models"]["pose"])
            if group == "head" and not (d / "face.npz").exists():
                F.compute_face_landmarks(d, root / cfg["models"]["face"])
            out[group].append(d)
    return out
