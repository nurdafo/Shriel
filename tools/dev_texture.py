"""Dev: texture stage alone on a dump written by the pipeline (set AVATAR_DEV_DUMP=work/p01/_dev_tex.pt for a run).
Usage: dev_texture.py [dump.pt]  ->  work/p01/_dev_face.jpg, work/p01/_dev_turn.jpg"""
import sys
from pathlib import Path
import torch, yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from avatar.stage_texture import run_texture
from avatar.stage_head import face_closeups
from avatar.pipeline import turnaround

cfg = yaml.safe_load((ROOT / "config/default.yaml").read_text(encoding="utf-8"))
subject = yaml.safe_load((ROOT / "subjects/p01/subject.yaml").read_text(encoding="utf-8"))
d = torch.load(sys.argv[1] if len(sys.argv) > 1 else ROOT / "work/p01/_dev_tex.pt", weights_only=False)
ctx = {"cfg": cfg, "subject": subject, "log": print, "device": torch.device("cuda"), "root": ROOT, "out": ROOT / "work/p01/_dev_out"}
(ROOT / "work/p01/_dev_out/report").mkdir(parents=True, exist_ok=True)
report = {}
run_texture(ctx, d["fitter"], d["extras"], d["parts"], report)
face_closeups(d["extras"], d["parts"], ROOT / "work/p01/_dev_face.jpg")
turnaround([dict(p) for p in d["parts"]], ROOT / "work/p01/_dev_turn.jpg", d["fitter"])
print({k: v for k, v in report["texture"].items() if k != "coverage"})
