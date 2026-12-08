"""Per-clip COLMAP SfM on indexed videos: tools/run_sfm.py subjects/p01/subject.yaml [--variant masked|full|both] [clip ...]"""
import argparse
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from avatar.cams.colmap import run_sfm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject")
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--variant", default="both")
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    subject = yaml.safe_load(Path(a.subject).read_text(encoding="utf-8"))
    variants = ["masked", "full"] if a.variant == "both" else [a.variant]
    for group, clips in subject["videos"].items():
        for c in clips:
            name = f"{group}_{c['id']}"
            if a.clips and name not in a.clips:
                continue
            for v in variants:
                t = time.time()
                r = run_sfm(ROOT / "work" / subject["id"] / name / "video", variant=v, every=a.every, force=a.force)
                print(f"{name}/{v}: ok={r.get('ok')} {time.time() - t:.0f} с", flush=True)


if __name__ == "__main__":
    main()
