"""Index every video of a subject (whole video, all frames): tools/run_index.py subjects/p01/subject.yaml"""
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from avatar.video_index import index_video  # noqa: E402


def main():
    subj_path = Path(sys.argv[1])
    subject = yaml.safe_load(subj_path.read_text(encoding="utf-8"))
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    pose_model = ROOT / cfg["models"].get("pose_heavy", "models/pose_heavy.task")
    only = set(sys.argv[2:])
    for group, clips in subject["videos"].items():
        for c in clips:
            name = f"{group}_{c['id']}"
            if only and name not in only:
                continue
            t = time.time()
            idx = index_video(c["path"], ROOT / "work" / subject["id"] / name / "video", pose_model)
            print(f"{name}: {len(idx['sharp'])} кадров за {time.time() - t:.0f} с", flush=True)


if __name__ == "__main__":
    main()
