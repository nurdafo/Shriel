"""Visual check of a body fit: reference person mask (green) and the model contour (red) on the same keyframes,
plus a strip of the model mesh alone. Local file only (client imagery is never uploaded).

tools/overlay_fit.py subjects/p01/subject.yaml --tag B1_dev [--role train] [--n 3] [clip]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from avatar.bodymodel.mhr import MHRBody  # noqa: E402
from avatar.eval import metrics as M  # noqa: E402
from avatar.mvfit import _rotvec_to_matrix  # noqa: E402
from avatar.scene import keyframes, load_scene, read_img, read_mask  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject")
    ap.add_argument("clip", nargs="?", default="body_front")
    ap.add_argument("--tag", default="B1_dev")
    ap.add_argument("--role", default="train")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    subject = yaml.safe_load(Path(a.subject).read_text(encoding="utf-8"))
    sid = subject["id"]
    st = torch.load(ROOT / "work" / sid / a.tag / "state.pt", weights_only=False)
    c = st["clips"].index(a.clip)
    m = MHRBody(device="cpu")
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
    off = None if st["offsets"] is None else T(st["offsets"])[None]
    with torch.no_grad():
        v, _ = m(T(st["shape"]), T(st["pose"][c]), offsets=off)
        R = _rotvec_to_matrix(T(st["rot"][c]))
        v = float(np.exp(st["logs"][c][0])) * (v[0] @ R.T + T(st["trans"][c]))
    v = v.numpy().astype(np.float64)
    s = load_scene(ROOT / "work" / sid / a.clip)
    fr = keyframes(s, a.role)
    fr = fr[np.linspace(0, len(fr) - 1, a.n).round().astype(int)]
    W, H = [int(x) for x in s["size"]]
    tiles = []
    for i in fr:
        img = read_img(s, i)
        mk = read_mask(s, i)
        sil, _, _ = M.render(v, m.faces_np, s["K"], s["R"][i], s["t"][i], H, W)
        ov = img.copy()
        ov[mk] = (0.55 * ov[mk] + [0, 110, 0]).astype(np.uint8)
        e = cv2.dilate(M.edge(sil).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        ov[e] = (0, 0, 255)
        iou = (sil & mk).sum() / max((sil | mk).sum(), 1)
        cv2.putText(ov, f"IoU {iou:.3f}  az {s['az'][i]:.0f}", (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
        tiles.append(cv2.resize(ov, (W // 2, H // 2), interpolation=cv2.INTER_AREA))
    out = Path(a.out) if a.out else ROOT / "work" / sid / a.tag / f"overlay_{a.clip}_{a.role}.jpg"
    cv2.imwrite(str(out), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(out)


if __name__ == "__main__":
    main()
