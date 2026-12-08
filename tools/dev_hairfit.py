"""Dev: rebuild the hair mesh on a saved head fit (work/p01/_dev_head_ft.pt from dev_head.py) and measure it
against the head close-up: silhouette width of head + hair per view and how much of the ears the hair covers.
Usage: dev_hairfit.py [key=value ...] [out=name]   (overrides of cfg["head"], e.g. hair_blob_r_m=0.02)
Writes work/p01/<name or _dev_hairfit>.jpg and prints the metrics."""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from avatar import overlay as O
from avatar.headfit import build_hair
from avatar.raster import render_parts
from avatar.stage_head import ear_vertices, hair_metrics

cfg = yaml.safe_load((ROOT / "config/default.yaml").read_text(encoding="utf-8"))
out = "_dev_hairfit"
for a in sys.argv[1:]:
    k, v = a.split("=", 1)
    if k == "out":
        out = v
        continue
    cfg["head"][k] = yaml.safe_load(v)
d = torch.load(ROOT / "work/p01/_dev_head_ft.pt", weights_only=False)
ft, hair_maps = d["ft"], d["hair_maps"]
ft.log = print
hair = build_hair(ft, hair_maps, cfg, print)
print({k: v for k, v in ft.hair_stats.items() if "cm3" in k or k == "blobs"})
m = hair_metrics(ft, hair, hair_maps)
for k, v in m.items():
    if k != "frames":
        print(k, v)

# ---- picture: source with outlines (magenta = person, green = avatar head + hair) and the avatar render
clip = ft.clips[0]
W, H = clip.size
focal = float(ft.focal) * H / ft.cfg["focal_ref_height"]
with torch.no_grad():
    V = ft.body(0)[0][0].cpu().numpy()
    R, t = ft.cam(0)
    R, t = R.cpu().numpy(), t.cpu().numpy()
yaw = ft.yaw_deg(0)
ears = ear_vertices(ft)
col = np.tile(np.array([[0.80, 0.72, 0.66]], np.float32), (len(V), 1))
col[ears] = (0.9, 0.2, 0.2)
parts = [{"vertices": V, "faces": ft.faces_np, "vertex_colors": col}]
if hair is not None:
    parts.append({"vertices": hair[0], "faces": hair[1], "color": (0.25, 0.18, 0.14)})
rows = {r["frame"]: r for r in m["frames"]}
tiles = []
for target in (0, 45, 90, 135, 160, 180, 200, 225, 270, 315):
    dd = np.minimum(np.abs(yaw - target), 360 - np.abs(yaw - target))
    f = int(dd.argmin())
    img = cv2.imread(str(clip.dir / "frames" / clip.names[f]))
    sx, sy = img.shape[1] / W, img.shape[0] / H
    ren = render_parts(parts, R[f], t[f], focal, H, W)
    ren = cv2.resize(ren, (img.shape[1], img.shape[0]))
    r = rows[f]
    sil = cv2.resize(r["_sil"].astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    msk = cv2.resize((clip.masks[f] > 0).astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    cut = int(r["_cut"] * sy)
    sil[cut:] = 0
    msk[cut:] = 0
    ov = img.copy()
    for mm, c in ((msk, (255, 0, 255)), (sil, (0, 220, 0))):
        cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cs, -1, c, 2)
    ys, xs = np.where(msk | sil)
    if not len(ys):
        continue
    x0, x1 = max(xs.min() - 30, 0), min(xs.max() + 30, img.shape[1])
    y0, y1 = max(ys.min() - 30, 0), min(cut + 10, img.shape[0])
    a, b = ov[y0:y1, x0:x1], ren[y0:y1, x0:x1]
    s = 360 / a.shape[0]
    a = cv2.resize(a, (int(a.shape[1] * s), 360))
    b = cv2.resize(b, (int(b.shape[1] * s), 360))
    lab = f"{yaw[f]:.0f}deg w{r['width_mm']:+.0f}mm ear {r['ear_cover']:.2f}/{r['ear_cover_src']:.2f}"
    cv2.putText(a, lab, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(a, lab, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    tiles.append(np.vstack([a, b]))
O.save(ROOT / f"work/p01/{out}.jpg", O.grid(tiles, 5))
