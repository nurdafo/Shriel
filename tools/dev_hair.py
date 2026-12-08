"""Dev: hair mesh from a saved head fit (tools/dev_head.py writes work/p01/_dev_head_ft.pt)."""
import sys
from pathlib import Path
import numpy as np, torch, yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from avatar import overlay as O
from avatar.headfit import build_hair
from avatar.raster import render_parts, look_at_camera

cfg = yaml.safe_load((ROOT / "config/default.yaml").read_text(encoding="utf-8"))
d = torch.load(ROOT / "work/p01/_dev_head_ft.pt", weights_only=False)
ft, hair_maps = d["ft"], d["hair_maps"]
h = build_hair(ft, hair_maps, cfg, print)
with torch.no_grad():
    V = ft.body(0)[0][0].cpu().numpy()
hv = np.where(ft.head_verts.cpu().numpy())[0]
c = V[hv].mean(0)
print("hair bbox rel. head centre (cm):", np.round((h[0].min(0) - c) * 100, 1), np.round((h[0].max(0) - c) * 100, 1))
print("head bbox rel. head centre (cm):", np.round((V[hv].min(0) - c) * 100, 1), np.round((V[hv].max(0) - c) * 100, 1))
row = []
for yaw in (0, 45, 90, 180, 270, 315):
    R, t = look_at_camera(yaw, c, 1.6, 10.0)
    row.append(render_parts([{"vertices": V, "faces": ft.faces_np}, {"vertices": h[0], "faces": h[1], "color": (0.25, 0.18, 0.14)}], R, t, 1400, 560, 460))
O.save(ROOT / "work/p01/_dev_hair.jpg", np.hstack(row))
