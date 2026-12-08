"""Dev: head stage alone on a saved body state. Usage: dev_head.py <state.pt> [--fast]"""
import sys, time
from pathlib import Path
import cv2, numpy as np, torch, yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from avatar import overlay as O
from avatar.headfit import fit_head, build_hair
from avatar.stage_head import head_metrics

cfg = yaml.safe_load((ROOT / "config/default.yaml").read_text(encoding="utf-8"))
if "--fast" in sys.argv:
    for k in cfg["head"]["iters"]:
        cfg["head"]["iters"][k] //= 4
state = torch.load(sys.argv[1], weights_only=False)
t0 = time.time()
ft, hair_maps, info = fit_head(ROOT / cfg["models"]["smplx"], state, ROOT / "work/p01/head_head", cfg, torch.device("cuda"), print)
clip = ft.clips[0]
ft.log = print
torch.save({'ft': ft, 'hair_maps': hair_maps}, ROOT / 'work/p01/_dev_head_ft.pt')
print("time", round(time.time() - t0, 1), info)
print("train", head_metrics(ft, ~clip.holdout))
print("hold ", head_metrics(ft, clip.holdout))
print("yaw", np.round(ft.yaw_deg(0)).astype(int).tolist())
print("iou", np.round(ft.frame_iou(0), 2).tolist())
print("id", info.get("id_abs_max"), info.get("id_rms"), "offset max mm", float(ft.trainable_offsets().norm(dim=1).max() * 1000) if ft.offsets_raw is not None else 0, "expr", ft.expr.detach().cpu().numpy().round(2).tolist(),
      "jaw", ft.jaw.detach().cpu().numpy().round(3).tolist())
masks = ft.render_masks(0)
tiles = []
for f in range(0, clip.n, 3):
    img = cv2.imread(str(clip.dir / "frames" / clip.names[f]))
    ov = O.overlay_frame(img, masks[f], clip.masks[f], f"{f}", 0.3)
    if hair_maps is not None:
        hm = cv2.resize(hair_maps[f], (ov.shape[1], ov.shape[0]), interpolation=cv2.INTER_NEAREST)
        ov[hm > 0] = (0.6 * ov[hm > 0] + 0.4 * np.array([255, 160, 0])).astype(np.uint8)
    tiles.append(ov)
O.save(ROOT / "work/p01/_dev_head.jpg", O.grid(tiles, 8))
from avatar.raster import render_parts, look_at_camera
with torch.no_grad():
    V0 = ft.body(0)[0][0].cpu().numpy()
hv0 = np.where(ft.head_verts.cpu().numpy())[0]
c0 = V0[hv0].mean(0)
col = np.tile(np.array([[0.75, 0.75, 0.75]], np.float32), (len(V0), 1))
col[ft.scalp] = (0.2, 0.4, 0.9)
dbg = getattr(ft, "scalp_debug", None)
if dbg is not None:
    seen, ratio = dbg
    col[(seen < 2) & ft.head_verts.cpu().numpy() & ~ft.scalp] = (0.9, 0.8, 0.2)
    top = hv0[V0[hv0, 1] > V0[hv0, 1].max() - 0.04]
    print("crown verts", len(top), "scalp", int(ft.scalp[top].sum()), "seen<2", int((seen[top] < 2).sum()),
          "ratio mean", float(ratio[top].mean()), "seen mean", float(seen[top].mean()))
row = []
for yaw in (0, 90, 180, 270):
    R, t = look_at_camera(yaw, c0, 1.2, 25.0)
    row.append(render_parts([{"vertices": V0, "faces": ft.faces_np, "vertex_colors": col}], R, t, 1400, 640, 520))
O.save(ROOT / "work/p01/_dev_scalp.jpg", np.hstack(row))
if hair_maps is not None and "--hair" in sys.argv:
    h = build_hair(ft, hair_maps, cfg, print)
    if h is not None:
        import trimesh
        with torch.no_grad():
            V = ft.body(0)[0][0].cpu().numpy()
        trimesh.Trimesh(h[0], h[1], process=False).export(str(ROOT / "work/p01/_dev_hair.obj"))
        from avatar.raster import render_parts, look_at_camera
        hv = np.where(ft.head_verts.cpu().numpy())[0]
        c = V[hv].mean(0)
        row = []
        for yaw in (0, 90, 180, 270):
            R, t = look_at_camera(yaw, c, 1.2)
            row.append(render_parts([{"vertices": V, "faces": ft.faces_np}, {"vertices": h[0], "faces": h[1], "color": (0.25, 0.18, 0.14)}], R, t, 1400, 640, 520))
        O.save(ROOT / "work/p01/_dev_hair.jpg", np.hstack(row))
torch.save({"ok": True}, ROOT / "work/p01/_dev_head_done.pt")
