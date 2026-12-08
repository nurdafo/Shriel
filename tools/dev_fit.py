"""Developer check: fit the given clips (no tape girths) and write overlays."""
import sys, time, yaml
from pathlib import Path
import numpy as np, torch, cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avatar.fit import Fitter, load_clip_data
from avatar.smplx_model import SMPLX
from avatar.bodyfit import evaluate, fit_cameras_only
from avatar import overlay as O

root = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load(open(root / "config/default.yaml", encoding="utf-8"))
clips = sys.argv[1].split(",")
dev = torch.device("cuda")
fc = cfg["fit"]
model = SMPLX(root / cfg["models"]["smplx"], num_betas=fc["num_betas"]).to(dev)
cl = [load_clip_data(root / "work/p01" / c, dev) for c in clips]
ft = Fitter(model, cl, cfg["camera"]["focal_px"], {**fc, "focal_ref_height": 1280}, dev)
ft.tape_targets["height"] = 1.67
ft.init(1.67)
w = dict(fc["weights"])
t = time.time()
ft.run_stage("kp", 250, {**w, "sil": 0}, ["cam", "pose", "betas"], {"betas": 0.01, "pose": 0.02, "cam_r": 0.01, "cam_t": 0.02})
ft.run_stage("sil", int(sys.argv[2]) if len(sys.argv) > 2 else 400, w, ["cam", "pose", "betas", "focal"], {"betas": 0.03, "pose": 0.01, "cam_r": 0.004, "cam_t": 0.01})
print("repaired", ft.repair_cameras(w, [~c.holdout for c in cl]))
ft.run_stage("sil2", 150, w, ["cam", "pose", "betas"], {"betas": 0.01, "pose": 0.005, "cam_r": 0.002, "cam_t": 0.005})
print("fit seconds", round(time.time() - t, 1), "focal", float(ft.focal))
hold = [c.holdout for c in cl]
print("train", {k: v for k, v in evaluate(ft, [~h for h in hold]).items() if k != "frames"})
fit_cameras_only(ft, hold, 150, w)
print("repaired holdout", ft.repair_cameras(w, hold))
ev = evaluate(ft, hold)
print("holdout", {k: v for k, v in ev.items() if k != "frames"})
tiles = []
for ci, c in enumerate(cl):
    masks = ft.render_masks(ci)
    yaw = ft.yaw_deg(ci)
    for f in np.linspace(0, c.n - 1, 8).astype(int):
        img = cv2.imread(str(c.dir / "frames" / c.names[f]))
        tiles.append(O.overlay_frame(img, masks[int(f)], c.masks[f], f"{c.name} {yaw[f]:.0f} deg {'HOLD' if c.holdout[f] else ''}", 0.4))
O.save(root / "work/p01/_dev_overlay.jpg", O.grid(tiles, 8))
torch.save(ft.state(), root / "work/p01/_dev_state.pt")
