import sys, time, yaml
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avatar.fit import Fitter, load_clip_data
from avatar.smplx_model import SMPLX
root = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load(open(root / "config/default.yaml", encoding="utf-8"))
dev = torch.device("cuda"); fc = cfg["fit"]
model = SMPLX(root / cfg["models"]["smplx"], num_betas=fc["num_betas"]).to(dev)
t=time.time(); cl = [load_clip_data(root / "work/p01/body_front", dev)]; print("load", time.time()-t)
ft = Fitter(model, cl, 1075, {**fc, "focal_ref_height": 1280}, dev)
ft.tape_targets["height"] = 1.67
t=time.time(); ft.init(1.67); print("init", time.time()-t)
_ = ft.pose_prior_w
sel = [~c.holdout for c in cl]
def T(fn, n=3):
    torch.cuda.synchronize(); t=time.time()
    for _ in range(n): r = fn()
    torch.cuda.synchronize(); return (time.time()-t)/n
print("refresh", T(lambda: ft.refresh_rims(sel)))
print("refresh", T(lambda: ft.refresh_rims(sel)))
print("body fwd", T(lambda: ft.body(0), 10))
w = dict(fc["weights"])
def step(ww):
    tot, _ = ft.loss(ww, sel); tot.backward(); return tot
print("loss sil only", T(lambda: step({**w, "kp": 0, "tape": 0}), 5))
print("loss kp only", T(lambda: step({**w, "sil": 0}), 5))
print("loss full", T(lambda: step(w), 5))
print("loss no tape", T(lambda: step({**w, "tape": 0}), 5))
