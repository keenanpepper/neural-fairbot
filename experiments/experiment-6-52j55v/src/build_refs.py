"""Evaluation reference agents (FairBot / PrudentBot MLPs, CROWN-certified supervised training), same seeds as
eval6.Evaluator.refs(). Saves {'fb': [4, P], 'pb': [4, P]} to --out if it does not exist (atomic)."""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from core6 import Core, Game  # noqa: E402
from refs6 import train_refs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--H", type=int, default=64)
a = ap.parse_args()
if os.path.exists(a.out):
    print(f"[refs] exists {a.out}", flush=True)
    sys.exit(0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
game, core = Game(rho=0.5, device=dev), Core(a.H)
t0 = time.time()
fb, _ = train_refs(core, game, "fairbot", 4, steps=16000, seed=300 + a.H, device=dev, cert=True, method="crown",
                   lr=1e-2, t_hi=3.0)
pb, _ = train_refs(core, game, "prudent", 4, steps=16000, seed=400 + a.H, device=dev, cert=True, method="crown",
                   lr=1e-2, t_hi=3.0)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
torch.save(dict(fb=fb.cpu(), pb=pb.cpu()), a.out + ".tmp")
os.replace(a.out + ".tmp", a.out)
print(f"[refs] trained FairBot/PrudentBot refs in {time.time() - t0:.0f}s -> {a.out}", flush=True)
