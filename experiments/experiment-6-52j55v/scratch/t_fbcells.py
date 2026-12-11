import sys, torch
sys.path.insert(0, "src")
from core6 import *
from build6 import cert_cells, dense_margin, BOUND
g = Game(rho=0.5); core = Core(64)
fb = torch.load("results/build/nets/fairbot_H64.pt")
for w in (2.0, 3.0, 4.0, 6.0):
    LB, UB, un = cert_cells(core, g, fb, (w, SQ), (-SQ, SQ))
    mn, _ = dense_margin(core, g, fb, torch.linspace(w, 8, 5).tolist(), [0.0], per_side=5)
    bad = (LB <= 0)
    print(f"w={w}: cert frac {bad.logical_not().float().mean(1).tolist()} truemin>0 frac {(mn>0).float().mean(1).tolist()} worst LB {LB.min(1).values.tolist()} worst true {mn.min(1).values.tolist()}")
