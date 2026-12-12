import sys, time, torch
sys.path.insert(0, "src")
from core6 import *
from build6 import dense_margin
g = Game(); core = Core(64)
gen = torch.Generator().manual_seed(1)
nets = {"rand": core.init(8, gen, "cpu"), "rand3": core.init(8, gen, "cpu")*3,
        "plain": torch.load("results/build/nets/code_H64_plain.pt"), "ibp": torch.load("results/build/nets/code_H64_ibp.pt"),}
for nm, th in nets.items():
    N, C = th.shape[0], g.ncell
    for (wlo, d) in [(-3.0, 1.0), (0.0, 0.0)]:
        w = torch.full((N,), wlo); dd = torch.full((N,), d)
        lo = torch.cat([(w/SQ)[:,None,None].expand(N,C,1), (dd/SQ)[:,None,None].expand(N,C,1), g.lo[None].expand(N,C,2)], -1)
        hi = torch.cat([torch.ones(N,C,1) if wlo<0 else (w/SQ)[:,None,None].expand(N,C,1), (dd/SQ)[:,None,None].expand(N,C,1), g.hi[None].expand(N,C,2)], -1)
        LBi, UBi = core.ibp_margin(th, lo, hi, g.k)
        LBc, UBc, un = core.crown_margin(th, lo, hi, g.k, want_unstable=True)
        svals = torch.linspace(wlo, 8, 7).tolist() if wlo < 0 else [0.0]
        mn, mx = dense_margin(core, g, th, svals, [d], per_side=7)
        print(f"{nm} w={wlo}: viol crownLB {int((LBc > mn + 1e-4).sum())} crownUB {int((UBc < mx - 1e-4).sum())} ibpLB {int((LBi>mn+1e-4).sum())} | "
              f"gap ibp {float((mn-LBi).median()):.3f} crown {float((mn-LBc).median()):.3f} | certified ibp {float((LBi>0).float().mean()):.3f} crown {float((LBc>0).float().mean()):.3f} true {float((mn>0).float().mean()):.3f} unst {float(un.mean()):.3f}")
