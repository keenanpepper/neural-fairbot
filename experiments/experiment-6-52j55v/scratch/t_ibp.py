import sys, time, torch
sys.path.insert(0, "src")
from core6 import *
from refs6 import train_refs
torch.manual_seed(0)
g = Game(); core = Core(64)
gen = torch.Generator().manual_seed(1)
th = core.init(8, gen, "cpu")
# IBP soundness vs dense samples on random nets
N, C = 8, g.ncell
w = torch.full((N,), -3.0); d = torch.full((N,), 1.0)
lo = torch.cat([(w/SQ)[:,None,None].expand(N,C,1), (d/SQ)[:,None,None].expand(N,C,1), g.lo[None].expand(N,C,2)], -1)
hi = torch.cat([torch.ones(N,C,1), (d/SQ)[:,None,None].expand(N,C,1), g.hi[None].expand(N,C,2)], -1)
LB, UB = core.ibp_margin(th, lo, hi, g.k)
pts = g.grid_in_cells(6)  # [C, 36, 2]
sm = torch.linspace(-3, 8, 5)
mins = torch.full((N, C), 1e9); maxs = torch.full((N, C), -1e9)
for s in sm:
    x = torch.cat([torch.full((C*36,1), s/SQ), torch.full((C*36,1), 1/SQ), pts.reshape(-1,2)], -1)[None].expand(N,-1,-1)
    m = Core.margin_from_logits(core.logits(th, x), g.k.repeat_interleave(36)).view(N, C, 36)
    mins = torch.minimum(mins, m.min(-1).values); maxs = torch.maximum(maxs, m.max(-1).values)
print("viol LB", int((LB > mins + 1e-5).sum()), "viol UB", int((UB < maxs - 1e-5).sum()), "gap med", float((mins-LB).median()))
LBl, UBl = core.lip_margin(th, torch.cat([torch.ones(N,C,1), (d/SQ)[:,None,None].expand(N,C,1), g.center[None].expand(N,C,2)],-1), torch.sqrt(((SQ-w)/SQ)**2 + 2*g.half**2)[:,None].expand(N,C), g.k)
print("lip viol", int((LBl > mins + 1e-5).sum()), "lip gap med", float((mins-LBl).median()))
t0=time.time()
th2, log = train_refs(core, g, "code", 4, steps=300, cert=True, log_every=100)
print("300 steps code", time.time()-t0, log[-1])
