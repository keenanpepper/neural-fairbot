import sys, time, torch, json
sys.path.insert(0, "src")
from core6 import *
from refs6 import train_refs
from build6 import cert_cells, BOUND, capability
from world6 import World6
H, steps, thi = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); kind = sys.argv[4] if len(sys.argv) > 4 else "fairbot"
torch.set_num_threads(5)
g = Game(rho=0.5); core = Core(H)
t0 = time.time()
fb, _ = train_refs(core, g, kind, 4, steps=steps, seed=(300 if kind == "fairbot" else 400) + H, cert=True, method="crown", lr=1e-2, t_hi=thi, t_lo=0.0)
torch.save(fb, f"results/build/nets/{kind}_H{H}_s{steps}_t{thi:g}.pt")
LB, UB, un = cert_cells(core, g, fb, (thi, SQ), (-SQ, SQ) if kind == "fairbot" else (-SQ, -thi))
_, UBd, _ = cert_cells(core, g, fb, (-SQ, 0.0), (-SQ, SQ))
W = World6("ibp", g, core, tau=0.2, bound="crown")
gen = torch.Generator().manual_seed(1)
c, cell = g.sample((4, 256), gen)
with torch.no_grad():
    o = W.pair(fb, fb, c, g.k[cell], gen)
cap, _ = capability(core, g, fb)
print(json.dumps(dict(H=H, steps=steps, t_hi=thi, coop_cert=(LB > 0).float().mean(1).tolist(), defect_cert=(UBd < 0).float().mean(1).tolist(),
    self_u=o["u"].tolist(), self_pA=o["pA"].mean(1).tolist(), cap=cap.tolist(), unstable=un.mean(1).tolist(), sec=round(time.time()-t0))), flush=True)
