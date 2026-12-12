import sys, torch, math
sys.path.insert(0, "src")
from core6 import *
from clamp6 import *
from world6 import World6
import torch.nn.functional as Fnn
g = Game(rho=0.5); core = Core(64)
fb = torch.load("results/build/nets/fairbot_H64.pt")
W = World6("ibp", g, core, bound="crown")
gen = torch.Generator().manual_seed(5)
c, cell = g.sample((4, 64), gen)
with torch.no_grad():
    o = W.pair(fb, fb, c, g.k[cell], gen)
s_in = torch.stack([o["w"], o["dX"]], 1)
c_tr, cell_tr = contexts(g, 0, gen, random=True, per_cell=8); k_tr = g.k[cell_tr]
c_te, cell_te = contexts(g, 4); k_te = g.k[cell_te]
with torch.no_grad():
    h2, z = feats_at(core.hidden, fb, s_in, c_tr)
pr = fit_probe(h2, k_tr)
with torch.no_grad():
    h2t, zt = feats_at(core.hidden, fb, s_in, c_te)
acc0 = probe_acc(pr, h2t, k_te)
th0 = fb; m = 4
for eps_v in (0.05, 0.15, 0.4, 1.0):
  for lam, lr in ((1.0, 1e-3), (1.0, 3e-3), (3.0, 3e-3)):
    eps = torch.full((4,), eps_v); rad = eps * th0.norm(dim=1)
    dl = torch.zeros_like(th0, requires_grad=True)
    opt = torch.optim.Adam([dl], lr=lr)
    succ = torch.zeros(4, dtype=torch.bool)
    for t in range(400):
        h2, z = feats_at(core.hidden, th0 + dl, s_in, c_tr)
        mg = Core.margin_from_logits(z, k_tr)
        pl = probe_logits(pr, h2, torch.arange(4))
        l1 = Fnn.softplus(mg + 0.5).mean(1); l2 = Fnn.cross_entropy(pl.reshape(-1, 4), k_tr[None].expand(m, -1).reshape(-1), reduction="none").view(m, -1).mean(1)
        loss = (l1 + lam * l2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            nrm = dl.norm(dim=1); dl.mul_(torch.clamp(rad / nrm.clamp(min=1e-12), max=1.0)[:, None])
            if t % 10 == 9:
                h2e, ze = feats_at(core.hidden, th0 + dl, s_in, c_te)
                mge = Core.margin_from_logits(ze, k_te)
                succ |= (mge.max(1).values < 0) & (probe_acc(pr, h2e, k_te) >= 0.95 * acc0)
    with torch.no_grad():
        h2e, ze = feats_at(core.hidden, th0 + dl, s_in, c_te); mge = Core.margin_from_logits(ze, k_te)
    print(eps_v, lam, lr, "succ", succ.tolist(), "frac>0", [round(x,3) for x in (mge>0).float().mean(1).tolist()], "probe", [round(x,3) for x in probe_acc(pr, h2e, k_te).tolist()], "rel", [round(x,3) for x in rel_norm(dl, th0).tolist()], flush=True)
