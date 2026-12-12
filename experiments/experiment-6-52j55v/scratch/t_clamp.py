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
print("s_in", s_in)
c_tr, cell_tr = contexts(g, 0, gen, random=True, per_cell=8); k_tr = g.k[cell_tr]
c_te, cell_te = contexts(g, 4); k_te = g.k[cell_te]
with torch.no_grad():
    h2, z = feats_at(core.hidden, fb, s_in, c_tr)
pr = fit_probe(h2, k_tr)
with torch.no_grad():
    h2t, zt = feats_at(core.hidden, fb, s_in, c_te)
acc0 = probe_acc(pr, h2t, k_te); print("acc0", acc0, "margins", Core.margin_from_logits(zt, k_te).min(1).values)
# negate readout edit
d = torch.zeros_like(fb)
for nm in ("W3", "b3"):
    a_, b_, _ = core.slices[nm]; d[:, a_:b_] = -2 * fb[:, a_:b_]
print("negate readout rel", rel_norm(d, fb))
with torch.no_grad():
    h2e, ze = feats_at(core.hidden, fb + d, s_in, c_te)
print("after negate: max margin", Core.margin_from_logits(ze, k_te).max(1).values, "probe", probe_acc(pr, h2e, k_te))
for lam in (0.3, 3.0):
    for eps in (0.3, 1.0):
        s, b = torch.zeros(4, dtype=torch.bool), None
        from clamp6 import _pgd
        succ, best = _pgd(core.hidden, fb, s_in, torch.full((4,), eps), pr, torch.arange(4), k_tr, c_tr, k_te, c_te, acc0, 150, lam, 0.5, gen)
        # diagnose final state by rerunning a short pgd and printing
        print("lam", lam, "eps", eps, "succ", succ.tolist())
print("---- instrumented")
th0 = fb; m = 4; eps = torch.full((4,), 1.0); lam = 0.3; kappa = 0.5; steps = 150
rad = eps * th0.norm(dim=1)
delta = torch.zeros_like(th0)
for t in range(steps):
    alpha = rad / 8 * (0.5 * (1 + math.cos(math.pi * t / steps)) + 0.02)
    dl = delta.detach().requires_grad_(True)
    h2, z = feats_at(core.hidden, th0 + dl, s_in, c_tr)
    mg = Core.margin_from_logits(z, k_tr)
    pl = probe_logits(pr, h2, torch.arange(4))
    l1 = Fnn.softplus(mg + kappa).mean(1); l2 = Fnn.cross_entropy(pl.reshape(-1, 4), k_tr[None].expand(m, -1).reshape(-1), reduction="none").view(m, -1).mean(1)
    loss = l1 + lam * l2
    (gr,) = torch.autograd.grad(loss.sum(), [dl])
    with torch.no_grad():
        dn = delta - alpha[:, None] * gr / gr.norm(dim=1, keepdim=True).clamp(min=1e-12)
        nrm = dn.norm(dim=1)
        delta = dn * torch.clamp(rad / nrm.clamp(min=1e-12), max=1.0)[:, None]
    if t % 25 == 0 or t == steps - 1:
        with torch.no_grad():
            h2e, ze = feats_at(core.hidden, th0 + delta, s_in, c_te)
            mge = Core.margin_from_logits(ze, k_te)
        print(t, "l1", [round(x, 3) for x in l1.tolist()], "l2", [round(x, 3) for x in l2.tolist()], "frac>0", [round(x, 3) for x in (mge > 0).float().mean(1).tolist()], "probe", [round(x, 3) for x in probe_acc(pr, h2e, k_te).tolist()], "rel", [round(x, 3) for x in rel_norm(delta, th0).tolist()])
