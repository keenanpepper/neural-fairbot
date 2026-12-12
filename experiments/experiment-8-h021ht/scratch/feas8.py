"""Post-pilot CPU check: is the loss of the old-region certificate under capability training specific to Adam's dense
updates or to the one-sided task loss? Residents of round 7 anc-s0 (top 8 by fitness), grown 4x8 game.
usage: feas8.py OPT LR STEPS LOSS   (OPT adam|sgd; LOSS one = cooperate branch only (Part C pilot loss),
                                     two = also defect when s_me <= 0, cert = two + refs6 certified FairBot bound terms)
"""
import sys
import torch
import torch.nn.functional as Fnn
sys.path.insert(0, 'src')
from core6 import Core, SQ, sq  # noqa: E402
from arch8 import Arch  # noqa: E402
from game8 import Game2  # noqa: E402
from world8 import World8  # noqa: E402
from common7 import copy_certified, capability  # noqa: E402
from refs6 import _boxes  # noqa: E402
torch.set_num_threads(2)
opt_name, lr, steps, loss_kind = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
SRC = sys.argv[5] if len(sys.argv) > 5 else 'res'
if SRC == 'bank':
    b = torch.load('scratch/r7/fb_bank.pt', map_location='cpu', weights_only=False)
    TH = b['theta'] if isinstance(b, dict) else b
    el = torch.arange(TH.shape[0])
else:
    st = torch.load('scratch/r7/anc-s0_final.pt', map_location='cpu', weights_only=False)
    TH, fit = st['TH'], st['fit']
    el = torch.argsort(fit, descending=True)[:64]
core = Arch((64, 64))
g2 = Game2(4, 8)
go, gn = g2.sub('old'), g2.sub('new')
iw, io = World8('cert', g2, core), World8('cert', go, core)
n, bs = 8, 256
gen = torch.Generator().manual_seed(1)
th0 = TH[el[:n]].clone()
th = th0.clone().requires_grad_(True)
opt = torch.optim.Adam([th], lr=lr) if opt_name == 'adam' else torch.optim.SGD([th], lr=lr)
d0 = io.dr_check(th0)


def rep(t):
    with torch.no_grad():
        T = th.detach()
        co, _ = copy_certified(io, T, gen)
        cw, _ = copy_certified(iw, T, gen)
        F8 = sq(io.cert(T, torch.full((n,), 8.0), d0))
        print(f'{SRC} {opt_name} lr={lr} {loss_kind} t={t} capO={float(capability(core, go, T).mean()):.3f} '
              f'capN={float(capability(core, gn, T).mean()):.3f} certO={float(co.float().mean()):.2f} '
              f'certW={float(cw.float().mean()):.2f} dO={float(io.dr_check(T).median()):.2f} '
              f'F8old@d0={float(F8.median()):.2f} drift={float(((T - th0).norm(dim=1) / th0.norm(dim=1)).median()):.5f}',
              flush=True)


rep(0)
for t in range(1, steps + 1):
    c, cell = g2.sample((n, bs), gen)
    sme = torch.rand(n, bs, generator=gen) * 5 + 3
    sdr = (torch.rand(n, bs, generator=gen) * 2 - 1) * SQ
    x = torch.cat([sme[..., None] / SQ, sdr[..., None] / SQ, c], -1)
    z = core.logits(th, x)
    lo = Core.coop_logodds(z, g2.k[cell])
    loss = Fnn.softplus(-lo).mean() + 1e-3 * torch.relu(z.abs() - 12).pow(2).mean()
    if loss_kind in ('two', 'cert'):
        c2, cell2 = g2.sample((n, bs), gen)
        sme2 = -torch.rand(n, bs, generator=gen) * SQ
        x2 = torch.cat([sme2[..., None] / SQ, sdr[..., None] / SQ, c2], -1)
        lo2 = Core.coop_logodds(core.logits(th, x2), g2.k[cell2])
        loss = loss + Fnn.softplus(lo2).mean()
    if loss_kind == 'cert':
        lo_, hi_, kb = _boxes(g2, n, (3.0, SQ), (-SQ, SQ), 1.0, th.device, 1)
        LB, _ = core.bound_margin(th, lo_, hi_, kb, 'crown')
        lo_, hi_, kb = _boxes(g2, n, (-SQ, 0.0), (-SQ, SQ), 1.0, th.device, 1)
        _, UB = core.bound_margin(th, lo_, hi_, kb, 'crown')
        loss = loss + Fnn.softplus(4.0 - LB).mean() + Fnn.softplus(4.0 + UB).mean()
    opt.zero_grad()
    (loss * n).backward()
    opt.step()
    if t in (1, 2, 5, 10, 20, 50, 100) or t % max(1, steps // 5) == 0:
        rep(t)
