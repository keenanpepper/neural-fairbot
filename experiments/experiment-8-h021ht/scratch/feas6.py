import sys, time, torch, math
import torch.nn.functional as Fnn
sys.path.insert(0, 'src')
from core6 import Core, Game, SQ, sq
from arch8 import Arch
from game8 import Game2
from world8 import World8
from common7 import copy_certified, capability
torch.set_num_threads(2)
lr, steps, drlo, PEN = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
st = torch.load('scratch/r7/anc-s0_final.pt', map_location='cpu', weights_only=False)
TH, fit = st['TH'], st['fit']
el = torch.argsort(fit, descending=True)[:64]
core = Arch((64, 64))
g2 = Game2(4, 8); go = g2.sub('old'); gn = g2.sub('new')
iw = World8('cert', g2, core); io = World8('cert', go, core)
n, bs = 8, 256
gen = torch.Generator().manual_seed(1)
th0 = TH[el[:n]].clone()
th = th0.clone().requires_grad_(True)
opt = torch.optim.Adam([th], lr=lr)
d0 = io.dr_check(th0)
def rep(t):
    with torch.no_grad():
        T = th.detach()
        co, uo = copy_certified(io, T, gen)
        cw, uw = copy_certified(iw, T, gen)
        # old-domain certificate at the ORIGINAL d (is the loss through d or through the bound itself?)
        F8 = sq(io.cert(T, torch.full((n,), 8.0), d0))
        print(f'lr={lr} t={t} capO={float(capability(core, go, T).mean()):.3f} capN={float(capability(core, gn, T).mean()):.3f} '
              f'certO={float(co.float().mean()):.2f} certW={float(cw.float().mean()):.2f} dO={float(io.dr_check(T).median()):.2f} dW={float(iw.dr_check(T).median()):.2f} '
              f'F8old@d0={float(F8.median()):.2f} drift={float(((T-th0).norm(dim=1)/th0.norm(dim=1)).median()):.4f}', flush=True)
rep(0)
for t in range(1, steps+1):
    c, cell = g2.sample((n, bs), gen)
    sme = torch.rand(n, bs, generator=gen) * 5 + 3
    sdr = drlo + torch.rand(n, bs, generator=gen) * (8 - drlo)
    x = torch.cat([sme[..., None] / SQ, sdr[..., None] / SQ, c], -1)
    z = core.logits(th, x)
    lo = Core.coop_logodds(z, g2.k[cell])
    loss = Fnn.softplus(-lo).mean() + PEN * torch.relu(z.abs() - 12).pow(2).mean()
    opt.zero_grad(); (loss * n).backward(); opt.step()
    if t in (1, 2, 5, 10, 20, 50) or t % (steps // 5) == 0: rep(t)
