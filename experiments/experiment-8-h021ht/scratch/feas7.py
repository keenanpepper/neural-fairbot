# positive control: can residents be re-trained to a whole-domain-certified FairBot on the grown game (certified training)?
import sys, time, torch, math
import torch.nn.functional as Fnn
sys.path.insert(0, 'src')
from core6 import Core, SQ, sq
from arch8 import Arch
from game8 import Game2
from world8 import World8
from refs6 import _boxes
from common7 import copy_certified, capability
torch.set_num_threads(4)
lr, steps, Gx, Gy, start = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
st = torch.load('scratch/r7/anc-s0_final.pt', map_location='cpu', weights_only=False)
TH, fit = st['TH'], st['fit']
el = torch.argsort(fit, descending=True)[:64]
core = Arch((64, 64))
g2 = Game2(Gx, Gy); go = g2.sub('old'); gn = g2.sub('new')
iw = World8('cert', g2, core); io = World8('cert', go, core)
n, bs = 8, 256
gen = torch.Generator().manual_seed(1)
th0 = TH[el[:n]].clone() if start == 'res' else core.init(n, gen, 'cpu')
th = th0.clone().requires_grad_(True)
opt = torch.optim.Adam([th], lr=lr)
t0 = time.time()
def rep(t):
    with torch.no_grad():
        T = th.detach()
        co, uo = copy_certified(io, T, gen); cw, uw = copy_certified(iw, T, gen)
        print(f'{start} lr={lr} {Gx}x{Gy} t={t} capO={float(capability(core, go, T).mean()):.3f} capN={float(capability(core, gn, T).mean()):.3f} '
              f'certO={float(co.float().mean()):.2f} certW={float(cw.float().mean()):.2f} uW={float(uw.median()):.2f} dW={float(iw.dr_check(T).median()):.2f} '
              f'drift={float(((T-th0).norm(dim=1)/th0.norm(dim=1)).median()):.4f} {time.time()-t0:.0f}s', flush=True)
rep(0)
for t in range(1, steps + 1):
    c, cell = g2.sample((n, bs), gen)
    sme = (torch.rand(n, bs, generator=gen) * 2 - 1) * SQ
    sdr = (torch.rand(n, bs, generator=gen) * 2 - 1) * SQ
    x = torch.cat([sme[..., None] / SQ, sdr[..., None] / SQ, c], -1)
    z = core.logits(th, x)
    lo_ = Core.coop_logodds(z, g2.k[cell])
    coop, dfx = sme >= 3, sme <= 0
    nom = ((Fnn.softplus(-lo_) * coop).sum() + (Fnn.softplus(lo_) * dfx).sum()) / (n * bs)
    scale = min(1.0, t / max(1, steps * 0.3))
    lo, hi, kb = _boxes(g2, n, (3.0, SQ), (-SQ, SQ), scale, 'cpu')
    LB, _ = core.bound_margin(th, lo, hi, kb, 'crown')
    lo, hi, kb = _boxes(g2, n, (-SQ, 0.0), (-SQ, SQ), scale, 'cpu')
    _, UB = core.bound_margin(th, lo, hi, kb, 'crown')
    loss = nom + Fnn.softplus(4.0 - LB).mean() + Fnn.softplus(4.0 + UB).mean() + 1e-3 * torch.relu(z.abs() - 12).pow(2).mean()
    opt.zero_grad(); (loss * n).backward(); opt.step()
    if t % (steps // 6) == 0: rep(t)
