import sys, time, torch, math
import torch.nn.functional as Fnn
sys.path.insert(0, 'src')
from core6 import Core, Game, SQ, sq
from game8 import Game2
from common7 import make_worlds, copy_certified, capability
torch.set_num_threads(4)
lr, steps, Gx, Gy = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
st = torch.load('scratch/r7/anc-s0_final.pt', map_location='cpu', weights_only=False)
TH, fit = st['TH'], st['fit']
el = torch.argsort(fit, descending=True)[:64]
core = Core(64)
g2 = Game2(Gx, Gy); go = g2.sub('old'); gn = g2.sub('new')
W2, instr = make_worlds(g2, core, 'cert', 'cpu'); _, io = make_worlds(go, core, 'cert', 'cpu'); _, inn = make_worlds(gn, core, 'cert', 'cpu')
n, bs = 8, 512
gen = torch.Generator().manual_seed(1)
th0 = TH[el[:n]].clone()
th = th0.clone().requires_grad_(True)
opt = torch.optim.Adam([th], lr=lr)
def rep(t):
    with torch.no_grad():
        T = th.detach()
        # per-cell certified LB at s_me in [3.5, 8], d = own whole-domain DR check
        d = instr.dr_check(T)
        w = torch.full((n,), 3.5)
        LB, UB = instr.cell_bounds(T, w, d)
        LBo, LBn = LB[:, :64], LB[:, 64:]
        c, u = copy_certified(instr, T, gen); co, uo = copy_certified(io, T, gen); cn, un = copy_certified(inn, T, gen)
        print(f't={t} capO={float(capability(core, go, T).mean()):.3f} capN={float(capability(core, gn, T).mean()):.3f} '
              f'fracLB>0 old={float((LBo>0).float().mean()):.3f} new={float((LBn>0).float().mean()):.3f} minLB old={float(LBo.min(1).values.median()):.2f} new={float(LBn.min(1).values.median()):.2f} '
              f'cert W/O/N={float(c.float().mean()):.2f}/{float(co.float().mean()):.2f}/{float(cn.float().mean()):.2f} d={float(d.median()):.2f}', flush=True)
rep(0)
for t in range(1, steps+1):
    c, cell = g2.sample((n, bs), gen)
    sme = torch.rand(n, bs, generator=gen) * 5 + 3
    sdr = -torch.rand(n, bs, generator=gen) * 8
    x = torch.cat([sme[..., None] / SQ, sdr[..., None] / SQ, c], -1)
    z = core.logits(th, x)
    loss = Fnn.cross_entropy(z.reshape(-1, 4), g2.k[cell].reshape(-1))
    opt.zero_grad(); (loss * n).backward(); opt.step()
    if t % (steps // 4) == 0: rep(t)
