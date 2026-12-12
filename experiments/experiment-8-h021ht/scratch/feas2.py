import sys, time, torch, math
import torch.nn.functional as Fnn
sys.path.insert(0, 'src')
from core6 import Core, Game, SQ
from game8 import Game2
from common7 import make_worlds, copy_certified, capability
torch.set_num_threads(8)
st = torch.load('scratch/r7/anc-s0_final.pt', map_location='cpu', weights_only=False)
TH, fit = st['TH'], st['fit']
el = torch.argsort(fit, descending=True)[:64]
core = Core(64)
g2 = Game2(); go = g2.sub('old'); gn = g2.sub('new')
_, instr = make_worlds(g2, core, 'cert', 'cpu')
_, instr_o = make_worlds(go, core, 'cert', 'cpu')
lr = float(sys.argv[1]); steps = int(sys.argv[2]); bs = int(sys.argv[3]); n = 16
gen = torch.Generator().manual_seed(1)
th = TH[el[:n]].clone().requires_grad_(True)
opt = torch.optim.Adam([th], lr=lr)
t0 = time.time()
def ev(t):
    with torch.no_grad():
        c, u = copy_certified(instr, th.detach(), gen)
        co, uo = copy_certified(instr_o, th.detach(), gen)
        print(f't={t} capO={float(capability(core, go, th).mean()):.4f} capN={float(capability(core, gn, th).mean()):.4f} '
              f'certW={float(c.float().mean()):.3f} uW={float(u.median()):.3f} certO={float(co.float().mean()):.3f} uO={float(uo.median()):.3f} '
              f'drift={float(((th-TH[el[:n]]).norm(dim=1)/TH[el[:n]].norm(dim=1)).median()):.4f} {time.time()-t0:.0f}s', flush=True)
ev(0)
for t in range(1, steps+1):
    c, cell = g2.sample((n, bs), gen)
    sme = torch.rand(n, bs, generator=gen) * 5 + 3
    sdr = -torch.rand(n, bs, generator=gen) * 8
    x = torch.cat([sme[..., None] / SQ, sdr[..., None] / SQ, c], -1)
    z = core.logits(th, x)
    loss = Fnn.cross_entropy(z.reshape(-1, 4), g2.k[cell].reshape(-1))
    opt.zero_grad(); (loss * n).backward(); opt.step()
    if t % (steps // 8) == 0: ev(t)
