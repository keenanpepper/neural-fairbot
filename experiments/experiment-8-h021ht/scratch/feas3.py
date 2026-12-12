import sys, time, torch, math
import torch.nn.functional as Fnn
sys.path.insert(0, 'src')
from core6 import Core, Game, SQ
from game8 import Game2
from common7 import make_worlds, copy_certified, capability
torch.set_num_threads(4)
mode, lr, steps, Gx, Gy = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
st = torch.load('scratch/r7/anc-s0_final.pt', map_location='cpu', weights_only=False)
TH, fit = st['TH'], st['fit']
el = torch.argsort(fit, descending=True)[:64]
core = Core(64)
g2 = Game2(Gx, Gy); go = g2.sub('old'); gn = g2.sub('new')
n, bs = 8, 512
gen = torch.Generator().manual_seed(1)
th0 = TH[el[:n]].clone() if mode == 'res' else core.init(n, gen, 'cpu')
th = th0.clone().requires_grad_(True)
opt = torch.optim.Adam([th], lr=lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr*0.05)
t0 = time.time()
for t in range(1, steps+1):
    c, cell = g2.sample((n, bs), gen)
    sme = torch.rand(n, bs, generator=gen) * 5 + 3
    sdr = -torch.rand(n, bs, generator=gen) * 8
    x = torch.cat([sme[..., None] / SQ, sdr[..., None] / SQ, c], -1)
    z = core.logits(th, x)
    loss = Fnn.cross_entropy(z.reshape(-1, 4), g2.k[cell].reshape(-1))
    opt.zero_grad(); (loss * n).backward(); opt.step(); sched.step()
    if t % (steps // 4) == 0:
        with torch.no_grad():
            print(f'{mode} lr={lr} {Gx}x{Gy} t={t} capO={float(capability(core, go, th).mean()):.4f} capN={float(capability(core, gn, th).mean()):.4f} loss={float(loss):.3f} drift={float(((th-th0).norm(dim=1)/th0.norm(dim=1)).median()):.3f} {time.time()-t0:.0f}s', flush=True)
