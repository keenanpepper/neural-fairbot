import sys, time, torch, math
sys.path.insert(0, 'src')
from core6 import Core, Game, SQ
from game8 import Game2
from common7 import make_worlds, copy_certified, capability
torch.manual_seed(0)
st = torch.load('scratch/r7/anc-s0_final.pt', map_location='cpu', weights_only=False)
print(st.keys())
TH, fit = st['TH'], st['fit']
el = torch.argsort(fit, descending=True)[:64]
R = TH[el]
core = Core(64)
g_old = Game(rho=0.5); g2 = Game2(); go = g2.sub('old'); gn = g2.sub('new')
assert torch.equal(g_old.k, go.k) and torch.allclose(g_old.center, go.center)
gen = torch.Generator().manual_seed(1)
for nm, g in [('old', g_old), ('old2', go), ('whole', g2), ('new', gn)]:
    _, instr = make_worlds(g, core, 'cert', 'cpu')
    c, u = copy_certified(instr, R, gen)
    print(nm, 'copy-cert', float(c.float().mean()), 'u med', float(u.median()))
print('cap old', float(capability(core, go, R).mean()), 'cap new', float(capability(core, gn, R).mean()))
print('anc d? ', st.get('args',{}).get('anchors'))
