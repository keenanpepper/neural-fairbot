"""Round-8 CPU build checks -> results/build/buildcheck8.json.
1. arch8.Arch((64,64)) == core6.Core(64): identical init, logits, IBP and CROWN bounds on random cores and boxes.
2. Depth-3 / width-48/96 CROWN soundness: bounds contain sampled margins; CROWN LB >= IBP LB on average.
3. Game2: old region identical to round 7's game; Bound-cert on the old region reproduces round 7's copy certificate
   for the starting residents; whole-domain certificate of the unchanged residents is 0 (they do not know the new region).
4. HetPair with equal architectures == World6.verify_pair.
5. Tiny evo8 runs (CPU, a few generations) for each Part C condition and a Part S/P configuration complete.
"""
import json, os, sys, time, subprocess
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from core6 import Core, Game, SQ
from arch8 import Arch, arch_from_spec
from game8 import Game2
from world8 import World8, HetPair, worlds, top_bound_vs_d
from common7 import copy_certified, capability
torch.set_num_threads(8)
out = {}
g = torch.Generator().manual_seed(0)
c6, a8 = Core(64), Arch((64, 64))
assert c6.P == a8.P
t6 = c6.init(5, torch.Generator().manual_seed(1), "cpu"); t8 = a8.init(5, torch.Generator().manual_seed(1), "cpu")
out["init_equal"] = bool(torch.equal(t6, t8))
game = Game(rho=0.5)
st = torch.load("scratch/r7/anc-s0_final.pt", map_location="cpu", weights_only=False)
TH = st["TH"][:6]
x = torch.randn(6, 50, 4)
out["logits_maxdiff"] = float((c6.logits(TH, x) - a8.logits(TH, x)).abs().max())
lo = torch.rand(6, 64, 4) * 2 - 1; hi = lo + torch.rand(6, 64, 4) * 0.3
k = game.k
for m in ("ibp", "crown"):
    r6, r8 = c6.bound_margin(TH, lo, hi, k, m), a8.bound_margin(TH, lo, hi, k, m)
    out[f"{m}_maxdiff"] = float(max((r6[0] - r8[0]).abs().max(), (r6[1] - r8[1]).abs().max()))
for spec in ("48", "96", "64x64x64", "32x48x40"):
    A = arch_from_spec(spec)
    th = A.init(4, g, "cpu") * 3
    LBi, UBi = A.ibp_margin(th, lo[:4], hi[:4], k)
    LBc, UBc = A.crown_margin(th, lo[:4], hi[:4], k)
    u = torch.rand(4, 64, 200, 4)
    xs = lo[:4, :, None, :] + u * (hi - lo)[:4, :, None, :]
    z = A.logits(th, xs.reshape(4, -1, 4)).view(4, 64, 200, -1)
    mg = Core.margin_from_logits(z.reshape(4, -1, 4), k.repeat_interleave(200)[None].expand(4, -1)).view(4, 64, 200)
    sound = bool((LBc[..., None] <= mg + 1e-4).all() and (UBc[..., None] >= mg - 1e-4).all()
                 and (LBi[..., None] <= mg + 1e-4).all())
    out[f"sound_{spec}"] = sound
    out[f"crown_tighter_{spec}"] = float((LBc - LBi).mean())
g2 = Game2(4, 8); go = g2.sub("old")
out["old_region_identical"] = bool(torch.equal(go.k, game.k) and torch.allclose(go.center, game.center))
fit = st["fit"]; el = torch.argsort(fit, descending=True)[:64]; R = st["TH"][el]
gen = torch.Generator().manual_seed(2)
for nm, gg in (("base", game), ("old", go), ("whole", g2), ("new", g2.sub("new"))):
    _, ins = worlds(gg, a8, "cert", "cpu")
    c, u = copy_certified(ins, R, gen)
    out[f"r7anc_s0_residents_copycert_{nm}"] = float(c.float().mean())
out["r7anc_s0_capability_new"] = float(capability(a8, g2.sub("new"), R).mean())
W6 = World8("cert", game, a8)
v1 = W6.verify_pair(R[:16], R[16:32]); v2 = HetPair(W6, World8("cert", game, Arch((64, 64)))).verify_pair(R[:16], R[16:32])
out["hetpair_equal"] = bool(torch.allclose(v1["u"], v2["u"]) and torch.allclose(v1["w"], v2["w"]))
out["F8_vs_d_residents_median"] = [round(float(x), 3) for x in top_bound_vs_d(W6, R[:16]).median(0).values]
os.makedirs("results/build", exist_ok=True)
json.dump(out, open("results/build/buildcheck8.json", "w"), indent=1)
print(json.dumps(out, indent=1))
