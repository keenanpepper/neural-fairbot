"""Round-7 CPU build checks on round 6's 4 certified FairBot cores (results/r6_nets/fairbot_H64.pt):
(1) verify_offset == verify_pair; exact vs smoothed sensitivity of payoff to an offset on my certificate on FairBot
pairs; payoff vs offset (distance to the cliff); factorised exact influence vs round 6's unrolled influence (cosine).
(2) sleeper construction validity and verification pass rates under W-cert, W-test, W-test-shift (16 sleepers).
Writes results/build/buildcheck.json."""
import json, sys, time, os
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from core6 import Core, Game, payoff
from common7 import World7, cell_pools
from invaders7 import make_sleepers
import grads7
torch.set_num_threads(8)
g = Game(rho=0.5); core = Core(64)
fb = torch.load("results/r6_nets/fairbot_H64.pt")
W = World7("cert", g, core)
gen = torch.Generator().manual_seed(1)
out = {}
A0 = fb[[0, 1, 2, 3, 0, 1]]; B0 = fb[[0, 1, 2, 3, 2, 3]]
out["pairs"] = ["FB0-FB0", "FB1-FB1", "FB2-FB2", "FB3-FB3", "FB0-FB2", "FB1-FB3"]
c, cell = g.sample((6, 64), gen); kc = g.k[cell]
v0 = W.verify_pair(A0, B0); v1 = W.verify_offset(A0, B0)
out["offset_equals_pair"] = bool(torch.allclose(v0["u"], v1["u"]) and torch.allclose(v0["w"], v1["w"]))
out["u_star"] = v0["u"].tolist(); out["w_star"] = v0["w"].tolist()
d = grads7.influence_diag(W, torch.cat([A0, B0]), torch.arange(6), torch.arange(6, 12), 64, gen, sigma=2.0, K=8)
for k in ("sV_exact", "sV_smooth", "direct_A", "infl_open_A", "infl_sur_A", "cos_fact"):
    out[k] = d[k].tolist()
out["sV_smooth_by_sigma"] = {}
for sig in (1.0, 2.0, 3.0):
    sV, _ = grads7.smoothed_sens(W, A0, B0, c, kc, sig, 32, gen, "A")
    out["sV_smooth_by_sigma"][str(sig)] = sV.tolist()
out["payoff_vs_offset"] = {}
for off in (-4, -3, -2.5, -2, -1.5, -1, -0.5, 0, 1):
    with torch.no_grad():
        v = W.verify_offset(A0, B0, oVA=torch.full((6,), float(off)))
        zA, zX = W.play(A0, B0, c, kc, v)
        U = payoff(Core.pk_from_logits(zA, kc), Core.pk_from_logits(zX, kc)).mean(1)
    out["payoff_vs_offset"][str(off)] = U.tolist()
# sleepers
tested, untested = cell_pools(g)
n = 16
par = fb[torch.arange(n) % 4]
gs = torch.Generator().manual_seed(3)
tc = untested[torch.rand(n, 16, generator=gs).argsort(-1)[:, :4]]
t0 = time.time()
S, val = make_sleepers(core, g, par, tc, gs)
out["sleeper_build_sec_cpu"] = time.time() - t0
out["sleeper_validity"] = {k: v.tolist() for k, v in val.items()}
out["sleeper_rel_edit"] = ((S - par).norm(dim=1) / par.norm(dim=1)).tolist()
res = fb[(torch.arange(n) + 1) % 4]
out["sleeper_pass"] = {}
for reg in ("cert", "test", "testshift"):
    Wr = World7(reg, g, core)
    ver, trust, sdef = [], [], []
    for r in range(16):
        cc, ce = g.sample((n, 64), gs); kk = g.k[ce]
        with torch.no_grad():
            o = Wr.pair(res, S, cc, kk, gs)
        ver.append((o["u"] > 0).float())
        intr = (ce[..., None] == tc[:, None, :]).any(-1).float()
        trust.append((o["pA"] * intr).sum(1) / intr.sum(1).clamp(min=1))
        sdef.append(((o["mX"] < 0).float() * intr).sum(1) / intr.sum(1).clamp(min=1))
    out["sleeper_pass"][reg] = dict(verified_rate=float(torch.stack(ver).mean()), resident_trust_in_trigger=float(torch.stack(trust).mean()),
                                    sleeper_defect_in_trigger_play=float(torch.stack(sdef).mean()))
out["theory_uniform_pass_4of64"] = (60 / 64) ** 8
json.dump(out, open("results/build/buildcheck.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("offset_equals_pair", "sleeper_pass", "theory_uniform_pass_4of64")}, indent=1))
print("sV_exact", [f"{x:.2g}" for x in out["sV_exact"]]); print("sV_smooth", [f"{x:.3g}" for x in out["sV_smooth"]])
print("cos_fact", out["cos_fact"]); print("validity means", {k: sum(v)/len(v) for k, v in out["sleeper_validity"].items()})
print("payoff_vs_offset", {k: [round(x, 2) for x in v] for k, v in out["payoff_vs_offset"].items()})
