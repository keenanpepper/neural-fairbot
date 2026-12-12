import sys, time, torch, json, itertools
sys.path.insert(0, "src")
from core6 import *
from refs6 import train_refs, _boxes
from build6 import dense_margin
torch.set_num_threads(6)
res = []
cfgs = [dict(H=64, method=m, split=sp, rho=r, steps=st, lr=lr) for (m, sp, r, st, lr) in [
    ("ibp", 1, 0.8, 3000, 3e-3), ("crown", 1, 0.8, 3000, 3e-3), ("ibp", 2, 0.8, 3000, 3e-3),
    ("ibp", 1, 0.5, 3000, 3e-3), ("crown", 1, 0.5, 3000, 3e-3), ("ibp", 1, 0.8, 8000, 3e-3), ("crown", 2, 0.8, 3000, 3e-3)]]
for cf in cfgs:
    g = Game(rho=cf["rho"]); core = Core(cf["H"])
    t0 = time.time()
    th, _ = train_refs(core, g, "code", 4, steps=cf["steps"], seed=1, cert=True, method=cf["method"], split=cf["split"], lr=cf["lr"])
    lo, hi, kb = _boxes(g, 4, (0.0, 0.0), (0.0, 0.0), 1.0, "cpu", 1)
    out = {}
    for m in ("ibp", "crown"):
        for sp in (1, 2):
            lo, hi, kb = _boxes(g, 4, (0.0, 0.0), (0.0, 0.0), 1.0, "cpu", sp)
            LB, UB = core.bound_margin(th, lo, hi, kb, m)
            LB = LB.view(4, g.ncell, sp*sp).min(-1).values
            out[f"cert_{m}_s{sp}"] = round(float((LB > 0).float().mean()), 3)
    mn, _ = dense_margin(core, g, th, [0.0], [0.0])
    out["true_correct"] = round(float((mn > 0).float().mean()), 3)
    pts = g.grid_in_cells(6).reshape(-1, 2); kk = g.k.repeat_interleave(36)
    z = core.logits(th, torch.cat([torch.zeros(pts.shape[0], 2), pts], -1)[None].expand(4, -1, -1))
    out["acc"] = round(float((z.argmax(-1) == kk).float().mean()), 3)
    out["pk"] = round(float(Core.pk_from_logits(z, kk).mean()), 3)
    out["sec"] = round(time.time() - t0)
    print(json.dumps({**cf, **out}), flush=True)
