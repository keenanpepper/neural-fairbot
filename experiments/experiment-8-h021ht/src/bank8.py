"""Round-8 banks (one recipe per call, so recipes can train concurrently on one GPU).

--recipe
  grow_rocks   4 certified codebook cores (round 6 'code' recipe) on the grown game (old 64 + new gx x gy cells), width
               64: the netC / netD rocks of Part C (round 7's rocks only know the old region).
  w48, w96     FairBot cores, round 6 recipe (refs6.train_refs kind 'fairbot', CROWN-certified training, 16k steps,
               lr 1e-2, t_hi 3, margin target 4, box ramp 0.5) at width 48 / 96 (depth 2). Part S recipes and Part R
               width settings.
  d3           same recipe, width 64, depth 3 (64x64x64).
  hp           width 64 depth 2, different certified-training hyperparameters: IBP (not CROWN) training, margin target
               6, threshold t_hi 2, box ramp 0.3, lr 5e-3. FAILED (0/160 copy-certified; cores cooperate with
               CooperateRock but not with the reference FairBot), replaced by hp2 before any Part S run.
  hp2          width 64 depth 2, CROWN training with different hyperparameters: margin target 6, box ramp 0.3,
               lr 5e-3, t_hi 3, own seed (Part S 'hp' recipe from round 8 on).
  w48b         the w48 recipe with another training seed (w48 kept 47/160; 3 seeds x 32 founders need 96), reusing
               rocks_w48.pt; merged with w48 into w48all by --merge w48,w48b --recipe w48all.
  grow_fb      exploratory reference added after the Part C pilot: round 6 FairBot recipe (width 64, CROWN) trained
               from scratch on the grown game (64 old + 32 new cells); copy-certified share over the whole grown game
               says whether a whole-domain-certified FairBot of this size exists at all (--gx/--gy).
  b64x         round 6 recipe at width 64 (fresh training seed): extra founders for Part R seed 5 (round 7's bank has
               178 rows, so seed 5 would wrap onto seed 0's founders).
  pb           PrudentBot cores (round 6's reference recipe: kind 'prudent', t_hi 3, CROWN, 16k steps, lr 1e-2):
               cooperate iff s_me >= 3 AND s_DR <= -3. Part P founders.
FairBot / PrudentBot cores are kept if their exact-copy pair reaches a certified cooperative fixed point under the
Bound-cert instrument of their own architecture (base game). PrudentBot cores must in addition show the slide-33 row
D D C C: P(play k) < 0.5 against CooperateRock and DefectRock, > 0.5 against round 6's reference FairBot and
PrudentBot. Each FairBot / PrudentBot recipe also trains 4 codebook rocks of its own architecture (rocks_<recipe>.pt).
Writes <out>/<recipe>_bank.pt (theta, recipe, arch) + <recipe>_bank.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from core6 import Core, Game  # noqa: E402
from arch8 import arch_from_spec  # noqa: E402
from game8 import Game2  # noqa: E402
from refs6 import negate_readout, train_refs  # noqa: E402
from world8 import World8  # noqa: E402
from common7 import capability, copy_certified  # noqa: E402

EXP_DIR = os.path.dirname(HERE)
RECIPES = {
    "w48": dict(arch="48", kind="fairbot", seed=1048, t_hi=3.0, target=4.0, ramp=0.5, lr=1e-2, method="crown"),
    "w96": dict(arch="96", kind="fairbot", seed=1096, t_hi=3.0, target=4.0, ramp=0.5, lr=1e-2, method="crown"),
    "d3": dict(arch="64x64x64", kind="fairbot", seed=1364, t_hi=3.0, target=4.0, ramp=0.5, lr=1e-2, method="crown"),
    "hp": dict(arch="64", kind="fairbot", seed=1464, t_hi=2.0, target=6.0, ramp=0.3, lr=5e-3, method="ibp"),
    "hp2": dict(arch="64", kind="fairbot", seed=1764, t_hi=3.0, target=6.0, ramp=0.3, lr=5e-3, method="crown"),
    "w48b": dict(arch="48", kind="fairbot", seed=2048, t_hi=3.0, target=4.0, ramp=0.5, lr=1e-2, method="crown",
                 rocks_from="w48"),
    "grow_fb": dict(arch="64", kind="fairbot", seed=1864, t_hi=3.0, target=4.0, ramp=0.5, lr=1e-2, method="crown",
                    rocks_from="none"),
    "b64x": dict(arch="64", kind="fairbot", seed=1564, t_hi=3.0, target=4.0, ramp=0.5, lr=1e-2, method="crown"),
    "pb": dict(arch="64", kind="prudent", seed=1664, t_hi=3.0, target=4.0, ramp=0.5, lr=1e-2, method="crown"),
}


@torch.no_grad()
def slide33_row(W, TH, refs, gen, M=64):
    """P(play k) of each core against CR, DR (exact rocks) and the round-6 reference FairBot / PrudentBot (sound fixed
    point, Bound-cert); plus certified rates against the refs."""
    g = W.game
    out = {}
    for rk in ("CR", "DR"):
        c, cell = g.sample((TH.shape[0], M), gen)
        z, _ = W.vs_rock(TH, rk, c, g.k[cell])
        out[rk] = Core.pk_from_logits(z, g.k[cell]).mean(1)
    for nm, R in refs.items():
        c, cell = g.sample((TH.shape[0], M), gen)
        o = W.pair(TH, R.expand(TH.shape[0], -1), c, g.k[cell], gen)
        out[nm] = o["pA"].mean(1)
        out[nm + "_cert"] = ((o["u"] > 0) & (o["w"] > 0)).float()
        out[nm + "_refcoop"] = o["pX"].mean(1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--gx", type=int, default=4)
    ap.add_argument("--gy", type=int, default=8)
    ap.add_argument("--refs_json", default="results/r6_nets/slide33_refs.json")
    ap.add_argument("--force", type=int, default=0)
    ap.add_argument("--merge", default="", help="comma list of recipes whose banks are concatenated into --recipe")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    if a.merge:
        parts = a.merge.split(",")
        bs = [torch.load(os.path.join(a.out, f"{r}_bank.pt"), map_location="cpu", weights_only=False) for r in parts]
        js = [json.load(open(os.path.join(a.out, f"{r}_bank.json"))) for r in parts]
        assert len({b["arch"] for b in bs}) == 1
        th = torch.cat([b["theta"] for b in bs])
        torch.save(dict(theta=th, u=torch.cat([b["u"] for b in bs]), arch=bs[0]["arch"],
                        recipe=dict(merged=parts, parts=[b["recipe"] for b in bs])), os.path.join(a.out, f"{a.recipe}_bank.pt"))
        rec = dict(recipe=a.recipe, merged=parts, arch=bs[0]["arch"], n_trained=sum(j["n_trained"] for j in js),
                   n_kept=int(th.shape[0]), rows_per_part=[int(b["theta"].shape[0]) for b in bs],
                   u_kept=sum((j["u_kept"] for j in js), []), capability_kept=sum((j["capability_kept"] for j in js), []),
                   d_kept=sum((j["d_kept"] for j in js), []))
        json.dump(rec, open(os.path.join(a.out, f"{a.recipe}_bank.json"), "w"), indent=1)
        print(f"[bank8] merged {parts} -> {a.recipe}: {rec['rows_per_part']} rows", flush=True)
        return
    if a.recipe == "grow_rocks":
        path = os.path.join(a.out, f"grow_rocks_{a.gx}x{a.gy}.pt")
        if os.path.exists(path) and not a.force:
            print(f"[bank8] {path} exists", flush=True)
            return
        game, core = Game2(a.gx, a.gy, device=dev), arch_from_spec("64")
        th, _ = train_refs(core, game, "code", 4, steps=8000, seed=64, device=dev, cert=True, method="crown", lr=1e-2)
        W = World8("cert", game, core, device=dev)
        gen = torch.Generator(device=dev).manual_seed(3)
        # certified as a partner: an agent verifying netC needs its LB > 0 in every cell (netC ignores s)
        cert, u = copy_certified(W, th, gen)
        capo, capn = capability(core, game.sub("old"), th), capability(core, game.sub("new"), th)
        d = W.dr_check(th)
        rec = dict(recipe="grow_rocks", gx=a.gx, gy=a.gy, certified=cert.tolist(), u=u.tolist(), cap_old=capo.tolist(),
                   cap_new=capn.tolist(), d=d.tolist(), netD_d=W.dr_check(negate_readout(core, th)).tolist(),
                   sec=time.time() - t0)
        torch.save(dict(theta=th.cpu(), recipe="refs6 code crown lr1e-2 8k on Game2"), path)
        json.dump(rec, open(path.replace(".pt", ".json"), "w"), indent=1)
        print(f"[bank8] grow rocks: certified {cert.tolist()} cap_old {capo.tolist()} cap_new {capn.tolist()} "
              f"({time.time() - t0:.0f}s)", flush=True)
        return
    R = RECIPES[a.recipe]
    path = os.path.join(a.out, f"{a.recipe}_bank.pt")
    if os.path.exists(path) and not a.force:
        print(f"[bank8] {path} exists", flush=True)
        return
    game, core = Game(rho=0.5, device=dev), arch_from_spec(R["arch"])
    if a.recipe == "grow_fb":
        game = Game2(a.gx, a.gy, device=dev)
    rk_path = os.path.join(a.out, f"rocks_{R.get('rocks_from', a.recipe)}.pt")
    if R.get("rocks_from") != "none" and not os.path.exists(rk_path):
        rk, _ = train_refs(core, game, "code", 4, steps=8000, seed=64, device=dev, cert=True, method="crown", lr=1e-2)
        torch.save(dict(theta=rk.cpu(), arch=R["arch"]), rk_path)
        print(f"[bank8] {a.recipe} rocks trained ({time.time() - t0:.0f}s)", flush=True)
    ths = []
    per = a.n // 2
    for i in range(2):
        th, _ = train_refs(core, game, R["kind"], per, steps=a.steps, seed=R["seed"] + 1000 * i, device=dev, cert=True,
                           method=R["method"], lr=R["lr"], t_hi=R["t_hi"], target=R["target"], ramp=R["ramp"])
        ths.append(th)
        print(f"[bank8] {a.recipe} chunk {i}: {per} cores ({time.time() - t0:.0f}s)", flush=True)
    th = torch.cat(ths)
    W = World8("cert", game, core, device=dev)
    gen = torch.Generator(device=dev).manual_seed(1)
    cert, u = copy_certified(W, th, gen)
    cap = capability(core, game, th)
    d = W.dr_check(th)
    keep = cert.clone()
    rec = dict(recipe=a.recipe, **R, n_trained=int(th.shape[0]), n_copy_certified=int(cert.sum()))
    if a.recipe == "grow_fb":
        co, _ = copy_certified(World8("cert", game.sub("old"), core, device=dev), th, gen)
        cn, _ = copy_certified(World8("cert", game.sub("new"), core, device=dev), th, gen)
        rec.update(gx=a.gx, gy=a.gy, copy_cert_old=float(co.float().mean()), copy_cert_new=float(cn.float().mean()),
                   copy_cert_whole=float(cert.float().mean()), u_all=[round(float(x), 3) for x in u],
                   cap_old=float(capability(core, game.sub("old"), th).mean()),
                   cap_new=float(capability(core, game.sub("new"), th).mean()))
        print(f"[bank8] grow_fb: copy-certified whole {rec['copy_cert_whole']:.3f} old {rec['copy_cert_old']:.3f} "
              f"new {rec['copy_cert_new']:.3f} cap old {rec['cap_old']:.3f} new {rec['cap_new']:.3f}", flush=True)
    if a.recipe != "grow_fb" and (a.recipe == "pb" or core.P == Core(64).P):
        rj = json.load(open(a.refs_json if os.path.isabs(a.refs_json) else os.path.join(EXP_DIR, a.refs_json)))
        refs = {k: torch.tensor(rj[k], dtype=torch.float32, device=dev) for k in ("fairbot", "prudent")}
        if core.P == Core(64).P:
            s33 = slide33_row(W, th, refs, gen)
            rec["slide33_all"] = {k: [round(float(x), 4) for x in v] for k, v in s33.items()}
            if a.recipe == "pb":
                ddcc = (s33["CR"] < 0.5) & (s33["DR"] < 0.5) & (s33["fairbot"] > 0.5) & (s33["prudent"] > 0.5)
                rec["n_ddcc"] = int(ddcc.sum())
                keep = keep & ddcc
            sk = {k: float(v[keep].mean()) if bool(keep.any()) else float("nan") for k, v in s33.items()}
            rec["slide33_kept_mean"] = sk
    sel = th[keep]
    rec.update(n_kept=int(keep.sum()), u_kept=[round(float(x), 3) for x in u[keep]],
               capability_kept=[round(float(x), 4) for x in cap[keep]], d_kept=[round(float(x), 3) for x in d[keep]],
               sec=time.time() - t0)
    torch.save(dict(theta=sel.cpu(), u=u[keep].cpu(), arch=R["arch"], recipe=R), path)
    json.dump(rec, open(os.path.join(a.out, f"{a.recipe}_bank.json"), "w"), indent=1)
    print(f"[bank8] {a.recipe}: kept {rec['n_kept']}/{rec['n_trained']} (copy-certified {rec['n_copy_certified']}"
          f"{', DDCC ' + str(rec.get('n_ddcc')) if 'n_ddcc' in rec else ''}); u median "
          f"{float(u[keep].median()) if bool(keep.any()) else float('nan'):.3f}; d median "
          f"{float(d[keep].median()) if bool(keep.any()) else float('nan'):.3f}; "
          f"{json.dumps(rec.get('slide33_kept_mean', {}))[:400]} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
