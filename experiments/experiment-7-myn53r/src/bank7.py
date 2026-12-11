"""Round-7 banks: certified FairBot cores (start b seeds) and the net rocks.

FairBot cores use round 6's recipe exactly (refs6.train_refs kind='fairbot': CROWN-certified supervised training,
16k steps, lr 1e-2, t_hi 3, width 64, rho 0.5), with a seed range disjoint from round 6's refs (364) and init bank
(564). Cores whose exact-copy pair reaches a certified cooperative fixed point under the Bound-cert instrument are kept.
Population seed s of a start-(b) run uses rows [s*32, (s+1)*32), so different seeds start from disjoint cores.
Rocks: round 6's bank code_rocks.pt (4 certified codebook cores) if readable, else retrained with round 6's recipe.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from core6 import Core, Game  # noqa: E402
from refs6 import train_refs  # noqa: E402
from common7 import capability, copy_certified, make_worlds  # noqa: E402

R6_ROCKS = "/shared/artifacts/silico/experiments/_flat/exp_01m9jf6zhhfs9a4rzazk52j55v/bank/code_rocks.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=192)
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--seed", type=int, default=764)
    ap.add_argument("--chunks", type=int, default=2)
    ap.add_argument("--force", type=int, default=0)
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "fb_bank.pt")) and not a.force:
        print(f"[bank] {a.out}/fb_bank.pt exists; skipping (use --force 1 to retrain)", flush=True)
        return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    game, core = Game(rho=0.5, device=dev), Core(64)
    rk = os.path.join(a.out, "code_rocks.pt")
    if os.path.exists(R6_ROCKS):
        shutil.copy(R6_ROCKS, rk)
        print(f"[rocks] copied round-6 rocks {R6_ROCKS}", flush=True)
    elif not os.path.exists(rk):
        th, _ = train_refs(core, game, "code", 4, steps=8000, seed=64, device=dev, cert=True, method="crown", lr=1e-2)
        torch.save(th.cpu(), rk)
        print("[rocks] retrained with round-6 recipe", flush=True)
    t0 = time.time()
    ths = []
    per = a.n // a.chunks
    for i in range(a.chunks):
        th, _ = train_refs(core, game, "fairbot", per, steps=a.steps, seed=a.seed + 1000 * i, device=dev, cert=True,
                           method="crown", lr=1e-2, t_hi=3.0)
        ths.append(th)
        print(f"[bank] chunk {i} trained {per} cores ({time.time() - t0:.0f}s)", flush=True)
    th = torch.cat(ths)
    W, instr = make_worlds(game, core, "cert", dev)
    gen = torch.Generator(device=dev).manual_seed(1)
    cert, u = copy_certified(instr, th, gen)
    cap = capability(core, game, th)
    sel = th[cert]
    rec = dict(n_trained=int(th.shape[0]), n_certified=int(cert.sum()), steps=a.steps, seed=a.seed,
               u_certified=[round(float(x), 3) for x in u[cert]], capability=[round(float(x), 4) for x in cap[cert]],
               theta_norm=[round(float(x), 2) for x in sel.norm(dim=1)], sec=time.time() - t0)
    torch.save(dict(theta=sel.cpu(), u=u[cert].cpu(), recipe="refs6.train_refs fairbot crown lr1e-2 t_hi3 16k"),
               os.path.join(a.out, "fb_bank.pt"))
    with open(os.path.join(a.out, "fb_bank.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"[bank] {rec['n_certified']}/{rec['n_trained']} self-certifying; u median "
          f"{float(u[cert].median()):.3f}; capability min {float(cap[cert].min()):.4f} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
