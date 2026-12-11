"""Bank of certified FairBot cores used as learner initialisations for the FB-init pilot variants.

Trains n FairBot cores (refs6.train_refs kind='fairbot', seeds disjoint from the evaluation FairBot refs), keeps the
ones whose self-play interval fixed point is cooperative under the CROWN instrument (u > 0), and saves the first
`keep` of them as a [keep, P] tensor. Learner (seed index s, learner i) of a train6 run with --init_bank takes row
s * nl + i, so the two pilot seeds start from disjoint FairBots (other-seed pairs are not copies).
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
from refs6 import train_refs  # noqa: E402
from world6 import World6  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--keep", type=int, default=16)
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--rho", type=float, default=0.5)
    ap.add_argument("--t_hi", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=500)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    game, core = Game(rho=a.rho, device=dev), Core(a.H)
    t0 = time.time()
    th, _ = train_refs(core, game, "fairbot", a.n, steps=a.steps, seed=a.seed + a.H, device=dev, cert=True,
                       method="crown", lr=1e-2, t_hi=a.t_hi)
    rec = dict(n=a.n, steps=a.steps, sec=time.time() - t0)
    c, cell = game.sample((a.n, 64))
    for mode in ("ibp", "norm", "sample"):
        w = World6(mode, game, core, device=dev, bound="crown")
        with torch.no_grad():
            o = w.pair(th, th, c, game.k[cell], torch.Generator(device=dev).manual_seed(1))
        rec[mode] = dict(u=[round(float(x), 3) for x in o["u"]], coop=[round(float(x), 3) for x in o["pA"].mean(1)])
    ok = torch.tensor(rec["ibp"]["u"], device=dev) > 0
    rec["n_ok"] = int(ok.sum())
    sel = th[ok][: a.keep]
    rec["kept"] = int(sel.shape[0])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(sel.cpu(), a.out)
    with open(os.path.splitext(a.out)[0] + ".json", "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"[init bank] {rec['n_ok']}/{a.n} self-certifying under ibp, kept {rec['kept']} -> {a.out} "
          f"({rec['sec']:.0f}s)", flush=True)
    print(json.dumps({k: rec[k] for k in ("ibp", "norm", "sample")}), flush=True)


if __name__ == "__main__":
    main()
