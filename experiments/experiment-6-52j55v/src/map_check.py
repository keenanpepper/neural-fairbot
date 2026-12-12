"""Copy-pair verification map at initialisation: does a steep s_me response alone create a cooperative fixed point?

For random cores (the from-scratch init, seeds 6000+s) with the s_me input column of W1 scaled by a gain g, for the
hand-trained certified FairBot cores, and for a codebook core with a steep s_me gate added to its first layer,
compute the copy-pair map F(u) = sq(V(u)) under ibp / norm / sample verification, its greatest fixed point u*, the
gain dF/du at the top and at u*, and whether u* > 0 (a cooperative fixed point exists).
Writes results/map_check.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from core6 import Core, Game  # noqa: E402
from world6 import World6  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fb", default=os.path.join(HERE, "..", "results", "build", "nets", "fairbot_H64.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "map_check.json"))
    ap.add_argument("--n", type=int, default=16)
    a = ap.parse_args()
    dev = torch.device("cpu")
    game, core = Game(rho=0.5, device=dev), Core(64)
    sm = core.s_col_mask(0, dev)
    th0 = torch.cat([core.init(8, torch.Generator().manual_seed(6000 + s), dev) for s in (0, 1)])[: a.n]
    pops = {}
    for g in (1.0, 4.0, 16.0, 64.0):
        th = th0.clone()
        th[:, sm] *= g
        pops[f"random_gain{g:g}"] = th
    if os.path.exists(a.fb):
        pops["fairbot_supervised"] = torch.load(a.fb, map_location=dev)
    out = {"u_grid": list(World6.U_GRID)}
    for nm, th in pops.items():
        out[nm] = {}
        for mode in ("ibp", "norm", "sample"):
            w = World6(mode, game, core, device=dev, bound="crown")
            r = w.copy_map(th, torch.Generator().manual_seed(5))
            rec = {k: v.tolist() for k, v in r.items()}
            rec["summary"] = dict(coop_fp_frac=float(r["coop_fp"].float().mean()), u_star_median=float(r["u"].median()),
                                  gain_top_median=float(r["gain_top"].median()),
                                  gain_fp_median=float(r["gain_fp"].median()), F8_median=float(r["F8"].median()),
                                  F_min_median=float(r["F"][:, 0].median()))
            out[nm][mode] = rec
            print(f"[{nm:20s} {mode:6s}] " + " ".join(f"{k}={v:.3f}" for k, v in rec["summary"].items()), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh)


if __name__ == "__main__":
    main()
