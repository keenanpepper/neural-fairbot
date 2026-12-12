#!/usr/bin/env python3
"""Strangers control (post-hoc, added after the pre-registered R3 verdict): were the independently seeded W-cert
populations already mutually compatible at generation 0, before any evolution?

Cross-play under the shared Bound-cert verifier (sound fixed point, same instrument as eval7) between:
  bank-s{0,1,2}   the unevolved certified FairBot cores that seeded start-(b) population s (rows [32s, 32s+32))
  sel-s{0,1,2}    final residents (top half by fitness) of sel-cert-b-s{s}, i.e. the R3 sets
  sur-s{0,1,2}    final FairBot-lineage agents of grad-sur-cert-b-s{s} (32 per seed)
Output: <out>/xbank7.json with labels, certified-cooperation and mutual-cooperation matrices, block summaries.

Usage: xbank7.py --root <main runs dir> --fb_bank <fb_bank.pt> --out <dir>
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
from common7 import make_worlds  # noqa: E402
from eval7 import boot_offdiag, load_final, xplay  # noqa: E402


def block(Mx, I, J):
    vals = [float(Mx[i, j]) for i in I for j in J if i != j]
    return sum(vals) / len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--fb_bank", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--fb_n", type=int, default=32)
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    game, core = Game(rho=0.5, device=dev), Core(64)
    gen = torch.Generator(device=dev).manual_seed(4243)
    _, instr = make_worlds(game, core, "cert", dev)
    seeds = [int(x) for x in a.seeds.split(",")]
    bank = torch.load(a.fb_bank, map_location=dev)["theta"]
    labels, sets = [], []
    for s in seeds:
        labels.append(f"bank-s{s}")
        sets.append(bank[s * a.fb_n:(s + 1) * a.fb_n])
    for s in seeds:
        _, TH, el = load_final(a.root, f"sel-cert-b-s{s}", dev)
        labels.append(f"sel-s{s}")
        sets.append(TH[el])
    for s in seeds:
        st, TH, _ = load_final(a.root, f"grad-sur-cert-b-s{s}", dev)
        fbr = torch.nonzero(st["root"].to(dev) >= 0).flatten()
        labels.append(f"sur-s{s}")
        sets.append(TH[fbr])
    t0 = time.time()
    C, Mu, U = xplay(instr, sets, a.M, gen)
    k = len(seeds)
    B, S, R = list(range(k)), list(range(k, 2 * k)), list(range(2 * k, 3 * k))

    def cross_seed(I, J):
        # pairs from different seeds only (i in I, j in J with seed(i) != seed(j))
        vals = [float(C[i, j]) for i in I for j in J if (i % k) != (j % k)]
        return sum(vals) / len(vals)

    def same_seed(I, J):
        vals = [float(C[i, j]) for i in I for j in J if (i % k) == (j % k)]
        return sum(vals) / len(vals)

    summ = dict(
        bank_within=sum(float(C[i, i]) for i in B) / k,
        bank_cross_seed=block(C, B, B),
        bank_cross_seed_boot=boot_offdiag(C[:k, :k]),
        sel_within=sum(float(C[i, i]) for i in S) / k,
        sel_cross_seed=block(C, S, S),
        sur_within=sum(float(C[i, i]) for i in R) / k,
        sur_cross_seed=block(C, R, R),
        sel_vs_bank_same_seed=same_seed(S, B), sel_vs_bank_other_seed=cross_seed(S, B),
        sur_vs_bank_same_seed=same_seed(R, B), sur_vs_bank_other_seed=cross_seed(R, B),
        sel_vs_sur_same_seed=same_seed(S, R), sel_vs_sur_other_seed=cross_seed(S, R))
    out = dict(labels=labels, n_agents=[int(x.shape[0]) for x in sets], cert=C.tolist(), mutual=Mu.tolist(),
               payoff=U.tolist(), summary=summ, M=a.M,
               note="certified mutual cooperation = fraction of ordered agent pairs (distinct agents on the diagonal) x "
                    "sampled contexts with a sound certified cooperative fixed point; same instrument as eval7 residents_cert")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "xbank7.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(summ, indent=1), flush=True)
    for lab, row in zip(labels, C.tolist()):
        print(f"{lab:8s} " + " ".join(f"{x:.3f}" for x in row), flush=True)
    print(f"[xbank7] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
