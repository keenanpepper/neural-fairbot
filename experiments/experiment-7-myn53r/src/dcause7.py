#!/usr/bin/env python3
"""Post hoc (CPU): where does the DefectRock-check drift come from, and is the acquired s_DR sensitivity what breaks
compatibility with the founders?

Founding FairBot cores have exactly zero first-layer weights on the s_DR input. Two checks:
  (a) random isotropic displacement of bank cores (relative sizes sigma): DR-check value d, top bound F(8) at the
      founders' d and at d = 0, and the s_DR column norm, to see whether generic weight drift alone moves d;
  (b) intervention on the final selection residents: zero their s_DR input column (W1[:, 1]) and recompute d, the top
      bound at the founders' d, copy certification, and certified mutual cooperation with the seed's own founders.

Usage: apy src/dcause7.py --sel '/path/sel-cert-b-s{s}_final.pt' --bank fb_bank.pt --out results/main/dcause7.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from core6 import SQ, Core, Game, sq  # noqa: E402
from common7 import copy_certified, make_worlds  # noqa: E402


def residents(st):
    E = int(st["fit"].numel() * st["args"]["elite"])
    return torch.argsort(st["fit"], descending=True)[:E]


def med(x):
    return float(x.float().nanmedian())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sel", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--fb_n", type=int, default=32)
    ap.add_argument("--n_sel", type=int, default=16)
    ap.add_argument("--sigmas", default="0.001,0.003,0.01")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(1)
    dev = torch.device("cpu")
    game, core = Game(rho=0.5, device=dev), Core(64)
    _, W = make_worlds(game, core, "cert", dev)
    gen = torch.Generator().manual_seed(77)
    bank = torch.load(a.bank, map_location=dev, weights_only=False)["theta"]
    seeds = [int(x) for x in a.seeds.split(",")]
    mDR = core.s_col_mask(1)
    F = lambda th, w, d: sq(W.cert(th, w, d))
    top = lambda n: torch.full((n,), SQ)
    out = dict(note="post hoc, CPU; certified world (Bound-cert, sound fixed point)", displacement=[], zero_sDR={})
    B = bank[:len(seeds) * a.fb_n]
    dB = W.dr_check(B)
    out["bank"] = dict(d=med(dB), sDR_norm=med(B[:, mDR].norm(dim=1)))
    # (a) random isotropic relative displacement of bank cores
    for sg in [float(x) for x in a.sigmas.split(",")]:
        Z = torch.randn(B.shape, generator=gen)
        Z = Z / Z.norm(dim=1, keepdim=True) * B.norm(dim=1, keepdim=True) * sg
        Bp = B + Z
        n = Bp.shape[0]
        d = W.dr_check(Bp)
        cert, _ = copy_certified(W, Bp, gen)
        r = dict(sigma=sg, d=med(d), d_p25=float(d.quantile(0.25)), d_p75=float(d.quantile(0.75)),
                 F8_at_bank_d=med(F(Bp, top(n), torch.full((n,), float(dB.median())))),
                 F8_at_0=med(F(Bp, top(n), torch.zeros(n))), sDR_norm=med(Bp[:, mDR].norm(dim=1)),
                 copy_certified=float(cert.float().mean()))
        out["displacement"].append(r)
        print(f"[dcause] random sigma {sg:g}: d {r['d']:+.3f} [{r['d_p25']:+.3f}, {r['d_p75']:+.3f}] F8@bank-d "
              f"{r['F8_at_bank_d']:.3f} F8@0 {r['F8_at_0']:.3f} |sDR| {r['sDR_norm']:.4f} copy-cert {r['copy_certified']:.3f}",
              flush=True)
    # (b) zero the s_DR input column of the final selection residents
    for s in seeds:
        Bs = bank[s * a.fb_n:(s + 1) * a.fb_n]
        dBs = W.dr_check(Bs)
        st = torch.load(a.sel.format(s=s), map_location=dev, weights_only=False)
        R = st["TH"][residents(st)]
        rec = {}
        for nm, T in (("as_evolved", R), ("sDR_column_zeroed", R.masked_fill(mDR[None], 0.0))):
            n = T.shape[0]
            d = W.dr_check(T)
            cert, _ = copy_certified(W, T, gen)
            A = T[:a.n_sel]
            ia, ib = torch.meshgrid(torch.arange(A.shape[0]), torch.arange(Bs.shape[0]), indexing="ij")
            ia, ib = ia.flatten(), ib.flatten()
            thA, thX = A[ia], Bs[ib]
            dA, dX = dBs[ib], d[:a.n_sel][ia]
            u, w, *_ = W.solve(lambda u_: F(thA, u_, dA), lambda w_: F(thX, w_, dX), thA.shape[0], dev)
            rec[nm] = dict(d=med(d), F8_at_bank_d=med(F(T, top(n), torch.full((n,), float(dBs.median())))),
                           F8_at_own_d=med(F(T, top(n), torch.full((n,), float(d.median())))),
                           copy_certified=float(cert.float().mean()),
                           both_with_bank=float(((u > 0) & (w > 0)).float().mean()), n_pairs=int(thA.shape[0]),
                           sDR_norm=med(T[:, mDR].norm(dim=1)),
                           rel_edit=med(R[:, mDR].norm(dim=1) / R.norm(dim=1)) if nm != "as_evolved" else 0.0)
            print(f"[dcause] s{s} {nm}: d {rec[nm]['d']:+.3f} F8@bank-d {rec[nm]['F8_at_bank_d']:.3f} F8@own-d "
                  f"{rec[nm]['F8_at_own_d']:.3f} copy-cert {rec[nm]['copy_certified']:.3f} with bank "
                  f"{rec[nm]['both_with_bank']:.3f}", flush=True)
        out["zero_sDR"][str(s)] = rec
    k = len(seeds)
    out["summary"] = {f"{nm}_{m}": sum(out["zero_sDR"][str(s)][nm][m] for s in seeds) / k
                      for nm in ("as_evolved", "sDR_column_zeroed")
                      for m in ("d", "F8_at_bank_d", "F8_at_own_d", "copy_certified", "both_with_bank", "sDR_norm",
                                "rel_edit")}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
