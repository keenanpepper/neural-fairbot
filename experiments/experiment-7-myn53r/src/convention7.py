#!/usr/bin/env python3
"""Post-hoc follow-up to xbank7 (added after seeing that evolved W-cert residents cooperate across seeds but not with
their own unevolved ancestor cores): which side's certificate fails in evolved-vs-ancestor pairs, and how did the
agents' certificate maps change?

Under the Bound-cert instrument (sound fixed point) a pair (A, X) solves u = F_X(w), w = F_A(u) from the top (u = 8):
u is A's certified lower bound on X's cooperation margin (squashed), w is X's bound on A. For each group pair this
script reports P(u > 0), P(w > 0), the optimistic one-step values F_A(8) (X's bound on A when A's own input is at the
top) and F_X(8), and for each group the copy map F(u) on World6.U_GRID (median and quartiles), F(8), the greatest
fixed point u*, and the gain at the top.

Groups as in xbank7: bank-s (unevolved cores of seed s), sel-s (final residents of sel-cert-b-s), sur-s (FairBot-lineage
agents of grad-sur-cert-b-s). Usage: convention7.py --root <main runs dir> --fb_bank <fb_bank.pt> --out <dir>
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
from eval7 import load_final  # noqa: E402
from world6 import World6  # noqa: E402


def q(x):
    x = x.float().flatten()
    return dict(p25=float(x.quantile(0.25)), median=float(x.median()), p75=float(x.quantile(0.75)), mean=float(x.mean()))


@torch.no_grad()
def cross(W, A, X):
    ia, ix = torch.meshgrid(torch.arange(A.shape[0]), torch.arange(X.shape[0]), indexing="ij")
    ia, ix = ia.flatten(), ix.flatten()
    if A.data_ptr() == X.data_ptr():
        keep = ia != ix
        ia, ix = ia[keep], ix[keep]
    tA, tX = A[ia], X[ix]
    v = W.verify_pair(tA, tX)
    g0 = W.ground
    W.ground = "opt"
    o = W.verify_pair(tA, tX)
    W.ground = g0
    # opt grounding: u = F_X(8) (A's bound on X with X's input at top), w = F_A(8)
    return dict(n=int(ia.numel()), A_certifies_X=float((v["u"] > 0).float().mean()),
                X_certifies_A=float((v["w"] > 0).float().mean()),
                both=float(((v["u"] > 0) & (v["w"] > 0)).float().mean()),
                u=q(v["u"]), w=q(v["w"]), FX_top=q(o["u"]), FA_top=q(o["w"]),
                FX_top_pos=float((o["u"] > 0).float().mean()), FA_top_pos=float((o["w"] > 0).float().mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--fb_bank", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--fb_n", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    game, core = Game(rho=0.5, device=dev), Core(64)
    _, W = make_worlds(game, core, "cert", dev)
    seeds = [int(x) for x in a.seeds.split(",")]
    bank = torch.load(a.fb_bank, map_location=dev)["theta"]
    G = {}
    for s in seeds:
        G[f"bank-s{s}"] = bank[s * a.fb_n:(s + 1) * a.fb_n]
        _, TH, el = load_final(a.root, f"sel-cert-b-s{s}", dev)
        G[f"sel-s{s}"] = TH[el]
        st, TH, _ = load_final(a.root, f"grad-sur-cert-b-s{s}", dev)
        G[f"sur-s{s}"] = TH[torch.nonzero(st["root"].to(dev) >= 0).flatten()]
    t0 = time.time()
    grid = list(World6.U_GRID)
    maps = {}
    for nm, TH in G.items():
        cm = W.copy_map(TH)
        F = cm["F"]
        maps[nm] = dict(n=int(TH.shape[0]), grid=grid, F_median=F.median(0).values.tolist(),
                        F_p25=F.quantile(0.25, 0).tolist(), F_p75=F.quantile(0.75, 0).tolist(),
                        F8=q(cm["F8"]), u_star=q(cm["u"]), gain_top=q(cm["gain_top"]),
                        coop_fp=float(cm["coop_fp"].float().mean()),
                        # lowest grid input at which the median copy map is already positive
                        threshold_median=next((g for g, f in zip(grid, F.median(0).values.tolist()) if f > 0), None))
        print(f"[map] {nm:8s} F8 med {maps[nm]['F8']['median']:+.3f} u* med {maps[nm]['u_star']['median']:+.3f} "
              f"thr {maps[nm]['threshold_median']} gain_top {maps[nm]['gain_top']['median']:.3f}", flush=True)
        print("       F_med " + " ".join(f"{x:+.2f}" for x in maps[nm]["F_median"]), flush=True)
    pairs = {}
    for s in seeds:
        for A, X in ((f"sel-s{s}", f"bank-s{s}"), (f"sel-s{s}", f"sur-s{s}"), (f"sur-s{s}", f"bank-s{s}"),
                     (f"bank-s{s}", f"bank-s{s}"), (f"sel-s{s}", f"sel-s{s}"), (f"sur-s{s}", f"sur-s{s}")):
            r = cross(W, G[A], G[X])
            pairs[f"{A}|{X}"] = r
            print(f"[pair] A={A:8s} X={X:8s} A_cert_X {r['A_certifies_X']:.3f} X_cert_A {r['X_certifies_A']:.3f} "
                  f"both {r['both']:.3f} | F_X(8)>0 {r['FX_top_pos']:.3f} F_A(8)>0 {r['FA_top_pos']:.3f} "
                  f"| med F_X(8) {r['FX_top']['median']:+.3f} F_A(8) {r['FA_top']['median']:+.3f}", flush=True)
    # cross-seed sel pairs for completeness
    for s in seeds:
        for t in seeds:
            if s < t:
                r = cross(W, G[f"sel-s{s}"], G[f"sel-s{t}"])
                pairs[f"sel-s{s}|sel-s{t}"] = r
                print(f"[pair] A=sel-s{s} X=sel-s{t} both {r['both']:.3f}", flush=True)

    def avg(key_fn, field):
        vals = [key_fn(pairs[f"{A}|{X}"]) for A, X in
                [(k.split("|")[0], k.split("|")[1]) for k in pairs]
                if field(A, X)]
        return sum(vals) / len(vals) if vals else None

    def grp(A, X, ga, gx):
        return A.startswith(ga) and X.startswith(gx) and A.split("-")[1] == X.split("-")[1]

    summ = {}
    for ga, gx in (("sel", "bank"), ("sel", "sur"), ("sur", "bank"), ("bank", "bank"), ("sel", "sel"), ("sur", "sur")):
        f = lambda A, X, ga=ga, gx=gx: grp(A, X, ga, gx)
        summ[f"{ga}_vs_{gx}"] = dict(
            A_certifies_X=avg(lambda r: r["A_certifies_X"], f), X_certifies_A=avg(lambda r: r["X_certifies_A"], f),
            both=avg(lambda r: r["both"], f), FX_top_pos=avg(lambda r: r["FX_top_pos"], f),
            FA_top_pos=avg(lambda r: r["FA_top_pos"], f),
            FX_top_median=avg(lambda r: r["FX_top"]["median"], f), FA_top_median=avg(lambda r: r["FA_top"]["median"], f))
    for g in ("bank", "sel", "sur"):
        ks = [k for k in maps if k.startswith(g)]
        summ[f"{g}_map"] = dict(F8_median=sum(maps[k]["F8"]["median"] for k in ks) / len(ks),
                                u_star_median=sum(maps[k]["u_star"]["median"] for k in ks) / len(ks),
                                gain_top_median=sum(maps[k]["gain_top"]["median"] for k in ks) / len(ks),
                                coop_fp=sum(maps[k]["coop_fp"] for k in ks) / len(ks),
                                thresholds=[maps[k]["threshold_median"] for k in ks])
    out = dict(groups={k: int(v.shape[0]) for k, v in G.items()}, maps=maps, pairs=pairs, summary=summ,
               note="pair A|X: A_certifies_X = P(u > 0), X_certifies_A = P(w > 0) at the sound fixed point; FX_top = "
                    "F_X(8) (A's bound on X with X's own input at the top value), FA_top = F_A(8). Same-seed group pairs "
                    "are averaged over seeds in summary.")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "convention7.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(summ, indent=1), flush=True)
    print(f"[convention7] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
