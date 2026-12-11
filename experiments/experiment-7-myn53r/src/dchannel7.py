#!/usr/bin/env python3
"""Post hoc: does the selected population's failure with its own ancestors run through the DefectRock-check channel?

In the certified world a verifier's bound on agent A is computed with A's s_DR input set to dA = DR-check about A's
partner. In copy play that is the population's own DR-check value; against a founding FairBot it is the bank's value.
For each seed this script (CPU, final generation) measures:
  * d = W.dr_check(th) for bank cores, selection residents and surrogate-gradient FairBot agents;
  * the selection residents' top bound F_A(8) as a function of the s_DR input (sweep), and at the own-group, bank and
    surrogate d values;
  * each group's step threshold: the smallest s_me input w at which its own bound turns positive, given the partner's d;
  * a counterfactual coupled fixed point for selection-vs-bank pairs in which the bank's d (as seen by the selection
    agent) is replaced by the selection agent's own d, holding everything else fixed.

Usage: apy src/dchannel7.py --sel <dir with sel-cert-b-s{0,1,2}_final.pt> --sur <grad-sur ... final.pt pattern>
       --bank <fb_bank.pt> --out results/main/dchannel7.json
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
from common7 import make_worlds  # noqa: E402
from core6 import SQ, sq  # noqa: E402


def q(x):
    x = x.float().flatten()
    ok = ~torch.isnan(x)
    return dict(median=float(x.nanmedian()), p25=float(x.nanquantile(0.25)), p75=float(x.nanquantile(0.75)),
                mean=float(x[ok].mean()) if bool(ok.any()) else float("nan"), frac_nan=float((~ok).float().mean()))


def residents(st):
    E = int(st["fit"].numel() * st["args"]["elite"])
    return torch.argsort(st["fit"], descending=True)[:E]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sel", required=True, help="pattern with {s}, e.g. /path/sel-cert-b-s{s}_final.pt")
    ap.add_argument("--sur", default="", help="pattern with {s} for grad-sur final.pt")
    ap.add_argument("--bank", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--fb_n", type=int, default=32)
    ap.add_argument("--n_sel", type=int, default=16, help="selection residents per seed in the counterfactual")
    ap.add_argument("--snaps", default="", help="pattern with {s} and {g} for selection snapshots (FairBot lineage)")
    ap.add_argument("--snap_gens", default="50,100,150,200")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = torch.device("cpu")
    game, core = Game(rho=0.5, device=dev), Core(64)
    _, W = make_worlds(game, core, "cert", dev)
    bank = torch.load(a.bank, map_location=dev, weights_only=False)["theta"]
    seeds = [int(x) for x in a.seeds.split(",")]
    dgrid = [-8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 6.0, 8.0]
    wgrid = torch.linspace(0.0, 8.0, 81)
    top = lambda n: torch.full((n,), SQ)
    F = lambda th, w, d: sq(W.cert(th, w, d))
    out = dict(note="post hoc, CPU, final generation; certified world (Bound-cert, sound fixed point)", seeds={},
               dgrid=dgrid, wgrid=wgrid.tolist())

    def threshold(th, d):
        """smallest w on wgrid with F(th; w, d) > 0 (nan if never)."""
        n = th.shape[0]
        vals = torch.stack([F(th, torch.full((n,), float(w)), d) for w in wgrid], 1)     # [n, len]
        pos = vals > 0
        idx = torch.where(pos.any(1), pos.float().argmax(1), torch.full((n,), -1))
        return torch.where(idx >= 0, wgrid[idx.clamp(min=0)], torch.full((n,), float("nan")))

    for s in seeds:
        B = bank[s * a.fb_n:(s + 1) * a.fb_n]
        st = torch.load(a.sel.format(s=s), map_location=dev, weights_only=False)
        R = st["TH"][residents(st)]
        groups = dict(bank=B, sel=R)
        if a.sur:
            ss = torch.load(a.sur.format(s=s), map_location=dev, weights_only=False)
            groups["sur"] = ss["TH"][torch.nonzero(ss["root"] >= 0).flatten()]
        d = {k: W.dr_check(v) for k, v in groups.items()}
        rec = dict(d={k: q(v) for k, v in d.items()})
        # selection residents' top bound as a function of the s_DR input
        n = R.shape[0]
        rec["sel_F8_vs_d"] = [q(F(R, top(n), torch.full((n,), x))) for x in dgrid]
        rec["F8_vs_d"] = {g: [q(F(th, top(th.shape[0]), torch.full((th.shape[0],), x))) for x in dgrid]
                          for g, th in groups.items()}
        rec["sel_F8_at"] = {k: q(F(R, top(n), torch.full((n,), float(d[k].median())))) for k in d}
        rec["bank_F8_at"] = {k: q(F(B, top(B.shape[0]), torch.full((B.shape[0],), float(d[k].median())))) for k in d}
        # step thresholds given the partner's d (median)
        rec["threshold"] = {}
        for g, th in groups.items():
            rec["threshold"][g] = {k: q(threshold(th, torch.full((th.shape[0],), float(d[k].median())))) for k in d}
        # counterfactual coupled fixed point: selection A vs bank X
        A = R[:a.n_sel]
        ia, ib = torch.meshgrid(torch.arange(A.shape[0]), torch.arange(B.shape[0]), indexing="ij")
        ia, ib = ia.flatten(), ib.flatten()
        thA, thX = A[ia], B[ib]
        dA_true, dX = d["bank"][ib], d["sel"][:a.n_sel][ia]
        dA_cf = d["sel"][:a.n_sel][ia]                      # as in copy play: A's own population value
        res = {}
        for nm, dA in (("actual", dA_true), ("bank_d_replaced_by_sel_d", dA_cf)):
            FA = lambda u_, dA=dA: F(thA, u_, dA)
            FX = lambda w_: F(thX, w_, dX)
            u, w, it, r_, fb = W.solve(FA, FX, thA.shape[0], dev)
            res[nm] = dict(both=float(((u > 0) & (w > 0)).float().mean()), FA_top=q(FA(top(thA.shape[0]))),
                           n=int(thA.shape[0]))
        rec["counterfactual"] = res
        out["seeds"][str(s)] = rec
        print(f"[dchannel] s{s}: d " + " ".join(f"{k}={v['median']:+.3f}" for k, v in rec["d"].items()) +
              " | sel F8 at d: " + " ".join(f"{k}={v['median']:.3f}" for k, v in rec["sel_F8_at"].items()) +
              " | thresholds bank|sel-d " + f"{rec['threshold']['bank']['sel']['median']:.2f}" +
              f" sel|bank-d {rec['threshold']['sel']['bank']['median']:.2f}" +
              f" sel|sel-d {rec['threshold']['sel']['sel']['median']:.2f}" +
              f" | cf both: actual {res['actual']['both']:.3f} swapped {res['bank_d_replaced_by_sel_d']['both']:.3f}",
              flush=True)
    # trajectory over snapshots: the FairBot lineage's DR-check value and its bound at the bank's d
    if a.snaps:
        traj = {}
        for g in [int(x) for x in a.snap_gens.split(",")]:
            per = []
            for s in seeds:
                p = a.snaps.format(s=s, g=g)
                if not os.path.exists(p):
                    continue
                B = bank[s * a.fb_n:(s + 1) * a.fb_n]
                sn = torch.load(p, map_location=dev, weights_only=False)
                T = sn["TH"][torch.nonzero(sn["root"] >= 0).flatten()]
                if T.shape[0] == 0:
                    continue
                T = T[torch.randperm(T.shape[0])[:64]]
                n = T.shape[0]
                dT, dB = W.dr_check(T), W.dr_check(B)
                thr_b = threshold(B, torch.full((B.shape[0],), float(dT.median())))
                f_bank = F(T, top(n), torch.full((n,), float(dB.median())))
                f_own = F(T, top(n), torch.full((n,), float(dT.median())))
                A = T[:a.n_sel]
                ia, ib = torch.meshgrid(torch.arange(A.shape[0]), torch.arange(B.shape[0]), indexing="ij")
                ia, ib = ia.flatten(), ib.flatten()
                thA, thX = A[ia], B[ib]
                cf = {}
                for nm, dA in (("actual", dB[ib]), ("bank_d_replaced_by_sel_d", dT[:a.n_sel][ia])):
                    FA = lambda u_, dA=dA: F(thA, u_, dA)
                    FX = lambda w_, dX=dT[:a.n_sel][ia]: F(thX, w_, dX)
                    u, w, *_ = W.solve(FA, FX, thA.shape[0], dev)
                    cf[nm] = float(((u > 0) & (w > 0)).float().mean())
                per.append(dict(seed=s, n=n, d=float(dT.median()), F8_at_bank_d=float(f_bank.median()),
                                F8_at_own_d=float(f_own.median()), bank_threshold=float(thr_b.nanmedian()),
                                frac_above_bank_threshold=float((f_bank > thr_b.nanmedian()).float().mean()),
                                cf_actual=cf["actual"], cf_swapped=cf["bank_d_replaced_by_sel_d"]))
                print(f"[dchannel] g{g} s{s}: d {per[-1]['d']:+.3f} F8@bank-d {per[-1]['F8_at_bank_d']:.3f} "
                      f"F8@own-d {per[-1]['F8_at_own_d']:.3f} above-thr {per[-1]['frac_above_bank_threshold']:.3f} "
                      f"cf {cf['actual']:.3f} -> {cf['bank_d_replaced_by_sel_d']:.3f}", flush=True)
            if per:
                traj[str(g)] = dict(per_seed=per, **{k: sum(r[k] for r in per) / len(per) for k in
                                    ("d", "F8_at_bank_d", "F8_at_own_d", "frac_above_bank_threshold", "cf_actual",
                                     "cf_swapped")})
        out["trajectory"] = traj
    # seed means
    summ = {}
    rs = list(out["seeds"].values())
    m = lambda f: sum(f(r) for r in rs) / len(rs)
    for k in rs[0]["d"]:
        summ[f"d_{k}"] = m(lambda r: r["d"][k]["median"])
        summ[f"sel_F8_at_d_{k}"] = m(lambda r: r["sel_F8_at"][k]["median"])
        summ[f"bank_F8_at_d_{k}"] = m(lambda r: r["bank_F8_at"][k]["median"])
        for g in rs[0]["threshold"]:
            summ[f"threshold_{g}_given_d_{k}"] = m(lambda r: r["threshold"][g][k]["median"])
    summ["sel_F8_vs_d"] = [m(lambda r: r["sel_F8_vs_d"][i]["median"]) for i in range(len(dgrid))]
    for g in rs[0]["F8_vs_d"]:
        summ[f"{g}_F8_vs_d"] = [m(lambda r: r["F8_vs_d"][g][i]["median"]) for i in range(len(dgrid))]
    if "trajectory" in out:
        summ["trajectory"] = {g: {k: v for k, v in t.items() if k != "per_seed"} for g, t in out["trajectory"].items()}
    for nm in ("actual", "bank_d_replaced_by_sel_d"):
        summ[f"cf_{nm}_both"] = m(lambda r: r["counterfactual"][nm]["both"])
        summ[f"cf_{nm}_FA_top"] = m(lambda r: r["counterfactual"][nm]["FA_top"]["median"])
    out["summary"] = summ
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
