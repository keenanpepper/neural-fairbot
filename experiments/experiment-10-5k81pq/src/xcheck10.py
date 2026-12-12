#!/usr/bin/env python3
"""(round 10, post hoc, CPU) Attribute the cross-type result: why do round-10 W-cert PrudentBot winners and round-9
W-cert FairBot winners not certify mutual cooperation, when Stage-1 PrudentBot successors and round-9 Stage-1 FairBot
successors do?

2 x 2 design, per seed s (PrudentBot side seed s, FairBot side seed s):
  PrudentBots: Stage-1 warm successors (round-10 market_s{s}.pt types.warm, first 32; the builder that won W-cert)
               vs W-cert winners (round-10 M-cert-s{s}/final.pt; certified-lineage, whole-domain certified residents,
               first 32; eval10.winners)
  FairBots:    Stage-1 warm successors (round-9 market_s{s}.pt types.warm, first 32; round 9's W-cert winning builder)
               and Stage-1 scratch successors (types.scratch, first 32; the FairBot reference of build10's Stage-1 check)
               vs W-cert winners (round-9 M-cert-s{s}/final.pt, same selection)
Measured with the same instrument as eval10 (build9.pair_cert under the whole-domain and old-region Bound-cert worlds):
certified mutual cooperation of every (PB, FB) pair; plus, per group, the DefectRock-check value d (the s_DR input a
partner sees: upper bound on the core's margin toward DefectRock, whole domain, median) and, for PrudentBot groups, the
nominal cooperation probability at s_me = +8 as a function of s_DR (the PrudentBot's s_DR threshold).

  OMP_NUM_THREADS=8 apy src/xcheck10.py --inputs scratch/xinputs --out results/market/xcheck10.json
  (or one seed per process: --seeds 0 --out /tmp/xcheck_s0.json, ..., then
   python3 src/xcheck10.py --merge /tmp/xcheck_s0.json,/tmp/xcheck_s1.json,/tmp/xcheck_s2.json --out results/market/xcheck10.json)
inputs (fetched from the cluster): r10_market_s{s}.pt, r10_Mcert_s{s}_final.pt, r9_market_s{s}.pt, r9_Mcert_s{s}_final.pt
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
from core6 import SQ, Core  # noqa: E402
from build9 import pair_cert  # noqa: E402
from eval10 import Ctx, winners  # noqa: E402

SDR_GRID = [-8.0, -6.0, -4.0, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0]


@torch.no_grad()
def coop_vs_sdr(ctx, X, gen, M=96):
    """Nominal P(play k) at s_me = +8 for each s_DR in SDR_GRID, contexts uniform over all 96 cells."""
    out = {}
    c, cell = ctx.game.sample((X.shape[0], M), gen)
    kc = ctx.game.k[cell]
    sme = torch.full((X.shape[0],), SQ)
    for v in SDR_GRID:
        z = ctx.core.logits(X, ctx.W.xin(sme, torch.full((X.shape[0],), v), c))
        out[f"{v:g}"] = float(Core.pk_from_logits(z, kc).mean())
    return out


def summarize(res):
    """Mean and range over seeds of every pair and group statistic (written under 'summary')."""
    seeds = sorted(res["seeds"])
    summ = dict(pairs={}, groups={}, n_seeds=len(seeds))
    for part in ("pairs", "groups"):
        for k in res["seeds"][seeds[0]][part]:
            summ[part][k] = {}
            for stat, v0 in res["seeds"][seeds[0]][part][k].items():
                if isinstance(v0, dict):
                    summ[part][k][stat] = {g: sum(res["seeds"][s][part][k][stat][g] for s in seeds) / len(seeds)
                                           for g in v0}
                elif isinstance(v0, (int, float)):
                    vals = [res["seeds"][s][part][k][stat] for s in seeds]
                    summ[part][k][stat] = dict(mean=sum(vals) / len(vals), min=min(vals), max=max(vals))
    res["summary"] = summ
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="scratch/xinputs")
    ap.add_argument("--out", default="results/market/xcheck10.json")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--merge", default="", help="comma-separated per-seed outputs to merge into --out")
    a = ap.parse_args()
    if a.merge:
        parts = [json.load(open(f)) for f in a.merge.split(",")]
        res = dict(args=dict(parts[0]["args"], seeds=",".join(s for p in parts for s in p["seeds"])),
                   sdr_grid=parts[0]["sdr_grid"], seeds={}, sec_per_part=[p.get("sec") for p in parts])
        for p in parts:
            res["seeds"].update(p["seeds"])
        json.dump(summarize(res), open(a.out, "w"), indent=1)
        print(f"[xcheck] merged {len(parts)} parts -> {a.out}")
        return
    torch.manual_seed(0)
    dev = torch.device("cpu")
    t0 = time.time()
    ctx = Ctx(dev)
    gen = ctx.gen
    L = lambda f: torch.load(os.path.join(a.inputs, f), map_location=dev, weights_only=False)
    res = dict(args=vars(a), sdr_grid=SDR_GRID, seeds={})
    for s in [int(x) for x in a.seeds.split(",")]:
        m10, m9 = L(f"r10_market_s{s}.pt"), L(f"r9_market_s{s}.pt")
        G = {"PB_stage1_warm": m10["types"]["warm"][:a.n],
             "PB_winners": winners(ctx, L(f"r10_Mcert_s{s}_final.pt"))[:a.n],
             "FB_stage1_warm": m9["types"]["warm"][:a.n],
             "FB_stage1_scratch": m9["types"]["scratch"][:a.n],
             "FB_winners": winners(ctx, L(f"r9_Mcert_s{s}_final.pt"))[:a.n]}
        r = dict(groups={}, pairs={})
        for nm, X in G.items():
            d = ctx.W.dr_check(X)
            do, dn, drc = ctx.drcert(X)
            g = dict(n=int(X.shape[0]), d_whole_median=float(d.median()), d_whole_min=float(d.min()),
                     d_whole_max=float(d.max()), d_old_median=float(do.median()), d_new_median=float(dn.median()),
                     drcert_both=float(drc.float().mean()), frac_d_le_m3=float((d <= -3).float().mean()))
            if nm.startswith("PB"):
                g["coop_vs_sdr"] = coop_vs_sdr(ctx, X, gen)
            r["groups"][nm] = g
            print(f"[xcheck] s{s} {nm}: {json.dumps(g)} ({time.time() - t0:.0f}s)", flush=True)
        for p in ("PB_stage1_warm", "PB_winners"):
            for f in ("FB_stage1_warm", "FB_stage1_scratch", "FB_winners"):
                rw = pair_cert(ctx.W, G[p], G[f], gen)
                ro = pair_cert(ctx.Wo, G[p], G[f], gen)
                r["pairs"][f"{p}|{f}"] = dict(whole=rw["cert"], whole_pb_verifies_fb=rw["a_verifies_b"],
                                              whole_fb_verifies_pb=rw["b_verifies_a"], old=ro["cert"],
                                              n_pairs=rw["n_pairs"])
                print(f"[xcheck] s{s} {p} x {f}: {json.dumps(r['pairs'][f'{p}|{f}'])} ({time.time() - t0:.0f}s)",
                      flush=True)
        res["seeds"][str(s)] = r
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
    res["sec"] = time.time() - t0
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"[xcheck] done in {res['sec']:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
