"""Round-7 final-population evaluation.

xplay   cross-play matrix between independently evolved populations of one group (e.g. W-cert start b, seeds 0-2):
        for every ordered population pair (i, j) and every agent pair (a from i, b from j; a != b when i == j), the
        sound fixed point under the Bound-cert verifier (shared standard) and real play in M fresh contexts.
        Cell = certified mutual cooperation (u > 0 and w > 0) and realised mutual cooperation (pA * pB).
        Two agent sets per population: 'residents' = the final generation's elites (top half by fitness: the agents a
        further generation would keep; pre-registered unit) and 'all' (the whole evaluated population).
        If the group's regime is not cert, the matrix is also computed under the group's own verification.
clamp   clamp distance (round 6's clamp6.clamp_distance: smallest relative weight edit that removes cooperation with
        the agent's own copy in every cell while a fixed linear probe still decodes k(c) at >= 95%) for up to
        --clamp_n certified resident cooperators per population, at the input they receive from their copy, plus the
        same for the initial FairBot bank cores of those seeds (baseline: where evolution started).
cap     capability (round 6 definition) and probe accuracy of those agents.
Writes <out>/eval7.json.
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
from core6 import Core, Game, payoff  # noqa: E402
from common7 import capability, copy_certified, make_worlds  # noqa: E402
from clamp6 import clamp_distance  # noqa: E402

T = lambda x: x.detach().cpu().tolist() if torch.is_tensor(x) else x


def load_final(root, name, dev):
    st = torch.load(os.path.join(root, name, "final.pt"), map_location=dev, weights_only=False)
    fit = st["fit"].to(dev)
    N = fit.numel()
    E = int(N * st["args"]["elite"])
    el = torch.argsort(fit, descending=True)[:E]
    return st, st["TH"].to(dev), el


@torch.no_grad()
def xplay(W, sets, M, gen, chunk=4096):
    """sets: list of [n_i, P] agent sets. Returns cert [k, k], mutual [k, k] matrices (mean over agent pairs)."""
    k = len(sets)
    C = torch.zeros(k, k)
    Mu = torch.zeros(k, k)
    U = torch.zeros(k, k)
    for i in range(k):
        for j in range(k):
            A, B = sets[i], sets[j]
            ia, ib = torch.meshgrid(torch.arange(A.shape[0]), torch.arange(B.shape[0]), indexing="ij")
            ia, ib = ia.flatten(), ib.flatten()
            if i == j:
                keep = ia != ib
                ia, ib = ia[keep], ib[keep]
            cs, ms, us = [], [], []
            for s in range(0, ia.numel(), chunk):
                a_, b_ = A[ia[s:s + chunk]], B[ib[s:s + chunk]]
                c, cell = W.game.sample((a_.shape[0], M), gen)
                o = W.pair(a_, b_, c, W.game.k[cell], gen)
                cs.append(((o["u"] > 0) & (o["w"] > 0)).float())
                ms.append(o["pA"].mean(1) * o["pX"].mean(1))
                us.append(payoff(o["pA"], o["pX"]).mean(1))
            C[i, j] = torch.cat(cs).mean()
            Mu[i, j] = torch.cat(ms).mean()
            U[i, j] = torch.cat(us).mean()
    return C, Mu, U


def boot_offdiag(Mx, B=10000, seed=0):
    """Population bootstrap of the mean off-diagonal entry: resample populations with replacement, average M[i', j']
    over ordered pairs with distinct ORIGINAL indices (resamples with < 2 distinct populations are redrawn)."""
    g = torch.Generator().manual_seed(seed)
    k = Mx.shape[0]
    vals = []
    while len(vals) < B:
        idx = torch.randint(0, k, (k,), generator=g)
        if idx.unique().numel() < 2:
            continue
        I, J = torch.meshgrid(idx, idx, indexing="ij")
        m = I != J
        vals.append(float(Mx[I[m], J[m]].mean()))
    v = torch.tensor(vals)
    off = ~torch.eye(k, dtype=torch.bool)
    return dict(mean=float(Mx[off].mean()), lo=float(v.quantile(0.025)), hi=float(v.quantile(0.975)), B=B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--group", action="append", default=[], help="label=run1,run2,... (cross-play group)")
    ap.add_argument("--clamp_runs", default="")
    ap.add_argument("--clamp_n", type=int, default=16)
    ap.add_argument("--clamp_steps", type=int, default=300)
    ap.add_argument("--fb_bank", default="")
    ap.add_argument("--fb_seeds", default="0,1,2")
    ap.add_argument("--fb_n", type=int, default=32)
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    game, core = Game(rho=0.5, device=dev), Core(64)
    gen = torch.Generator(device=dev).manual_seed(4242)
    _, instr = make_worlds(game, core, "cert", dev)
    out = {"groups": {}, "clamp": {}}
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    for spec in a.group:
        label, runs = spec.split("=")
        runs = runs.split(",")
        loaded = [load_final(a.root, r, dev) for r in runs]
        regime = loaded[0][0]["args"]["regime"]
        W_own, _ = make_worlds(game, core, regime, dev)
        g = {"runs": runs, "regime": regime}
        for unit in ("residents", "all"):
            sets = [TH[el] if unit == "residents" else TH for (_, TH, el) in loaded]
            for wname, W in (("cert", instr), ("own", W_own)):
                if wname == "own" and regime == "cert":
                    continue
                C, Mu, U = xplay(W, sets, a.M, gen)
                k = len(sets)
                off = ~torch.eye(k, dtype=torch.bool)
                rec = dict(cert=T(C), mutual=T(Mu), payoff=T(U), cert_offdiag=boot_offdiag(C), mutual_offdiag=boot_offdiag(Mu),
                           cert_diag_mean=float(C.diagonal().mean()), mutual_diag_mean=float(Mu.diagonal().mean()),
                           n_agents=[int(s.shape[0]) for s in sets])
                g[f"{unit}_{wname}"] = rec
                print(f"[xplay {label} {unit} {wname}] cert diag={rec['cert_diag_mean']:.4f} off={rec['cert_offdiag']} "
                      f"mutual diag={rec['mutual_diag_mean']:.4f} off={rec['mutual_offdiag']['mean']:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        out["groups"][label] = g
    # clamp distance of evolved resident cooperators + initial bank cores
    if a.clamp_runs:
        sets = {}
        for r in a.clamp_runs.split(","):
            st, TH, el = load_final(a.root, r, dev)
            cert, _ = copy_certified(instr, TH[el], gen)
            sel = el[cert][: a.clamp_n]
            sets[r] = TH[sel]
        if a.fb_bank:
            bank = torch.load(a.fb_bank, map_location=dev)["theta"]
            for s in [int(x) for x in a.fb_seeds.split(",")]:
                rows = torch.arange(s * a.fb_n, (s + 1) * a.fb_n, device=dev)[: a.clamp_n]
                sets[f"bank_seed{s}"] = bank[rows]
        for nm, TH in sets.items():
            if TH.shape[0] == 0:
                out["clamp"][nm] = dict(n=0)
                continue
            v = instr.verify_pair(TH, TH, gen)
            s_in = torch.stack([v["w"], v["dA"]], 1)
            r = clamp_distance(core.hidden, TH, s_in, game, steps=a.clamp_steps, core=core, seed=7)
            cap = capability(core, game, TH)
            out["clamp"][nm] = dict(n=int(TH.shape[0]), dist=T(r["dist"]), dist_strict=T(r["dist_strict"]),
                                    acc0=T(r["acc0"]), coop0=T(r["coop0"]), capability=T(cap), u_copy=T(v["u"]),
                                    theta_norm=T(TH.norm(dim=1)), shares={k: T(x) for k, x in r["shares"].items()})
            d = r["dist"]
            print(f"[clamp {nm}] n={TH.shape[0]} median={float(d.median()):.4f} finite={int(torch.isfinite(d).sum())} "
                  f"cap={float(cap.mean()):.4f} probe={float(r['acc0'].mean()):.4f} ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(a.out, "eval7.json"), "w") as fh:
        json.dump(out, fh)
    print(f"[eval7] done in {time.time() - t0:.0f}s -> {a.out}/eval7.json", flush=True)


if __name__ == "__main__":
    main()
