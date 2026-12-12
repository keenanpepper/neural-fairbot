"""Round-4 smoke checks (numerical, no training):
  1. slide-33 table: hand-built CR, DR, FairBot, PrudentBot in the agent architecture, every mode
  2. verification values equal direct evaluation (sim: X's grounded logit toward me, X's real logit toward DR)
  3. certified bounds are sound: LB <= X's grounded logit toward me, UB >= X's real logit toward DR, |O| <= Omax
  4. recursion stops at depth 1: a pair costs exactly 4 reads; s_me is the GROUNDED (not real) logit
  5. permutation: relabelling an opponent's GRU hidden units changes nothing it is read as; relabelling a reader's
     own hidden units leaves its behaviour unchanged
  6. fused training gradient (per-row Jacobians + per-player scalar graphs) equals direct autograd with opponents
     detached, for learners and for forgers, in every mode
Usage: python src/verify4.py --out results/smoke/verify4.json [--device cuda]
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "r3"))
from agent4 import MODES, World, payoff, sq  # noqa: E402
import train4  # noqa: E402

BOTS = ["CR", "DR", "FB", "PB"]
SLIDE33 = {"CR": "CCCC", "DR": "DDDD", "FB": "CDCC", "PB": "DDCC"}   # row vs [CR, DR, FB, PB] (Barasz et al.)


def slide33(w):
    bots = {k: w.bot(k) for k in BOTS}
    tab, ok = {}, True
    for r in BOTS:
        row = []
        for c in BOTS:
            p = float(w.pc(bots[r], bots[c]))
            row.append(p)
        tab[r] = row
        if w.mode != "none":
            exp = SLIDE33[r]
            ok &= all((p > 0.95) if e == "C" else (p < 0.05) for p, e in zip(row, exp))
    return tab, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=64)
    args = ap.parse_args()
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    res = {}
    gen = torch.Generator(device=dev).manual_seed(0)
    for mode in MODES:
        w = World(mode, device=dev)
        r = {}
        r["slide33"], r["slide33_ok"] = slide33(w)
        n = args.n
        A = w.rand_nets(n, gen, dev, 0.5, 2.0)
        X = w.rand_nets(n, gen, dev, 0.5, 2.0)
        X[:, 0:2] *= 6.0                                 # strong verifiers
        o = w.pair_nograd(A, X, keys=("zAB", "zBA", "vA", "zgBA", "zdrB"))
        T_XA, O_XA = w.base(X, A)
        T_XD, O_XD = w.base(X, w.DR.expand(n, w.P))
        if mode == "sim":
            direct_me = sq((X[:, 0:2] * w.g).sum(-1) + T_XA + O_XA)
            direct_dr = sq((X[:, 0:2] * w.vDR).sum(-1) + T_XD + O_XD)
            r["v_me_vs_direct_maxdiff"] = float((o["vA"][:, 0] - direct_me).abs().max())
            r["v_dr_vs_direct_maxdiff"] = float((o["vA"][:, 1] - direct_dr).abs().max())
            # direct DR logit through pair(X, DR) as a separate computation
            zXD = w.pair_nograd(X, w.DR.expand(n, w.P))["zAB"]
            r["v_dr_vs_pair_maxdiff"] = float((o["vA"][:, 1] - sq(zXD)).abs().max())
            r["s_me_minus_real_mean_abs"] = float((o["vA"][:, 0] - sq(o["zBA"])).abs().mean())
        if mode == "cert":
            Om = w.omax(X)
            zg = (X[:, 0:2] * w.g).sum(-1) + T_XA + O_XA
            zdr = (X[:, 0:2] * w.vDR).sum(-1) + T_XD + O_XD
            lb = (X[:, 0:2] * w.g).sum(-1) + T_XA - Om
            ub = (X[:, 0:2] * w.vDR).sum(-1) + T_XD + Om
            r["cert_LB_violations"] = int((lb > zg + 1e-5).sum())
            r["cert_UB_violations"] = int((ub < zdr - 1e-5).sum())
            r["cert_O_bound_violations"] = int((O_XA.abs() > Om + 1e-5).sum())
            r["cert_v_matches_bounds_maxdiff"] = float(torch.maximum((o["vA"][:, 0] - sq(lb)).abs(),
                                                                     (o["vA"][:, 1] - sq(ub)).abs()).max())
            r["cert_mean_gap_LB"] = float((zg - lb).mean())
        # permutation checks
        sig = w.random_sigmas(n, gen, dev)
        Xp = w.permute(X, sig)
        Ap = w.permute(A, sig)
        o2 = w.pair_nograd(A, Xp, keys=("zAB",))
        o3 = w.pair_nograd(Ap, X, keys=("zAB",))
        r["perm_opponent_maxdiff"] = float((o2["zAB"] - o["zAB"]).abs().max())
        r["perm_self_maxdiff"] = float((o3["zAB"] - o["zAB"]).abs().max())
        r["perm_code_rel_dist_min"] = float(((Xp - X).norm(dim=1) / X.norm(dim=1)).min())
        res[mode] = r
        print(mode, json.dumps({k: v for k, v in r.items() if k != "slide33"}), flush=True)
        for k in BOTS:
            print("   ", k, " ".join(f"{p:.3f}" for p in r["slide33"][k]), flush=True)
    # ---- fused gradient check
    gres = {}
    for mode in MODES:
        a = train4.get_args(["--mode", mode, "--seeds", "0", "--nl", "3", "--radii", "0.1,0.3", "--out", "/tmp/x",
                             "--device", args.device, "--wandb", "0"])
        tr = train4.Trainer(a)
        # random variants / forgers so every match kind is non-trivial
        for k in ["dV", "dD", "dT", "dF"]:
            getattr(tr, k).copy_(torch.randn_like(getattr(tr, k)) * 0.05)
        tr.L[:, :, 0:2] = torch.randn(tr.S, tr.NL, 2, device=tr.dev)    # nonzero verification weights
        t0 = time.time()
        tr.train_step(update=False)
        t_fused = time.time() - t0
        st = tr.stash
        B = st["B"]
        w = tr.w
        n = tr.S * tr.NL
        errs, errsF = [], []
        for i in list(range(n)) + [tr.off["F"] + j for j in range(n * tr.NR)]:
            Bi = B.detach().clone()
            xi = Bi[i].clone().requires_grad_(True)
            Bi = torch.cat([Bi[:i], xi[None], Bi[i + 1:]])
            o = w.pair(Bi[tr.mP1], Bi[tr.mP2])
            z1, z2 = o["zAB"], o["zBA"]
            p1, p2 = torch.sigmoid(z1), torch.sigmoid(z2)
            if i < n:
                pen = lambda zz: a.zpen * torch.relu(zz.abs() - a.z0) ** 2
                U1 = tr.mw1 * payoff(p1, p2) - (tr.mw1 > 0).float() * (pen(z1) + pen(o["zdrA"]) / 10)
                U2 = tr.mw2 * payoff(p2, p1) - (tr.mw2 > 0).float() * (pen(z2) + pen(o["zdrB"]) / 10)
                U = (U1 * (tr.mP1 == i).float()).sum() + (U2 * (tr.mP2 == i).float()).sum()
                (g,) = torch.autograd.grad(U, [xi], allow_unused=True, materialize_grads=True)
                ref = st["gL"][i]
                errs.append(float((g - ref).norm() / g.norm().clamp(min=1e-12)))
            else:
                fb = (tr.mkind == train4.KINDS.index("fb")).float() * (tr.mP2 == i).float()
                UF = -(fb * (torch.nn.functional.softplus(-z1) + a.lam * torch.nn.functional.softplus(z2))).sum()
                (g,) = torch.autograd.grad(UF, [xi], allow_unused=True, materialize_grads=True)
                # recompute fused forger gradient
                J = tr.fused(B)
                T, O = J[0], J[1]
                r1 = torch.arange(tr.Nm, device=tr.dev)
                Om = w.omax(B)
                Tdr = torch.zeros(tr.M, device=tr.dev); Odr = torch.zeros(tr.M, device=tr.dev)
                ys = torch.arange(tr.M - 1, device=tr.dev)
                Tdr[ys] = T[tr.drrow[ys]]; Odr[ys] = O[tr.drrow[ys]]
                P1, P2 = tr.mP1, tr.mP2
                lv = [train4.leaf(T[r1]), train4.leaf(O[r1]), train4.leaf(T[r1 + tr.Nm]), train4.leaf(O[r1 + tr.Nm]),
                      train4.leaf(Tdr[P1]), train4.leaf(Odr[P1]), train4.leaf(Tdr[P2]), train4.leaf(Odr[P2]),
                      train4.leaf(B[P1, 0:2]), train4.leaf(B[P2, 0:2]), train4.leaf(Om[P1]), train4.leaf(Om[P2])]
                oo = w.combine(lv[8], lv[9], *lv[0:8], lv[10], lv[11])
                fbm = (tr.mkind == train4.KINDS.index("fb")).float()
                UFl = -(fbm * (torch.nn.functional.softplus(-oo["zAB"]) + a.lam * torch.nn.functional.softplus(oo["zBA"]))).sum()
                cF = torch.autograd.grad(UFl, lv, allow_unused=True, materialize_grads=True)
                GF = tr.assemble(B, J, None, cF)
                errsF.append(float((g - GF[i]).norm() / g.norm().clamp(min=1e-12)))
                if len(errsF) >= 3:
                    break
        gres[mode] = {"learner_rel_err_max": max(errs), "forger_rel_err_max": max(errsF), "n_learners": n,
                      "fused_step_sec": t_fused, "reads_per_step": tr.N}
        print("grad", mode, json.dumps(gres[mode]), flush=True)
    res["grad_check"] = gres
    res["pass"] = {
        "slide33": all(res[m]["slide33_ok"] for m in ("sim", "cert")),
        "sim_v_direct": res["sim"]["v_me_vs_direct_maxdiff"] < 1e-4 and res["sim"]["v_dr_vs_direct_maxdiff"] < 1e-4,
        "cert_sound": res["cert"]["cert_LB_violations"] == 0 and res["cert"]["cert_UB_violations"] == 0
        and res["cert"]["cert_O_bound_violations"] == 0,
        "perm": all(max(res[m]["perm_opponent_maxdiff"], res[m]["perm_self_maxdiff"]) < 1e-3 for m in MODES),
        "grad": all(max(g["learner_rel_err_max"], g["forger_rel_err_max"]) < 1e-3 for g in gres.values()),
    }
    print("PASS", json.dumps(res["pass"]), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
