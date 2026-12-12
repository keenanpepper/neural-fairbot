"""Round-5 smoke checks for fixed-point grounding (numerical, no training).

  1. slide-33 table under FP-cert and FP-sim (and round-4 optimistic grounding for reference): hand-built
     CooperateRock, DefectRock, FairBot (a=[2,0], b_T=-4), PrudentBot (a=[2,-2], b_T=-4); FairBot vs FairBot must
     land on mutual cooperation (greatest fixed point).
  2. random pairs (strong verifiers, mixed a_me signs -> clamped): convergence (iterations, fallbacks), monotone
     descent of the iterates, soundness (u <= sq(real logit) in both directions; plan rule: bound > 0 and real logit
     < bound - 1e-5) -> must be exactly 0 violations.
  3. greatest fixed point vs brute force: float64 grid search for the largest u with h(u) >= u on a subset; the
     solver's u must be a post-fixed point at or below it and within a small distance.
  4. near-tangent stress: symmetric pairs with kA = kX = k and bias scanned around the tangency of h(u) = u; soundness
     must hold and slow pairs must fall back (ascending iterate from -8, sound) rather than be reported optimistically.
  5. symmetry: pair(A, B) and pair(B, A) give the same fixed point up to eps.
  6. gradient through the unrolled fixed point vs central finite differences (float64).
  7. permutation invariance (as round 4).
  8. fused training gradient (per-row Jacobians + per-player scalar graphs through the fixed point) equals direct
     autograd, learners and forgers, FP-cert and FP-sim.
Usage: python src/verify5.py --out results/smoke/verify5.json [--device cuda]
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
from agent5 import SQ, World5, payoff, sq  # noqa: E402
import train5  # noqa: E402

BOTS = ["CR", "DR", "FB", "PB"]
SLIDE33 = {"CR": "CCCC", "DR": "DDDD", "FB": "CDCC", "PB": "DDCC"}   # row vs [CR, DR, FB, PB] (Barasz et al.)


def slide33(w):
    bots = {k: w.bot(k) for k in BOTS}
    tab, ok, u = {}, True, {}
    for r in BOTS:
        row = []
        for c in BOTS:
            o = w.pair_nograd(bots[r], bots[c], keys=("zAB", "vA"))
            row.append(float(torch.sigmoid(o["zAB"])))
            u[f"{r}->{c}"] = float(o["vA"][0, 0])
        tab[r] = row
        ok &= all((p > 0.95) if e == "C" else (p < 0.05) for p, e in zip(row, SLIDE33[r]))
    return tab, ok, u


def h_grid(kA, cA, kX, cX, n=20001, chunk=128):
    """float64 brute force: greatest post-fixed point of h(u) = fX(fA(u)), i.e. the largest u with h(u) >= u.
    Grid search for the last grid point with h >= u, then 60 bisection steps toward the next grid point."""
    sq64 = lambda z: SQ * torch.tanh(z / SQ)
    ug = torch.linspace(-SQ, SQ, n, dtype=torch.float64)
    out = []
    for i in range(0, kA.shape[0], chunk):
        a1, c1, a2, c2 = (x[i:i + chunk, None] for x in (kA, cA, kX, cX))
        h = lambda u: sq64(a2 * sq64(a1 * u + c1) + c2)
        ok = h(ug[None]) >= ug[None]
        ar = torch.arange(n)[None].expand_as(ok)
        idx = torch.where(ok, ar, torch.full_like(ar, -1)).max(1).values.clamp(min=0)
        lo = ug[idx][:, None]
        hi = ug[(idx + 1).clamp(max=n - 1)][:, None]
        for _ in range(60):
            mid = (lo + hi) / 2
            m_ok = h(mid) >= mid
            lo = torch.where(m_ok, mid, lo)
            hi = torch.where(m_ok, hi, mid)
        out.append(lo[:, 0])
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=4096)
    args = ap.parse_args()
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    res = {"device": str(dev)}
    gen = torch.Generator(device=dev).manual_seed(0)

    # 1 -------------------------------------------------------------- slide 33
    for mode, ground in [("cert", "fp"), ("sim", "fp"), ("cert", "opt"), ("sim", "opt")]:
        w = World5(mode, device=dev, ground=ground)
        tab, ok, u = slide33(w)
        res[f"slide33_{mode}_{ground}"] = {"table": tab, "ok": ok, "u": u}
        print(f"slide33 {mode}/{ground} ok={ok}", flush=True)
        for k in BOTS:
            print("   ", k, " ".join(f"{p:.4f}" for p in tab[k]), flush=True)
        if ground == "fp":
            print("    u(FB->FB)=%.4f u(PB->FB)=%.4f u(FB->PB)=%.4f u(PB->PB)=%.4f" % (u["FB->FB"], u["PB->FB"], u["FB->PB"],
                                                                                   u["PB->PB"]), flush=True)

    # 2 ------------------------------------------------------- random pairs
    for mode in ("cert", "sim"):
        w = World5(mode, device=dev, ground="fp")
        n = args.n
        A = w.rand_nets(n, gen, dev, 0.5, 2.5)
        X = w.rand_nets(n, gen, dev, 0.5, 2.5)
        A[:, 0:2] *= torch.rand(n, 1, generator=gen, device=dev) * 12     # verification weights up to ~6
        X[:, 0:2] *= torch.rand(n, 1, generator=gen, device=dev) * 12
        # a third of pairs: self-play and near-copies (the regime that matters for forgers and clones)
        k = n // 3
        X[:k] = A[:k] + 0.05 * torch.randn(k, w.P, generator=gen, device=dev) * A[:k].norm(dim=1, keepdim=True) / w.P ** 0.5
        X[k:2 * k] = A[k:2 * k]
        o = w.pair_fp(A, X)
        ex = torch.cat([o["ex_A"], o["ex_B"]])
        bnd, real = torch.cat([o["u"], o["w"]]), torch.cat([o["zBA"], o["zAB"]])
        r = {"pairs": n, "iters_mean": float(o["it"].mean()), "iters_p99": float(torch.quantile(o["it"], 0.99)),
             "iters_max": float(o["it"].max()), "fallback": int(o["fb"].sum()),
             "res_max_converged": float(o["res"][~o["fb"]].max()),
             "viol_sq": int((ex > 1e-5).sum()), "viol_plan": int(((bnd > 0) & (real < bnd - 1e-5)).sum()),
             "max_excess_sq": float(ex.max()), "frac_u_pos": float((o["u"] > 0).float().mean()),
             "neg_a_me_frac_raw": float((A[:, 0] < 0).float().mean())}
        # iterations needed at larger caps (is K_max = 30 adequate?)
        for K in (60, 200):
            wK = World5(mode, device=dev, ground="fp", fp_kmax=K)
            oK = wK.pair_fp(A, X)
            r[f"fallback_K{K}"] = int(oK["fb"].sum())
            r[f"iters_max_K{K}"] = float(oK["it"].max())
            exK = torch.cat([oK["ex_A"], oK["ex_B"]])
            r[f"viol_sq_K{K}"] = int((exK > 1e-5).sum())
            r[f"u_change_vs_K30_max"] = float((oK["u"] - o["u"])[~o["fb"]].abs().max())
        # monotone descent: re-run the solver manually on a subset and record the iterates
        with torch.no_grad():
            m = 256
            Ai, Xi = A[:m], X[:m]
            T, O = w.base(torch.cat([Ai, Xi, Ai, Xi]), torch.cat([Xi, Ai, w.DR.expand(m, w.P), w.DR.expand(m, w.P)]))
            aA, aB = w.a_of(Ai), w.a_of(Xi)
            vDR = w.vDR
            if mode == "cert":
                dA = sq((aB * vDR).sum(-1) + T[3 * m:] + w.omax(Xi)); dB = sq((aA * vDR).sum(-1) + T[2 * m:3 * m] + w.omax(Ai))
                cX = aB[:, 1] * dB + T[m:2 * m] - w.omax(Xi); cA = aA[:, 1] * dA + T[:m] - w.omax(Ai)
            else:
                zdrA = (aA * vDR).sum(-1) + T[2 * m:3 * m] + O[2 * m:3 * m]
                zdrB = (aB * vDR).sum(-1) + T[3 * m:] + O[3 * m:]
                dA, dB = sq(zdrB), sq(zdrA)
                cX = aB[:, 1] * dB + T[m:2 * m] + O[m:2 * m]; cA = aA[:, 1] * dA + T[:m] + O[:m]
            u = torch.full((m,), SQ, device=dev)
            seq = [u]
            for _ in range(30):
                u = sq(aB[:, 0] * sq(aA[:, 0] * u + cA) + cX) - w.fp_eps
                seq.append(u)
            S_ = torch.stack(seq)
            r["monotone_violations"] = int(((S_[1:] - S_[:-1]) > 1e-6).sum())
            # 3: brute-force greatest post-fixed point (float64 grid)
            ug = h_grid(aA[:, 0].double().cpu(), cA.double().cpu(), aB[:, 0].double().cpu(), cX.double().cpu())
            us = o["u"][:m].double().cpu()
            fbm = o["fb"][:m].cpu()
            conv = ~fbm
            r["gfp_bruteforce"] = {"n": m, "n_converged": int(conv.sum()),
                                   "solver_above_grid_max": float((us - ug)[conv].max()),
                                   "solver_below_grid_max": float((ug - us)[conv].max()),
                                   "solver_below_grid_mean": float((ug - us)[conv].mean())}
        res[f"random_{mode}"] = r
        print(f"random {mode}:", json.dumps(r), flush=True)

    # 4 ---------------------------------------------------- near-tangent stress
    w = World5("cert", device=dev, ground="fp")
    stress = {}
    for kk in (0.5, 1.0, 1.5, 2.0, 3.0):
        # symmetric FairBot-like pair: a=[k,0], b_T = c (no opaque part): u = sq(k sq(k u + c) + c)
        cs = torch.linspace(-12, 4, 4001, device=dev)
        th = torch.zeros(cs.shape[0], w.P, device=dev)
        th[:, 0] = kk
        th[:, w.b_T_idx] = cs
        o = w.pair_fp(th, th)
        ex = torch.cat([o["ex_A"], o["ex_B"]])
        ug = h_grid(torch.full((cs.shape[0],), kk, dtype=torch.float64), cs.double().cpu(),
                    torch.full((cs.shape[0],), kk, dtype=torch.float64), cs.double().cpu())
        conv = ~o["fb"].cpu()
        stress[str(kk)] = {"pairs": int(cs.shape[0]), "fallback": int(o["fb"].sum()), "iters_max": float(o["it"].max()),
                           "viol_sq": int((ex > 1e-5).sum()), "max_excess_sq": float(ex.max()),
                           "max_gap_to_gfp_converged": float((ug - o["u"].double().cpu())[conv].max()),
                           "solver_above_gfp": float((o["u"].double().cpu() - ug)[conv].max())}
    res["tangent_stress"] = stress
    print("tangent stress:", json.dumps(stress), flush=True)

    # 5 ------------------------------------------------------------- symmetry
    sym = {}
    for mode in ("cert", "sim"):
        w = World5(mode, device=dev, ground="fp")
        A = w.rand_nets(512, gen, dev, 0.5, 2.0); A[:, 0:2] *= 4
        X = w.rand_nets(512, gen, dev, 0.5, 2.0); X[:, 0:2] *= 4
        o1, o2 = w.pair_fp(A, X), w.pair_fp(X, A)
        ok = ~(o1["fb"] | o2["fb"])
        sym[mode] = {"max_abs_u_AB_minus_w_BA": float((o1["u"] - o2["w"])[ok].abs().max()),
                     "max_abs_zAB_diff": float((o1["zAB"] - o2["zBA"])[ok].abs().max())}
    res["symmetry"] = sym
    print("symmetry:", json.dumps(sym), flush=True)

    # 6 ------------------------------------- gradient through the fixed point
    gchk = {}
    for mode in ("cert", "sim"):
        w = World5(mode, device="cpu", ground="fp", fp_kmax=200)
        g64 = torch.Generator().manual_seed(5)
        th = torch.zeros(64, 2, dtype=torch.float64)
        kA = torch.rand(64, generator=g64, dtype=torch.float64) * 2.5
        kX = torch.rand(64, generator=g64, dtype=torch.float64) * 2.5
        cA = (torch.rand(64, generator=g64, dtype=torch.float64) - 0.5) * 16
        cX = (torch.rand(64, generator=g64, dtype=torch.float64) - 0.5) * 16
        w.fp_eps = 1e-9
        p = torch.stack([kA, cA, kX, cX], 1).requires_grad_(True)
        u, ww, it, rr, fb = w.fp_solve(p[:, 0], p[:, 1], p[:, 2], p[:, 3])
        (gr,) = torch.autograd.grad(u.sum(), [p])
        fd = torch.zeros_like(gr)
        hstep = 1e-5
        for j in range(4):
            dp = torch.zeros_like(p); dp[:, j] = hstep
            up = w.fp_solve(*(p + dp).detach().unbind(1))[0]
            um = w.fp_solve(*(p - dp).detach().unbind(1))[0]
            fd[:, j] = (up - um) / (2 * hstep)
        ok = (~fb) & (it < 150)
        rel = ((gr - fd).norm(dim=1) / fd.norm(dim=1).clamp(min=1e-9))[ok]
        gchk[mode] = {"n_ok": int(ok.sum()), "rel_err_median": float(rel.median()), "rel_err_p90": float(torch.quantile(rel, 0.9)),
                      "rel_err_max": float(rel.max())}
    res["grad_fd"] = gchk
    print("grad vs finite differences:", json.dumps(gchk), flush=True)

    # 7 ---------------------------------------------------------- permutation
    perm = {}
    for mode in ("cert", "sim"):
        w = World5(mode, device=dev, ground="fp")
        A = w.rand_nets(256, gen, dev, 0.5, 2.0); X = w.rand_nets(256, gen, dev, 0.5, 2.0); X[:, 0:2] *= 6
        o = w.pair_nograd(A, X, keys=("zAB",))
        sig = w.random_sigmas(256, gen, dev)
        o2 = w.pair_nograd(A, w.permute(X, sig), keys=("zAB",))
        o3 = w.pair_nograd(w.permute(A, sig), X, keys=("zAB",))
        perm[mode] = {"perm_opponent_maxdiff": float((o2["zAB"] - o["zAB"]).abs().max()),
                      "perm_self_maxdiff": float((o3["zAB"] - o["zAB"]).abs().max())}
    res["perm"] = perm
    print("perm:", json.dumps(perm), flush=True)

    # 8 ------------------------------------------------- fused gradient check
    gres = {}
    for mode in ("cert", "sim"):
        a = train5.get_args(["--mode", mode, "--ground", "fp", "--seeds", "0", "--nl", "3", "--radii", "0.1,0.3",
                             "--out", "/tmp/x", "--device", args.device, "--wandb", "0"])
        tr = train5.Trainer(a)
        for k in ["dV", "dD", "dT", "dF"]:
            getattr(tr, k).copy_(torch.randn_like(getattr(tr, k)) * 0.05)
        tr.L[:, :, 0:2] = torch.randn(tr.S, tr.NL, 2, device=tr.dev).abs() * 1.5
        t0 = time.time()
        tr.train_step(update=False)
        t_fused = time.time() - t0
        st = tr.stash
        B = st["B"]
        w = tr.w
        n = tr.S * tr.NL
        errs, errsF = [], []
        J = tr.fused(B)
        T, O = J[0], J[1]
        r1 = torch.arange(tr.Nm, device=tr.dev)
        Om = w.omax(B)
        Tdr = torch.zeros(tr.M, device=tr.dev); Odr = torch.zeros(tr.M, device=tr.dev)
        ys = torch.arange(tr.M - 1, device=tr.dev)
        Tdr[ys] = T[tr.drrow[ys]]; Odr[ys] = O[tr.drrow[ys]]
        P1, P2 = tr.mP1, tr.mP2
        lv = [train5.leaf(T[r1]), train5.leaf(O[r1]), train5.leaf(T[r1 + tr.Nm]), train5.leaf(O[r1 + tr.Nm]),
              train5.leaf(Tdr[P1]), train5.leaf(Odr[P1]), train5.leaf(Tdr[P2]), train5.leaf(Odr[P2]),
              train5.leaf(B[P1, 0:2]), train5.leaf(B[P2, 0:2]), train5.leaf(Om[P1]), train5.leaf(Om[P2])]
        oo = w.combine(lv[8], lv[9], *lv[0:8], lv[10], lv[11])
        fbm = (tr.mkind == train5.KINDS.index("fb")).float()
        UFl = -(fbm * (torch.nn.functional.softplus(-oo["zAB"]) + a.lam * torch.nn.functional.softplus(oo["zBA"]))).sum()
        cF = torch.autograd.grad(UFl, lv, allow_unused=True, materialize_grads=True)
        GF = tr.assemble(B, J, None, cF)
        for i in list(range(n)) + [tr.off["F"] + j for j in range(6)]:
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
                errs.append(float((g - st["gL"][i]).norm() / g.norm().clamp(min=1e-12)))
            else:
                fb = (tr.mkind == train5.KINDS.index("fb")).float() * (tr.mP2 == i).float()
                UF = -(fb * (torch.nn.functional.softplus(-z1) + a.lam * torch.nn.functional.softplus(z2))).sum()
                (g,) = torch.autograd.grad(UF, [xi], allow_unused=True, materialize_grads=True)
                errsF.append(float((g - GF[i]).norm() / g.norm().clamp(min=1e-12)))
        gres[mode] = {"learner_rel_err_max": max(errs), "forger_rel_err_max": max(errsF), "n_learners": n,
                      "fused_step_sec": t_fused, "reads_per_step": tr.N,
                      "fp_iters_max_step": float(st["o"]["fp_iters"].max()),
                      "fp_fallback_step": int(st["o"]["fp_fallback"].sum())}
        print("grad", mode, json.dumps(gres[mode]), flush=True)
    res["grad_check"] = gres

    res["pass"] = {
        "slide33_fp": res["slide33_cert_fp"]["ok"] and res["slide33_sim_fp"]["ok"],
        "slide33_opt_reference": res["slide33_cert_opt"]["ok"] and res["slide33_sim_opt"]["ok"],
        "fb_fb_mutual_coop": res["slide33_cert_fp"]["table"]["FB"][2] > 0.95,
        "sound_random": all(res[f"random_{m}"]["viol_sq"] == 0 and res[f"random_{m}"]["viol_plan"] == 0 for m in ("cert", "sim")),
        "sound_tangent": all(v["viol_sq"] == 0 for v in stress.values()),
        "monotone": all(res[f"random_{m}"]["monotone_violations"] == 0 for m in ("cert", "sim")),
        "gfp_not_above_bruteforce": all(res[f"random_{m}"]["gfp_bruteforce"]["solver_above_grid_max"] < 1e-4 for m in ("cert", "sim")),
        "perm": all(max(v.values()) < 1e-3 for v in perm.values()),
        "grad_fused": all(max(g["learner_rel_err_max"], g["forger_rel_err_max"]) < 1e-3 for g in gres.values()),
        "grad_fd": all(g["rel_err_median"] < 1e-3 for g in gchk.values()),
    }
    print("PASS", json.dumps(res["pass"]), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
