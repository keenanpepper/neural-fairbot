"""Round-5 CPU diagnosis: why cooperation fails under fixed-point (FP) grounding.

For each population (final.pt, 2 seeds x 8 learners) and every ordered learner pair (A, X) incl. A == X:
  * the FP quantities exactly as played (World5.combine, K_max 30, eps 1e-4): u (A's certified bound on X's logit
    toward A), w, iterations, fallback, A's real logit zAB and P(A->X);
  * the same pair under round-4 optimistic grounding (g_me = +8) for comparison;
  * the fixed-point structure of g(u) = fX(fA(u)), fA(u) = sq(kA u + cA), fX(w) = sq(kX w + cX), in float64 without
    the eps margin: greatest fixed point (descending from +8), least fixed point (ascending from -8), whether they
    differ (several fixed points), and which side of 0 the greatest one is on;
  * decomposition of the "constant" cA = a_DR,A d_A + T_A(X) - Omax_A (the part of A's certified logit that does not
    depend on the recursion) and, for A == X, the a_me needed for a positive fixed point given that constant;
  * gradients of A's real logit zAB with respect to kA = a_me,A and cA: through the unrolled solver as trained
    (autograd through World5.fp_solve) versus the implicit-function value at the fixed point, and under optimistic
    grounding (dz/dkA = s_me).
Also writes training trajectories (a_me, Omax, |T|, cross-learner cooperation, mean verification value, FP iterations,
per-learner gradient norm) from the history logs. Only the overall per-learner gradient norm was logged in training.

Usage: python src/diagnose5.py --out results/diagnosis NAME=path/final.pt[@history.jsonl] ...
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent5 import SQ, World5, sq  # noqa: E402

torch.set_grad_enabled(True)


def load(path):
    st = torch.load(path, map_location="cpu", weights_only=False)
    L = st["L"].float()
    S, NL, P = L.shape
    return st, L.reshape(S * NL, P), torch.arange(S).repeat_interleave(NL)


def fixed_points(kA, cA, kX, cX, iters=4000):
    """Greatest and least fixed point of u = sq(kX sq(kA u + cA) + cX), float64, no eps."""
    kA, cA, kX, cX = (x.double() for x in (kA, cA, kX, cX))
    g = lambda u: sq(kX * sq(kA * u + cA) + cX)
    hi = torch.full_like(cA, SQ)
    lo = torch.full_like(cA, -SQ)
    for _ in range(iters):
        hi = g(hi)
        lo = g(lo)
    return hi, lo


def k_needed(c, grid=4000):
    """Smallest a_me (symmetric self pair, constant c) for which u = sq(k u + c) has a fixed point u > 0:
    k*(c) = min_u (8 atanh(u/8) - c) / u over u in (0, 8). Equals 0 when c >= 0."""
    u = torch.linspace(1e-3, SQ - 1e-3, grid, dtype=torch.float64)
    c = c.double().unsqueeze(-1)
    val = (SQ * torch.atanh(u / SQ) - c) / u
    k = val.min(-1).values
    return torch.where(c.squeeze(-1) >= 0, torch.zeros_like(k), k)


def dsq(x):
    return 1.0 - torch.tanh(x / SQ) ** 2


def analyse(name, path):
    st, A, seed_of = load(path)
    cfg = st["world"]
    wf = World5.from_config(cfg, device="cpu", ground="fp")
    wo = World5.from_config(cfg, device="cpu", ground="opt")
    n = A.shape[0]
    ii, jj = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    ii, jj = ii.reshape(-1), jj.reshape(-1)
    cls = np.where(ii == jj, "self", np.where(seed_of[ii] == seed_of[jj], "same_seed", "other_seed"))
    Ai, Xj = A[ii], A[jj]
    with torch.no_grad():
        of = wf.pair(Ai, Xj, grad=False)
        oo = wo.pair(Ai, Xj, grad=False)
        aA, aX = wf.a_of(Ai), wf.a_of(Xj)
        OmA, OmX = wf.omax(Ai), wf.omax(Xj)
        dA, dX = of["vA"][:, 1], of["vB"][:, 1]
        kA, kX = aA[:, 0], aX[:, 0]
        cA = aA[:, 1] * dA + of["T_AB"] - OmA
        cX = aX[:, 1] * dX + of["T_BA"] - OmX
        u, w = of["vA"][:, 0], of["vB"][:, 0]
        gfp, lfp = fixed_points(kA, cA, kX, cX)
        # sanity: World5.combine logit equals kA*u + cA + OmA + O_AB
        z_chk = kA * u + cA + OmA + of["O_AB"]
        assert float((z_chk - of["zAB"]).abs().max()) < 1e-3
    # gradients of zAB wrt kA, cA: unrolled solver (as trained) vs implicit at the fixed point
    kA_l = kA.clone().requires_grad_(True)
    cA_l = cA.clone().requires_grad_(True)
    uu, ww, it, res, fb = wf.fp_solve(kA_l, cA_l, kX, cX)
    z = kA_l * uu + cA_l + OmA + of["O_AB"]
    gk, gc = torch.autograd.grad(z.sum(), [kA_l, cA_l])
    with torch.no_grad():
        ud, kAd, cAd, kXd, cXd = (x.double() for x in (uu.detach(), kA, cA, kX, cX))
        wd = sq(kAd * ud + cAd)
        fA1 = dsq(kAd * ud + cAd)          # sq'(kA u + cA)
        fX1 = dsq(kXd * wd + cXd)          # sq'(kX w + cX)
        gprime = fX1 * kXd * fA1 * kAd     # g'(u)
        du_dc = fX1 * kXd * fA1 / (1 - gprime)
        du_dk = fX1 * kXd * fA1 * ud / (1 - gprime)
        gk_imp = ud + kAd * du_dk
        gc_imp = 1 + kAd * du_dc
        s_me_opt = oo["vA"][:, 0]          # optimistic: dz/dkA = s_me (no recursion)
    rows = []
    for t in range(ii.numel()):
        rows.append({"pop": name, "A": int(ii[t]), "X": int(jj[t]), "cls": str(cls[t]),
                     "kA": float(kA[t]), "cA": float(cA[t]), "kX": float(kX[t]), "cX": float(cX[t]),
                     "T_AB": float(of["T_AB"][t]), "OmA": float(OmA[t]), "O_AB": float(of["O_AB"][t]),
                     "drterm_A": float(aA[t, 1] * dA[t]),
                     "u_fp": float(u[t]), "w_fp": float(w[t]), "u_gfp": float(gfp[t]), "u_lfp": float(lfp[t]),
                     "multi_fp": bool(abs(float(gfp[t] - lfp[t])) > 1e-3), "fp_iters": int(of["fp_iters"][t]),
                     "fp_fallback": bool(of["fp_fallback"][t]),
                     "z_fp": float(of["zAB"][t]), "p_fp": float(torch.sigmoid(of["zAB"][t])),
                     "z_opt": float(oo["zAB"][t]), "p_opt": float(torch.sigmoid(oo["zAB"][t])),
                     "s_me_opt": float(s_me_opt[t]),
                     "dz_dk_unroll": float(gk[t]), "dz_dk_implicit": float(gk_imp[t]),
                     "dz_dc_unroll": float(gc[t]), "dz_dc_implicit": float(gc_imp[t]), "gprime": float(gprime[t])})
    # self-pair existence analysis
    sel = ii == jj
    kneed = k_needed(cA[sel])
    for r, kn in zip([r for r in rows if r["cls"] == "self"], kneed.tolist()):
        r["k_needed_self"] = kn
    return rows


def summarise(rows):
    out = {}
    pops = sorted(set(r["pop"] for r in rows), key=lambda p: [r["pop"] for r in rows].index(p))
    for p in pops:
        rp = [r for r in rows if r["pop"] == p]
        out[p] = {}
        for c in ["self", "same_seed", "other_seed", "all"]:
            rc = rp if c == "all" else [r for r in rp if r["cls"] == c]
            a = lambda k: np.array([r[k] for r in rc], float)
            ugfp, p_fp, p_opt = a("u_gfp"), a("p_fp"), a("p_opt")
            d = {"n_pairs": len(rc),
                 "p_coop_fp_mean": float(p_fp.mean()), "p_coop_opt_mean": float(p_opt.mean()),
                 "frac_defect_fp": float((p_fp < 0.5).mean()), "frac_defect_opt": float((p_opt < 0.5).mean()),
                 "frac_gfp_noncoop": float((ugfp <= 0).mean()),
                 "frac_multi_fp": float(a("multi_fp").mean()),
                 "frac_fallback": float(a("fp_fallback").mean()),
                 "u_fp_median": float(np.median(a("u_fp"))), "u_fp_q10": float(np.quantile(a("u_fp"), 0.1)),
                 "u_fp_q90": float(np.quantile(a("u_fp"), 0.9)),
                 "w_fp_median": float(np.median(a("w_fp"))),
                 "s_me_opt_median": float(np.median(a("s_me_opt"))),
                 "kA_median": float(np.median(a("kA"))), "cA_median": float(np.median(a("cA"))),
                 "frac_cA_neg": float((a("cA") < 0).mean()),
                 "T_AB_median": float(np.median(a("T_AB"))), "OmA_median": float(np.median(a("OmA"))),
                 "drterm_median": float(np.median(a("drterm_A"))),
                 "iters_mean": float(a("fp_iters").mean()), "iters_max": int(a("fp_iters").max()),
                 "dz_dk_unroll_median": float(np.median(a("dz_dk_unroll"))),
                 "dz_dk_implicit_median": float(np.median(a("dz_dk_implicit"))),
                 "dz_dk_opt_median": float(np.median(a("s_me_opt"))),
                 "frac_dz_dk_neg_fp": float((a("dz_dk_unroll") < 0).mean()),
                 "frac_dz_dk_neg_opt": float((a("s_me_opt") < 0).mean()),
                 "dz_dc_unroll_median": float(np.median(a("dz_dc_unroll"))),
                 "dz_dc_implicit_median": float(np.median(a("dz_dc_implicit"))),
                 "grad_rel_err_k_median": float(np.median(np.abs(a("dz_dk_unroll") - a("dz_dk_implicit")) /
                                                          np.maximum(np.abs(a("dz_dk_implicit")), 1e-6))),
                 "grad_rel_err_c_median": float(np.median(np.abs(a("dz_dc_unroll") - a("dz_dc_implicit")) /
                                                          np.maximum(np.abs(a("dz_dc_implicit")), 1e-6))),
                 "gprime_median": float(np.median(a("gprime")))}
            if c == "self":
                kn = a("k_needed_self")
                d["k_needed_self_median"] = float(np.median(kn))
                d["frac_self_k_below_needed"] = float((a("kA") < kn).mean())
            out[p][c] = d
    return out


TRAJ = ["train/a_me", "train/Omax", "train/abs_T", "train/abs_av", "train/cross_coop", "train/v_me_mean",
        "train/fp_iters_mean", "train/fp_fallback_frac", "train/gnorm_med", "train/gnorm_max", "train/opaque_share"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("pops", nargs="+", help="NAME=final.pt[@history.jsonl]")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, traj = [], []
    for spec in a.pops:
        name, rest = spec.split("=", 1)
        ck, hist = (rest.split("@", 1) + [None])[:2]
        rows += analyse(name, ck)
        if hist:
            for line in open(hist):
                h = json.loads(line)
                rec = {"run": name, "step": h["step"]}
                rec.update({k.split("/")[-1]: h.get(k, float("nan")) for k in TRAJ})
                traj.append(rec)
        print(f"[diag] {name} done", flush=True)
    keys = list(rows[0].keys()) + (["k_needed_self"] if "k_needed_self" not in rows[0] else [])
    with open(os.path.join(a.out, "pairs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    if traj:
        with open(os.path.join(a.out, "trajectories.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(traj[0].keys()))
            w.writeheader()
            w.writerows(traj)
    summ = summarise(rows)
    summ["_meta"] = {"pops": a.pops, "note": "ordered learner pairs incl. self; u = A's certified lower bound on X's "
                     "squashed logit toward A; gfp/lfp = greatest/least fixed point of u = fX(fA(u)) in float64 without "
                     "eps; dz_dk = d zAB / d a_me,A; opt = round-4 optimistic grounding on the same agents"}
    json.dump(summ, open(os.path.join(a.out, "diagnosis.json"), "w"), indent=1)
    for p, d in summ.items():
        if p.startswith("_"):
            continue
        for c in ["self", "same_seed", "other_seed"]:
            x = d[c]
            print(f"{p:14s} {c:10s} n={x['n_pairs']:3d} Pfp={x['p_coop_fp_mean']:.3f} Popt={x['p_coop_opt_mean']:.3f} "
                  f"gfp<=0 {x['frac_gfp_noncoop']:.3f} multi {x['frac_multi_fp']:.3f} u_med {x['u_fp_median']:+.2f} "
                  f"s_me_opt {x['s_me_opt_median']:+.2f} k {x['kA_median']:.2f} c {x['cA_median']:+.2f} "
                  f"(T {x['T_AB_median']:+.2f} Om {x['OmA_median']:.2f} dr {x['drterm_median']:+.2f}) "
                  f"dz/dk fp {x['dz_dk_unroll_median']:+.2f} impl {x['dz_dk_implicit_median']:+.2f} "
                  f"opt {x['dz_dk_opt_median']:+.2f} relerr {x['grad_rel_err_k_median']:.3f} "
                  + (f"k_needed {x['k_needed_self_median']:.2f} below {x['frac_self_k_below_needed']:.2f}"
                     if c == "self" else ""))


if __name__ == "__main__":
    main()
