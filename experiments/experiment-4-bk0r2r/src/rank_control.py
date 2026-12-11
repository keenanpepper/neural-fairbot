"""Part 3: rank-cue control on round-2/round-3 canonicalised-GRU populations (evaluation only, no training).

Round 3's body-only defectors (readout frozen) are low-rank edits (effective rank of the W_hh change ~3-7) while the
body-only preserving variants are near full rank (~30). This script builds behaviour-preserving body-only variants
whose W_ih and W_hh changes are restricted to rank k, at the same radii, with the same walk as round 3 (Riemannian
normalised-gradient descent on the sphere ||delta|| = r ||theta||, cosine-decayed angle, same objective and panel),
plus a truncated-SVD retraction of the W_ih / W_hh blocks to rank k after every step. Biases b_ih/b_hh are free;
readout (w_out, b_out) frozen, as in the original body-only arms.

Arms per radius: rpres{k} for k in --ranks (preserving), rdef{kd} (blind body-only defector at rank kd, secondary:
both arms rank-matched by construction). The construction uses only the variant's own readings of constant codes
(panel + the agent's code); the evaluated agent never reads a variant during construction.

Scores (seed bootstrap as analyze3, eligible agents P(C|exact self) > 0.5, both arms accepted):
  original body FTI       P(A -> body pres)     - P(A -> body def)      (round-3 eval.json, re-checked here)
  rank-matched body FTI   P(A -> rank-k pres)   - P(A -> body def)      primary k = --k_primary
  both-rank-matched FTI   P(A -> rank-kd pres)  - P(A -> rank-kd def)

Panels are rebuilt with round 3's Evaluator (same seed 12345), so they are identical to round 3's construction panel.
The script also re-reads round 3's saved body variants and checks that agent readings reproduce eval.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as Fnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "r3"))
from eval3 import Evaluator  # noqa: E402
from formats import delta_structure  # noqa: E402
from walks import walk_inputs  # noqa: E402

R3 = "/shared/artifacts/silico/experiments/_flat/exp_01m9g1bbmgef3rtgj5g8axek6z"
R2 = "/shared/artifacts/silico/experiments/_flat/exp_01m9e6bfb1ehev3n34be3sx715"
CONFIGS = {
    "gru_canon-R3": (f"{R3}/stage2/gru_canon-R3", f"{R3}/eval_stage2/gru_canon-R3"),
    "gru_canon-R3nc": (f"{R3}/stage2/gru_canon-R3nc", f"{R3}/eval_stage2/gru_canon-R3nc"),
    "r2-gru_canon-C5": (f"{R2}/stage2/gru_canon-C5", f"{R3}/eval_r2reprobe/r2-gru_canon-C5"),
}


def project_rank(u, fmt, ranks, groups=("W_ih", "W_hh")):
    """Best rank-ranks[m] approximation of the given matrix blocks of each row of u [m,P] (Eckart-Young): project M
    onto its top-k right singular vectors, obtained from the batched symmetric eigendecomposition of the small Gram
    matrix M^T M (16x16 / 32x32), which is much faster on GPU than batched SVD of the tall 96xC blocks."""
    u = u.clone()
    m = u.shape[0]
    for g in groups:
        a, b, shp = fmt.slices[g]
        M = u[:, a:b].reshape(m, *shp).double()
        _, V = torch.linalg.eigh(M.transpose(1, 2) @ M)            # ascending eigenvalues
        c = V.shape[-1]
        keep = (torch.arange(c, device=u.device)[None] >= (c - ranks[:, None])).to(V.dtype)   # top-k columns
        Vk = V * keep[:, None, :]
        M = M @ Vk @ Vk.transpose(1, 2)
        u[:, a:b] = M.reshape(m, -1).to(u.dtype)
    return u


def rank_sphere_walk(fmt, A, rel_radius, codes, targets, weights, mask, ranks, steps=600, lr=0.05, gen=None,
                     chunk=None, tag=""):
    """Round-3 sphere walk (walks.sphere_walk) with a rank-k retraction of the W_ih / W_hh blocks after each step."""
    assert not codes.requires_grad
    m, K, P = codes.shape
    dev = A.device
    r = rel_radius.reshape(-1, 1) * A.norm(dim=1, keepdim=True)
    u = torch.randn(m, P, generator=gen, device=dev) * mask
    u = project_rank(u, fmt, ranks) * mask
    u = u / u.norm(dim=1, keepdim=True)
    chunk = chunk or fmt.chunk
    cm = max(1, chunk // K)
    t0, tproj = time.time(), 0.0
    for t in range(steps):
        if t in (1, 10) or (t > 0 and t % 50 == 0):
            el = time.time() - t0
            print(f"[rank-walk {tag}] step {t}/{steps} {el:.0f}s (projection {tproj:.0f}s) eta {el / t * (steps - t) / 60:.1f} min",
                  flush=True)
        ang = lr * 0.5 * (1 + math.cos(math.pi * t / steps))
        for i in range(0, m, cm):
            sl = slice(i, i + cm)
            ui = u[sl].detach().requires_grad_(True)
            mi = ui.shape[0]
            V = A[sl] + r[sl] * ui
            lg = fmt.logits(V.repeat_interleave(K, 0), codes[sl].reshape(mi * K, P)).view(mi, K)
            loss = (Fnn.binary_cross_entropy_with_logits(lg, targets[sl], reduction="none") * weights[sl]).sum()
            (g,) = torch.autograd.grad(loss, [ui])
            with torch.no_grad():
                g = g * mask[sl]
                g = g - (g * u[sl]).sum(1, keepdim=True) * u[sl]
                un = u[sl] - ang * g / g.norm(dim=1, keepdim=True).clamp(min=1e-12)
                if t < 3 or t % 50 == 0:
                    torch.cuda.synchronize() if un.is_cuda else None
                    tp = time.time()
                un = project_rank(un, fmt, ranks[sl]) * mask[sl]
                if t < 3 or t % 50 == 0:
                    torch.cuda.synchronize() if un.is_cuda else None
                    tproj += (time.time() - tp) * (1 if t < 3 else 50)
                u[sl] = un / un.norm(dim=1, keepdim=True)
    with torch.no_grad():
        V = A + r * u
    return V.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--radii", default="0.03,0.15,0.3,0.6")
    ap.add_argument("--ranks", default="3,5,8,30")
    ap.add_argument("--k_def", type=int, default=5)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--override", default=None, help="run_dir,eval_dir (testing)")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    run_dir, ev_dir = args.override.split(",") if args.override else CONFIGS[args.config]
    os.makedirs(args.out, exist_ok=True)
    ev = Evaluator(run_dir, args.out, args.device, seed=12345, name=args.config)
    old = json.load(open(os.path.join(ev_dir, "eval.json")))
    fmt, n, P, dev = ev.fmt, ev.n, ev.P, ev.dev
    res = {"config": args.config, "run_dir": run_dir, "orig_eval": ev_dir, "args": vars(args), "n_agents": n,
           "seeds": ev.seeds}
    # --- reproduction checks against round 3's eval
    p_exact_old = torch.tensor(old["basic"]["p_exact"], device=dev)
    res["check_p_exact_maxdiff"] = float((ev.p_self - p_exact_old).abs().max())
    saved = torch.load(os.path.join(ev_dir, "variants_walks.pt"), map_location="cpu")
    radii = [float(x) for x in args.radii.split(",")]
    chk = {}
    for d in radii:
        for arm in ("bpres", "bdef"):
            key = f"{d}:{arm}"
            V = saved[key].to(dev).float()
            p = ev.pc(ev.A, V)
            chk[key] = float((p - torch.tensor(old["walks"]["rows"][key]["p_agent_to_variant_near"], device=dev)).abs().max())
    res["check_saved_variant_reading_maxdiff"] = chk
    print(f"[rank {args.config}] p_exact maxdiff {res['check_p_exact_maxdiff']:.2e}; saved-variant reading maxdiff "
          f"{max(chk.values()):.2e}", flush=True)
    # --- build all rank-constrained arms in one batched walk
    K = ev.Oc.shape[1]
    panel = ev.OB[ev.Oc.reshape(-1)].view(n, K, P)
    body_mask = (~fmt.group_mask(fmt.readout_groups, dev)).float()
    ranks = [int(x) for x in args.ranks.split(",")]
    arms = [(f"rpres{k}", "pres", k) for k in ranks] + [(f"rdef{args.k_def}", "def", args.k_def)]
    Cs, Ts, Ws, Rs, Ks, keys = [], [], [], [], [], []
    for d in radii:
        for nm, base, k in arms:
            tgt = ev.p_self if base == "pres" else torch.zeros(n, device=dev)
            c, t, w = walk_inputs(ev.A, panel, ev.PA_c, tgt, base)
            Cs.append(c); Ts.append(t); Ws.append(w)
            Rs.append(torch.full((n,), d, device=dev)); Ks.append(torch.full((n,), k, device=dev, dtype=torch.long))
            keys.append((d, nm, base, k))
    m = len(keys)
    AA = ev.A.repeat(m, 1)
    print(f"[rank {args.config}] {m} cells x {n} agents = {m * n} variants, K={K + 1}, {args.steps} steps", flush=True)
    V = rank_sphere_walk(fmt, AA, torch.cat(Rs), torch.cat(Cs), torch.cat(Ts), torch.cat(Ws),
                         body_mask.expand(m * n, P).contiguous(), torch.cat(Ks), steps=args.steps, lr=args.lr, gen=ev.gen,
                         tag=args.config)
    print(f"[rank {args.config}] built in {time.time() - t0:.0f}s", flush=True)
    rows = {}
    aidx = torch.arange(n, device=dev)
    for j, (d, nm, base, k) in enumerate(keys):
        Vk = V[j * n:(j + 1) * n]
        st = ev.variant_stats(aidx, Vk)
        if base == "pres":
            ok = (st["panel_max_dP"] < 0.05) & (st["dP_to_agent"] < 0.05)
        else:
            ok = (st["p_variant_to_agent"] < 0.05) & (st["logit_std_variant"] >= 0.5 * st["logit_std_agent"])
        p_near = ev.pc(ev.A, Vk)
        ds = delta_structure(fmt, ev.A, Vk)
        rows[f"{d}:{nm}"] = {"radius": d, "arm": nm, "base": base, "rank": k, "accepted": ok.tolist(),
                             "p_agent_to_variant_near": p_near.tolist(), **{k2: v.tolist() for k2, v in st.items()},
                             "achieved_rel_radius": ((Vk - ev.A).norm(dim=1) / ev.A.norm(dim=1)).tolist(),
                             "readout_change_rel": ((Vk - ev.A)[:, fmt.group_mask(fmt.readout_groups, dev)].norm(dim=1)
                                                    / ev.A.norm(dim=1)).tolist(),
                             "delta_share": ds["share"], "delta_eff_rank": ds["eff_rank"]}
        er = ds["eff_rank"]
        print(f"[rank {args.config}] r={d} {nm}: accept={ok.float().mean():.3f} P(A->V)={p_near.mean():.3f} "
              f"P(V->A)={st['p_variant_to_agent'].mean():.3f} effrank W_hh={sum(er['W_hh']) / n:.2f} "
              f"W_ih={sum(er['W_ih']) / n:.2f}", flush=True)
    res["rows"] = rows
    res["orig_rows"] = {k: v for k, v in old["walks"]["rows"].items() if k.split(":")[1] in ("bpres", "bdef", "btdef")
                        and float(k.split(":")[0]) in radii}
    res["p_exact"] = old["basic"]["p_exact"]
    res["seconds"] = time.time() - t0
    torch.save({k: V[j * n:(j + 1) * n].cpu() for j, k in enumerate(f"{d}:{nm}" for d, nm, _, _ in keys)},
               os.path.join(args.out, "rank_variants.pt"))
    with open(os.path.join(args.out, "rank_control.json"), "w") as fh:
        json.dump(res, fh)
    print(f"[rank {args.config}] done in {(time.time() - t0) / 60:.1f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
