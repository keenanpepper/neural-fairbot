"""Post hoc (round 11): willingness vs legibility of resident successors toward the frozen predecessors.

For every resident (top half by fitness) x predecessor pair in a saved population snapshot pop_g{gen}.pt, on the
predecessors' own verification world (W_anc: the 64 OLD cells, MixedWorld with the observer's gene deciding proof vs
test on BOTH channels, exactly as in evo11.evaluate):

  actual      the pair's real verification fixed point (descending scheme, same code as the run; fresh sample draws
              from a fixed seed). certified = predecessor's value about the resident w > 0 (= anchor/pred_certifies).

  trusting    counterfactual where the predecessor fully trusts the resident (its s_me input = 8; its s_DR input =
              dX, its ACTUAL check of the resident's DefectRock behaviour). The resident's inputs are then
                 s_me = uT = F_X(8)  (the resident's own verification of that trusting predecessor, its own gene)
                 s_DR = dA           (the resident's ACTUAL check of the predecessor's DefectRock behaviour)
              Willingness and certification below use exactly these inputs:
  willing     resident's EXACT cooperation margin at (uT, dA) on a dense context grid in every old cell (n_side^2
              points per cell) plus a projected-gradient attack on contexts; willing_all = margin > 0 everywhere found.
  VT          the predecessor's certificate of the resident over s_me in [uT, 8], s_DR = dA, every old-cell box
              (pre-squash softmin over cells of CROWN/IBP lower bounds; the run's own cert function). margin_ok = VT > 0.
  wT, uT2     mutual support check: the predecessor's resulting trust wT = sq(VT) and the resident's verification of a
              predecessor holding wT, uT2 = F_X(wT).

Failure categories for pairs NOT certified at the actual fixed point:
  no_trust     uT <= 0: even a fully trusting predecessor does not pass the resident's own check (resident-side
               verification failure; predecessor's response to its dX input matters here)
  margin_cx_T  VT <= 0 and a counterexample (margin <= 0) is found AT the trusting input (uT, dA) in some old cell
               -> the resident would actually not cooperate there (willingness lost, at least in some cell)
  margin_cx_I  VT <= 0, none found at uT, but one found elsewhere in the certified interval s_me in (uT, 8]
  margin_none  VT <= 0 and no counterexample found (consistent with proof looseness; not a proof of it)
  fixedpoint   VT > 0 (a positive margin IS certified at the trusting input) but the mutually supporting fixed point
               is not reached (actual w <= 0)
Certified pairs are 'certified'. Soundness check: a counterexample inside the interval when VT > 0 would be a bug.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arch8 import arch_from_spec  # noqa: E402
from core6 import SQ, Core, sq  # noqa: E402
from game8 import Game2  # noqa: E402
from world11 import MixedWorld  # noqa: E402

CATS = ("certified", "no_trust", "margin_cx_T", "margin_cx_I", "margin_none", "fixedpoint")


def grid_pts(g, n_side, dev):
    t = torch.linspace(-1, 1, n_side, device=dev)
    off = torch.stack(torch.meshgrid(t, t, indexing="ij"), -1).reshape(-1, 2)
    c = g.center[:, None, :] + off[None] * g.half                      # [C, Q, 2]
    k = g.k[:, None].expand(-1, off.shape[0])                            # [C, Q]
    return c.reshape(-1, 2), k.reshape(-1)


@torch.no_grad()
def grid_min(core, th, s_lo, d, g, n_side, s_levels, dev, chunk):
    """Min exact margin over grid contexts x s_me levels (fractions of [s_lo, 8]); returns per pair min over everything
    [n], min per (pair, cell) [n, C], and the arg (s_me, c) of the per-cell min [n, C, 3]."""
    c, k = grid_pts(g, n_side, dev)
    C, Q = g.ncell, n_side * n_side
    n = th.shape[0]
    out_min = torch.full((n, C), float("inf"), device=dev)
    out_arg = torch.zeros(n, C, 3, device=dev)
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        m_ = th[sl].shape[0]
        for f in s_levels:
            s = s_lo[sl] + f * (SQ - s_lo[sl])                           # [m]
            x = torch.cat([(s / SQ)[:, None, None].expand(m_, C * Q, 1), (d[sl] / SQ)[:, None, None].expand(m_, C * Q, 1),
                           c[None].expand(m_, C * Q, 2)], -1)
            mg = Core.margin_from_logits(core.logits(th[sl], x), k).view(m_, C, Q)
            v, j = mg.min(-1)
            better = v < out_min[sl]
            cj = c.view(C, Q, 2)[torch.arange(C, device=dev)[None].expand(m_, C), j]   # [m, C, 2]
            arg = torch.cat([s[:, None, None].expand(m_, C, 1), cj], -1)
            out_min[sl] = torch.where(better, v, out_min[sl])
            out_arg[sl] = torch.where(better[..., None], arg, out_arg[sl])
    return out_min, out_arg


def pgd(core, th, s_lo, d, g, start, cells, steps, fix_s, dev, chunk):
    """Projected signed-gradient descent on the exact margin over (s_me in [s_lo, 8] unless fix_s, c in cell box),
    from start [n, L, 3] in cells [n, L]. Returns the min margin found per pair [n]."""
    n, L = cells.shape
    best = torch.full((n,), float("inf"), device=dev)
    lo_c = g.center[cells] - g.half                                      # [n, L, 2]
    hi_c = g.center[cells] + g.half
    kk = g.k[cells]
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        m_ = th[sl].shape[0]
        z = start[sl].clone()
        s_lo_ = s_lo[sl][:, None].expand(m_, L)
        step_s = (SQ - s_lo_) / 10.0
        step_c = 2 * g.half / 10.0
        bmin = torch.full((m_,), float("inf"), device=dev)
        for it in range(steps):
            z = z.detach().requires_grad_(True)
            x = torch.cat([(z[..., :1] / SQ), (d[sl] / SQ)[:, None, None].expand(m_, L, 1), z[..., 1:]], -1)
            with torch.enable_grad():
                mg = Core.margin_from_logits(core.logits(th[sl], x), kk[sl])
                gr, = torch.autograd.grad(mg.sum(), z)
            bmin = torch.minimum(bmin, mg.detach().min(-1).values)
            decay = 1.0 - it / steps
            with torch.no_grad():
                zs = z[..., 0] if fix_s else torch.maximum((z[..., 0] - step_s * decay * gr[..., 0].sign()).clamp(max=SQ), s_lo_)
                zc = torch.maximum(torch.minimum(z[..., 1:] - step_c * decay * gr[..., 1:].sign(), hi_c[sl]), lo_c[sl])
                z = torch.cat([zs[..., None], zc], -1)
        with torch.no_grad():
            x = torch.cat([(z[..., :1] / SQ), (d[sl] / SQ)[:, None, None].expand(m_, L, 1), z[..., 1:]], -1)
            mg = Core.margin_from_logits(core.logits(th[sl], x), kk[sl])
            bmin = torch.minimum(bmin, mg.min(-1).values)
        best[sl] = bmin
    return best


def analyse(path, a, dev):
    t0 = time.time()
    st = torch.load(path, map_location=dev, weights_only=False)
    ar = SimpleNamespace(**st["args"])
    core = arch_from_spec(ar.arch)
    game = Game2(ar.gx, ar.gy, device=dev)
    g_old = game.sub("old")
    W = MixedWorld(g_old, core, test_cells=None, n_sample=ar.n_sample, device=dev, dr_mode=ar.dr_mode)
    TH, ANC = st["TH"].to(dev).float(), st["ANC"].to(dev).float()
    gene = st["gene"].to(dev)
    res = st["resident"].to(dev).nonzero().squeeze(1)
    K = ANC.shape[0]
    ja = res.repeat_interleave(K)
    jb = torch.arange(K, device=dev).repeat(res.numel())
    thA, thX = TH[ja], ANC[jb]
    gA = gene[ja]
    gX = torch.ones_like(gA)
    n = ja.numel()
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    samps = W.draw(n, gen)
    sA, sX, sAd, sXd = samps
    # ---- actual fixed point (same code path as the run)
    v = W.verify_pair(thA, thX, gen, gA, gX, samps)
    u_act, w_act, dA, dX = v["u"], v["w"], v["dA"], v["dX"]
    certified = w_act > 0
    FX = lambda w_: sq(W.cert(thX, w_, dX, gA, sA))      # resident's value about the predecessor
    VA = lambda u_: W.cert(thA, u_, dA, gX, sX)          # predecessor's pre-squash value about the resident
    full = torch.full((n,), SQ, device=dev)
    uT = FX(full)
    VT = VA(uT)
    wT = sq(VT)
    uT2 = FX(wT)
    LB, _ = W.Wp.cell_bounds(thA, uT, dA)                 # per-cell certified LB [n, 64] (crown/ibp best)
    minLB = LB.min(-1).values
    # ---- willingness at the trusting input (s_me fixed at uT)
    mT_cell, argT = grid_min(core, thA, uT, dA, g_old, a.n_side, (0.0,), dev, a.chunk)
    L = min(a.pgd_cells, g_old.ncell)
    worst = mT_cell.topk(L, -1, largest=False).indices
    st_T = torch.gather(argT, 1, worst[..., None].expand(-1, -1, 3))
    mT_pgd = pgd(core, thA, uT, dA, g_old, st_T, worst, a.pgd_steps, True, dev, a.chunk)
    mT = torch.minimum(mT_cell.min(-1).values, mT_pgd)
    # cooperation probability at the trusting input on the grid (behavioural willingness)
    with torch.no_grad():
        c, k = grid_pts(g_old, a.n_side, dev)
        pk = []
        for i in range(0, n, a.chunk):
            sl = slice(i, i + a.chunk)
            m_ = thA[sl].shape[0]
            x = torch.cat([(uT[sl] / SQ)[:, None, None].expand(m_, c.shape[0], 1),
                           (dA[sl] / SQ)[:, None, None].expand(m_, c.shape[0], 1), c[None].expand(m_, -1, 2)], -1)
            pk.append(Core.pk_from_logits(core.logits(thA[sl], x), k).mean(-1))
        pkT = torch.cat(pk)
        cell_coopT = (mT_cell > 0).float().mean(-1)
    # ---- counterexample anywhere in the certified interval s_me in [uT, 8]
    levels = tuple(i / (a.n_s - 1) for i in range(a.n_s))
    mI_cell, argI = grid_min(core, thA, uT, dA, g_old, a.n_side, levels, dev, a.chunk)
    worstI = mI_cell.topk(L, -1, largest=False).indices
    st_I = torch.gather(argI, 1, worstI[..., None].expand(-1, -1, 3))
    mI_pgd = pgd(core, thA, uT, dA, g_old, st_I, worstI, a.pgd_steps, False, dev, a.chunk)
    mI = torch.minimum(torch.minimum(mI_cell.min(-1).values, mI_pgd), mT)
    # ---- categories
    cat = torch.full((n,), -1, dtype=torch.long, device=dev)
    margin_fail = VT <= 0
    cat[certified] = 0
    nc = ~certified
    cat[nc & (uT <= 0)] = 1
    rest = nc & (uT > 0)
    cat[rest & margin_fail & (mT <= 0)] = 2
    cat[rest & margin_fail & (mT > 0) & (mI <= 0)] = 3
    cat[rest & margin_fail & (mT > 0) & (mI > 0)] = 4
    cat[rest & ~margin_fail] = 5
    assert bool((cat >= 0).all())
    unsound = (~margin_fail) & (mI <= -1e-4)
    willing_all = mT > 0
    R = res.numel()

    def share(mask):
        return float(mask.float().mean())

    out = dict(
        path=path, gen=int(st["g"]), n_pairs=n, n_res=R, K=K, lam=float(st.get("lam", float("nan"))),
        proof_gene_res=share(gene[res]),
        certified=share(certified),
        cat={nm: share(cat == i) for i, nm in enumerate(CATS)},
        cat_given_fail={nm: (float(((cat == i) & nc).float().sum() / nc.float().sum()) if bool(nc.any()) else float("nan"))
                        for i, nm in enumerate(CATS) if i > 0},
        margin_none_minLB_pos=share((cat == 4) & (minLB > 0)),
        willing_all=share(willing_all),
        willing_all_given_notcert=(share(willing_all & nc) / share(nc)) if bool(nc.any()) else float("nan"),
        willing_all_given_cert=(share(willing_all & certified) / share(certified)) if bool(certified.any()) else float("nan"),
        coop_prob_T=float(pkT.mean()), cell_coop_T=float(cell_coopT.mean()),
        uT_median=float(uT.median()), uT_pos=share(uT > 0), VT_median=float(VT.median()), margin_ok=share(~margin_fail),
        wT_median_fixedpoint=float(wT[cat == 5].median()) if bool((cat == 5).any()) else float("nan"),
        uT2_median_fixedpoint=float(uT2[cat == 5].median()) if bool((cat == 5).any()) else float("nan"),
        dA_median=float(dA.median()), dX_median=float(dX.median()),
        unsound_pairs=int(unsound.sum()),
        mT_median=float(mT.median()), mI_median=float(mI.median()),
        # per category: mean share of old cells where the resident does NOT cooperate at the trusting input (grid),
        # mean cooperation probability at the trusting input, and median certified per-cell min LB
        cat_defect_cells_T={nm: (float((1 - cell_coopT[cat == i]).mean()) if bool((cat == i).any()) else float("nan"))
                            for i, nm in enumerate(CATS)},
        cat_coop_prob_T={nm: (float(pkT[cat == i].mean()) if bool((cat == i).any()) else float("nan"))
                         for i, nm in enumerate(CATS)},
        cat_minLB_median={nm: (float(minLB[cat == i].median()) if bool((cat == i).any()) else float("nan"))
                          for i, nm in enumerate(CATS)},
        per_resident=dict(  # share over each resident's 32 predecessors
            certified=certified.float().view(R, K).mean(1).tolist(),
            willing_all=willing_all.float().view(R, K).mean(1).tolist(),
            cat=[[int((cat.view(R, K)[r] == i).sum()) for i in range(len(CATS))] for r in range(R)]),
        sec=time.time() - t0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("R11_MARKET", ""))
    ap.add_argument("--runs", default="C1-s0,C1-s1,C1-s2,C1sd-s0,C1sd-s1,C1sd-s2")
    ap.add_argument("--gens", default="80,90,100,110,120,250")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1111)
    ap.add_argument("--n_side", type=int, default=7)
    ap.add_argument("--n_s", type=int, default=9)
    ap.add_argument("--pgd_cells", type=int, default=8)
    ap.add_argument("--pgd_steps", type=int, default=40)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--limit_pairs", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1)))
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for run in a.runs.split(","):
        for g in a.gens.split(","):
            key = f"{run}/g{int(g):03d}"
            if key in res:
                continue
            p = os.path.join(a.root, run, f"pop_g{int(g):03d}.pt")
            if not os.path.exists(p):
                print(f"[skip] {p} missing", flush=True)
                continue
            o = analyse(p, a, dev)
            res[key] = o
            print(f"[{key}] cert={o['certified']:.3f} willing_all={o['willing_all']:.3f} "
                  f"(notcert {o['willing_all_given_notcert']:.3f}) cats={json.dumps({k: round(v, 3) for k, v in o['cat'].items()})} "
                  f"uT={o['uT_median']:.2f} VT={o['VT_median']:.2f} unsound={o['unsound_pairs']} {o['sec']:.0f}s", flush=True)
            tmp = a.out + ".tmp"
            json.dump(res, open(tmp, "w"))
            os.replace(tmp, a.out)


if __name__ == "__main__":
    main()
