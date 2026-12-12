"""Round-7 gradient arms (W-cert only). Every agent ascends its OWN expected payoff; the opponent is held fixed.

  naive  direct path only: the verification values (u, w, dA, dX) are computed from detached parameters, so my
         weights reach my payoff only through my own action at fixed inputs (the CDT reference).
  open   round 6's default: gradients flow through the whole unrolled interval fixed point, i.e. also through the
         opponent's verification of my weights (w, dX) into the opponent's action and back into my own input u.
  sur    open-source with a surrogate on the influence path. Forward play is exactly the sound fixed point. The
         influence gradient is factorised through the two scalar channels by which the opponent sees me,
             V = my certified lower bound (pre-squash) at my fixed-point interval [u*, 8],  D = my DefectRock bound,
         as  g_infl = s_V * dV/dtheta + s_D * dD/dtheta, where s_V, s_D are Gaussian-SMOOTHED sensitivities of my
         payoff to an additive offset on V and D (temperature sigma, in logits): the whole fixed point is re-solved with
         the offset (so the collapse to mutual defection when I drop below my opponent's threshold is seen) and
         s = E[U(offset) xi] / sigma by antithetic sampling (K samples, common contexts). The exact local version of s
         (autograd through the unrolled solve) is ~0 on the cooperative plateau; the smoothed version is not.
Diagnostics: per agent ||g_open - g_naive|| / ||g_naive|| and ||g_sur - g_naive|| / ||g_naive||, the exact and
smoothed sensitivities, and the agreement between the factorised exact influence and the unrolled one.
"""
from __future__ import annotations

import torch

from core6 import Core, payoff


def leaf(x):
    return x.detach().clone().requires_grad_(True)


def zpen(z, zp, z0):
    return zp * torch.relu(z.abs() - z0).pow(2).mean((1, 2))


def _direct_or_open(W, A0, B0, c, kc, gen, arm, zp, z0):
    P1, P2 = leaf(A0), leaf(B0)
    if arm == "open":
        v = W.verify_pair(P1, P2, gen)
    else:
        with torch.no_grad():
            v = W.verify_pair(A0, B0, gen)
    zA, zX = W.play(P1, P2, c, kc, v)
    pA, pX = Core.pk_from_logits(zA, kc), Core.pk_from_logits(zX, kc)
    UA = payoff(pA, pX).mean(1)
    UB = payoff(pX, pA).mean(1)
    gA = torch.autograd.grad((UA - zpen(zA, zp, z0)).sum(), P1, retain_graph=True)[0]
    gB = torch.autograd.grad((UB - zpen(zX, zp, z0)).sum(), P2)[0]
    vd = {k: v[k].detach() for k in ("u", "w", "dA", "dX", "it", "fb")}
    return gA, gB, dict(UA=UA.detach(), UB=UB.detach(), pA=pA.mean(1).detach(), pB=pX.mean(1).detach(), **vd)


def channel_grads(W, th, s_in, d_in):
    """dV/dtheta and dD/dtheta at the fixed point: V = cert(th, s_in, d_in) (pre-squash), D = dr_pre(th)."""
    P = leaf(th)
    V = W.cert(P, s_in, d_in)
    D = W.dr_pre(P)
    gV = torch.autograd.grad(V.sum(), P, retain_graph=True)[0]
    gD = torch.autograd.grad(D.sum(), P)[0]
    return gV, gD, V.detach(), D.detach()


@torch.no_grad()
def smoothed_sens(W, A0, B0, c, kc, sigma, K, gen, side="A", ret_fp=False):
    """Smoothed sensitivity of side's payoff to offsets on its (V, D) channels. Returns sV, sD [n].
    Each draw re-solves the whole interval fixed point, so the estimate is the Gaussian-smoothed slope of the payoff
    step that occurs when the cooperative fixed point disappears (the bifurcation), not a smoothed local bound.
    With ret_fp also returns, per match, the fraction of perturbed solves that keep a cooperative fixed point
    (u > 0 and w > 0) and the antithetic slope of that indicator w.r.t. the V offset."""
    n = A0.shape[0]
    h = K // 2
    xi = torch.randn(h, n, 2, generator=gen, device=A0.device)
    xi = torch.cat([xi, -xi], 0)
    sV = torch.zeros(n, device=A0.device)
    sD = torch.zeros(n, device=A0.device)
    fk = torch.zeros(n, device=A0.device)
    fs = torch.zeros(n, device=A0.device)
    for k in range(K):
        if side == "A":
            v = W.verify_offset(A0, B0, oVA=sigma * xi[k, :, 0], oDA=sigma * xi[k, :, 1])
        else:
            v = W.verify_offset(A0, B0, oVX=sigma * xi[k, :, 0], oDX=sigma * xi[k, :, 1])
        zA, zX = W.play(A0, B0, c, kc, v)
        pA, pX = Core.pk_from_logits(zA, kc), Core.pk_from_logits(zX, kc)
        U = payoff(pA, pX).mean(1) if side == "A" else payoff(pX, pA).mean(1)
        sV += U * xi[k, :, 0]
        sD += U * xi[k, :, 1]
        if ret_fp:
            keep = ((v["u"] > 0) & (v["w"] > 0)).float()
            fk += keep
            fs += keep * xi[k, :, 0]
    if ret_fp:
        return sV / (K * sigma), sD / (K * sigma), fk / K, fs / (K * sigma)
    return sV / (K * sigma), sD / (K * sigma)


def exact_sens(W, A0, B0, c, kc):
    """Exact local sensitivity of A's payoff to offsets on A's (V, D) channels (autograd through the unrolled solve)."""
    n = A0.shape[0]
    oV = torch.zeros(n, device=A0.device, requires_grad=True)
    oD = torch.zeros(n, device=A0.device, requires_grad=True)
    v = W.verify_offset(A0.detach(), B0.detach(), oVA=oV, oDA=oD)
    zA, zX = W.play(A0, B0, c, kc, v)
    U = payoff(Core.pk_from_logits(zA, kc), Core.pk_from_logits(zX, kc)).mean(1)
    gV, gD = torch.autograd.grad(U.sum(), [oV, oD])
    return gV, gD


def pair_grads(W, TH, ia, ib, M, gen, arm, zp=0.01, z0=64.0, sigma=2.0, K=8, chunk=1024):
    """Sum over matches of each agent's own-payoff gradient. Returns G [N, P] and per-match stats (detached)."""
    N, P = TH.shape
    G = torch.zeros(N, P, device=TH.device)
    stats = {}
    game = W.game
    for s in range(0, ia.numel(), chunk):
        a, b = ia[s:s + chunk], ib[s:s + chunk]
        A0, B0 = TH[a].detach(), TH[b].detach()
        c, cell = game.sample((A0.shape[0], M), gen)
        kc = game.k[cell]
        gA, gB, st = _direct_or_open(W, A0, B0, c, kc, gen, "open" if arm == "open" else "naive", zp, z0)
        if arm == "sur":
            iA, iB, ss = sur_influence(W, A0, B0, st, c, kc, sigma, K, gen)
            gA, gB = gA + iA, gB + iB
            st.update(ss)
        G.index_add_(0, a, gA)
        G.index_add_(0, b, gB)
        for k, v in st.items():
            stats.setdefault(k, []).append(v)
    return G, {k: torch.cat(v) for k, v in stats.items()}


def sur_influence(W, A0, B0, v, c, kc, sigma, K, gen):
    gVA, gDA, VA, DA = channel_grads(W, A0, v["u"], v["dA"])
    gVX, gDX, VX, DX = channel_grads(W, B0, v["w"], v["dX"])
    sVA, sDA, fkA, fsA = smoothed_sens(W, A0, B0, c, kc, sigma, K, gen, "A", ret_fp=True)
    sVX, sDX = smoothed_sens(W, A0, B0, c, kc, sigma, K, gen, "X")
    iA = sVA[:, None] * gVA + sDA[:, None] * gDA
    iB = sVX[:, None] * gVX + sDX[:, None] * gDX
    return iA, iB, dict(sVA=sVA, sDA=sDA, sVX=sVX, sDX=sDX, VA=VA, VX=VX, fpkeepA=fkA, fpslopeA=fsA)


def rock_grads(W, TH, rocksC, rocksD, M, gen, zp=0.01, z0=64.0):
    """Direct-path gradient of each agent's payoff vs CR, DR (exact rocks) and netC, netD (net rocks ignore s, so the
    influence path is zero for every arm). Returns G [N, P], U [N, 4]."""
    game = W.game
    N = TH.shape[0]
    P1 = leaf(TH)
    Us = []
    tot = 0.0
    for rk in ("CR", "DR"):
        c, cell = game.sample((N, M), gen)
        kc = game.k[cell]
        z, pr = W.vs_rock(P1, rk, c, kc)
        U = payoff(Core.pk_from_logits(z, kc), pr[:, None]).mean(1)
        tot = tot + (U - zpen(z, zp, z0)).sum()
        Us.append(U.detach())
    for R in (rocksC, rocksD):
        ri = torch.arange(N, device=TH.device) % R.shape[0]
        c, cell = game.sample((N, M), gen)
        kc = game.k[cell]
        with torch.no_grad():
            v = W.verify_pair(TH.detach(), R[ri], gen)
        zA, zX = W.play(P1, R[ri], c, kc, v)
        U = payoff(Core.pk_from_logits(zA, kc), Core.pk_from_logits(zX, kc)).mean(1)
        tot = tot + (U - zpen(zA, zp, z0)).sum()
        Us.append(U.detach())
    (g,) = torch.autograd.grad(tot, P1)
    return g, torch.stack(Us, 1)


def influence_diag(W, TH, ia, ib, M, gen, sigma=2.0, K=8, chunk=512):
    """Per-agent influence/direct gradient-norm ratios for open and surrogate on the given matches (both sides of every
    match), the exact and smoothed sensitivities of A's payoff to its V/D channels, and per match the cosine between
    the factorised exact influence (s_exact_V dV + s_exact_D dD) and the unrolled one (g_open - g_naive), A side."""
    N, P = TH.shape
    Gn = torch.zeros(N, P, device=TH.device)
    Go = torch.zeros_like(Gn)
    Gs = torch.zeros_like(Gn)
    rec = {k: [] for k in ("sV_exact", "sV_smooth", "sD_exact", "sD_smooth", "u", "w", "cos_fact", "infl_open_A",
                           "infl_fact_A", "infl_sur_A", "direct_A", "fp_keep", "fp_slope")}
    game = W.game
    for s in range(0, ia.numel(), chunk):
        a, b = ia[s:s + chunk], ib[s:s + chunk]
        A0, B0 = TH[a].detach(), TH[b].detach()
        c, cell = game.sample((A0.shape[0], M), gen)
        kc = game.k[cell]
        gnA, gnB, st = _direct_or_open(W, A0, B0, c, kc, gen, "naive", 0.0, 1e9)
        goA, goB, _ = _direct_or_open(W, A0, B0, c, kc, gen, "open", 0.0, 1e9)
        iA, iB, ss = sur_influence(W, A0, B0, st, c, kc, sigma, K, gen)
        eV, eD = exact_sens(W, A0, B0, c, kc)
        gVA, gDA, _, _ = channel_grads(W, A0, st["u"], st["dA"])
        fA = eV[:, None] * gVA + eD[:, None] * gDA
        oA = goA - gnA
        Gn.index_add_(0, a, gnA); Gn.index_add_(0, b, gnB)
        Go.index_add_(0, a, goA); Go.index_add_(0, b, goB)
        Gs.index_add_(0, a, gnA + iA); Gs.index_add_(0, b, gnB + iB)
        rec["cos_fact"].append(torch.nn.functional.cosine_similarity(fA, oA, dim=1, eps=1e-30))
        rec["infl_open_A"].append(oA.norm(dim=1)); rec["infl_fact_A"].append(fA.norm(dim=1))
        rec["infl_sur_A"].append(iA.norm(dim=1)); rec["direct_A"].append(gnA.norm(dim=1))
        rec["sV_exact"].append(eV.detach()); rec["sD_exact"].append(eD.detach())
        rec["sV_smooth"].append(ss["sVA"]); rec["sD_smooth"].append(ss["sDA"])
        rec["fp_keep"].append(ss["fpkeepA"]); rec["fp_slope"].append(ss["fpslopeA"])
        rec["u"].append(st["u"]); rec["w"].append(st["w"])
    seen = torch.zeros(N, dtype=torch.bool, device=TH.device)
    seen[ia] = True
    seen[ib] = True
    nrm = Gn.norm(dim=1).clamp(min=1e-30)
    out = dict(ratio_open=(Go - Gn).norm(dim=1) / nrm, ratio_sur=(Gs - Gn).norm(dim=1) / nrm,
               direct_norm=Gn.norm(dim=1), seen=seen)
    out.update({k: torch.cat(v) for k, v in rec.items()})
    return out
