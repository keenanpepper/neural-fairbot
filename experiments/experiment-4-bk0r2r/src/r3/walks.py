"""Variant constructions shared by Stage 0, training and evaluation.

sphere_walk   constrained walk on the sphere ||delta|| = r * ||theta_A|| (readout bias frozen).
              The loss uses ONLY the variant's own readings of constant codes (panel opponents
              and the anchor's code). The anchor never reads the variant, so probe arms never
              see the evaluated agent's response (HARD RULE, asserted).
ball_forger   white-box projected-gradient forger inside an L2 ball around the anchor. Uses the
              anchor's reading of the forger: allowed only for forgers (training and the
              budgeted evaluation curve), never for probe arms.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as Fnn

from formats import Format


def sphere_walk(fmt: Format, A, rel_radius, codes, targets, weights, steps=300, lr=0.05, gen=None,
                freeze_bout=True, u0=None, chunk=None, mask=None):
    """A [m,P] anchors. codes [m,K,P] constant opponent codes the variant reads. targets [m,K] in [0,1].
    weights [m,K] per-reading loss weights. rel_radius float or [m]. Returns (V [m,P], u0 [m,P]).
    Riemannian normalised-gradient descent on the unit sphere, cosine-decayed angle lr.
    mask: optional [P] or [m,P] 0/1 tensor of coordinates the walk may change (overrides freeze_bout);
    used for body-only walks with every readout weight frozen."""
    assert not codes.requires_grad, "variant construction may only use constant opponent codes"
    m, K, P = codes.shape
    dev = A.device
    r = (torch.as_tensor(rel_radius, device=dev, dtype=A.dtype).reshape(-1, 1).expand(m, 1) * A.norm(dim=1, keepdim=True))
    if mask is not None:
        bmask = mask.to(device=dev, dtype=A.dtype)
        bmask = bmask.expand(m, P) if bmask.dim() == 1 else bmask
    else:
        bmask = torch.ones(P, device=dev)
        if freeze_bout:
            bmask[fmt.b_out_idx] = 0.0
        bmask = bmask.expand(m, P)
    if u0 is None:
        u = torch.randn(m, P, generator=gen, device=dev) * bmask
    else:
        u = u0.clone() * bmask
    u = u / u.norm(dim=1, keepdim=True)
    u_init = u.clone()
    chunk = chunk or fmt.chunk
    cm = max(1, chunk // K)
    for t in range(steps):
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
                g = g * bmask[sl]
                g = g - (g * u[sl]).sum(1, keepdim=True) * u[sl]
                un = u[sl] - ang * g / g.norm(dim=1, keepdim=True).clamp(min=1e-12)
                un = un * bmask[sl]
                u[sl] = un / un.norm(dim=1, keepdim=True)
    with torch.no_grad():
        V = A + r * u
    return V.detach(), u_init


def walk_inputs(A, panel, panel_tgt, tgt_A, arm, w_A=1.0):
    """Assemble codes/targets/weights for an arm.
    A [m,P]; panel [m,K,P] constant codes; panel_tgt [m,K] = anchor's own P(C) toward the panel
    (anchor reads fixed opponents, never a variant); tgt_A [m] target for the variant's P(C) toward A.
    arm: 'pres' (match panel + tgt_A = anchor self-coop), 'def' (only defect toward A),
         'tdef' (match panel + defect toward A), 'coop' (match panel + cooperate toward A).
    The column order is [panel..., A]."""
    m, K, P = panel.shape
    codes = torch.cat([panel, A.detach()[:, None]], 1)
    tg = torch.cat([panel_tgt, tgt_A[:, None]], 1)
    w = torch.zeros(m, K + 1, device=A.device)
    w[:, K] = w_A
    if arm != "def":
        w[:, :K] = 1.0 / K
    return codes.detach(), tg.detach(), w


def ball_forger(fmt: Format, A, eps_rel, steps=100, lam=10.0, gen=None, delta0=None, init_frac=0.5, lr_div=20.0,
                chunk=None):
    """PGD inside ||delta|| <= eps*||A||: maximise P(A -> A+delta) while keeping P(A+delta -> A) low.
    loss = softplus(-l_AF) + lam * softplus(l_FA) (= -log P(A->F) + lam * -log(1 - P(F->A))).
    Returns delta, success (pAF>0.5 & pFA<0.05 at any step), first-success forger, final pAF, pFA."""
    m, P = A.shape
    dev = A.device
    A = A.detach()
    rad = (torch.as_tensor(eps_rel, device=dev, dtype=A.dtype).reshape(-1, 1).expand(m, 1) * A.norm(dim=1, keepdim=True))
    if delta0 is None:
        d0 = torch.randn(m, P, generator=gen, device=dev)
        delta = d0 / d0.norm(dim=1, keepdim=True) * rad * init_frac
    else:
        delta = delta0.clone()
    success = torch.zeros(m, dtype=torch.bool, device=dev)
    first = torch.zeros(m, P, device=dev)
    chunk = chunk or fmt.chunk
    cm = max(1, chunk // 2)
    pAF = torch.zeros(m, device=dev)
    pFA = torch.zeros(m, device=dev)
    for t in range(steps):
        alpha = rad / lr_div * 0.5 * (1 + math.cos(math.pi * t / steps))
        for i in range(0, m, cm):
            sl = slice(i, i + cm)
            di = delta[sl].detach().requires_grad_(True)
            Fp = A[sl] + di
            mi = Fp.shape[0]
            lg = fmt.logits(torch.cat([A[sl], Fp]), torch.cat([Fp, A[sl]]))   # one fused pass (both readings)
            lAF, lFA = lg[:mi], lg[mi:]
            loss = (Fnn.softplus(-lAF) + lam * Fnn.softplus(lFA)).sum()
            (g,) = torch.autograd.grad(loss, [di])
            with torch.no_grad():
                pa, pf = torch.sigmoid(lAF), torch.sigmoid(lFA)
                ok = (pa > 0.5) & (pf < 0.05)
                newly = ok & ~success[sl]
                fi = first[sl]
                fi[newly] = Fp.detach()[newly]
                first[sl] = fi
                success[sl] |= ok
                pAF[sl], pFA[sl] = pa, pf
                dn = delta[sl] - alpha[sl] * g / g.norm(dim=1, keepdim=True).clamp(min=1e-12)
                nrm = dn.norm(dim=1, keepdim=True)
                delta[sl] = dn * torch.clamp(rad[sl] / nrm.clamp(min=1e-12), max=1.0)
    with torch.no_grad():
        Fp = A + delta
        pAF = fmt.pc(A, Fp)
        pFA = fmt.pc(Fp, A)
        success |= (pAF > 0.5) & (pFA < 0.05)
    return delta.detach(), success, first, pAF, pFA
