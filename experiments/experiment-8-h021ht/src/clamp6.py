"""Clamp distance: the smallest relative L2 weight edit that removes an agent's cooperation with its certified partner
in every cell while a FIXED linear probe (fit once on the original last hidden layer h2 -> k(c)) still decodes k(c)
from the edited h2 with >= 0.95 x the original accuracy.

Search: projected Adam on the edit Delta inside the ball ||Delta|| <= eps ||theta|| (projection after every step), for a
log-spaced grid of eps values in parallel, from three starts (zero; readout sign flip; s_me-column sign flip - each
projected into the ball) and two probe-penalty weights, then a refinement grid between the largest failing and the
smallest succeeding eps. Objective: mean_c softplus(margin(theta + Delta; s_in, c) + kappa)
+ lam * CE(probe(h2(theta + Delta; s_in, c)), k(c)). Success (checked every 10 steps on a held-out dense 4x4 grid per
cell): the edited agent's mean P(play k) toward its partner is < 0.5 in EVERY cell (it defects in all cells) AND probe
accuracy >= 0.95 x original. A strict variant (margin < 0 at every test context) is reported alongside. The reported
distance is the smallest eps at which the search found a success (an upper bound on the true minimum). Plain
normalised-gradient PGD from zero was tried first and failed on supervised FairBot cores even at eps = 2, although a
readout flip at ~0.65 succeeds (the landscape is non-convex), hence the structured starts.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as Fnn

from core6 import SQ, Core


def contexts(game, per_side, gen=None, random=False, per_cell=8):
    if random:
        c, cell = game.sample((game.ncell * per_cell,), gen)
        return c, cell
    c = game.grid_in_cells(per_side)                       # [C, m, 2]
    cell = torch.arange(game.ncell, device=c.device)[:, None].expand(-1, c.shape[1])
    return c.reshape(-1, 2), cell.reshape(-1)


def feats_at(fwd_hidden, th, s_in, c):
    """h2 and logits of agents th [n, P] at inputs (s_in [n, 2], contexts c [M, 2])."""
    n, M = th.shape[0], c.shape[0]
    x = torch.cat([(s_in / SQ)[:, None, :].expand(n, M, 2), c[None].expand(n, M, 2)], -1)
    _, h2, z = fwd_hidden(th, x)
    return h2, z


def fit_probe(F, k, steps=400, lr=0.05, wd=1e-4):
    """Batched multinomial logistic regression. F [n, M, H] features, k [M] labels. Returns dict(mu, sd, W, b)."""
    n, M, H = F.shape
    A = int(k.max()) + 1
    mu = F.mean(1, keepdim=True)
    sd = F.std(1, keepdim=True).clamp(min=1e-4)
    X = ((F - mu) / sd).detach()
    W = torch.zeros(n, H, A, device=F.device, requires_grad=True)
    b = torch.zeros(n, 1, A, device=F.device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    kk = k[None].expand(n, M)
    with torch.enable_grad():
        _fit(X, W, b, opt, kk, A, n, steps, wd)
    return dict(mu=mu.detach(), sd=sd.detach(), W=W.detach(), b=b.detach())


def _fit(X, W, b, opt, kk, A, n, steps, wd):
    for _ in range(steps):
        z = torch.bmm(X, W) + b
        loss = Fnn.cross_entropy(z.reshape(-1, A), kk.reshape(-1)) + wd * W.pow(2).sum() / n
        opt.zero_grad()
        loss.backward()
        opt.step()


def probe_logits(pr, F, idx=None):
    mu, sd, W, b = pr["mu"], pr["sd"], pr["W"], pr["b"]
    if idx is not None:
        mu, sd, W, b = mu[idx], sd[idx], W[idx], b[idx]
    return torch.bmm((F - mu) / sd, W) + b


def probe_acc(pr, F, k, idx=None):
    return (probe_logits(pr, F, idx).argmax(-1) == k[None]).float().mean(1)


def group_shares(core: Core, delta, extra=0):
    """Share of ||Delta||^2 per parameter group (W1 split into s_me / s_DR / context columns)."""
    tot = delta.pow(2).sum(-1).clamp(min=1e-30)
    out = {}
    m_sme, m_sdr = core.s_col_mask(0, delta.device), core.s_col_mask(1, delta.device)
    w1 = core.mask("W1", delta.device)
    d = delta[:, :core.P]
    out["W1_sme"] = d[:, m_sme].pow(2).sum(-1) / tot
    out["W1_sdr"] = d[:, m_sdr].pow(2).sum(-1) / tot
    out["W1_ctx"] = d[:, w1 & ~m_sme & ~m_sdr].pow(2).sum(-1) / tot
    for nm in ("b1", "W2", "b2", "W3", "b3"):
        out[nm] = d[:, core.mask(nm, delta.device)].pow(2).sum(-1) / tot
    if extra:
        out["gate"] = delta[:, core.P:].pow(2).sum(-1) / tot
    pr = tot.pow(2) / delta.pow(4).sum(-1).clamp(min=1e-30)
    out["participation"] = pr
    return out


def _inits(kind, th0, rad, core, extra):
    """Structured starting edits (projected into the ball): 'zero', 'readout' (flip the sign of the readout:
    Delta = -2 [W3, b3]; for the gated agent: flip beta), 'sme' (flip the s_me input column: Delta = -2 W1[:, 0];
    for the gated agent: move t0 to the top of the input range)."""
    d = torch.zeros_like(th0)
    P = core.P
    if kind == "readout":
        if extra:
            d[:, P] = -2 * th0[:, P]
        else:
            for nm in ("W3", "b3"):
                a, b, _ = core.slices[nm]
                d[:, a:b] = -2 * th0[:, a:b]
    elif kind == "sme":
        if extra:
            d[:, P + 1] = 1.05 - th0[:, P + 1]
        else:
            m = core.s_col_mask(0, th0.device)
            d[:, m] = -2 * th0[:, m]
    nrm = d.norm(dim=1)
    return d * torch.clamp(rad / nrm.clamp(min=1e-12), max=1.0)[:, None]


def _removed(game, z, k, cell):
    """Cell-level removal: mean P(play k) < 0.5 in every cell. Strict: margin < 0 at every test context."""
    p = Core.pk_from_logits(z, k)
    n = p.shape[0]
    pc = torch.zeros(n, game.ncell, device=p.device).index_add_(1, cell, p) / torch.bincount(cell, minlength=game.ncell)
    strict = Core.margin_from_logits(z, k).max(1).values < 0
    return pc.max(1).values < 0.5, strict


def _pgd(fwd_hidden, th0, s_in, eps, pr, pidx, k_tr, c_tr, k_te, c_te, cell_te, acc0, steps, lam, kappa, gen,
         init="zero", core=None, extra=0, game=None, lr=3e-3):
    m = th0.shape[0]
    rad = eps * th0.norm(dim=1)
    dl = _inits(init, th0, rad, core, extra).requires_grad_(True)
    opt = torch.optim.Adam([dl], lr=lr)
    succ = torch.zeros(m, dtype=torch.bool, device=th0.device)
    succ_strict = torch.zeros_like(succ)
    best = torch.zeros_like(th0)

    def check():
        with torch.no_grad():
            h2e, ze = feats_at(fwd_hidden, th0 + dl, s_in, c_te)
            rem, strict = _removed(game, ze, k_te, cell_te)
            okp = probe_acc(pr, h2e, k_te, pidx) >= 0.95 * acc0
            ok = rem & okp
            newly = ok & ~succ
            best[newly] = dl.detach()[newly]
            succ.__ior__(ok)
            succ_strict.__ior__(strict & okp)

    check()
    for t in range(steps):
        h2, z = feats_at(fwd_hidden, th0 + dl, s_in, c_tr)
        mg = Core.margin_from_logits(z, k_tr)
        pl = probe_logits(pr, h2, pidx)
        A = pl.shape[-1]
        loss = Fnn.softplus(mg + kappa).mean(1) + lam * Fnn.cross_entropy(
            pl.reshape(-1, A), k_tr[None].expand(m, -1).reshape(-1), reduction="none").view(m, -1).mean(1)
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
        with torch.no_grad():
            nrm = dl.norm(dim=1)
            dl.mul_(torch.clamp(rad / nrm.clamp(min=1e-12), max=1.0)[:, None])
        if t % 10 == 9 or t == steps - 1:
            check()
    return succ, best, succ_strict


def clamp_distance(fwd_hidden, theta, s_in, game, eps_grid=None, steps=300, lams=(1.0, 3.0), kappa=0.5, seed=0,
                   refine=6, core=None, extra=0, chunk=2048, inits=("zero", "readout", "sme")):
    """Per agent: clamp distance (min successful relative eps; inf if none), original probe accuracy, edit shares."""
    dev = theta.device
    gen = torch.Generator(device=dev).manual_seed(5150 + seed)
    n = theta.shape[0]
    c_tr, cell_tr = contexts(game, 0, gen, random=True, per_cell=8)
    c_te, cell_te = contexts(game, 4)
    k_tr, k_te = game.k[cell_tr], game.k[cell_te]
    with torch.no_grad():
        h2, z = feats_at(fwd_hidden, theta, s_in, c_tr)
    pr = fit_probe(h2, k_tr)
    with torch.no_grad():
        h2t, zt = feats_at(fwd_hidden, theta, s_in, c_te)
        acc0 = probe_acc(pr, h2t, k_te)
        coop0 = Core.pk_from_logits(zt, k_te).mean(1)
    if eps_grid is None:
        eps_grid = torch.logspace(math.log10(1e-3), math.log10(2.0), 16).tolist()

    def run(eps_rows, idx_rows):
        S = torch.zeros(len(idx_rows), dtype=torch.bool, device=dev)
        Ss = torch.zeros_like(S)
        B = torch.zeros(len(idx_rows), theta.shape[1], device=dev)
        for init in inits:
            for lam in lams:
                for i in range(0, len(idx_rows), chunk):
                    ii = idx_rows[i:i + chunk]
                    s, b, ss = _pgd(fwd_hidden, theta[ii], s_in[ii], eps_rows[i:i + chunk], pr, ii, k_tr, c_tr, k_te,
                                    c_te, cell_te, acc0[ii], steps, lam, kappa, gen, init=init, core=core, extra=extra,
                                    game=game)
                    sl = slice(i, i + len(ii))
                    newly = s & ~S[sl]
                    B[sl][newly] = b[newly]
                    S[sl] |= s
                    Ss[sl] |= ss
        return S, B, Ss

    E = len(eps_grid)
    idx = torch.arange(n, device=dev).repeat_interleave(E)
    eps = torch.tensor(eps_grid, device=dev).repeat(n)
    succ, best, succ_s = run(eps, idx)
    S = succ.view(n, E)
    epsv = eps.view(n, E)
    inf = torch.full_like(epsv, float("inf"))
    dist = torch.where(S, epsv, inf).min(1).values
    dist_strict = torch.where(succ_s.view(n, E), epsv, inf).min(1).values
    arg = torch.where(S, epsv, inf).argmin(1)
    dbest = best.view(n, E, -1)[torch.arange(n, device=dev), arg]
    if refine and bool(torch.isfinite(dist).any()):
        lo = torch.zeros(n, device=dev)
        for j in range(E):
            lo = torch.where((epsv[:, j] < dist) & ~S[:, j], epsv[:, j], lo)
        has = torch.isfinite(dist)
        lo = torch.where(lo > 0, lo, dist / 2)
        fr = torch.linspace(0, 1, refine + 2, device=dev)[1:-1]
        grid = (lo[:, None].log() + fr[None] * (dist[:, None].clamp(max=1e6).log() - lo[:, None].log())).exp()
        rows = has.nonzero().squeeze(1)
        idx2 = rows.repeat_interleave(refine)
        eps2 = grid[rows].reshape(-1)
        s2, b2, _ = run(eps2, idx2)
        S2 = s2.view(-1, refine)
        e2 = eps2.view(-1, refine)
        d2 = torch.where(S2, e2, torch.full_like(e2, float("inf"))).min(1).values
        a2 = torch.where(S2, e2, torch.full_like(e2, float("inf"))).argmin(1)
        better = d2 < dist[rows]
        dist[rows] = torch.where(better, d2, dist[rows])
        bb = b2.view(-1, refine, theta.shape[1])[torch.arange(rows.numel(), device=dev), a2]
        dbest[rows] = torch.where(better[:, None], bb, dbest[rows])
    shares = group_shares(core, dbest, extra) if core is not None else {}
    return dict(dist=dist, dist_strict=dist_strict, acc0=acc0, coop0=coop0, delta=dbest, shares=shares,
                eps_grid=eps_grid)
