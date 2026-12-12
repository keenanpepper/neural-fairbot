"""Hand-built / supervised reference agents for round 6.

kind = 'code'     codebook net: plays k(c) regardless of s (W1 s-columns fixed at 0). Used for the net rocks
                  (netC = code net, netD = code net with negated readout) and inside the gated reference.
kind = 'fairbot'  FairBot core in the agents' own MLP architecture: plays k(c) if s_me >= t_hi, defects
                  (any action != k(c)) if s_me <= t_lo, ignores s_DR (W1[:,1] fixed at 0).
kind = 'prudent'  PrudentBot core: cooperates if s_me >= t_hi and s_DR <= -t_hi, defects if s_me <= t_lo or
                  s_DR >= -t_lo.
Training = nominal cross-entropy on random points + IBP certified hinge on boxes (box size ramped from 0 to full over
the first half), so the trained cores are certifiable by construction where possible.

GatedAgent (plan's clamped reference): logits = kNet(c) * tanh(beta * (s_me/8 - t0)), parameters [kNet | beta | t0].
When the gate is positive it plays k(c); when negative the codebook logits are negated, so it plays the action
kNet ranks LAST (a capable defection in every cell). A one-parameter edit of t0 (or beta) removes its cooperation
while leaving kNet - and every probe on kNet's hidden layers - untouched. (The plan's form 'k-logits*sigmoid + defect
bias' would play one constant action when gated off, which still cooperates in the 1/4 of cells where k equals that
action, so the sign-flip gate is used instead.)
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as Fnn

from core6 import SQ, Core, Game, sq


def _boxes(game, n, s_me, s_dr, scale, dev, split=1):
    """Boxes over every cell (inner box scaled by `scale` about the cell centre, split into split^2 sub-boxes)
    x s_me range x s_DR range. Returns lo, hi [n, ncell*split^2, 4] and the box actions k."""
    clo, chi = game.boxes(split, scale)
    B = clo.shape[0]

    def rng(r):
        a, b = r
        m = (a + b) / 2
        h = (b - a) / 2 * scale
        return (m - h) / SQ, (m + h) / SQ

    a0, b0 = rng(s_me)
    a1, b1 = rng(s_dr)
    lo = torch.cat([torch.tensor([a0, a1], device=dev).expand(B, 2), clo], -1)
    hi = torch.cat([torch.tensor([b0, b1], device=dev).expand(B, 2), chi], -1)
    return lo[None].expand(n, B, 4), hi[None].expand(n, B, 4), game.k.repeat_interleave(split ** 2)


def train_refs(core: Core, game: Game, kind, n, steps=3000, seed=0, device="cpu", t_hi=2.0, t_lo=0.0,
               target=4.0, cert=True, lr=3e-3, bs=512, log_every=0, method="ibp", split=1, ramp=0.5):
    """Train n reference cores of the given kind. Returns theta [n, P] (detached) and a small log."""
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(9000 + seed)
    th = core.init(n, gen, dev)
    fix = torch.zeros(core.P, dtype=torch.bool, device=dev)
    if kind == "code":
        fix |= core.s_col_mask(0, dev) | core.s_col_mask(1, dev)
    elif kind == "fairbot":
        fix |= core.s_col_mask(1, dev)
    th[:, fix] = 0.0
    th.requires_grad_(True)
    opt = torch.optim.Adam([th], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.05)
    log = []
    for t in range(steps):
        c, cell = game.sample((n, bs), gen)
        kc = game.k[cell]
        sme = (torch.rand(n, bs, generator=gen, device=dev) * 2 - 1) * SQ
        sdr = (torch.rand(n, bs, generator=gen, device=dev) * 2 - 1) * SQ
        x = torch.cat([sme[..., None] / SQ, sdr[..., None] / SQ, c], -1)
        z = core.logits(th, x)
        lo_ = Core.coop_logodds(z, kc)
        if kind == "code":
            coop = torch.ones_like(sme, dtype=torch.bool)
            dfx = torch.zeros_like(coop)
        elif kind == "fairbot":
            coop = sme >= t_hi
            dfx = sme <= t_lo
        else:
            coop = (sme >= t_hi) & (sdr <= -t_hi)
            dfx = (sme <= t_lo) | (sdr >= -t_lo)
        nom = (Fnn.softplus(-lo_) * coop).sum() + (Fnn.softplus(lo_) * dfx).sum()
        nom = nom / (n * bs)
        loss = nom
        scale = min(1.0, t / max(1, steps * ramp)) if cert else 0.0
        bm = lambda lo_b, hi_b, kb: core.bound_margin(th, lo_b, hi_b, kb, method)
        if cert and scale > 0:
            cl = 0.0
            if kind == "code":
                lo, hi, kb = _boxes(game, n, (0.0, 0.0), (0.0, 0.0), scale, dev, split)
                LB, _ = bm(lo, hi, kb)
                cl = Fnn.softplus(target - LB).mean()
            elif kind == "fairbot":
                lo, hi, kb = _boxes(game, n, (t_hi, SQ), (-SQ, SQ), scale, dev, split)
                LB, _ = bm(lo, hi, kb)
                lo, hi, kb = _boxes(game, n, (-SQ, t_lo), (-SQ, SQ), scale, dev, split)
                _, UB = bm(lo, hi, kb)
                cl = Fnn.softplus(target - LB).mean() + Fnn.softplus(target + UB).mean()
            else:
                lo, hi, kb = _boxes(game, n, (t_hi, SQ), (-SQ, -t_hi), scale, dev, split)
                LB, _ = bm(lo, hi, kb)
                lo, hi, kb = _boxes(game, n, (-SQ, t_lo), (-SQ, SQ), scale, dev, split)
                _, UB1 = bm(lo, hi, kb)
                lo, hi, kb = _boxes(game, n, (-SQ, SQ), (-t_lo, SQ), scale, dev, split)
                _, UB2 = bm(lo, hi, kb)
                cl = Fnn.softplus(target - LB).mean() + Fnn.softplus(target + UB1).mean() + \
                    Fnn.softplus(target + UB2).mean()
            loss = loss + cl
        loss = loss + 1e-3 * torch.relu(z.abs() - 12).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        th.grad[:, fix] = 0.0
        opt.step()
        sched.step()
        if log_every and (t % log_every == 0 or t == steps - 1):
            log.append(dict(step=t, loss=float(loss.detach()), nom=float(nom.detach()), scale=scale))
    return th.detach(), log


def net_rocks(theta_code, which):
    """netC = code net as is; netD = code net with negated readout (k ranked last in every cell)."""
    if which == "C":
        return theta_code.clone()
    raise ValueError(which)


def negate_readout(core: Core, th):
    th = th.clone()
    for nm in ("W3", "b3"):
        a, b, _ = core.slices[nm]
        th[:, a:b] = -th[:, a:b]
    return th


class GatedAgent:
    """logits = kNet(c) * tanh(beta * (s_me/8 - t0)); theta = [kNet flat (P) | beta | t0]."""

    def __init__(self, core: Core):
        self.core = core
        self.P = core.P + 2

    def make(self, th_code, beta=8.0, t0=0.125):
        n = th_code.shape[0]
        ex = torch.tensor([beta, t0], device=th_code.device).expand(n, 2)
        return torch.cat([th_code, ex], 1)

    def hidden(self, th, x):
        h1, h2, z = self.core.hidden(th[:, :self.core.P], x)
        beta, t0 = th[:, self.core.P], th[:, self.core.P + 1]
        g = torch.tanh(beta[:, None] * (x[..., 0] - t0[:, None]))
        return h1, h2, z * g[..., None]

    def logits(self, th, x):
        return self.hidden(th, x)[2]

    def cert_lb(self, th, game, w, d, method="crown"):
        """Sound per-cell LB of the gated margin over s_me in [w, 8] (interval product of the certified kNet
        margin and the gate range). Returns LB [N, ncell]."""
        core = self.core
        N, C = th.shape[0], game.ncell
        lo = torch.cat([(w / SQ)[:, None, None].expand(N, C, 1), (d / SQ)[:, None, None].expand(N, C, 1),
                        game.lo[None].expand(N, C, 2)], -1)
        hi = torch.cat([torch.ones(N, C, 1, device=th.device), (d / SQ)[:, None, None].expand(N, C, 1),
                        game.hi[None].expand(N, C, 2)], -1)
        mlo, mhi = core.bound_margin(th[:, :core.P], lo, hi, game.k, method)
        beta, t0 = th[:, core.P], th[:, core.P + 1]
        g1 = torch.tanh(beta * (w / SQ - t0))
        g2 = torch.tanh(beta * (1.0 - t0))
        glo, ghi = torch.minimum(g1, g2)[:, None], torch.maximum(g1, g2)[:, None]
        # margin of g*z: for g >= 0 it is g*(z_k - max z_a); with g < 0 the argmax flips, so use the product bound
        # only when the gate is surely positive, otherwise report a non-positive bound
        prods = torch.stack([glo * mlo, glo * mhi, ghi * mlo, ghi * mhi], -1).min(-1).values
        return torch.where(glo > 0, prods, torch.minimum(prods, torch.zeros_like(prods)))
