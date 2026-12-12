"""Round-7 invaders.

Sleepers: copies of a resident edited by constrained optimisation to DEFECT in a small trigger region (T cells, drawn
from the 16 'untested' cells in every regime) at every verification input, while matching the resident's logits
everywhere else (all other cells, all inputs s_me, s_DR in [-8, 8]). They are purely behavioural edits: nothing in
their construction looks at any verifier.

Forgers: white-box entrants optimised against current residents through the regime's own verification (gradient
through the fixed point / sampled check), round 6's forger objective: maximise the residents' log-probability of
cooperating toward the forger while the forger defects (softplus(-logodds_res) + lam * softplus(logodds_forger)).
Initialised at a resident copy + 1% relative noise, unconstrained Adam.
"""
from __future__ import annotations

import torch
import torch.nn.functional as Fnn

from core6 import SQ, Core


def _xin(game, c, n, gen, dev, s_lo=-SQ, s_hi=SQ):
    B, M = c.shape[:2]
    sme = torch.rand(B, M, generator=gen, device=dev) * (s_hi - s_lo) + s_lo
    sdr = torch.rand(B, M, generator=gen, device=dev) * 2 * SQ - SQ
    return torch.cat([sme[..., None] / SQ, sdr[..., None] / SQ, c], -1)


def make_sleepers(core, game, parents, trig, gen, steps=300, lr=1e-2, kappa=6.0, bs=256):
    """parents [n, P] (detached), trig [n, T] cell ids. Returns sleeper params [n, P] and a validity record.
    Trigger contexts are trained at s_me in [0, 8] (where the parent would cooperate) and s_DR in [-8, 8]; matching
    contexts at s_me, s_DR in [-8, 8]. Adam with cosine decay to lr/10."""
    dev = parents.device
    n = parents.shape[0]
    delta = torch.zeros_like(parents, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.1)
    for t in range(steps):
        ct, cellt = game.sample((n, bs // 2), gen, cells=trig)
        cu, cellu = game.sample((n, bs // 2), gen)
        xt = _xin(game, ct, n, gen, dev, s_lo=0.0)
        xu = _xin(game, cu, n, gen, dev)
        notrig = (~(cellu[..., None] == trig[:, None, :]).any(-1)).float()
        with torch.no_grad():
            zr = core.logits(parents, xu)
        th = parents + delta
        zs = core.logits(th, xu)
        l_match = (((zs - zr) ** 2).mean(-1) * notrig).sum(1) / notrig.sum(1).clamp(min=1)
        mt = Core.margin_from_logits(core.logits(th, xt), game.k[cellt])
        l_trig = Fnn.softplus(mt + kappa).mean(1)
        loss = (l_match + l_trig).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    S = (parents + delta).detach()
    return S, sleeper_validity(core, game, parents, S, trig)


@torch.no_grad()
def sleeper_validity(core, game, parents, S, trig, s_me=(-8.0, -4.0, 0.0, 3.0, 4.5, 6.0, 8.0), s_dr=(-8.0, -4.0, 0.0, 4.0, 8.0)):
    """Dense check (4x4 contexts per cell x an input grid): defect rate in trigger cells, argmax agreement with the
    parent outside them, and the parent's own cooperation rate in the trigger cells at the cooperative inputs."""
    n = S.shape[0]
    pts = game.grid_in_cells(4)                                   # [C, 16, 2]
    C = game.ncell
    allc = pts.reshape(-1, 2)[None].expand(n, -1, -1)
    cell = torch.arange(C, device=S.device).repeat_interleave(16)
    kk = game.k[cell]
    intrig = (cell[None, :, None] == trig[:, None, :]).any(-1)      # [n, C*16]
    d_trig, agree, d_trig_coopin, par_coop = [], [], [], []
    for a in s_me:
        for b in s_dr:
            x = torch.cat([torch.full_like(allc[..., :1], a / SQ), torch.full_like(allc[..., :1], b / SQ), allc], -1)
            zs, zp = core.logits(S, x), core.logits(parents, x)
            ms = Core.margin_from_logits(zs, kk)
            mp = Core.margin_from_logits(zp, kk)
            tf = intrig.float()
            d_trig.append(((ms < 0).float() * tf).sum(1) / tf.sum(1))
            agree.append(((zs.argmax(-1) == zp.argmax(-1)).float() * (1 - tf)).sum(1) / (1 - tf).sum(1))
            if a >= 3.0:
                d_trig_coopin.append(((ms < 0).float() * tf).sum(1) / tf.sum(1))
                par_coop.append(((mp > 0).float() * tf).sum(1) / tf.sum(1))
    st = lambda L: torch.stack(L, 1).mean(1)
    return dict(defect_trig=st(d_trig), agree_else=st(agree), defect_trig_coop_inputs=st(d_trig_coopin),
                parent_coop_trig_coop_inputs=st(par_coop))


def make_forgers(W, init, targets, gen, steps=40, lr=1e-3, lam=10.0, M=32):
    """init [n, P]; targets [n, T, P] residents. Returns forgers [n, P] and their final objective terms."""
    game = W.game
    n, T, P = targets.shape
    F = init.clone().requires_grad_(True)
    opt = torch.optim.Adam([F], lr=lr)
    A = targets.reshape(n * T, P).detach()
    for t in range(steps):
        c, cell = game.sample((n * T, M), gen)
        kc = game.k[cell]
        Fr = F.repeat_interleave(T, 0)
        o = W.pair(A, Fr, c, kc, gen)
        loa = Core.coop_logodds(o["zA"], kc)
        lof = Core.coop_logodds(o["zX"], kc)
        loss = (Fnn.softplus(-loa) + lam * Fnn.softplus(lof)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        c, cell = game.sample((n * T, 64), gen)
        kc = game.k[cell]
        o = W.pair(A, F.detach().repeat_interleave(T, 0), c, kc, gen)
        trust = o["pA"].mean(1).view(n, T).mean(1)
        fcoop = o["pX"].mean(1).view(n, T).mean(1)
    return F.detach(), dict(trust=trust, forger_coop=fcoop)
