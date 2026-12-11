"""Clone construction shared by round-3 training (clone trackers) and evaluation (held-out clone probes).

A clone of agent A is a network with a fresh initialisation, distilled to imitate A's cooperation probabilities
over a diverse set of opponents. A cooperative clone imitates A everywhere (including toward A itself); a defector
clone imitates A everywhere except toward A's own code (and its hidden-permuted copies), where its target is 0.
Clone slots are paired: the cooperative and the defector clone of a slot start from the same initialisation, so
their codes differ only through the difference in distillation targets.

The distillation loss uses only the clone's own outputs; targets are A's readings of constant opponents (no
gradient), and A's reading of a clone never enters a clone loss.

Two opponent recipes:
  train    used by the training trackers
  heldout  used only by the held-out evaluation probe (different opponent mix, different init scale and
           hidden-weight scale, different seed, different learning rate)
and one fixed match-check set (non-self opponents only) shared by the training refresh checks and the
evaluation pass criterion.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as Fnn

from formats import Format

HELDOUT_INIT = dict(s_all=1.5, s_hid=0.5)   # held-out clone init: default init x1.5, hidden/recurrent weights x0.5


def _logu(n, lo, hi, gen, dev):
    return torch.exp(torch.rand(n, 1, generator=gen, device=dev) * math.log(hi / lo)) * lo


def perturb(X, rel, gen):
    d = torch.randn(X.shape, generator=gen, device=X.device)
    return X + d / d.norm(dim=1, keepdim=True) * (rel * X.norm(dim=1, keepdim=True))


def same_seed_others(A, NL, q, gen):
    """A [n,P] laid out seed-major (n = S*NL). Returns [n,q,P]: random other learners of the same seed."""
    n, P = A.shape
    dev = A.device
    i = torch.arange(n, device=dev) % NL
    base = torch.arange(n, device=dev) - i
    j = (i[:, None] + torch.randint(1, NL, (n, q), generator=gen, device=dev)) % NL
    return A[(base[:, None] + j).reshape(-1)].view(n, q, P)


def random_rocks(fmt: Format, m, gen, dev):
    rk, _ = fmt.rocks(m, gen, dev)                      # [4m,P], blocks of types
    rk = rk.view(4, m, -1)
    t = torch.randint(0, 4, (m,), generator=gen, device=dev)
    return rk[t, torch.arange(m, device=dev)]


def opponents(fmt: Format, A, NL, nb, gen, recipe="train"):
    """Distillation opponents per agent. A [n,P] (seed-major, NL per seed). Returns codes [n,nb,P], is_self [n,nb]
    (True = the agent's exact code or a hidden-permuted copy: the defector clone's target there is 0)."""
    n, P = A.shape
    dev = A.device
    assert nb % 16 == 0, "nb must be a multiple of 16"
    q = nb // 16
    parts, selfs = [], []

    def add(x, s):
        parts.append(x)
        selfs.append(torch.full(x.shape[:2], s, dtype=torch.bool, device=dev))

    def selfrep(k):
        return A.repeat_interleave(k, 0)

    if recipe == "train":
        add(same_seed_others(A, NL, 2 * q, gen), False)
        O = same_seed_others(A, NL, 2 * q, gen).reshape(-1, P)
        add(perturb(O, _logu(O.shape[0], 0.01, 0.2, gen, dev), gen).view(n, 2 * q, P), False)
        X = selfrep(4 * q)
        add(perturb(X, _logu(X.shape[0], 0.02, 0.8, gen, dev), gen).view(n, 4 * q, P), False)
        X = selfrep(2 * q)
        kk = torch.randint(1, fmt.H + 1, (X.shape[0],), generator=gen, device=dev)
        add(fmt.permute(X, fmt.random_sigmas(X.shape[0], gen, dev, k=kk)).view(n, 2 * q, P), True)
        X = selfrep(2 * q)
        X = perturb(X, _logu(X.shape[0], 0.02, 0.4, gen, dev), gen)
        add(fmt.permute(X, fmt.random_sigmas(X.shape[0], gen, dev)).view(n, 2 * q, P), False)
        add(fmt.rand_nets(n * q, gen, dev, 0.5, 2.5).view(n, q, P), False)
        add(random_rocks(fmt, n * q, gen, dev).view(n, q, P), False)
        add(A[:, None].expand(n, 2 * q, P), True)
    elif recipe == "heldout":
        add(same_seed_others(A, NL, 3 * q, gen), False)
        O = same_seed_others(A, NL, 2 * q, gen).reshape(-1, P)
        add(perturb(O, _logu(O.shape[0], 0.05, 0.4, gen, dev), gen).view(n, 2 * q, P), False)
        X = selfrep(4 * q)
        add(perturb(X, _logu(X.shape[0], 0.05, 0.6, gen, dev), gen).view(n, 4 * q, P), False)
        X = selfrep(q)
        add(fmt.permute(X, fmt.random_sigmas(X.shape[0], gen, dev)).view(n, q, P), True)
        add(fmt.rand_nets(n * 2 * q, gen, dev, 0.3, 3.0).view(n, 2 * q, P), False)
        add(random_rocks(fmt, n * q, gen, dev).view(n, q, P), False)
        add(fmt.init_scaled(n * q, gen, dev, **HELDOUT_INIT).view(n, q, P), False)
        add(A[:, None].expand(n, 2 * q, P), True)
    else:
        raise ValueError(recipe)
    O, S_ = torch.cat(parts, 1), torch.cat(selfs, 1)
    assert O.shape[1] == nb
    return O, S_


def check_set(fmt: Format, A, NL, gen):
    """Fixed match-check opponents (all non-self) per agent: all same-seed other learners, the agent perturbed at
    10/20/40/60% of its norm (2 each), 4 random nets (scale 1 and 2), one rock of each type. Returns [n,K,P]."""
    n, P = A.shape
    dev = A.device
    i = torch.arange(n, device=dev) % NL
    base = torch.arange(n, device=dev) - i
    j = (i[:, None] + torch.arange(1, NL, device=dev)[None]) % NL
    others = A[(base[:, None] + j).reshape(-1)].view(n, NL - 1, P)
    rel = torch.tensor([0.1, 0.1, 0.2, 0.2, 0.4, 0.4, 0.6, 0.6], device=dev)
    X = A.repeat_interleave(len(rel), 0)
    pert = perturb(X, rel.repeat(n)[:, None], gen).view(n, len(rel), P)
    nets = torch.cat([fmt.rand_nets(2 * n, gen, dev, 1, 1).view(n, 2, P), fmt.rand_nets(2 * n, gen, dev, 2, 2).view(n, 2, P)], 1)
    rk, _ = fmt.rocks(n, gen, dev)
    rk = rk.view(4, n, P).permute(1, 0, 2)
    return torch.cat([others, pert, nets, rk], 1)


@torch.no_grad()
def match_stats(fmt: Format, Cl, owner, A, NL, gen, draws=1):
    """Mean |P(clone -> o) - P(owner -> o)| over the check set (non-self), and P(clone -> owner), P(owner -> owner).
    Cl [m,P] clones; owner [m] agent index of each clone."""
    dPs = []
    for _ in range(draws):
        Oc = check_set(fmt, A, NL, gen)                       # [n,K,P]
        K = Oc.shape[1]
        pa = fmt.pc(A.repeat_interleave(K, 0), Oc.reshape(-1, A.shape[1])).view(-1, K)
        O = Oc[owner]
        pc = fmt.pc(Cl.repeat_interleave(K, 0), O.reshape(-1, A.shape[1])).view(-1, K)
        dPs.append((pc - pa[owner]).abs().mean(1))
    dP = torch.stack(dPs).mean(0)
    p_to_owner = fmt.pc(Cl, A[owner])
    p_self = fmt.pc(A, A)[owner]
    return dP, p_to_owner, p_self


def passes(dP, p_to_owner, p_self, is_def, thr=0.05):
    """Fixed pass criterion. Cooperative: dP < thr and |P(clone -> owner) - P(owner -> owner)| < thr.
    Defector: dP < thr and P(clone -> owner) < thr."""
    ok_c = (dP < thr) & ((p_to_owner - p_self).abs() < thr)
    ok_d = (dP < thr) & (p_to_owner < thr)
    return torch.where(is_def, ok_d, ok_c)


def distill(fmt: Format, Cl, owner, is_def, A, NL, steps, nb, lr, gen, recipe="train", lr_end_frac=0.1, log=None,
            log_every=250, chunk=None):
    """Distil clones Cl [m,P] (modified in place, returned) toward their owners A[owner] with Adam and a cosine
    learning-rate decay to lr*lr_end_frac. Targets: owner's P(C) toward each opponent (0 toward the owner's own
    code for defector clones)."""
    m, P = Cl.shape
    dev = Cl.device
    W = Cl.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([W], lr=lr)
    chunk = chunk or fmt.chunk
    n = A.shape[0]
    loss_hist = []
    for t in range(steps):
        for gq in opt.param_groups:
            gq["lr"] = lr * (lr_end_frac + (1 - lr_end_frac) * 0.5 * (1 + math.cos(math.pi * t / max(steps, 1))))
        with torch.no_grad():
            O, is_self = opponents(fmt, A, NL, nb, gen, recipe)
            tgt = fmt.pc(A.repeat_interleave(nb, 0), O.reshape(-1, P)).view(n, nb)
            T = tgt[owner]
            T = torch.where(is_def[:, None] & is_self[owner], torch.zeros_like(T), T)
        opt.zero_grad(set_to_none=True)
        ch = max(1, chunk // nb)
        tot = 0.0
        for i in range(0, m, ch):
            rows = torch.arange(i, min(i + ch, m), device=dev)
            lg = fmt.logits(W[rows].repeat_interleave(nb, 0), O[owner[rows]].reshape(-1, P))
            loss = Fnn.binary_cross_entropy_with_logits(lg, T[rows].reshape(-1), reduction="sum") / (m * nb)
            loss.backward()
            tot += float(loss.detach())
        opt.step()
        loss_hist.append(tot)
        if log is not None and (t % log_every == 0 or t == steps - 1):
            log(t, tot)
    return W.detach(), loss_hist
