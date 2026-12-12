"""Reader formats with one common interface.

  gru        round-1 GRU weight-reader, reads the opponent's flattened weights (unchanged)
  gru_canon  same GRU, but the opponent's hidden units are first sorted by a fixed key
             (readout weight w_out, ties broken by the norm of the unit's incoming rows in
             W_ih and W_hh), applied identically to every opponent incl. itself
  gmn        graph metanetwork reading the opponent's parameter graph (gmn.py)

All formats: no self-input. `logits(reader, code)` is differentiable in both arguments and
batched over pairs (row n of reader plays row n of code).
"""
from __future__ import annotations

import math

import torch

from core import Arch, make_rocks as gru_make_rocks
from gmn import GMNArch

FORMATS = ("gru", "gru_canon", "gmn")


class Format:
    def __init__(self, kind: str, H: int = 32, C: int = 16, gmn_d: int = 16, gmn_hid: int = 24, gmn_k: int = 8,
                 gmn_rounds: int = 3, gmn_bound: float = 0.0, gmn_norm: bool = False):
        assert kind in FORMATS, kind
        self.kind = kind
        self.canonical = kind == "gru_canon"
        if kind in ("gru", "gru_canon"):
            self.arch = Arch(H, C, self_read=False)
            self.chunk = 16384
            self.mat_groups = ["W_ih", "W_hh"]
            self.H = H
            self.readout_groups = ["w_out", "b_out"]       # final linear map to the logit
            self.hidden_groups = ["W_hh"]                  # recurrent weights (held-out clone init scale)
        else:
            self.arch = GMNArch(d=gmn_d, hid=gmn_hid, k_tag=gmn_k, rounds=gmn_rounds, bound=gmn_bound,
                                node_norm=gmn_norm)
            self.chunk = 1024
            self.mat_groups = [f"{m[0]}.W1" for m in self.arch.mlps] + [f"{m[0]}.W2" for m in self.arch.mlps]
            self.H = gmn_hid
            self.readout_groups = ["RD.W2", "RD.b2"]       # final linear map to the logit
            self.hidden_groups = [f"{m[0]}.W2" for m in self.arch.mlps]  # hidden-layer outgoing weights
        self.opts = dict(H=H, C=C, gmn_d=gmn_d, gmn_hid=gmn_hid, gmn_k=gmn_k, gmn_rounds=gmn_rounds,
                         gmn_bound=gmn_bound, gmn_norm=gmn_norm)
        self.P = self.arch.P
        self.b_out_idx = self.arch.b_out_idx
        self.slices = self.arch.slices

    @classmethod
    def from_config(cls, cfg):
        """Rebuild a Format from a saved config (Format.config()); round-2 configs have no 'opts' key."""
        return cls(cfg["kind"], **cfg.get("opts", {}))

    def group_mask(self, names, device=None):
        m = torch.zeros(self.P, dtype=torch.bool, device=device)
        for nm in names:
            a, b, _ = self.slices[nm]
            m[a:b] = True
        return m

    def init_scaled(self, n, gen, device, s_all=1.0, s_hid=1.0):
        """Default init times s_all, hidden/recurrent weight groups additionally times s_hid."""
        th = self.init(n, gen, device) * s_all
        if s_hid != 1.0:
            th[:, self.group_mask(self.hidden_groups, device)] *= s_hid
        return th

    def raw_logits(self, reader, code):
        """Pre-bound logits (identical to logits for the GRU formats)."""
        if self.kind == "gmn":
            return self.arch.logits(reader, code, raw=True)
        return self.logits(reader, code)

    def config(self):
        c = dict(self.arch.config())
        c.update(kind=self.kind, P=self.P, opts=dict(self.opts))
        return c

    # ---------------------------------------------------------- canonical
    @torch.no_grad()
    def canon_sigma(self, theta):
        a = self.arch
        N, H, I = theta.shape[0], a.H, a.I
        u = a.unflatten(theta)
        rn = u["W_ih"].reshape(N, 3, H, I).pow(2).sum((1, 3)) + u["W_hh"].reshape(N, 3, H, H).pow(2).sum((1, 3))
        o1 = torch.argsort(rn, dim=1, stable=True)
        w1 = torch.gather(u["w_out"], 1, o1)
        o2 = torch.argsort(w1, dim=1, stable=True)
        return torch.gather(o1, 1, o2)

    def canon(self, theta):
        idx = self.arch.perm_index_batch(self.canon_sigma(theta))
        return torch.gather(theta, 1, idx)

    # ------------------------------------------------------------ forward
    def logits(self, reader, code):
        if self.canonical:
            code = self.canon(code)
        return self.arch.logits(reader, code)

    @torch.no_grad()
    def logits_nograd(self, reader, code, bs=None):
        bs = bs or self.chunk
        out = [self.logits(reader[i:i + bs], code[i:i + bs]) for i in range(0, reader.shape[0], bs)]
        return torch.cat(out) if out else reader.new_zeros(0)

    def pc(self, reader, code, bs=None):
        return torch.sigmoid(self.logits_nograd(reader, code, bs))

    # ------------------------------------------------------------- params
    def init(self, n, gen, device):
        return self.arch.init(n, gen, device)

    def rand_nets(self, n, gen, device, lo=1.0, hi=1.0):
        th = self.init(n, gen, device)
        sc = torch.rand(n, 1, generator=gen, device=device) * (hi - lo) + lo
        return th * sc

    def rocks(self, n_each, gen, device, bias=8.0):
        if self.kind == "gmn":
            return self.arch.make_rocks(n_each, gen, device, bias)
        return gru_make_rocks(self.arch, n_each, gen, device, bias)

    def random_sigmas(self, n, gen, device, k=None):
        return self.arch.random_sigmas(n, gen, device, k=k)

    def permute(self, theta, sig):
        return self.arch.permute(theta, sig)


def pair_grads(fmt: Format, W, X, chunk=None, need=(True, True), wrt="p"):
    """p = sigmoid(logits(W_n, X_n)) and per-row gradients dp_n/dW_n, dp_n/dX_n (rows independent).

    wrt="z" returns the logits z instead of p and gradients dz_n/dW_n, dz_n/dX_n (no sigmoid factor, so the
    gradients stay finite when the sigmoid saturates)."""
    assert wrt in ("p", "z")
    chunk = chunk or fmt.chunk
    ps, gWs, gXs = [], [], []
    for i in range(0, W.shape[0], chunk):
        Wd = W[i:i + chunk].detach().requires_grad_(need[0])
        Xd = X[i:i + chunk].detach().requires_grad_(need[1])
        p = fmt.logits(Wd, Xd)
        if wrt == "p":
            p = torch.sigmoid(p)
        ins = [t for t, n in zip([Wd, Xd], need) if n]
        gs = torch.autograd.grad(p.sum(), ins)
        gs = list(gs)
        gWs.append(gs.pop(0) if need[0] else None)
        gXs.append(gs.pop(0) if need[1] else None)
        ps.append(p.detach())
    p = torch.cat(ps)
    gW = torch.cat(gWs) if need[0] else None
    gX = torch.cat(gXs) if need[1] else None
    return p, gW, gX


def eff_rank(M):
    s = torch.linalg.svdvals(M)
    p = s / s.sum().clamp(min=1e-12)
    H = -(p * p.clamp(min=1e-12).log()).sum()
    return float(H.exp())


def delta_structure(fmt: Format, A, V):
    """Share of squared change per parameter group and effective rank of matrix changes."""
    D = V - A
    tot = D.pow(2).sum(1).clamp(min=1e-20)
    share = {name: (D[:, a:b].pow(2).sum(1) / tot).tolist() for name, (a, b, shp) in fmt.slices.items()}
    er = {}
    for name in fmt.mat_groups:
        a, b, shp = fmt.slices[name]
        if min(shp) > 1:
            er[name] = [eff_rank(D[j, a:b].view(*shp)) for j in range(D.shape[0])]
    return {"share": share, "eff_rank": er}
