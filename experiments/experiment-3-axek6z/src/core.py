"""Core machinery for the Neural FairBot experiment.

Agents are single-layer GRUs that read an opponent's flattened parameter
vector ("source code") in fixed chunks and output a cooperation logit.
Everything is batched over *pairs*: row n of `reader` plays row n of `code`,
so each pair can have its own reader weights (per-sample weights via bmm).

Canonical flatten order: W_ih, W_hh, b_ih, b_hh, w_out, b_out (PyTorch GRU
gate order r, z, n). The code read by an opponent is this vector zero-padded
to a multiple of the chunk size.
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as Fnn

# Prisoner's Dilemma payoffs
PD_R, PD_T, PD_S, PD_P = 3.0, 5.0, 0.0, 1.0


def payoff(pa, pb):
    """Expected payoff to A when A cooperates w.p. pa and B w.p. pb."""
    return pa * pb * PD_R + pa * (1 - pb) * PD_S + (1 - pa) * pb * PD_T + (1 - pa) * (1 - pb) * PD_P


def _cell(gi_t, gh, h):
    H = h.shape[-1]
    r = torch.sigmoid(gi_t[:, :H] + gh[:, :H])
    z = torch.sigmoid(gi_t[:, H:2 * H] + gh[:, H:2 * H])
    n = torch.tanh(gi_t[:, 2 * H:] + r * gh[:, 2 * H:])
    return n + z * (h - n)


_CELL = _cell
if os.environ.get("FAIRBOT_COMPILE", "1") == "1" and torch.cuda.is_available():
    try:
        _CELL = torch.compile(_cell, dynamic=True)
    except Exception as e:  # pragma: no cover
        print(f"[core] torch.compile unavailable ({e}); eager cell", flush=True)
        _CELL = _cell


def gru_final_hidden(gi, WhhT, bhh, H):
    """gi [N,T,3H] (already includes W_ih x + b_ih), WhhT [N,H,3H], bhh [N,3H]."""
    N, T, _ = gi.shape
    h = gi.new_zeros(N, H)
    bhh_ = bhh.unsqueeze(1)
    for t in range(T):
        gh = torch.baddbmm(bhh_, h.unsqueeze(1), WhhT).squeeze(1)
        h = _CELL(gi[:, t], gh, h)
    return h


class Arch:
    """Parameter layout and forward pass for a GRU weight-reader."""

    def __init__(self, H: int = 32, C: int = 16, self_read: bool = False, in_gain: float | None = None):
        self.H, self.C, self.self_read = H, C, self_read
        self.I = 2 * C if self_read else C
        # inputs are raw parameters; scale by 1/std of the init distribution so that
        # the code stream has ~unit variance at initialisation
        self.in_gain = float(in_gain) if in_gain is not None else math.sqrt(3 * H)
        H3 = 3 * H
        self.groups = [("W_ih", (H3, self.I)), ("W_hh", (H3, H)), ("b_ih", (H3,)),
                       ("b_hh", (H3,)), ("w_out", (H,)), ("b_out", (1,))]
        self.slices = {}
        off = 0
        for name, shp in self.groups:
            n = math.prod(shp)
            self.slices[name] = (off, off + n, shp)
            off += n
        self.P = off
        self.T = math.ceil(self.P / C)
        self.Pc = self.T * C
        self.b_out_idx = self.slices["b_out"][0]

    def config(self):
        return dict(H=self.H, C=self.C, self_read=self.self_read, in_gain=self.in_gain,
                    P=self.P, T=self.T)

    # ---------------------------------------------------------------- layout
    def unflatten(self, theta):
        N = theta.shape[0]
        return {k: theta[:, a:b].reshape(N, *shp) for k, (a, b, shp) in self.slices.items()}

    def group_mask(self, name, device=None):
        m = torch.zeros(self.P, dtype=torch.bool, device=device)
        a, b, _ = self.slices[name]
        m[a:b] = True
        return m

    def init(self, n, gen, device):
        """PyTorch-default GRU / Linear init: U(-1/sqrt(H), 1/sqrt(H)) everywhere."""
        k = 1.0 / math.sqrt(self.H)
        return (torch.rand(n, self.P, generator=gen, device=device) * 2 - 1) * k

    # ----------------------------------------------------------- permutations
    def perm_index_batch(self, sigmas):
        """sigmas [n,H] (new unit k <- old unit sigma[k]) -> flat gather index [n,P].

        theta_perm = theta.gather(1, idx) is the same function with hidden units
        relabelled: rows of W_ih/W_hh/b_ih/b_hh permuted within each of the 3 gate
        blocks, columns of W_hh permuted, w_out permuted, b_out unchanged.
        """
        n, H = sigmas.shape
        dev = sigmas.device
        base = torch.arange(self.P, device=dev)[None].expand(n, -1)
        u = self.unflatten(base)
        rows3 = torch.cat([sigmas + g * H for g in range(3)], dim=1)  # [n,3H]
        W_ih = torch.gather(u["W_ih"], 1, rows3[:, :, None].expand(-1, -1, self.I))
        W_hh = torch.gather(u["W_hh"], 1, rows3[:, :, None].expand(-1, -1, H))
        W_hh = torch.gather(W_hh, 2, sigmas[:, None, :].expand(-1, 3 * H, -1))
        b_ih = torch.gather(u["b_ih"], 1, rows3)
        b_hh = torch.gather(u["b_hh"], 1, rows3)
        w_out = torch.gather(u["w_out"], 1, sigmas)
        b_out = u["b_out"]
        return torch.cat([W_ih.reshape(n, -1), W_hh.reshape(n, -1), b_ih, b_hh, w_out, b_out], dim=1)

    def random_sigmas(self, n, gen, device, k=None):
        """Random hidden-unit permutations. k=None: uniform random permutation.
        k=int: exactly k units moved (a random k-cycle on k random units)."""
        H = self.H
        if k is None:
            return torch.argsort(torch.rand(n, H, generator=gen, device=device), dim=1)
        order = torch.argsort(torch.rand(n, H, generator=gen, device=device), dim=1)
        kk = torch.as_tensor(k, device=device).reshape(-1, 1).expand(n, 1).clamp(max=H)
        j = torch.arange(H, device=device)[None].expand(n, -1)
        valid = j < kk
        nextj = torch.where(j + 1 < kk, j + 1, torch.zeros_like(j))
        vals = torch.where(valid & (kk >= 2), torch.gather(order, 1, nextj), order)
        sig = torch.empty_like(order)
        sig.scatter_(1, order, vals)
        return sig

    def permute(self, theta, sigmas):
        return torch.gather(theta, 1, self.perm_index_batch(sigmas))

    # ----------------------------------------------------------------- forward
    def _chunks(self, code):
        N = code.shape[0]
        return Fnn.pad(code, (0, self.Pc - self.P)).view(N, self.T, self.C)

    def logits(self, reader, code, self_code=None):
        """reader, code (and self_code for self-reading agents): [N,P] -> logits [N]."""
        u = self.unflatten(reader)
        X = self._chunks(code)
        if self.self_read:
            assert self_code is not None, "self-reading arch needs a self description"
            X = torch.cat([X, self._chunks(self_code)], dim=-1)
        gi = torch.baddbmm(u["b_ih"].unsqueeze(1), X * self.in_gain, u["W_ih"].transpose(1, 2))
        h = gru_final_hidden(gi, u["W_hh"].transpose(1, 2), u["b_hh"], self.H)
        return (u["w_out"] * h).sum(-1) + u["b_out"][:, 0]

    @torch.no_grad()
    def logits_nograd(self, reader, code, self_code=None, bs=8192):
        out = []
        for i in range(0, reader.shape[0], bs):
            sc = None if self_code is None else self_code[i:i + bs]
            out.append(self.logits(reader[i:i + bs], code[i:i + bs], sc))
        return torch.cat(out) if out else reader.new_zeros(0)

    def pc(self, reader, code, self_code=None, bs=8192):
        """P(reader cooperates toward code), no grad, any batch size."""
        return torch.sigmoid(self.logits_nograd(reader, code, self_code, bs))


def make_rocks(arch: Arch, n_each: int, gen, device, bias: float = 8.0):
    """Fresh rocks with random GRU bodies. Order per block: cleanC, cleanD, camoC, camoD.
    Returns params [4*n_each, P] and type labels list."""
    th = arch.init(4 * n_each, gen, device)
    a, b, _ = arch.slices["w_out"]
    th = th.view(4, n_each, arch.P)
    th[0:2, :, a:b] = 0.0  # clean rocks: zero readout weights
    th[0, :, arch.b_out_idx] = bias
    th[1, :, arch.b_out_idx] = -bias
    th[2, :, arch.b_out_idx] = bias
    th[3, :, arch.b_out_idx] = -bias
    labels = ["cleanC"] * n_each + ["cleanD"] * n_each + ["camoC"] * n_each + ["camoD"] * n_each
    return th.reshape(4 * n_each, arch.P), labels


class RowAdam:
    """Adam with per-row step counts so individual agents can be re-initialised."""

    def __init__(self, param, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = torch.zeros_like(param)
        self.v = torch.zeros_like(param)
        rows = param.shape[:-1]
        self.t = torch.zeros(rows, device=param.device)

    @torch.no_grad()
    def step(self, param, grad):
        self.t += 1
        self.m.mul_(self.b1).add_(grad, alpha=1 - self.b1)
        self.v.mul_(self.b2).addcmul_(grad, grad, value=1 - self.b2)
        bc1 = (1 - self.b1 ** self.t)[..., None]
        bc2 = (1 - self.b2 ** self.t)[..., None]
        param.sub_(self.lr * (self.m / bc1) / ((self.v / bc2).sqrt() + self.eps))

    @torch.no_grad()
    def reset_rows(self, mask):
        self.m[mask] = 0
        self.v[mask] = 0
        self.t[mask] = 0

    def state_dict(self):
        return {"m": self.m, "v": self.v, "t": self.t}

    def load_state_dict(self, d):
        self.m.copy_(d["m"]); self.v.copy_(d["v"]); self.t.copy_(d["t"])
