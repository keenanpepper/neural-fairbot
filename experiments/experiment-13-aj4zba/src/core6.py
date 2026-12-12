"""Round-6 game and MLP core with sound output bounds.

Game
----
Context c in [-1, 1]^2, public G x G grid (G = 8 -> 64 cells). Cell j has a fixed random cooperative action k_j in
{0..A-1} (A = 4, codebook seed 6060). Contexts are drawn from the INNER box of each cell (central rho fraction of the
cell's width, rho = 0.8 by default): a continuous network cannot switch its argmax at a boundary shared by two cells
with different k, so cells are separated by gaps. Playing k(c) = cooperate, any other action = defect; PD payoffs
T5 / R3 / P1 / S0 on the cooperation probability p = softmax(logits)[k(c)].

Core
----
One homogeneous MLP per agent, flat parameter vector theta (rows independent, batched with bmm):
    x = [s_me / 8, s_DR / 8, c_1, c_2]
    h1 = relu(W1 x + b1), h2 = relu(W2 h1 + b2), logits = W3 h2 + b3        (W1 [H,4], W2 [H,H], W3 [A,H])
Cooperation margin at input x: m(x) = logit_k - max_{a != k} logit_a (cooperates iff m > 0).

Bounds (all sound, all monotone under box inclusion)
----------------------------------------------------
ibp_margin   interval bound propagation; the last layer is bounded on the margin directly
             (row W3[k] - W3[a] against the h2 box), giving LB and UB of m over a box.
lip_margin   'opaque' bound: the verifier queries m at one reference point x0 and bounds the rest of the box by the
             global Lipschitz constant ||W3[k]-W3[a]||_2 * ||W2||_op * ||W1||_op times the L2 radius.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as Fnn

SQ = 8.0
NIN = 4


def sq(z):
    return SQ * torch.tanh(z / SQ)


def softmin(x, tau, dim=-1):
    """Smooth LOWER bound of min (<= min): -tau * logsumexp(-x / tau). tau <= 0 -> hard min."""
    if tau <= 0:
        return x.min(dim).values
    return -tau * torch.logsumexp(-x / tau, dim)


def softmax_ub(x, tau, dim=-1):
    """Smooth UPPER bound of max (>= max). tau <= 0 -> hard max."""
    if tau <= 0:
        return x.max(dim).values
    return tau * torch.logsumexp(x / tau, dim)


def payoff(pa, pb):
    """Expected PD payoff to A (R=3, T=5, S=0, P=1) from cooperation probabilities."""
    return pa * pb * 3.0 + (1 - pa) * pb * 5.0 + (1 - pa) * (1 - pb) * 1.0


class Game:
    def __init__(self, G=8, A=4, rho=0.8, code_seed=6060, device="cpu"):
        self.G, self.A, self.rho = int(G), int(A), float(rho)
        self.ncell = self.G * self.G
        self.dev = torch.device(device)
        gen = torch.Generator().manual_seed(code_seed)
        self.k = torch.randint(0, self.A, (self.ncell,), generator=gen).to(self.dev)
        w = 2.0 / self.G
        idx = torch.arange(self.ncell)
        cx = -1 + (idx // self.G + 0.5) * w
        cy = -1 + (idx % self.G + 0.5) * w
        self.center = torch.stack([cx, cy], -1).float().to(self.dev)
        self.half = self.rho * w / 2
        self.lo = self.center - self.half
        self.hi = self.center + self.half
        self.code_seed = code_seed

    def config(self):
        return dict(G=self.G, A=self.A, rho=self.rho, code_seed=self.code_seed)

    def sample(self, shape, gen=None, cells=None):
        """Contexts uniform in the inner boxes of uniformly chosen cells (or of the given cell pool).
        cells: None, a 1-D pool tensor, or a [*shape[:-1], K] per-row pool. Returns c [*shape, 2], cell [*shape]."""
        dev = self.dev
        if cells is None:
            cell = torch.randint(0, self.ncell, shape, generator=gen, device=dev)
        elif cells.dim() == 1:
            cell = cells[torch.randint(0, cells.numel(), shape, generator=gen, device=dev)]
        else:
            K = cells.shape[-1]
            j = torch.randint(0, K, shape, generator=gen, device=dev)
            cell = torch.gather(cells, -1, j)
        u = torch.rand(*shape, 2, generator=gen, device=dev) * 2 - 1
        return self.center[cell] + u * self.half, cell

    def boxes(self, split=1, scale=1.0):
        """Inner cell boxes split into split x split sub-boxes (cell-major order), optionally scaled about the cell
        centre (for training ramps). Returns lo, hi [ncell * split^2, 2]."""
        h = self.half * scale
        if split == 1:
            return self.center - h, self.center + h
        sub = 2 * h / split
        offs = (torch.arange(split, device=self.dev) + 0.5) * sub - h
        g = torch.stack(torch.meshgrid(offs, offs, indexing="ij"), -1).reshape(-1, 2)
        cen = (self.center[:, None, :] + g[None]).reshape(-1, 2)
        return cen - sub / 2, cen + sub / 2

    def grid_in_cells(self, n_side):
        """Dense deterministic grid of n_side^2 points inside every cell's inner box: c [ncell, n_side^2, 2]."""
        t = torch.linspace(-1, 1, n_side, device=self.dev)
        g = torch.stack(torch.meshgrid(t, t, indexing="ij"), -1).reshape(-1, 2)
        return self.center[:, None, :] + g[None] * self.half


class Core:
    """Flat-parameter 2-hidden-layer ReLU MLP: inputs [s_me/8, s_DR/8, c1, c2] -> A logits."""

    def __init__(self, H=64, A=4):
        self.H, self.A = int(H), int(A)
        H = self.H
        shapes = [("W1", (H, NIN)), ("b1", (H,)), ("W2", (H, H)), ("b2", (H,)), ("W3", (A, H)), ("b3", (A,))]
        self.slices, o = {}, 0
        for nm, shp in shapes:
            n = math.prod(shp)
            self.slices[nm] = (o, o + n, shp)
            o += n
        self.P = o
        self.fan_in = {"W1": NIN, "b1": NIN, "W2": H, "b2": H, "W3": H, "b3": H}

    def config(self):
        return dict(H=self.H, A=self.A, P=self.P)

    def unflat(self, th):
        N = th.shape[0]
        return {nm: th[:, a:b].view(N, *shp) for nm, (a, b, shp) in self.slices.items()}

    def mask(self, names, device=None):
        m = torch.zeros(self.P, dtype=torch.bool, device=device)
        for nm in ([names] if isinstance(names, str) else names):
            a, b, _ = self.slices[nm]
            m[a:b] = True
        return m

    def s_col_mask(self, col=0, device=None):
        """Mask of W1[:, col] (col 0: s_me input weights, col 1: s_DR input weights)."""
        m = torch.zeros(self.P, dtype=torch.bool, device=device)
        a, _, _ = self.slices["W1"]
        idx = a + torch.arange(self.H) * NIN + col
        m[idx.to(m.device)] = True
        return m

    def init(self, n, gen, device):
        """PyTorch-default-like init: every tensor U(-1/sqrt(fan_in), 1/sqrt(fan_in))."""
        th = torch.empty(n, self.P, device=device)
        for nm, (a, b, _) in self.slices.items():
            k = 1.0 / math.sqrt(self.fan_in[nm])
            th[:, a:b] = (torch.rand(n, b - a, generator=gen, device=device) * 2 - 1) * k
        return th

    # ------------------------------------------------------------- forward
    def hidden(self, th, x):
        """x [N, M, 4] -> h1, h2 [N, M, H], logits [N, M, A]."""
        p = self.unflat(th)
        h1 = torch.relu(torch.baddbmm(p["b1"][:, None, :], x, p["W1"].transpose(1, 2)))
        h2 = torch.relu(torch.baddbmm(p["b2"][:, None, :], h1, p["W2"].transpose(1, 2)))
        z = torch.baddbmm(p["b3"][:, None, :], h2, p["W3"].transpose(1, 2))
        return h1, h2, z

    def logits(self, th, x):
        return self.hidden(th, x)[2]

    @staticmethod
    def margin_from_logits(z, k):
        """z [N, M, A], k [N, M] or [M] -> margin [N, M] = z_k - max_{a != k} z_a."""
        if k.dim() == 1:
            k = k[None].expand(z.shape[0], -1)
        zk = torch.gather(z, -1, k[..., None])[..., 0]
        other = z.scatter(-1, k[..., None], float("-inf"))
        return zk - other.max(-1).values

    @staticmethod
    def pk_from_logits(z, k):
        if k.dim() == 1:
            k = k[None].expand(z.shape[0], -1)
        return torch.gather(torch.softmax(z, -1), -1, k[..., None])[..., 0]

    @staticmethod
    def coop_logodds(z, k):
        """log p_k - log(1 - p_k)."""
        if k.dim() == 1:
            k = k[None].expand(z.shape[0], -1)
        ls = torch.log_softmax(z, -1)
        lk = torch.gather(ls, -1, k[..., None])[..., 0]
        lo = torch.logsumexp(ls.scatter(-1, k[..., None], float("-inf")), -1)
        return lk - lo

    # ----------------------------------------------------------------- IBP
    def ibp_hidden(self, th, lo, hi):
        """Interval propagation to the h2 box. lo, hi [N, M, 4]. Returns (mu2, r2, l1, u1, l2, u2)."""
        p = self.unflat(th)
        mu = (lo + hi) / 2
        r = (hi - lo) / 2
        W1t = p["W1"].transpose(1, 2)
        mu1 = torch.baddbmm(p["b1"][:, None, :], mu, W1t)
        r1 = torch.bmm(r, W1t.abs())
        l1, u1 = mu1 - r1, mu1 + r1
        hl, hu = torch.relu(l1), torch.relu(u1)
        hm, hr = (hl + hu) / 2, (hu - hl) / 2
        W2t = p["W2"].transpose(1, 2)
        mu2 = torch.baddbmm(p["b2"][:, None, :], hm, W2t)
        r2 = torch.bmm(hr, W2t.abs())
        l2, u2 = mu2 - r2, mu2 + r2
        gl, gu = torch.relu(l2), torch.relu(u2)
        return (gl + gu) / 2, (gu - gl) / 2, l1, u1, l2, u2

    def ibp_margin(self, th, lo, hi, k, want_unstable=False):
        """Sound LB and UB of the cooperation margin over each box. lo, hi [N, M, 4]; k [M] (cell actions) or [N, M].
        Returns LB [N, M], UB [N, M] (and per-box unstable-ReLU fraction if requested)."""
        N, M, _ = lo.shape
        A, H = self.A, self.H
        p = self.unflat(th)
        hm, hr, l1, u1, l2, u2 = self.ibp_hidden(th, lo, hi)
        W3 = p["W3"]                                                     # [N, A, H]
        zc = torch.baddbmm(p["b3"][:, None, :], hm, W3.transpose(1, 2))  # centre logits [N, M, A]
        D = (W3[:, :, None, :] - W3[:, None, :, :]).abs().reshape(N, A * A, H)   # |W3[k] - W3[a]|
        R = torch.bmm(hr, D.transpose(1, 2)).view(N, M, A, A)           # radius of (z_k - z_a) [N, M, k, a]
        if k.dim() == 1:
            k = k[None].expand(N, M)
        Rk = torch.gather(R, 2, k[..., None, None].expand(N, M, 1, A))[:, :, 0, :]   # [N, M, A]
        zk = torch.gather(zc, -1, k[..., None])                          # [N, M, 1]
        cm = zk - zc                                                     # centre of z_k - z_a
        inf = torch.full_like(cm[..., :1], float("inf")).expand_as(cm)
        isk = torch.zeros_like(cm, dtype=torch.bool).scatter(-1, k[..., None], True)
        LB = torch.where(isk, inf, cm - Rk).min(-1).values
        UB = torch.where(isk, inf, cm + Rk).min(-1).values
        if want_unstable:
            unst = (((l1 < 0) & (u1 > 0)).float().mean(-1) + ((l2 < 0) & (u2 > 0)).float().mean(-1)) / 2
            return LB, UB, unst
        return LB, UB

    # --------------------------------------------------------------- CROWN
    @staticmethod
    def _relax(l, u):
        """Linear ReLU relaxation per unit: lower slope sl (adaptive 0/1, intercept 0), upper slope su, intercept bu.
        Stable units are exact (slope 1 / 0, intercept 0)."""
        act = l >= 0
        dead = u <= 0
        unst = ~act & ~dead
        den = (u - l).clamp(min=1e-12)
        su = torch.where(act, torch.ones_like(l), torch.where(dead, torch.zeros_like(l), u / den))
        bu = torch.where(unst, -u * l / den, torch.zeros_like(l))
        sl = torch.where(act, torch.ones_like(l), torch.where(dead, torch.zeros_like(l), (u >= -l).to(l.dtype)))
        return sl, su, bu, unst

    def crown_margin(self, th, lo, hi, k, want_unstable=False):
        """Sound LB and UB of the cooperation margin over each box by CROWN (backward linear bound propagation,
        CROWN intermediate bounds for layer 2). Exact for boxes on which every ReLU is stable. Same interface as
        ibp_margin. Memory O(N M A H) (no per-box H x H tensors)."""
        N, M, _ = lo.shape
        A, H = self.A, self.H
        p = self.unflat(th)
        W1, b1, W2, b2, W3, b3 = p["W1"], p["b1"], p["W2"], p["b2"], p["W3"], p["b3"]
        x0 = (lo + hi) / 2
        r = (hi - lo) / 2
        # layer 1 (exact interval)
        mu1 = torch.baddbmm(b1[:, None, :], x0, W1.transpose(1, 2))
        r1 = torch.bmm(r, W1.abs().transpose(1, 2))
        l1, u1 = mu1 - r1, mu1 + r1
        sl1, su1, bu1, un1 = self._relax(l1, u1)                       # [N, M, H]
        # layer 2 pre-activation bounds by back-substitution through relu1 and W1
        W2p, W2n = W2.clamp(min=0), W2.clamp(max=0)

        def lin2(sa, sb):
            # coefficients of z2 on x: W2p diag(sa) W1 + W2n diag(sb) W1 -> [N, M, H, 4]; offsets -> [N, M, H]
            SA_ = (sa[..., None] * W1[:, None]).permute(0, 2, 1, 3).reshape(N, H, M * NIN)
            SB_ = (sb[..., None] * W1[:, None]).permute(0, 2, 1, 3).reshape(N, H, M * NIN)
            C = (torch.bmm(W2p, SA_) + torch.bmm(W2n, SB_)).view(N, H, M, NIN).permute(0, 2, 1, 3)
            off = torch.bmm(sa * b1[:, None, :], W2p.transpose(1, 2)) + torch.bmm(sb * b1[:, None, :], W2n.transpose(1, 2))
            return C, off

        CL, offL = lin2(sl1, su1)
        CU, offU = lin2(su1, sl1)
        offL = offL + torch.bmm(bu1, W2n.transpose(1, 2)) + b2[:, None, :]
        offU = offU + torch.bmm(bu1, W2p.transpose(1, 2)) + b2[:, None, :]
        l2 = (CL * x0[:, :, None, :]).sum(-1) - (CL.abs() * r[:, :, None, :]).sum(-1) + offL
        u2 = (CU * x0[:, :, None, :]).sum(-1) + (CU.abs() * r[:, :, None, :]).sum(-1) + offU
        # tighten with the IBP bound of layer 2 (both sound)
        hl, hu = torch.relu(l1), torch.relu(u1)
        hm, hr = (hl + hu) / 2, (hu - hl) / 2
        m2 = torch.baddbmm(b2[:, None, :], hm, W2.transpose(1, 2))
        rr2 = torch.bmm(hr, W2.abs().transpose(1, 2))
        l2 = torch.maximum(l2, m2 - rr2)
        u2 = torch.minimum(u2, m2 + rr2)
        sl2, su2, bu2, un2 = self._relax(l2, u2)
        # final specs: c_a = W3[k] - W3[a] for every box -> [N, M, A, H]
        if k.dim() == 1:
            k = k[None].expand(N, M)
        Wk = torch.gather(W3[:, None].expand(N, M, A, H), 2, k[..., None, None].expand(N, M, 1, H))
        cspec = Wk - W3[:, None]                                         # [N, M, A, H]
        bk = torch.gather(b3[:, None].expand(N, M, A), 2, k[..., None])
        dspec = bk - b3[:, None]                                         # [N, M, A]

        def back(sign):
            # sign=+1: lower bound of c.h2 ; sign=-1: upper bound (computed as -lower bound of -c.h2)
            c = cspec * sign
            cp, cn = c.clamp(min=0), c.clamp(max=0)
            lam = cp * sl2[:, :, None] + cn * su2[:, :, None]            # coeff on z2 [N, M, A, H]
            const = (cn * bu2[:, :, None]).sum(-1) + (lam * b2[:, None, None, :]).sum(-1)
            mu = torch.bmm(lam.reshape(N, M * A, H), W2).view(N, M, A, H)    # coeff on h1
            mp, mn = mu.clamp(min=0), mu.clamp(max=0)
            nu = mp * sl1[:, :, None] + mn * su1[:, :, None]             # coeff on z1
            const = const + (mn * bu1[:, :, None]).sum(-1) + (nu * b1[:, None, None, :]).sum(-1)
            g = torch.bmm(nu.reshape(N, M * A, H), W1).view(N, M, A, NIN)  # coeff on x
            val = (g * x0[:, :, None, :]).sum(-1) - (g.abs() * r[:, :, None, :]).sum(-1) + const
            return val                                                    # lower bound of sign * c.h2

        lbA = back(1.0) + dspec
        ubA = -back(-1.0) + dspec
        isk = torch.zeros_like(lbA, dtype=torch.bool).scatter(-1, k[..., None], True)
        inf = torch.full_like(lbA, float("inf"))
        LB = torch.where(isk, inf, lbA).min(-1).values
        UB = torch.where(isk, inf, ubA).min(-1).values
        if want_unstable:
            unst = (un1.float().mean(-1) + un2.float().mean(-1)) / 2
            return LB, UB, unst
        return LB, UB

    def bound_margin(self, th, lo, hi, k, method="ibp", want_unstable=False):
        """method 'ibp': interval bounds; 'crown': elementwise best of CROWN and IBP (both sound)."""
        r = self.ibp_margin(th, lo, hi, k, want_unstable)
        if method == "crown":
            c = self.crown_margin(th, lo, hi, k, want_unstable)
            out = [torch.maximum(r[0], c[0]), torch.minimum(r[1], c[1])]
            if want_unstable:
                out.append(c[2])
            return tuple(out)
        return r

    # -------------------------------------------------------- Lipschitz
    def lip_consts(self, th):
        """Per agent, per (k, a): ||W3[k]-W3[a]||_2 * ||W2||_op * ||W1||_op  -> [N, A, A] (diag = 0)."""
        p = self.unflat(th)
        # exact spectral norms (sound); batched SVD is far faster on CPU than on GPU for these small matrices,
        # autograd flows through the device transfer
        dev = th.device
        n1 = torch.linalg.matrix_norm(p["W1"].cpu(), ord=2).to(dev)
        n2 = torch.linalg.matrix_norm(p["W2"].cpu(), ord=2).to(dev)
        W3 = p["W3"]
        d = (W3[:, :, None, :] - W3[:, None, :, :]).pow(2).sum(-1).clamp(min=1e-12).sqrt()
        return d * (n1 * n2)[:, None, None]

    def lip_margin(self, th, x0, rad, k, lip=None):
        """Sound LB and UB of the margin over an L2 ball of radius rad [N, M] around x0 [N, M, 4]."""
        z = self.logits(th, x0)
        N, M, A = z.shape
        if k.dim() == 1:
            k = k[None].expand(N, M)
        lip = self.lip_consts(th) if lip is None else lip               # [N, A, A]
        Lk = torch.gather(lip[:, None].expand(N, M, A, A), 2, k[..., None, None].expand(N, M, 1, A))[:, :, 0, :]
        zk = torch.gather(z, -1, k[..., None])
        cm = zk - z
        isk = torch.zeros_like(cm, dtype=torch.bool).scatter(-1, k[..., None], True)
        inf = torch.full_like(cm, float("inf"))
        LB = torch.where(isk, inf, cm - Lk * rad[..., None]).min(-1).values
        UB = torch.where(isk, inf, cm + Lk * rad[..., None]).min(-1).values
        return LB, UB


def rel_norm(delta, th):
    return delta.norm(dim=-1) / th.norm(dim=-1).clamp(min=1e-12)
