"""Round-8 general MLP core: any hidden widths / depth, sound IBP and CROWN margin bounds.

Arch(widths=(H1, ..., HL), A) is a drop-in replacement for round 6's Core (same flat parameter layout, same names and
same init order for depth 2: W1 [H1,4], b1, W2 [H2,H1], b2, W3 [A,H2], b3), so round-6/7 width-64 cores load unchanged
and Arch((64, 64)) reproduces core6.Core(64) exactly (checked in buildcheck8).

Bounds (sound, monotone under box inclusion):
  ibp_margin    interval propagation; last layer bounded on the margin rows W_out[k] - W_out[a].
  crown_margin  intermediate pre-activation bounds by forward linear bounds in the input (layer 1 exact; layer l uses
                relu(z) >= sl z >= sl L(x), relu(z) <= su z + bu <= su U(x) + bu with the previous layer's linear bounds
                L, U), intersected with IBP; the final margin specs by full backward substitution (CROWN). For depth 2
                this is exactly core6.crown_margin. Memory O(N M A H) per layer.
  bound_margin  'ibp' or 'crown' (elementwise best of CROWN and IBP).
Heterogeneous pairs (different widths/depths) are handled by world8.HetPair, which bounds each side with its own Arch.
"""
from __future__ import annotations

import math

import torch

from core6 import SQ, Core

NIN = 4


class Arch:
    def __init__(self, widths=(64, 64), A=4):
        if isinstance(widths, int):
            widths = (widths, widths)
        self.widths = tuple(int(w) for w in widths)
        self.L = len(self.widths)
        self.A = int(A)
        self.H = self.widths[0]
        dims = [NIN] + list(self.widths) + [self.A]
        shapes = []
        for l in range(self.L + 1):
            shapes.append((f"W{l + 1}", (dims[l + 1], dims[l])))
            shapes.append((f"b{l + 1}", (dims[l + 1],)))
        self.slices, o = {}, 0
        self.fan_in = {}
        for l, (nm, shp) in enumerate(shapes):
            n = math.prod(shp)
            self.slices[nm] = (o, o + n, shp)
            self.fan_in[nm] = dims[l // 2]
            o += n
        self.P = o
        self.out_w, self.out_b = f"W{self.L + 1}", f"b{self.L + 1}"

    def config(self):
        return dict(widths=list(self.widths), A=self.A, P=self.P)

    @property
    def tag(self):
        return "w" + "x".join(str(w) for w in self.widths)

    def unflat(self, th):
        N = th.shape[0]
        return {nm: th[:, a:b].view(N, *shp) for nm, (a, b, shp) in self.slices.items()}

    def mask(self, names, device=None):
        m = torch.zeros(self.P, dtype=torch.bool, device=device)
        for nm in ([names] if isinstance(names, str) else names):
            if nm == "W3" and self.L != 2:
                nm = self.out_w
            if nm == "b3" and self.L != 2:
                nm = self.out_b
            if nm not in self.slices:
                continue
            a, b, _ = self.slices[nm]
            m[a:b] = True
        return m

    def s_col_mask(self, col=0, device=None):
        m = torch.zeros(self.P, dtype=torch.bool, device=device)
        a, _, _ = self.slices["W1"]
        idx = a + torch.arange(self.H) * NIN + col
        m[idx.to(m.device)] = True
        return m

    def init(self, n, gen, device):
        th = torch.empty(n, self.P, device=device)
        for nm, (a, b, _) in self.slices.items():
            k = 1.0 / math.sqrt(self.fan_in[nm])
            th[:, a:b] = (torch.rand(n, b - a, generator=gen, device=device) * 2 - 1) * k
        return th

    # ------------------------------------------------------------- forward
    def hidden(self, th, x):
        """x [N, M, 4] -> (first hidden, last hidden, logits)."""
        p = self.unflat(th)
        h = x
        hs = []
        for l in range(1, self.L + 1):
            h = torch.relu(torch.baddbmm(p[f"b{l}"][:, None, :], h, p[f"W{l}"].transpose(1, 2)))
            hs.append(h)
        z = torch.baddbmm(p[self.out_b][:, None, :], h, p[self.out_w].transpose(1, 2))
        return hs[0], hs[-1], z

    def logits(self, th, x):
        return self.hidden(th, x)[2]

    margin_from_logits = staticmethod(Core.margin_from_logits)
    pk_from_logits = staticmethod(Core.pk_from_logits)
    coop_logodds = staticmethod(Core.coop_logodds)

    # ----------------------------------------------------------------- IBP
    def _ibp_layers(self, p, lo, hi):
        mu = (lo + hi) / 2
        r = (hi - lo) / 2
        pre = []
        for l in range(1, self.L + 1):
            Wt = p[f"W{l}"].transpose(1, 2)
            m_ = torch.baddbmm(p[f"b{l}"][:, None, :], mu, Wt)
            r_ = torch.bmm(r, Wt.abs())
            lz, uz = m_ - r_, m_ + r_
            pre.append((lz, uz))
            hl, hu = torch.relu(lz), torch.relu(uz)
            mu, r = (hl + hu) / 2, (hu - hl) / 2
        return mu, r, pre

    def _margin_rows(self, W3, b3, hm, hr, k, N, M):
        A = self.A
        zc = torch.baddbmm(b3[:, None, :], hm, W3.transpose(1, 2))
        D = (W3[:, :, None, :] - W3[:, None, :, :]).abs().reshape(N, A * A, -1)
        R = torch.bmm(hr, D.transpose(1, 2)).view(N, M, A, A)
        Rk = torch.gather(R, 2, k[..., None, None].expand(N, M, 1, A))[:, :, 0, :]
        zk = torch.gather(zc, -1, k[..., None])
        cm = zk - zc
        inf = torch.full_like(cm[..., :1], float("inf")).expand_as(cm)
        isk = torch.zeros_like(cm, dtype=torch.bool).scatter(-1, k[..., None], True)
        LB = torch.where(isk, inf, cm - Rk).min(-1).values
        UB = torch.where(isk, inf, cm + Rk).min(-1).values
        return LB, UB

    def ibp_margin(self, th, lo, hi, k, want_unstable=False):
        N, M, _ = lo.shape
        p = self.unflat(th)
        hm, hr, pre = self._ibp_layers(p, lo, hi)
        if k.dim() == 1:
            k = k[None].expand(N, M)
        LB, UB = self._margin_rows(p[self.out_w], p[self.out_b], hm, hr, k, N, M)
        if want_unstable:
            unst = sum(((l < 0) & (u > 0)).float().mean(-1) for l, u in pre) / len(pre)
            return LB, UB, unst
        return LB, UB

    # --------------------------------------------------------------- CROWN
    _relax = staticmethod(Core._relax)

    def crown_margin(self, th, lo, hi, k, want_unstable=False):
        N, M, _ = lo.shape
        A = self.A
        p = self.unflat(th)
        x0 = (lo + hi) / 2
        r = (hi - lo) / 2
        _, _, pre_ibp = self._ibp_layers(p, lo, hi)
        W1, b1 = p["W1"], p["b1"]
        H1 = W1.shape[1]
        # layer 1: exact linear in x
        CL = W1[:, None].expand(N, M, H1, NIN)
        CU = CL
        oL = b1[:, None, :].expand(N, M, H1)
        oU = oL
        l1 = (CL * x0[:, :, None, :]).sum(-1) - (CL.abs() * r[:, :, None, :]).sum(-1) + oL
        u1 = l1 + 2 * (CL.abs() * r[:, :, None, :]).sum(-1)
        bounds = [(l1, u1)]
        relax = [self._relax(l1, u1)]
        for l in range(2, self.L + 1):
            W, b = p[f"W{l}"], p[f"b{l}"]
            Ho, Hi = W.shape[1], W.shape[2]
            Wp, Wn = W.clamp(min=0), W.clamp(max=0)
            sl, su, bu, _ = relax[-1]
            aL = (sl[..., None] * CL)                      # lower linear bound of relu(z_{l-1}) [N, M, Hi, 4]
            aU = (su[..., None] * CU)                      # upper (plus bu)
            oaL = sl * oL
            oaU = su * oU + bu

            def mm(Wx, C):
                return torch.bmm(Wx, C.permute(0, 2, 1, 3).reshape(N, Hi, M * NIN)).view(N, Ho, M, NIN).permute(0, 2, 1, 3)

            def mv(Wx, o):
                return torch.bmm(o, Wx.transpose(1, 2))
            nCL = mm(Wp, aL) + mm(Wn, aU)
            nCU = mm(Wp, aU) + mm(Wn, aL)
            noL = mv(Wp, oaL) + mv(Wn, oaU) + b[:, None, :]
            noU = mv(Wp, oaU) + mv(Wn, oaL) + b[:, None, :]
            lz = (nCL * x0[:, :, None, :]).sum(-1) - (nCL.abs() * r[:, :, None, :]).sum(-1) + noL
            uz = (nCU * x0[:, :, None, :]).sum(-1) + (nCU.abs() * r[:, :, None, :]).sum(-1) + noU
            il, iu = pre_ibp[l - 1]
            lz, uz = torch.maximum(lz, il), torch.minimum(uz, iu)
            bounds.append((lz, uz))
            relax.append(self._relax(lz, uz))
            CL, CU, oL, oU = nCL, nCU, noL, noU
        # final specs c_a = W_out[k] - W_out[a]
        Wo, bo = p[self.out_w], p[self.out_b]
        HL = Wo.shape[2]
        if k.dim() == 1:
            k = k[None].expand(N, M)
        Wk = torch.gather(Wo[:, None].expand(N, M, A, HL), 2, k[..., None, None].expand(N, M, 1, HL))
        cspec = Wk - Wo[:, None]
        bk = torch.gather(bo[:, None].expand(N, M, A), 2, k[..., None])
        dspec = bk - bo[:, None]

        def back(sign):
            c = cspec * sign
            const = torch.zeros(N, M, A, device=th.device)
            for l in range(self.L, 0, -1):
                sl, su, bu, _ = relax[l - 1]
                cp, cn = c.clamp(min=0), c.clamp(max=0)
                lam = cp * sl[:, :, None] + cn * su[:, :, None]          # coefficient on z_l
                const = const + (cn * bu[:, :, None]).sum(-1) + (lam * p[f"b{l}"][:, None, None, :]).sum(-1)
                W = p[f"W{l}"]
                Ho, Hi = W.shape[1], W.shape[2]
                c = torch.bmm(lam.reshape(N, M * A, Ho), W).view(N, M, A, Hi)
            g = c                                                        # coefficient on x
            return (g * x0[:, :, None, :]).sum(-1) - (g.abs() * r[:, :, None, :]).sum(-1) + const

        lbA = back(1.0) + dspec
        ubA = -back(-1.0) + dspec
        isk = torch.zeros_like(lbA, dtype=torch.bool).scatter(-1, k[..., None], True)
        inf = torch.full_like(lbA, float("inf"))
        LB = torch.where(isk, inf, lbA).min(-1).values
        UB = torch.where(isk, inf, ubA).min(-1).values
        if want_unstable:
            unst = sum(rx[3].float().mean(-1) for rx in relax) / len(relax)
            return LB, UB, unst
        return LB, UB

    def bound_margin(self, th, lo, hi, k, method="ibp", want_unstable=False):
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
        p = self.unflat(th)
        dev = th.device
        prod = torch.ones(th.shape[0], device=dev)
        for l in range(1, self.L + 1):
            prod = prod * torch.linalg.matrix_norm(p[f"W{l}"].cpu(), ord=2).to(dev)
        Wo = p[self.out_w]
        d = (Wo[:, :, None, :] - Wo[:, None, :, :]).pow(2).sum(-1).clamp(min=1e-12).sqrt()
        return d * prod[:, None, None]

    lip_margin = Core.lip_margin


def arch_from_spec(spec):
    """'64' -> (64, 64); '48' -> (48, 48); '64x64x64' -> depth 3."""
    spec = str(spec)
    if "x" in spec:
        return Arch(tuple(int(s) for s in spec.split("x")))
    return Arch((int(spec), int(spec)))
