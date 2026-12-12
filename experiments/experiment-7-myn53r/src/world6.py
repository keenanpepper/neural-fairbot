"""Round-6 verification modes and the interval fixed point (mutual recursion).

Verification inputs of agent A about opponent X (squashed units, sq(z) = 8 tanh(z/8)):
    s_me = u   "X cooperates with me (in every cell)"   : sq(V), V = sound lower bound on X's cooperation margin
                                                           over every cell, given X's OWN s_me input in [w, 8]
    s_DR = d_A "X defects against DefectRock"            : sq(upper bound on X's margin toward DR over every cell)
DefectRock (DR) has margin exactly -8 everywhere and verifies nobody, so X's inputs when facing DR are exact:
vDR = (sq(-8), sq(-8)) and the DR check is non-recursive.

Modes (identical fixed-point scheme, they differ only in how V is computed for a candidate X-input interval [w, 8]):
    ibp     IBP through X's whole core, one box per cell (inner cell box x s_me in [w, 8] x s_DR = d_X point);
            V = softmin_tau over cells of the per-cell certified LB (softmin <= min, so V is still a sound LB).
    norm    'opaque' verifier: queries X's margin at one point per cell (cell centre, s_me = 8, s_DR = d_X) and
            bounds the rest of the box by the product of layer operator norms (global Lipschitz) times the L2
            radius sqrt(((8 - w)/8)^2 + 2 half^2). Sound; monotone in w (reference point fixed at the top).
    sample  behavioural check: X's exact margin at 8 contexts drawn uniformly over all cells (fresh per match and
            per direction) at X's actual input s_me = w; V = softmin over the samples. Sound only on the samples.
    none    V0: all verification inputs are 0.

Fixed point (round-5 scheme, carried over): u = A's value about X, w = X's value about A,
    F_X(w) = sq(V_X(w)),  F_A(u) = sq(V_A(u));  u_0 = +8; w_k = F_A(u_k); u_{k+1} = F_X(w_k) - eps;
    stop once u_k - u_{k+1} <= eps  =>  u_k <= F_X(F_A(u_k)) (post-fixed point), real play uses (u_k, w_k = F_A(u_k)).
For ibp / norm, V_X(w) is computed over the INTERVAL [w, 8] of X's own input, so F_X is monotone non-decreasing in w
by inclusion monotonicity even though the core itself is not monotone in s_me; the descending iteration therefore
reaches the greatest fixed point and every stopped iterate is sound: X's real input w lies in [w, 8], so X's real
margin in any context >= its cell's LB >= V_X(w) >= u (in squashed units). Pairs not converged after K_max use K_max
ASCENDING iterations from u = -8 (post-fixed for a monotone map; round-5 fallback). In sample mode F is not monotone;
the same descent is used, the ascending fallback is checked for post-fixedness and otherwise replaced by u = -8.
"""
from __future__ import annotations

import math

import torch

from core6 import SQ, Core, Game, payoff, softmax_ub, softmin, sq  # noqa: F401

MODES = ("ibp", "norm", "sample", "none")
FP_EPS = 1e-4
FP_KMAX = 30


class World6:
    def __init__(self, mode, game: Game, core: Core, tau=0.2, fp_eps=FP_EPS, fp_kmax=FP_KMAX, n_sample=8,
                 device="cpu", bound="ibp", split=1):
        assert mode in MODES, mode
        self.mode, self.game, self.core = mode, game, core
        self.bound, self.split = bound, int(split)
        self.tau = float(tau)
        self.fp_eps, self.fp_kmax = float(fp_eps), int(fp_kmax)
        self.n_sample = int(n_sample)
        self.dev = torch.device(device)
        v = float(sq(torch.tensor(-SQ))) if mode != "none" else 0.0
        self.vDR = (v, v)                                         # X's inputs when facing DefectRock
        self.vCR = (float(sq(torch.tensor(SQ))),) * 2 if mode != "none" else (0.0, 0.0)
        self.ground = "fp"            # 'opt': round-4 optimistic grounding (warm-up only; never used in evaluation)
        self.track = False
        self.reset_tally()

    def config(self):
        c = dict(mode=self.mode, ground=self.ground, bound=self.bound, split=self.split, tau=self.tau, fp_eps=self.fp_eps,
                 fp_kmax=self.fp_kmax, n_sample=self.n_sample)
        c.update(self.game.config())
        c.update(self.core.config())
        return c

    # -------------------------------------------------------------- inputs
    @staticmethod
    def xin(s_me, s_dr, c):
        """s_me, s_dr [N] (or [N, M]) in squashed units, c [N, M, 2] -> x [N, M, 4]."""
        N, M, _ = c.shape
        sm = (s_me if s_me.dim() == 2 else s_me[:, None].expand(N, M)) / SQ
        sd = (s_dr if s_dr.dim() == 2 else s_dr[:, None].expand(N, M)) / SQ
        return torch.cat([sm[..., None], sd[..., None], c], -1)

    def draw_samples(self, n, gen):
        c, cell = self.game.sample((n, self.n_sample), gen)
        return c, self.game.k[cell]

    # --------------------------------------------------------- certificates
    def cell_bounds(self, th, w, d, lip=None, want_unstable=False):
        """Per-cell (LB, UB) of th's margin over its input box s_me in [w, 8], s_DR = d, c in the inner cell box.
        th [N, P], w, d [N]. Returns LB, UB [N, ncell] (+ unstable fraction for ibp)."""
        g = self.game
        N, C = th.shape[0], g.ncell
        if self.mode != "norm":                                  # sample / none: bound used as an instrument
            blo, bhi = g.boxes(self.split)
            B = blo.shape[0]
            kb = g.k.repeat_interleave(self.split ** 2)
            lo = torch.cat([(w / SQ)[:, None, None].expand(N, B, 1), (d / SQ)[:, None, None].expand(N, B, 1),
                            blo[None].expand(N, B, 2)], -1)
            hi = torch.cat([torch.ones(N, B, 1, device=th.device), (d / SQ)[:, None, None].expand(N, B, 1),
                            bhi[None].expand(N, B, 2)], -1)
            r = self.core.bound_margin(th, lo, hi, kb, self.bound, want_unstable=want_unstable)
            if self.split == 1:
                return r
            s2 = self.split ** 2
            out = [r[0].view(N, C, s2).min(-1).values, r[1].view(N, C, s2).max(-1).values]
            if want_unstable:
                out.append(r[2].view(N, C, s2).mean(-1))
            return tuple(out)
        x0 = torch.cat([torch.ones(N, C, 1, device=th.device), (d / SQ)[:, None, None].expand(N, C, 1),
                        g.center[None].expand(N, C, 2)], -1)
        rad = torch.sqrt(((SQ - w) / SQ) ** 2 + 2 * g.half ** 2)[:, None].expand(N, C)
        return self.core.lip_margin(th, x0, rad, g.k, lip)

    def cert(self, th, w, d, samp=None, lip=None):
        """V: lower bound on th's cooperation margin (logit units) toward the verifier, th's s_me input in [w, 8]."""
        if self.mode == "sample":
            c, kk = samp
            m = Core.margin_from_logits(self.core.logits(th, self.xin(w, d, c)), kk)
            return softmin(m, self.tau)
        LB, _ = self.cell_bounds(th, w, d, lip)
        return softmin(LB, self.tau)

    def dr_check(self, th, samp=None, lip=None):
        """d: the verifier's s_DR input about th = sq(upper bound on th's margin toward DefectRock)."""
        N = th.shape[0]
        g = self.game
        vm = torch.full((N,), self.vDR[0], device=th.device)
        if self.mode == "none":
            return torch.zeros(N, device=th.device)
        if self.mode == "sample":
            c, kk = samp
            m = Core.margin_from_logits(self.core.logits(th, self.xin(vm, vm, c)), kk)
            return sq(softmax_ub(m, self.tau))
        C = g.ncell
        if self.mode == "ibp":
            blo, bhi = g.boxes(self.split)
            B = blo.shape[0]
            s = torch.cat([(vm / SQ)[:, None, None].expand(N, B, 1)] * 2, -1)
            lo = torch.cat([s, blo[None].expand(N, B, 2)], -1)
            hi = torch.cat([s, bhi[None].expand(N, B, 2)], -1)
            _, UB = self.core.bound_margin(th, lo, hi, g.k.repeat_interleave(self.split ** 2), self.bound)
        else:
            x0 = torch.cat([torch.cat([(vm / SQ)[:, None, None].expand(N, C, 1)] * 2, -1),
                            g.center[None].expand(N, C, 2)], -1)
            rad = torch.full((N, C), math.sqrt(2) * g.half, device=th.device)
            _, UB = self.core.lip_margin(th, x0, rad, g.k, lip)
        return sq(softmax_ub(UB, self.tau))

    # ----------------------------------------------------------- fixed point
    def solve(self, FA, FX, n, device):
        eps, K = self.fp_eps, self.fp_kmax
        u = torch.full((n,), SQ, device=device)
        done = torch.zeros(n, dtype=torch.bool, device=device)
        it = torch.zeros(n, dtype=torch.long, device=device)
        res = torch.full((n,), float("inf"), device=device)
        for k in range(K):
            w = FA(u)
            un = FX(w) - eps
            step = (u - un).detach()
            conv = (step <= eps) & ~done
            res = torch.where(done, res, step)
            it = torch.where(conv, torch.full_like(it, k + 1), it)
            done = done | conv
            u = torch.where(done, u, un)
            if (k % 2 == 1 or k == K - 1) and bool(done.all()):
                break
        fb = ~done
        it = torch.where(fb, torch.full_like(it, K), it)
        if bool(fb.any()):
            ul = torch.full_like(u, -SQ)
            for _ in range(K):
                ul = FX(FA(ul))
            if self.mode == "sample":                       # non-monotone: keep only verified post-fixed points
                ok = (ul.detach() <= FX(FA(ul)).detach() + 1e-6)
                ul = torch.where(ok, ul, torch.full_like(ul, -SQ))
            u = torch.where(fb, ul, u)
        w = FA(u)
        return u, w, it, res, fb

    def verify_pair(self, thA, thX, gen=None, samps=None):
        """Verification inputs for the pair (A, X): A gets (u, dA), X gets (w, dX)."""
        n, dev = thA.shape[0], thA.device
        if self.mode == "none":
            z = torch.zeros(n, device=dev)
            return dict(u=z, w=z, dA=z, dX=z, it=torch.zeros(n, dtype=torch.long, device=dev), res=z,
                        fb=torch.zeros(n, dtype=torch.bool, device=dev))
        lipA = lipX = None
        sA = sX = sAd = sXd = None
        if self.mode == "norm":
            lipA, lipX = self.core.lip_consts(thA), self.core.lip_consts(thX)
        if self.mode == "sample":
            if samps is None:
                samps = [self.draw_samples(n, gen) for _ in range(4)]
            sA, sX, sAd, sXd = samps
        dA = self.dr_check(thX, sAd, lipX)        # A's s_DR input about X
        dX = self.dr_check(thA, sXd, lipA)        # X's s_DR input about A
        FX = lambda w_: sq(self.cert(thX, w_, dX, sA, lipX))   # A's verification of X, X's own input in [w, 8]
        FA = lambda u_: sq(self.cert(thA, u_, dA, sX, lipA))
        if self.ground == "opt":
            # optimistic grounding (round-4 analogue, unsound): each side is verified as if its own s_me input were the
            # top value 8, i.e. assuming the verifier cooperates with it; real play uses these values
            top = torch.full((n,), SQ, device=dev)
            u, w = FX(top), FA(top)
            it = torch.ones(n, dtype=torch.long, device=dev)
            res = torch.zeros(n, device=dev)
            fb = torch.zeros(n, dtype=torch.bool, device=dev)
        else:
            u, w, it, res, fb = self.solve(FA, FX, n, dev)
        out = dict(u=u, w=w, dA=dA, dX=dX, it=it, res=res, fb=fb)
        if self.mode == "sample":
            out["samps"] = samps
        if self.track:
            self._tally(out)
        return out

    U_GRID = (-8.0, -6.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 7.5, 8.0)

    @torch.no_grad()
    def copy_map(self, th, gen=None, h=0.25):
        """Copy-pair verification map F(u) = sq(V_th(u)) (A = X = th, so the pair's fixed point is symmetric and the
        1-D map F decides it). Returns F on U_GRID [N, len], the greatest fixed point u* (descending solver), the gain
        dF/du at the top (finite difference over [8 - 2h, 8]) and at u* (over [u* - h, u*]), F(8) (optimistic value)
        and whether the greatest fixed point is cooperative (u* > 0)."""
        n, dev = th.shape[0], th.device
        if self.mode == "none":
            z = torch.zeros(n, device=dev)
            return dict(F=torch.zeros(n, len(self.U_GRID), device=dev), u=z, gain_top=z, gain_fp=z, F8=z,
                        coop_fp=torch.zeros(n, dtype=torch.bool, device=dev))
        lip = self.core.lip_consts(th) if self.mode == "norm" else None
        samp = sd = None
        if self.mode == "sample":
            samp, sd = self.draw_samples(n, gen), self.draw_samples(n, gen)
        d = self.dr_check(th, sd, lip)
        F = lambda u_: sq(self.cert(th, u_, d, samp, lip))
        grid = torch.tensor(self.U_GRID, device=dev)
        Fg = torch.stack([F(torch.full((n,), float(x), device=dev)) for x in grid], 1)
        u, _, _, _, _ = self.solve(F, F, n, dev)
        top = torch.full((n,), SQ, device=dev)
        F8 = F(top)
        gain_top = (F8 - F(top - 2 * h)) / (2 * h)
        gain_fp = (F(u) - F(u - h)) / h
        return dict(F=Fg, u=u, gain_top=gain_top, gain_fp=gain_fp, F8=F8, coop_fp=u > 0)

    def play(self, thA, thX, c, kc, v):
        """Real play in contexts c [N, M, 2] (cell actions kc [N, M]) at the verification inputs v."""
        zA = self.core.logits(thA, self.xin(v["u"], v["dA"], c))
        zX = self.core.logits(thX, self.xin(v["w"], v["dX"], c))
        return zA, zX

    def pair(self, thA, thX, c, kc, gen=None, samps=None):
        v = self.verify_pair(thA, thX, gen, samps)
        zA, zX = self.play(thA, thX, c, kc, v)
        v.update(zA=zA, zX=zX, pA=Core.pk_from_logits(zA, kc), pX=Core.pk_from_logits(zX, kc),
                 mA=Core.margin_from_logits(zA, kc), mX=Core.margin_from_logits(zX, kc))
        return v

    def vs_rock(self, th, rock, c, kc):
        """th plays an exact rock ('CR' margin +8 everywhere, 'DR' margin -8). Rocks verify nobody; th's inputs are
        the exact rock values. Returns th's logits and the rock's cooperation probability."""
        n = th.shape[0]
        val = self.vCR if rock == "CR" else self.vDR
        s = torch.full((n,), val[0], device=th.device)
        z = self.core.logits(th, self.xin(s, s, c))
        zr = torch.full((1,), SQ if rock == "CR" else -SQ, device=th.device)
        pr = torch.exp(zr) / (torch.exp(zr) + (self.game.A - 1))
        return z, pr.expand(n)

    # ------------------------------------------------------------ soundness
    def reset_tally(self):
        self.tally = {"pairs": 0, "fallback": 0, "iters_sum": 0, "iters_max": 0, "ctx_checks": 0, "viol_cell": 0,
                      "viol_u": 0, "max_excess": -float("inf")}

    def _tally(self, out):
        t = self.tally
        n = int(out["u"].numel())
        t["pairs"] += n
        t["fallback"] += int(out["fb"].sum())
        t["iters_sum"] += int(out["it"].sum())
        t["iters_max"] = max(t["iters_max"], int(out["it"].max())) if n else t["iters_max"]

    @torch.no_grad()
    def soundness(self, thA, thX, v, c, cell, tol=1e-4):
        """Check, for every context c (cell index cell [N, M]): X's real margin >= its cell LB at [w, 8] and
        u <= sq(X's real margin) (and symmetrically for A). Returns (n_checks, n_cell_viol, n_u_viol, max_excess)."""
        if self.mode in ("none", "sample"):
            return 0, 0, 0, float("nan")
        lipA = self.core.lip_consts(thA) if self.mode == "norm" else None
        lipX = self.core.lip_consts(thX) if self.mode == "norm" else None
        LBX, _ = self.cell_bounds(thX, v["w"], v["dX"], lipX)
        LBA, _ = self.cell_bounds(thA, v["u"], v["dA"], lipA)
        kc = self.game.k[cell]
        mX = Core.margin_from_logits(self.core.logits(thX, self.xin(v["w"], v["dX"], c)), kc)
        mA = Core.margin_from_logits(self.core.logits(thA, self.xin(v["u"], v["dA"], c)), kc)
        exX = torch.gather(LBX, 1, cell) - mX
        exA = torch.gather(LBA, 1, cell) - mA
        exuX = v["u"][:, None] - sq(mX)
        exuA = v["w"][:, None] - sq(mA)
        ex = torch.cat([exX.flatten(), exA.flatten()])
        exu = torch.cat([exuX.flatten(), exuA.flatten()])
        nc = int(ex.numel())
        vc, vu = int((ex > tol).sum()), int((exu > tol).sum())
        mx = float(torch.maximum(ex.max(), exu.max())) if nc else float("nan")
        t = self.tally
        t["ctx_checks"] += nc
        t["viol_cell"] += vc
        t["viol_u"] += vu
        t["max_excess"] = max(t["max_excess"], mx)
        return nc, vc, vu, mx
