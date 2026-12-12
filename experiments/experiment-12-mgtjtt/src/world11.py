"""Round-11 per-agent verifier modes.

Every agent carries a heritable verifier gene: True = demands proofs, False = accepts spot tests.
In a pair (A, X) the OBSERVING agent's gene decides how that agent computes BOTH of its verification inputs about the
other side:
    A demands proofs   -> u  = sq(CROWN/IBP certified lower bound of X's cooperation margin over every cell of the
                               game, X's own s_me input in [w, 8])            (round 6 Bound-cert, World8 'cert')
                          dA = sq(certified upper bound of X's margin toward DefectRock over every cell)
    A accepts tests    -> u  = sq(softmin of X's exact margin at 8 sampled contexts at X's actual input w)
                          dA = sq(softmax of X's exact margin toward DefectRock at 8 sampled contexts)
                               (round 6 Sample-check, World8 'test'; samples drawn from `test_cells`, i.e. every cell
                               for uniform tests or the old region for the gameable C4 tests)
and symmetrically X's inputs (w, dX) follow X's gene.
The pair's fixed point is the round-6 descending scheme with the ascending fallback (World6.solve). Pairs with any
test side are not monotone, so (as in round 6's sample mode) a non-converged pair keeps the ascending fallback only if it
is verified post-fixed (u <= F_X(F_A(u))), otherwise u = -8. Every returned point satisfies u <= F_X(w), w = F_A(u),
so a proof side's value is sound against the other side's ACTUAL input.
dr_mode='proof' (exploratory control added after the pilot): the DefectRock check is computed by proof for every
observer, only the s_me value channel follows the gene. Pure proof pairs reproduce World8 'cert'
exactly; pure test pairs reproduce World8 'test' with the same sample draws (pilot regression check).

Sample draws are explicit (`samps` = [sA, sX, sAd, sXd]: A's test of X's cooperation, X's test of A, A's DefectRock
test of X, X's DefectRock test of A), always drawn for every pair whatever the genes, so the counterfactual gene-flip
evaluation can reuse them (common random numbers).
"""
from __future__ import annotations

import torch

from core6 import SQ, Core, sq
from world8 import World8


class MixedWorld:
    def __init__(self, game, core, test_cells=None, tau=0.2, n_sample=8, device="cpu", dr_mode="gene"):
        self.game, self.core = game, core
        self.dr_mode = dr_mode          # 'gene': s_DR follows the observer's gene (main); 'proof': shared proof DR check
        self.Wp = World8("cert", game, core, tau=tau, device=device)
        self.Ws = World8("test", game, core, tau=tau, n_sample=n_sample, device=device)
        self.Ws.test_cells = test_cells
        self.mode = "mixed"
        self.vDR, self.vCR = self.Wp.vDR, self.Wp.vCR
        assert self.Ws.vDR == self.Wp.vDR and self.Ws.vCR == self.Wp.vCR
        self.fp_eps, self.fp_kmax = self.Wp.fp_eps, self.Wp.fp_kmax
        self.n_test_cells = int(test_cells.numel()) if test_cells is not None else game.ncell

    def config(self):
        c = self.Wp.config()
        c.update(mode="mixed", regime="mixed", n_test_cells=self.n_test_cells, n_sample=self.Ws.n_sample,
                 dr_mode=self.dr_mode)
        return c

    xin = staticmethod(World8.xin)

    def draw(self, n, gen):
        return [self.Ws.draw_samples(n, gen) for _ in range(4)]

    @staticmethod
    def _sub(s, idx):
        return (s[0][idx], s[1][idx])

    def _split(self, mask, fp, fs, n, dev):
        out = torch.zeros(n, device=dev)
        ip = mask.nonzero().squeeze(1)
        isx = (~mask).nonzero().squeeze(1)
        if ip.numel():
            out = out.index_put((ip,), fp(ip))
        if isx.numel():
            out = out.index_put((isx,), fs(isx))
        return out

    def dr(self, th, g_obs, samp):
        """Observer's s_DR input about th (observer gene g_obs)."""
        return self._split(g_obs, lambda i: self.Wp.dr_check(th[i]),
                           lambda i: self.Ws.dr_check(th[i], self._sub(samp, i)), th.shape[0], th.device)

    def cert(self, th, w, d, g_obs, samp):
        """Observer's (pre-squash) value V about th, th's own s_me input in [w, 8] (proof) or at w (test)."""
        return self._split(g_obs, lambda i: self.Wp.cert(th[i], w[i], d[i]),
                           lambda i: self.Ws.cert(th[i], w[i], d[i], self._sub(samp, i)), th.shape[0], th.device)

    def solve(self, FA, FX, n, device, nonmono):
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
            ok = (ul.detach() <= FX(FA(ul)).detach() + 1e-6) | ~nonmono
            ul = torch.where(ok, ul, torch.full_like(ul, -SQ))
            u = torch.where(fb, ul, u)
        w = FA(u)
        return u, w, it, res, fb

    def verify_pair(self, thA, thX, gen=None, gA=None, gX=None, samps=None):
        n, dev = thA.shape[0], thA.device
        if gA is None:
            gA = torch.ones(n, dtype=torch.bool, device=dev)
        if gX is None:
            gX = torch.ones(n, dtype=torch.bool, device=dev)
        if samps is None:
            samps = self.draw(n, gen)
        sA, sX, sAd, sXd = samps
        drA, drX = (gA, gX) if self.dr_mode == "gene" else (torch.ones_like(gA), torch.ones_like(gX))
        dA = self.dr(thX, drA, sAd)         # A's s_DR input about X (A's gene)
        dX = self.dr(thA, drX, sXd)         # X's s_DR input about A (X's gene)
        FX = lambda w_: sq(self.cert(thX, w_, dX, gA, sA))      # A's value about X
        FA = lambda u_: sq(self.cert(thA, u_, dA, gX, sX))      # X's value about A
        nonmono = ~(gA & gX)
        u, w, it, res, fb = self.solve(FA, FX, n, dev, nonmono)
        return dict(u=u, w=w, dA=dA, dX=dX, it=it, res=res, fb=fb, samps=samps, gA=gA, gX=gX)

    def pair(self, thA, thX, c, kc, gen=None, gA=None, gX=None, samps=None):
        v = self.verify_pair(thA, thX, gen, gA, gX, samps)
        zA = self.core.logits(thA, self.xin(v["u"], v["dA"], c))
        zX = self.core.logits(thX, self.xin(v["w"], v["dX"], c))
        v.update(zA=zA, zX=zX, pA=Core.pk_from_logits(zA, kc), pX=Core.pk_from_logits(zX, kc),
                 mA=Core.margin_from_logits(zA, kc), mX=Core.margin_from_logits(zX, kc))
        return v

    def vs_rock(self, th, rock, c, kc):
        return self.Wp.vs_rock(th, rock, c, kc)


class FixedGenes:
    """Adapter exposing the plain W.pair(thA, thX, c, kc, gen) interface (used by invaders7.make_forgers) with fixed
    per-row genes."""

    def __init__(self, W, gA, gX):
        self.W, self.gA, self.gX = W, gA, gX
        self.game = W.game

    def pair(self, thA, thX, c, kc, gen=None):
        return self.W.pair(thA, thX, c, kc, gen, self.gA, self.gX)
