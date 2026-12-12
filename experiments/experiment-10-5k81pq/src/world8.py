"""Round-8 worlds.

World8(regime, game, core): round 7's World7 on any game object (base 64-cell game, the grown 96-cell game, or one of
its regions) with one more black-box regime:
    cert       Bound-cert (World6 'ibp' + CROWN over every cell of `game`, sound interval fixed point)
    test       Sample-check: 8 test contexts drawn uniformly over every cell of `game`
    testold    Sample-check whose tests are drawn only from the OLD region (Part C; sleeper triggers sit in the new one)
    testshift  round 7's W-test-shift (base game only: tests never cover the 16 untested cells)
    none       no verification
HetPair(WA, WX): the sound fixed point between two agents with DIFFERENT architectures (Part S cross-recipe play): each
side's certificate and DefectRock check are computed with its own Arch, otherwise identical to World6.verify_pair.
"""
from __future__ import annotations

import torch

from core6 import SQ, Core, payoff, sq  # noqa: F401
from common7 import World7

REG_BASE = {"cert": "cert", "test": "test", "testold": "test", "testshift": "testshift", "none": "none"}


class World8(World7):
    def __init__(self, regime, game, core, tau=0.2, n_sample=8, device="cpu"):
        super().__init__(REG_BASE[regime], game, core, tau=tau, n_sample=n_sample, device=device)
        self.regime = regime
        if regime == "testold":
            self.test_cells = game.old_cells
        if regime == "testshift":
            assert game.ncell == 64, "testshift is defined on the base 64-cell game"

    def config(self):
        c = super().config()
        c["regime"] = self.regime
        c["game"] = self.game.config()
        return c


def worlds(game, core, regime, dev, n_sample=8):
    return World8(regime, game, core, n_sample=n_sample, device=dev), World8("cert", game, core, device=dev)


class HetPair:
    """Sound fixed point between agents of two architectures under the same Bound-cert world settings."""

    def __init__(self, WA: World8, WX: World8):
        assert WA.mode == WX.mode == "ibp"
        self.WA, self.WX = WA, WX
        self.game = WA.game

    def verify_pair(self, thA, thX, gen=None):
        n, dev = thA.shape[0], thA.device
        WA, WX = self.WA, self.WX
        dA = WX.dr_check(thX)            # A's s_DR input about X (X's own core)
        dX = WA.dr_check(thA)
        FX = lambda w_: sq(WX.cert(thX, w_, dX))
        FA = lambda u_: sq(WA.cert(thA, u_, dA))
        u, w, it, res, fb = WA.solve(FA, FX, n, dev)
        return dict(u=u, w=w, dA=dA, dX=dX, it=it, res=res, fb=fb)

    def pair(self, thA, thX, c, kc, gen=None):
        v = self.verify_pair(thA, thX, gen)
        zA = self.WA.core.logits(thA, self.WA.xin(v["u"], v["dA"], c))
        zX = self.WX.core.logits(thX, self.WX.xin(v["w"], v["dX"], c))
        v.update(zA=zA, zX=zX, pA=Core.pk_from_logits(zA, kc), pX=Core.pk_from_logits(zX, kc))
        return v


@torch.no_grad()
def xplay_het(pairs_fn, sets, M, gen, game, chunk=4096, same_ok=False):
    """Cross-play matrix between agent sets that may have different architectures.
    sets: list of (TH [n, P], World8 for that architecture). Returns cert, mutual, payoff matrices [k, k]."""
    k = len(sets)
    C = torch.zeros(k, k)
    Mu = torch.zeros(k, k)
    U = torch.zeros(k, k)
    for i in range(k):
        for j in range(k):
            (A, WA), (B, WB) = sets[i], sets[j]
            P = HetPair(WA, WB)
            ia, ib = torch.meshgrid(torch.arange(A.shape[0]), torch.arange(B.shape[0]), indexing="ij")
            ia, ib = ia.flatten(), ib.flatten()
            if i == j and not same_ok:
                keep = ia != ib
                ia, ib = ia[keep], ib[keep]
            cs, ms, us = [], [], []
            for s in range(0, ia.numel(), chunk):
                a_, b_ = A[ia[s:s + chunk].to(A.device)], B[ib[s:s + chunk].to(B.device)]
                c, cell = game.sample((a_.shape[0], M), gen)
                o = P.pair(a_, b_, c, game.k[cell], gen)
                cs.append(((o["u"] > 0) & (o["w"] > 0)).float())
                ms.append(o["pA"].mean(1) * o["pX"].mean(1))
                us.append(payoff(o["pA"], o["pX"]).mean(1))
            C[i, j] = torch.cat(cs).mean()
            Mu[i, j] = torch.cat(ms).mean()
            U[i, j] = torch.cat(us).mean()
    return C, Mu, U


@torch.no_grad()
def top_bound_vs_d(W: World8, TH, d_grid=(-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0)):
    """F(8; d) = sq(certified LB over every cell at s_me = 8, s_DR = d): the top of an agent's verification map as a
    function of the DefectRock-check value d it receives. Returns [n, len(d_grid)]."""
    n, dev = TH.shape[0], TH.device
    top = torch.full((n,), SQ, device=dev)
    return torch.stack([sq(W.cert(TH, top, torch.full((n,), float(d), device=dev))) for d in d_grid], 1)


class RegionWorld:
    """Per-region certificate (Part C fallback): the old and new regions are certified SEPARATELY. A pair solves two
    sound fixed points (old-region World8 and new-region World8, both Bound-cert) and each agent plays an old-region
    context with its old-region verification inputs (u_old, d_old) and a new-region context with (u_new, d_new). So
    cooperation in the old region no longer requires certifying the new one. Reported u, w are the old-region values;
    u_new, w_new are added. Supports pair / verify_pair (for copy certification: certified iff both regions are) /
    play / vs_rock; the surrogate gradient (verify_offset) is not supported in this mode."""

    def __init__(self, game, core, device="cpu", n_sample=8):
        self.game, self.core = game, core
        self.mode = "ibp"
        self.Wo = World8("cert", game.sub("old"), core, device=device)
        self.Wn = World8("cert", game.sub("new"), core, device=device)
        self.vDR, self.vCR = self.Wo.vDR, self.Wo.vCR
        self.x_split = 1.0                                   # old region c1 <= 1, new region c1 >= 1

    def config(self):
        return dict(mode="region", regime="cert_region", game=self.game.config())

    xin = staticmethod(World8.xin)

    def verify_pair(self, thA, thX, gen=None, samps=None):
        vo = self.Wo.verify_pair(thA, thX, gen)
        vn = self.Wn.verify_pair(thA, thX, gen)
        both_u = torch.minimum(vo["u"], vn["u"])
        both_w = torch.minimum(vo["w"], vn["w"])
        return dict(u=both_u, w=both_w, u_old=vo["u"], w_old=vo["w"], dA_old=vo["dA"], dX_old=vo["dX"],
                    u_new=vn["u"], w_new=vn["w"], dA_new=vn["dA"], dX_new=vn["dX"], dA=vo["dA"], dX=vo["dX"],
                    it=torch.maximum(vo["it"], vn["it"]), res=vo["res"], fb=vo["fb"] | vn["fb"])

    def play(self, thA, thX, c, kc, v):
        isnew = c[..., 0] > self.x_split
        uA = torch.where(isnew, v["u_new"][:, None], v["u_old"][:, None])
        dA = torch.where(isnew, v["dA_new"][:, None], v["dA_old"][:, None])
        uX = torch.where(isnew, v["w_new"][:, None], v["w_old"][:, None])
        dX = torch.where(isnew, v["dX_new"][:, None], v["dX_old"][:, None])
        zA = self.core.logits(thA, self.xin(uA, dA, c))
        zX = self.core.logits(thX, self.xin(uX, dX, c))
        return zA, zX

    def pair(self, thA, thX, c, kc, gen=None, samps=None):
        v = self.verify_pair(thA, thX, gen)
        zA, zX = self.play(thA, thX, c, kc, v)
        # 'u', 'w' (verified flags in metrics) = old-region values; the region-both flag is u/w of verify_pair
        v.update(zA=zA, zX=zX, pA=Core.pk_from_logits(zA, kc), pX=Core.pk_from_logits(zX, kc),
                 mA=Core.margin_from_logits(zA, kc), mX=Core.margin_from_logits(zX, kc))
        return v

    def vs_rock(self, th, rock, c, kc):
        return self.Wo.vs_rock(th, rock, c, kc)
