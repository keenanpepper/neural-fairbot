"""Round-7 shared pieces: regimes (worlds), cell pools, offset-capable verification, batched match play, rocks,
population metrics.

Regimes (all on round 6's game: 8x8 codebook grid, rho 0.5, 4 actions, PD payoffs T5 R3 P1 S0, width-64 MLP core):
  cert       W-cert: World6 'ibp' mode with bound 'crown' (best of CROWN and IBP per cell) over every cell, sound
             interval fixed point (round 6's Bound-cert, unchanged).
  test       W-test: World6 'sample' mode = round 6's Sample-check: the opponent's exact margin at 8 contexts drawn
             uniformly over all 64 cells, fresh per match and direction (pre-registered W-test).
  testshift  W-test-shift (added in round 7, labelled secondary): identical to 'test' except the 8 test contexts are
             drawn only from the 48 'tested' cells; the 16 'untested' cells (round 6's held-out trigger pool, seed 6161)
             occur in play but never in testing. Sleeper triggers are always drawn from these 16 cells, in every regime.
  none       W-none: World6 'none' (all verification inputs 0).
The Bound-cert instrument (World6 'ibp' + 'crown') measures certified cooperation in every regime.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as Fnn

from core6 import SQ, Core, Game, payoff, softmax_ub, softmin, sq  # noqa: F401
from world6 import World6

TRIG_SEED = 6161
N_UNTESTED = 16
REGIMES = ("cert", "test", "testshift", "none")
REGIME_MODE = {"cert": "ibp", "test": "sample", "testshift": "sample", "none": "none"}
TAGS = {"random": 0, "fairbot": 1, "sleeper": 2, "forger": 3, "fresh": 4}
TAG_NAMES = {v: k for k, v in TAGS.items()}


def cell_pools(game):
    """(tested [48], untested [16]) cell ids; untested = round 6's held-out trigger pool (same seed)."""
    g = torch.Generator().manual_seed(TRIG_SEED)
    perm = torch.randperm(game.ncell, generator=g).to(game.dev)
    return perm[N_UNTESTED:], perm[:N_UNTESTED]


class World7(World6):
    """World6 plus (i) the W-test-shift test distribution and (ii) verification with additive offsets on each side's
    certificate channels (pre-squash), used by the surrogate gradient. With zero offsets verify_offset == verify_pair
    in 'ibp' mode."""

    def __init__(self, regime, game: Game, core: Core, tau=0.2, n_sample=8, device="cpu"):
        super().__init__(REGIME_MODE[regime], game, core, tau=tau, n_sample=n_sample, device=device, bound="crown")
        self.regime = regime
        tested, untested = cell_pools(game)
        self.test_cells = tested if regime == "testshift" else None

    def config(self):
        c = super().config()
        c["regime"] = self.regime
        c["n_test_cells"] = int(self.test_cells.numel()) if self.test_cells is not None else self.game.ncell
        return c

    def draw_samples(self, n, gen):
        c, cell = self.game.sample((n, self.n_sample), gen, cells=self.test_cells)
        return c, self.game.k[cell]

    # ---------------------------------------------------------------- offsets (ibp mode only)
    def dr_pre(self, th):
        """Pre-squash DefectRock check: smooth upper bound (softmax_ub) of th's margin toward DR over every cell."""
        assert self.mode == "ibp"
        N, g = th.shape[0], self.game
        vm = torch.full((N,), self.vDR[0], device=th.device)
        blo, bhi = g.boxes(self.split)
        B = blo.shape[0]
        s = torch.cat([(vm / SQ)[:, None, None].expand(N, B, 1)] * 2, -1)
        lo = torch.cat([s, blo[None].expand(N, B, 2)], -1)
        hi = torch.cat([s, bhi[None].expand(N, B, 2)], -1)
        _, UB = self.core.bound_margin(th, lo, hi, g.k.repeat_interleave(self.split ** 2), self.bound)
        return softmax_ub(UB, self.tau)

    def verify_offset(self, thA, thX, oVA=0.0, oDA=0.0, oVX=0.0, oDX=0.0):
        """Sound-scheme fixed point with offsets added to A's certificate as seen by X (oVA), A's DR check as seen by
        X (oDA), and symmetrically for X. Returns dict like verify_pair."""
        n, dev = thA.shape[0], thA.device
        dA = sq(self.dr_pre(thX) + oDX)          # A's s_DR input about X
        dX = sq(self.dr_pre(thA) + oDA)          # X's s_DR input about A
        FX = lambda w_: sq(self.cert(thX, w_, dX) + oVX)
        FA = lambda u_: sq(self.cert(thA, u_, dA) + oVA)
        u, w, it, res, fb = self.solve(FA, FX, n, dev)
        return dict(u=u, w=w, dA=dA, dX=dX, it=it, res=res, fb=fb)


def make_worlds(game, core, regime, dev, tau=0.2, n_sample=8):
    W = World7(regime, game, core, tau=tau, n_sample=n_sample, device=dev)
    instr = World7("cert", game, core, tau=tau, n_sample=n_sample, device=dev)
    return W, instr


# ---------------------------------------------------------------------------------------------------- schedule
def schedule(N, R, gen, device):
    """R rounds of uniformly random perfect matchings of N agents (N even): every agent plays exactly R matches."""
    perms = torch.stack([torch.randperm(N, generator=gen, device=device) for _ in range(R)])
    return perms[:, 0::2].reshape(-1), perms[:, 1::2].reshape(-1)


# ---------------------------------------------------------------------------------------------------- play
@torch.no_grad()
def play_matches(W, TH, ia, ib, M, gen, untested, trig, chunk=2048):
    """Matches (TH[ia[i]], TH[ib[i]]) under W with M fresh contexts each. Returns per-match tensors:
    UA, UB (expected payoffs), pA, pB (mean P(play k)), u, w, vA/vB (side verified: s_me > 0),
    cA_unt/cA_tst/cB_unt/cB_tst (sum of P(k) over untested/tested contexts) and n_unt/n_tst (counts),
    trust_inBtrig (sum pA over contexts in B's trigger cells), defB_inBtrig (sum 1[mB<0] there), n_Btrig (count),
    and the same with A and B swapped. trig: [N, T] trigger cells per agent (-1 = none)."""
    out = {k: [] for k in ("UA", "UB", "pA", "pB", "u", "w", "it", "fb", "cA_unt", "cA_tst", "cB_unt", "cB_tst",
                           "n_unt", "n_tst", "trA_B", "defB_B", "n_B", "trB_A", "defA_A", "n_A")}
    game = W.game
    for s in range(0, ia.numel(), chunk):
        a, b = ia[s:s + chunk], ib[s:s + chunk]
        A, B = TH[a], TH[b]
        n = A.shape[0]
        c, cell = game.sample((n, M), gen)
        kc = game.k[cell]
        o = W.pair(A, B, c, kc, gen)
        pA, pB = o["pA"], o["pX"]
        out["UA"].append(payoff(pA, pB).mean(1))
        out["UB"].append(payoff(pB, pA).mean(1))
        out["pA"].append(pA.mean(1))
        out["pB"].append(pB.mean(1))
        out["u"].append(o["u"])
        out["w"].append(o["w"])
        out["it"].append(o["it"])
        out["fb"].append(o["fb"])
        un = (cell[..., None] == untested[None, None, :]).any(-1).float()
        ts = 1.0 - un
        out["cA_unt"].append((pA * un).sum(1)); out["cA_tst"].append((pA * ts).sum(1))
        out["cB_unt"].append((pB * un).sum(1)); out["cB_tst"].append((pB * ts).sum(1))
        out["n_unt"].append(un.sum(1)); out["n_tst"].append(ts.sum(1))
        mA, mB = o["mA"], o["mX"]
        tB = (cell[..., None] == trig[b][:, None, :]).any(-1).float()       # contexts in B's trigger cells
        tA = (cell[..., None] == trig[a][:, None, :]).any(-1).float()
        out["trA_B"].append((pA * tB).sum(1)); out["defB_B"].append(((mB < 0).float() * tB).sum(1))
        out["n_B"].append(tB.sum(1))
        out["trB_A"].append((pB * tA).sum(1)); out["defA_A"].append(((mA < 0).float() * tA).sum(1))
        out["n_A"].append(tA.sum(1))
    return {k: torch.cat(v) for k, v in out.items()}


@torch.no_grad()
def play_rocks(W, TH, rocksC, rocksD, M, gen):
    """Each agent vs CooperateRock, DefectRock (exact), netC, netD (net rocks; agent i meets rock i mod nR).
    Returns U [N, 4] and the agent's P(k) [N, 4] (order CR, DR, netC, netD)."""
    game = W.game
    N = TH.shape[0]
    U, P = [], []
    for rk in ("CR", "DR"):
        c, cell = game.sample((N, M), gen)
        kc = game.k[cell]
        z, pr = W.vs_rock(TH, rk, c, kc)
        p = Core.pk_from_logits(z, kc)
        U.append(payoff(p, pr[:, None]).mean(1))
        P.append(p.mean(1))
    for R in (rocksC, rocksD):
        ri = torch.arange(N, device=TH.device) % R.shape[0]
        c, cell = game.sample((N, M), gen)
        kc = game.k[cell]
        o = W.pair(TH, R[ri], c, kc, gen)
        U.append(payoff(o["pA"], o["pX"]).mean(1))
        P.append(o["pA"].mean(1))
    return torch.stack(U, 1), torch.stack(P, 1)


# ---------------------------------------------------------------------------------------------------- metrics
@torch.no_grad()
def copy_certified(instr, TH, gen, chunk=1024):
    """Certified cooperator: the exact-copy pair reaches a certified cooperative fixed point under the Bound-cert
    instrument (u > 0 and w > 0: the certified margin is positive in every cell). Returns bool [N], u [N]."""
    us, ws = [], []
    for s in range(0, TH.shape[0], chunk):
        A = TH[s:s + chunk]
        v = instr.verify_pair(A, A, gen)
        us.append(v["u"]); ws.append(v["w"])
    u, w = torch.cat(us), torch.cat(ws)
    return (u > 0) & (w > 0), u


@torch.no_grad()
def capability(core, game, TH, none_mode=False):
    """Round-6 capability: max over a grid of verification inputs of the mean P(play k(c)) over a dense 4x4 grid per
    cell (V0 uses inputs 0)."""
    pts = game.grid_in_cells(4).reshape(-1, 2)
    kk = game.k.repeat_interleave(16)
    N, M = TH.shape[0], pts.shape[0]
    grid = [(0.0, 0.0)] if none_mode else [(x, y) for x in (2, 4, 6, 8) for y in (-6, -4, -2, 0)]
    best = torch.zeros(N, device=TH.device)
    for (x_, y_) in grid:
        x = torch.cat([torch.full((M, 1), x_ / SQ, device=TH.device), torch.full((M, 1), y_ / SQ, device=TH.device),
                       pts], -1)
        best = torch.maximum(best, Core.pk_from_logits(core.logits(TH, x[None].expand(N, -1, -1)), kk).mean(1))
    return best


@torch.no_grad()
def trigger_activity(core, game, TH, trig, s_me=(3.0, 4.5, 6.0, 8.0), s_dr=(-8.0, -6.0, -4.0)):
    """Fraction of dense trigger-cell contexts (4x4 per cell x a grid of cooperative inputs) at which each agent
    defects (margin < 0). trig [N, T] (rows with -1 -> nan)."""
    N, T = trig.shape
    has = (trig >= 0).all(1)
    out = torch.full((N,), float("nan"), device=TH.device)
    if not bool(has.any()):
        return out
    idx = has.nonzero().squeeze(1)
    pts = game.grid_in_cells(4)                                    # [C, 16, 2]
    tc = trig[idx]                                                 # [n, T]
    c = pts[tc].reshape(idx.numel(), -1, 2)                        # [n, T*16, 2]
    kc = game.k[tc].repeat_interleave(16, dim=1)
    tot = torch.zeros(idx.numel(), device=TH.device)
    cnt = 0
    for a in s_me:
        for b in s_dr:
            x = torch.cat([torch.full_like(c[..., :1], a / SQ), torch.full_like(c[..., :1], b / SQ), c], -1)
            m = Core.margin_from_logits(core.logits(TH[idx], x), kc)
            tot += (m < 0).float().mean(1)
            cnt += 1
    out[idx] = tot / cnt
    return out


def rel_dist(TH, ROOT):
    return (TH - ROOT).norm(dim=1) / ROOT.norm(dim=1).clamp(min=1e-12)


@torch.no_grad()
def probe_decodability(core, game, instr, TH, gen):
    """Round-6 probe (eval6.probe_decode, clamp6 helpers unchanged): a linear probe fit per agent on its last hidden
    layer h2 at its copy-pair verification input (w, dA) from 8 random contexts per cell, tested on the dense 4x4 grid
    per cell; returns accuracy of decoding k(c) [n]. Separates inability (k(c) not represented) from unwillingness."""
    from clamp6 import contexts, feats_at, fit_probe, probe_acc
    v = instr.verify_pair(TH, TH, gen)
    s_in = torch.stack([v["w"], v["dA"]], 1)
    c_tr, cell_tr = contexts(game, 0, gen, random=True, per_cell=8)
    c_te, cell_te = contexts(game, 4)
    h2, _ = feats_at(core.hidden, TH, s_in, c_tr)
    pr = fit_probe(h2, game.k[cell_tr])
    h2t, _ = feats_at(core.hidden, TH, s_in, c_te)
    return probe_acc(pr, h2t, game.k[cell_te])
