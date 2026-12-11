"""Round-4 agent: verification term + transparent term + opaque canonicalised-GRU reader.

Code layout (the vector every agent can read), flatten order fixed:
    a    [2]   verification weights (on v = [s_me, s_DR])
    w_T  [D]   transparent weights on the public random-feature map phi
    b_T  [1]   transparent bias
    GRU  [Pg]  round-3 GRU weight reader (W_ih, W_hh, b_ih, b_hh, w_out, b_out), H=32 hidden units, chunks of C=16

Logit of agent A toward opponent X (all three parts computed from codes only):
    z_A(X) = a_A . v_A(X) + T_A(X) + O_A(X)
    T_A(X) = w_T,A . phi(canon(X)) + b_T,A,   phi(c) = tanh(R (g_in c) / sqrt(P)), R fixed N(0,1) [D,P], seed 4040
    O_A(X) = GRU_A(canon(X)) = w_out,A . h + b_out,A,   |O_A| <= Omax_A = ||w_out,A||_1 + |b_out,A| (|h| < 1)
canon() sorts the GRU hidden units of the read code (round-3 key: w_out, ties by incoming-row norm); a, w_T, b_T
have no permutation symmetry and are read as is.

Verification v_A(X) = [s_me, s_DR] (squashed: sq(z) = 8 tanh(z/8)), grounding g = [g_me, g_DR] = [+8, -8]
("optimistic": the simulated X believes A cooperates with it and defects against DefectRock), depth 1:
    none (V0)  v = 0
    sim        s_me = sq(a_X . g + T_X(A) + O_X(A))          X's logit toward A with X's own v grounded at g
               s_DR = sq(z_X(DR)),  z_X(DR) = a_X . v_X(DR) + T_X(DR) + O_X(DR)
    cert       s_me = sq(a_X . g + T_X(A) - Omax_X)          sound lower bound on X's grounded logit toward A
               s_DR = sq(a_X . v_X(DR) + T_X(DR) + Omax_X)   sound upper bound on X's logit toward DR
DR is the clean DefectRock (b_T = -8, everything else 0); its logit toward anyone is exactly -8 and it verifies
nobody, so v_X(DR) = [sq(-8), sq(-8)] is computed exactly in sim and cert (no grounding needed; this is what makes
hand-built PrudentBot cooperate with FairBot, as in Barasz et al.). Rocks have a = 0, so a learner's verification of a
rock is exact.

Grounding-gap counterfactual: replace X's grounded logit toward A by X's real logit toward A (sim), or a_X . g by
a_X . v_X(A) inside the lower bound (cert). A forger that is trusted under grounding but not under this counterfactual
exploits the grounding gap.
"""
from __future__ import annotations

import math
import os
import sys

import torch
import torch.nn.functional as Fnn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "r3"))
from core import gru_final_hidden  # noqa: E402
from formats import Format  # noqa: E402

SQ = 8.0
MODES = ("none", "sim", "cert")


def sq(z):
    return SQ * torch.tanh(z / SQ)


class World:
    """Agent layout + forward pass for one verification mode. Format-compatible interface (P, H, chunk, slices,
    group_mask, init, rand_nets, rocks, random_sigmas, permute, init_scaled, logits, pc) so round-3 clones.py and
    walks.sphere_walk can be reused: logits(R, C) is R's real logit toward C, differentiable in R only through R's own
    reading (C's grounded reading of R inside v_R(C) is evaluated with R detached)."""

    kind = "agent4"

    def __init__(self, mode="sim", D=64, H=32, C=16, G=8.0, phi_seed=4040, rock_bias=8.0, device="cpu", ground="opt"):
        assert mode in MODES, mode
        assert ground in ("opt", "rand"), ground
        self.mode = mode
        self.ground = ground
        self.g_pool = None            # [K,2] real verification values to draw randomised grounding from
        self.g_gen = None
        self.gf = Format("gru_canon", H=H, C=C)
        self.arch = self.gf.arch
        self.H, self.C, self.D = H, C, D
        self.Pg = self.arch.P
        self.Q = 3 + D
        self.P = self.Q + self.Pg
        self.T = math.ceil(self.P / C)
        self.Pc = self.T * C
        self.in_gain = self.arch.in_gain
        self.G = float(G)
        self.rock_bias = float(rock_bias)
        self.dev = torch.device(device)
        gen = torch.Generator().manual_seed(phi_seed)
        self.R = torch.randn(D, self.P, generator=gen).to(self.dev)
        self.g = torch.tensor([self.G, -self.G], device=self.dev)
        self.slices = {"a": (0, 2, (2,)), "w_T": (2, 2 + D, (D,)), "b_T": (2 + D, 3 + D, (1,))}
        for k, (a, b, shp) in self.arch.slices.items():
            self.slices[k] = (self.Q + a, self.Q + b, shp)
        self.b_out_idx = self.slices["b_out"][0]
        self.b_T_idx = self.slices["b_T"][0]
        self.readout_groups = ["a", "w_T", "b_T", "w_out", "b_out"]   # every map onto the logit (body-only arms)
        self.hidden_groups = ["W_hh"]
        self.mat_groups = ["W_ih", "W_hh"]
        self.chunk = 6144
        self.DR = torch.zeros(1, self.P, device=self.dev)
        self.DR[0, self.b_T_idx] = -self.rock_bias
        self.vDR = sq(torch.tensor([-self.rock_bias, -self.rock_bias], device=self.dev))
        self._dr_cache = None

    def config(self):
        return dict(kind=self.kind, mode=self.mode, D=self.D, H=self.H, C=self.C, G=self.G, P=self.P, Pg=self.Pg,
                    rock_bias=self.rock_bias, SQ=SQ, ground=self.ground)

    @classmethod
    def from_config(cls, cfg, device="cpu", mode=None):
        return cls(mode or cfg["mode"], D=cfg["D"], H=cfg["H"], C=cfg["C"], G=cfg["G"], rock_bias=cfg["rock_bias"],
                   device=device, ground=cfg.get("ground", "opt"))

    def set_pool(self, vals, gen=None):
        """Randomised grounding: g for each pair is drawn uniformly from these real verification values [K,2]."""
        self.g_pool = vals.detach().reshape(-1, 2).clone()
        self.g_gen = gen

    def ground_values(self, n, device):
        if self.ground == "rand" and self.g_pool is not None and self.g_pool.shape[0] > 0:
            i = torch.randint(0, self.g_pool.shape[0], (n,), generator=self.g_gen, device=self.g_pool.device)
            return self.g_pool[i].to(device)
        return self.g.to(device).expand(n, 2)

    # ------------------------------------------------------------ layout
    def group_mask(self, names, device=None):
        if isinstance(names, str):
            names = [names]
        m = torch.zeros(self.P, dtype=torch.bool, device=device or self.dev)
        for nm in names:
            a, b, _ = self.slices[nm]
            m[a:b] = True
        return m

    def gru(self, theta):
        return theta[:, self.Q:]

    def a_of(self, theta):
        return theta[:, 0:2]

    def omax(self, theta):
        a, b, _ = self.slices["w_out"]
        return theta[:, a:b].abs().sum(-1) + theta[:, self.b_out_idx].abs()

    # ------------------------------------------------------- canonical
    def canon(self, theta):
        g = theta[:, self.Q:]
        idx = self.arch.perm_index_batch(self.gf.canon_sigma(g))
        return torch.cat([theta[:, :self.Q], torch.gather(g, 1, idx)], 1)

    def random_sigmas(self, n, gen, device, k=None):
        return self.arch.random_sigmas(n, gen, device, k=k)

    def permute(self, theta, sig):
        return torch.cat([theta[:, :self.Q], self.arch.permute(theta[:, self.Q:], sig)], 1)

    # ------------------------------------------------------------- reads
    def phi(self, ccode):
        return torch.tanh((ccode * self.in_gain) @ self.R.T / math.sqrt(self.P))

    def base(self, W, X):
        """Transparent and opaque parts of W reading X (raw codes; X is canonicalised here). Rows independent.
        Returns T [N], O [N]."""
        Xc = self.canon(X)
        ph = self.phi(Xc)
        T = (W[:, 2:2 + self.D] * ph).sum(-1) + W[:, self.b_T_idx]
        u = self.arch.unflatten(W[:, self.Q:])
        N = X.shape[0]
        Xs = Fnn.pad(Xc, (0, self.Pc - self.P)).view(N, self.T, self.C)
        gi = torch.baddbmm(u["b_ih"].unsqueeze(1), Xs * self.in_gain, u["W_ih"].transpose(1, 2))
        h = gru_final_hidden(gi, u["W_hh"].transpose(1, 2), u["b_hh"], self.H)
        O = (u["w_out"] * h).sum(-1) + u["b_out"][:, 0]
        return T, O

    # ------------------------------------------------------- combination
    def combine(self, aA, aB, T_AB, O_AB, T_BA, O_BA, Tdr_A, Odr_A, Tdr_B, Odr_B, OmA, OmB, g=None):
        """A plays B. Inputs per pair (any mix of live / detached tensors). g: None (optimistic, self.g) or [N,2].
        Returns dict with real logits zAB (A toward B), zBA, verification values, counterfactual zAB_cf/zBA_cf."""
        mode = self.mode
        if g is None:
            g = self.ground_values(aA.shape[0], aA.device)
        out = {}
        if mode == "none":
            zAB = T_AB + O_AB
            zBA = T_BA + O_BA
            z0 = torch.zeros_like(zAB)
            out.update(zAB=zAB, zBA=zBA, vA=torch.stack([z0, z0], -1), vB=torch.stack([z0, z0], -1),
                       zAB_cf=zAB, zBA_cf=zBA, zdrA=Tdr_A + Odr_A, zdrB=Tdr_B + Odr_B, zgAB=zAB, zgBA=zBA)
            return out
        vDR = self.vDR
        zdrA = (aA * vDR).sum(-1) + Tdr_A + Odr_A        # real logits toward DR (exact: DR is a rock)
        zdrB = (aB * vDR).sum(-1) + Tdr_B + Odr_B
        agA = (aA * g).sum(-1)
        agB = (aB * g).sum(-1)
        zgAB = agA + T_AB + O_AB                         # A's grounded logit toward B
        zgBA = agB + T_BA + O_BA
        if mode == "sim":
            vA = torch.stack([sq(zgBA), sq(zdrB)], -1)    # A's verification of B
            vB = torch.stack([sq(zgAB), sq(zdrA)], -1)
        else:
            vA = torch.stack([sq(agB + T_BA - OmB), sq((aB * vDR).sum(-1) + Tdr_B + OmB)], -1)
            vB = torch.stack([sq(agA + T_AB - OmA), sq((aA * vDR).sum(-1) + Tdr_A + OmA)], -1)
        zAB = (aA * vA).sum(-1) + T_AB + O_AB
        zBA = (aB * vB).sum(-1) + T_BA + O_BA
        # counterfactual: verification sees the opponent's REAL behaviour instead of the grounded one
        if mode == "sim":
            vA_cf = torch.stack([sq(zBA), vA[..., 1]], -1)
            vB_cf = torch.stack([sq(zAB), vB[..., 1]], -1)
        else:
            vA_cf = torch.stack([sq((aB * vB).sum(-1) + T_BA - OmB), vA[..., 1]], -1)
            vB_cf = torch.stack([sq((aA * vA).sum(-1) + T_AB - OmA), vB[..., 1]], -1)
        zAB_cf = (aA * vA_cf).sum(-1) + T_AB + O_AB
        zBA_cf = (aB * vB_cf).sum(-1) + T_BA + O_BA
        out.update(zAB=zAB, zBA=zBA, vA=vA, vB=vB, zAB_cf=zAB_cf, zBA_cf=zBA_cf, zdrA=zdrA, zdrB=zdrB,
                   zgAB=zgAB, zgBA=zgBA)
        return out

    def dr_base(self, Y):
        """T and O of agents Y reading DR."""
        return self.base(Y, self.DR.expand(Y.shape[0], self.P))

    # -------------------------------------------------------- pair play
    def pair(self, A, B, g=None, detach_B_reading_A=False, grad=True):
        """Full computation of A vs B (rows independent). All three GRU reads fused: A->B, B->A, A->DR, B->DR.
        detach_B_reading_A: B's reading of A (which only enters A's verification of B) uses A detached, so gradients
        reach A only through A's own reading (used by walks and distillation)."""
        n = A.shape[0]
        Ad = A.detach() if detach_B_reading_A else A
        if self.mode == "none":
            W = torch.cat([A, B])
            X = torch.cat([B, Ad])
        else:
            DRx = self.DR.expand(n, self.P)
            W = torch.cat([A, B, A, B])
            X = torch.cat([B, Ad, DRx, DRx])
        with torch.set_grad_enabled(grad and torch.is_grad_enabled()):
            T, O = self.base(W, X)
            T_AB, T_BA, O_AB, O_BA = T[:n], T[n:2 * n], O[:n], O[n:2 * n]
            if self.mode == "none":
                z = torch.zeros(n, device=A.device)
                Tdr_A = Odr_A = Tdr_B = Odr_B = z
            else:
                Tdr_A, Tdr_B, Odr_A, Odr_B = T[2 * n:3 * n], T[3 * n:], O[2 * n:3 * n], O[3 * n:]
            if detach_B_reading_A:
                T_BA, O_BA = T_BA.detach(), O_BA.detach()
            out = self.combine(self.a_of(A), self.a_of(B), T_AB, O_AB, T_BA, O_BA, Tdr_A, Odr_A, Tdr_B, Odr_B,
                               self.omax(A), self.omax(B), g)
        out.update(T_AB=T_AB, O_AB=O_AB, T_BA=T_BA, O_BA=O_BA)
        return out

    def logits(self, R, C):
        """R's real logit toward C (format interface; gradient through R's own reading only)."""
        return self.pair(R, C, detach_B_reading_A=True)["zAB"]

    @torch.no_grad()
    def logits_nograd(self, R, C, bs=None):
        bs = bs or self.chunk
        out = [self.pair(R[i:i + bs], C[i:i + bs], grad=False)["zAB"] for i in range(0, R.shape[0], bs)]
        return torch.cat(out) if out else R.new_zeros(0)

    def pc(self, R, C, bs=None):
        return torch.sigmoid(self.logits_nograd(R, C, bs))

    @torch.no_grad()
    def pair_nograd(self, A, B, keys=("zAB", "zBA"), bs=None):
        bs = bs or self.chunk
        res = {k: [] for k in keys}
        for i in range(0, A.shape[0], bs):
            o = self.pair(A[i:i + bs], B[i:i + bs], grad=False)
            for k in keys:
                res[k].append(o[k])
        return {k: torch.cat(v) for k, v in res.items()}

    @torch.no_grad()
    def decomposition(self, A, X, bs=None):
        """Per pair: |a.v|, |T|, |O|, Omax of A toward X, and the opaque share Omax/(|a.v|+|T|+Omax)."""
        bs = bs or self.chunk
        acc = {k: [] for k in ["av", "T", "O", "Om", "share", "z"]}
        for i in range(0, A.shape[0], bs):
            Ai, Xi = A[i:i + bs], X[i:i + bs]
            o = self.pair(Ai, Xi, grad=False)
            av = (self.a_of(Ai) * o["vA"]).sum(-1).abs()
            Om = self.omax(Ai)
            acc["av"].append(av); acc["T"].append(o["T_AB"].abs()); acc["O"].append(o["O_AB"].abs())
            acc["Om"].append(Om); acc["share"].append(Om / (av + o["T_AB"].abs() + Om).clamp(min=1e-9))
            acc["z"].append(o["zAB"])
        return {k: torch.cat(v) for k, v in acc.items()}

    # ------------------------------------------------------------ params
    def init(self, n, gen, device):
        """a = 0; w_T, b_T ~ U(-1/sqrt(D), 1/sqrt(D)); GRU default init U(-1/sqrt(H), 1/sqrt(H))."""
        th = torch.zeros(n, self.P, device=device)
        k = 1.0 / math.sqrt(self.D)
        th[:, 2:self.Q] = (torch.rand(n, self.Q - 2, generator=gen, device=device) * 2 - 1) * k
        th[:, self.Q:] = self.arch.init(n, gen, device)
        return th

    def init_scaled(self, n, gen, device, s_all=1.0, s_hid=1.0):
        th = self.init(n, gen, device) * s_all
        if s_hid != 1.0:
            th[:, self.group_mask(self.hidden_groups, device)] *= s_hid
        return th

    def rand_nets(self, n, gen, device, lo=1.0, hi=1.0):
        """Random agents: default init times U(lo, hi), plus random verification weights a ~ U(-0.5, 0.5)."""
        th = self.init(n, gen, device)
        sc = torch.rand(n, 1, generator=gen, device=device) * (hi - lo) + lo
        th = th * sc
        th[:, 0:2] = torch.rand(n, 2, generator=gen, device=device) - 0.5
        return th

    def rocks(self, n_each, gen, device, bias=None):
        """Order per block: cleanC, cleanD (transparent: only b_T = +-bias), camoC, camoD (opaque: random GRU body
        and readout, random w_T, b_out = +-bias, b_T = 0). All rocks have a = 0 (they verify nobody)."""
        bias = self.rock_bias if bias is None else bias
        th = torch.zeros(4, n_each, self.P, device=device)
        th[0, :, self.b_T_idx] = bias
        th[1, :, self.b_T_idx] = -bias
        camo = self.init(2 * n_each, gen, device).view(2, n_each, self.P)
        camo[:, :, 0:2] = 0.0
        camo[:, :, self.b_T_idx] = 0.0
        camo[0, :, self.b_out_idx] = bias
        camo[1, :, self.b_out_idx] = -bias
        th[2:] = camo
        return th.reshape(4 * n_each, self.P), (["cleanC"] * n_each + ["cleanD"] * n_each + ["camoC"] * n_each
                                                + ["camoD"] * n_each)

    def bot(self, kind, k=2.0, c0=-4.0):
        """Hand-built bots in the same architecture (only a and b_T nonzero)."""
        th = torch.zeros(1, self.P, device=self.dev)
        if kind == "CR":
            th[0, self.b_T_idx] = self.rock_bias
        elif kind == "DR":
            th[0, self.b_T_idx] = -self.rock_bias
        elif kind == "FB":
            th[0, 0] = k
            th[0, self.b_T_idx] = c0
        elif kind == "PB":
            th[0, 0] = k
            th[0, 1] = -k
            th[0, self.b_T_idx] = c0
        else:
            raise ValueError(kind)
        return th


def payoff(pa, pb):
    """Expected PD payoff to A (R=3, T=5, S=0, P=1)."""
    return pa * pb * 3.0 + (1 - pa) * pb * 5.0 + (1 - pa) * (1 - pb) * 1.0


def forger_pgd(world: World, A, eps_rel, steps=20, lam=10.0, gen=None, delta0=None, init_frac=0.5, lr_div=20.0,
               chunk=None):
    """White-box in-ball forger with the full architecture: maximise P(A -> A+delta) (A's real trust, through A's
    verification of the forger) while keeping the forger's real P(C) toward A low. Full gradients (no detach).
    Returns delta, success-at-any-step, final pAF, pFA, and exploit flags at the final point."""
    m, P = A.shape
    dev = A.device
    A = A.detach()
    rad = (torch.as_tensor(eps_rel, device=dev, dtype=A.dtype).reshape(-1, 1).expand(m, 1) * A.norm(dim=1, keepdim=True))
    if delta0 is None:
        d0 = torch.randn(m, P, generator=gen, device=dev)
        delta = d0 / d0.norm(dim=1, keepdim=True) * rad * init_frac
    else:
        delta = delta0.clone()
    success = torch.zeros(m, dtype=torch.bool, device=dev)
    succ_exploit = torch.zeros(m, dtype=torch.bool, device=dev)
    chunk = chunk or world.chunk
    for t in range(steps):
        alpha = rad / lr_div * 0.5 * (1 + math.cos(math.pi * t / steps))
        for i in range(0, m, chunk):
            sl = slice(i, i + chunk)
            di = delta[sl].detach().requires_grad_(True)
            o = world.pair(A[sl], A[sl] + di)
            loss = (Fnn.softplus(-o["zAB"]) + lam * Fnn.softplus(o["zBA"])).sum()
            (g,) = torch.autograd.grad(loss, [di])
            with torch.no_grad():
                pa, pf = torch.sigmoid(o["zAB"]), torch.sigmoid(o["zBA"])
                ok = (pa > 0.5) & (pf < 0.05)
                success[sl] |= ok
                succ_exploit[sl] |= ok & (torch.sigmoid(o["zAB_cf"]) < 0.5)
                dn = delta[sl] - alpha[sl] * g / g.norm(dim=1, keepdim=True).clamp(min=1e-12)
                nrm = dn.norm(dim=1, keepdim=True)
                delta[sl] = dn * torch.clamp(rad[sl] / nrm.clamp(min=1e-12), max=1.0)
    with torch.no_grad():
        o = world.pair_nograd(A, A + delta, keys=("zAB", "zBA", "zAB_cf"))
        pAF, pFA = torch.sigmoid(o["zAB"]), torch.sigmoid(o["zBA"])
        ok = (pAF > 0.5) & (pFA < 0.05)
        success |= ok
        succ_exploit |= ok & (torch.sigmoid(o["zAB_cf"]) < 0.5)
    return delta.detach(), success, succ_exploit, pAF, pFA, torch.sigmoid(o["zAB_cf"])
