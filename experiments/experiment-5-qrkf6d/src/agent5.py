"""Round-5 agent: the round-4 agent (agent4.World) with FIXED-POINT GROUNDING (ground='fp').

Round 4 grounded the recursion optimistically: when A verifies X, X's own verification of A was replaced by
g = [+8, -8] ("X believes A cooperates with it"), while in real play X uses its actual value. Forgers exploited that
gap. Round 5 replaces it with a self-consistent fixed point.

For a pair (A, X) only the "does the opponent cooperate with me" inputs depend on each other. Write
    u = A's verification value about X   (cert: certified lower bound on X's logit toward A; sim: X's exact logit)
    w = X's verification value about A
    kA = max(a_me,A, 0), kX = max(a_me,X, 0)      (non-negativity of the "cooperates with me" weight)
    cert:  fX(w) = sq(kX w + a_DR,X d_X + T_X(A) - Omax_X)      fA(u) = sq(kA u + a_DR,A d_A + T_A(X) - Omax_A)
    sim:   fX(w) = sq(kX w + a_DR,X d_X + T_X(A) + O_X(A))      fA(u) = sq(kA u + a_DR,A d_A + T_A(X) + O_A(X))
with d_X = X's DR input when reading A (cert: certified UB on A's logit toward DefectRock; sim: A's exact logit toward
DR), computed exactly and non-recursively as in round 4 because DefectRock verifies nobody.
Because kA, kX >= 0 the map (u, w) -> (fX(w), fA(u)) is monotone, so iterating from the optimistic top u = +8 descends
to the GREATEST fixed point (the most cooperative self-consistent assumption).

Solver (Gauss-Seidel on u with a pessimism margin eps, all per pair, differentiable through the unrolled iterations):
    u_0 = +8;  w_k = fA(u_k);  u_{k+1} = fX(w_k) - eps
    stop for a pair once u_k - u_{k+1} <= eps; it then holds that fX(fA(u_k)) >= u_k, i.e. (u_k, fA(u_k)) is a
    post-fixed point, which is exactly what soundness needs:
        A's input  u = u_k        <= fX(w) <= sq(X's real logit toward A)       (|O| <= Omax)
        X's input  w = fA(u_k)    <= sq(A's real logit toward X)
    pairs that have not stopped after K_max iterations fall back to K_max ASCENDING iterations from u = -8 (every
    ascending iterate is post-fixed, hence sound; it under-approximates the least fixed point; A trusts less).
Real play uses exactly these (u, w). eps (1e-4 in squashed units) also makes a tangential fixed point slide down to
the next genuine crossing instead of being reported optimistically, so non-convergence cannot be exploited.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as Fnn

from agent4 import MODES, SQ, World, payoff, sq  # noqa: F401

FP_EPS = 1e-4
FP_KMAX = 30
GROUNDS = ("opt", "rand", "fp")


class World5(World):
    kind = "agent5"

    def __init__(self, mode="cert", D=64, H=32, C=16, G=8.0, phi_seed=4040, rock_bias=8.0, device="cpu", ground="fp",
                 fp_kmax=FP_KMAX, fp_eps=FP_EPS):
        assert ground in GROUNDS, ground
        super().__init__(mode, D=D, H=H, C=C, G=G, phi_seed=phi_seed, rock_bias=rock_bias, device=device,
                         ground="opt" if ground == "fp" else ground)
        self.ground = ground
        self.fp_kmax = int(fp_kmax)
        self.fp_eps = float(fp_eps)
        self.track = False
        self.reset_tally()

    @property
    def fp(self):
        return self.ground == "fp" and self.mode != "none"

    def config(self):
        c = super().config()
        c.update(kind=self.kind, ground=self.ground, fp_kmax=self.fp_kmax, fp_eps=self.fp_eps)
        return c

    @classmethod
    def from_config(cls, cfg, device="cpu", mode=None, ground=None, fp_kmax=None):
        return cls(mode or cfg["mode"], D=cfg["D"], H=cfg["H"], C=cfg["C"], G=cfg["G"], rock_bias=cfg["rock_bias"],
                   device=device, ground=ground or cfg.get("ground", "opt"),
                   fp_kmax=fp_kmax or cfg.get("fp_kmax", FP_KMAX), fp_eps=cfg.get("fp_eps", FP_EPS))

    # --------------------------------------------------------- a_me >= 0
    def clamp_a(self, a):
        if not self.fp:
            return a
        return torch.cat([a[..., :1].clamp(min=0.0), a[..., 1:]], -1)

    def a_of(self, theta):
        return self.clamp_a(theta[:, 0:2])

    # ----------------------------------------------------------- tally
    def reset_tally(self):
        self.tally = {"pairs": 0, "directed_checks": 0, "viol_sq": 0, "viol_plan": 0, "max_excess_sq": -float("inf"),
                      "fallback": 0, "iters_sum": 0, "iters_max": 0, "res_max_converged": 0.0,
                      "pos_bound_checks": 0}

    @torch.no_grad()
    def _tally(self, u, w, zAB, zBA, it, res, fb):
        t = self.tally
        n = int(u.numel())
        t["pairs"] += n
        t["directed_checks"] += 2 * n
        ex = torch.cat([u - sq(zBA), w - sq(zAB)])
        bound = torch.cat([u, w])
        real = torch.cat([zBA, zAB])
        t["viol_sq"] += int((ex > 1e-5).sum())
        t["viol_plan"] += int(((bound > 0) & (real < bound - 1e-5)).sum())
        t["pos_bound_checks"] += int((bound > 0).sum())
        if n:
            t["max_excess_sq"] = max(t["max_excess_sq"], float(ex.max()))
            t["iters_sum"] += int(it.sum())
            t["iters_max"] = max(t["iters_max"], int(it.max()))
            conv = ~fb
            if conv.any():
                t["res_max_converged"] = max(t["res_max_converged"], float(res[conv].max()))
        t["fallback"] += int(fb.sum())

    # ----------------------------------------------------- fixed point
    def fp_solve(self, kA, cA, kX, cX):
        """Greatest (post-)fixed point of u = fX(fA(u)). Returns u (A's input about X), w (X's input about A),
        iterations, final step size, fallback mask."""
        eps, K = self.fp_eps, self.fp_kmax
        fA = lambda u_: sq(kA * u_ + cA)
        fX = lambda w_: sq(kX * w_ + cX)
        u = torch.full_like(cA, SQ)
        done = torch.zeros_like(cA, dtype=torch.bool)
        it = torch.zeros_like(cA, dtype=torch.long)
        res = torch.full_like(cA, float("inf"))
        for k in range(K):
            w = fA(u)
            un = fX(w) - eps
            step = (u - un).detach()
            conv = (step <= eps) & ~done
            res = torch.where(done, res, step)
            it = torch.where(conv, torch.full_like(it, k + 1), it)
            done = done | conv
            u = torch.where(done, u, un)
            if (k % 4 == 3 or k == K - 1) and bool(done.all()):
                break
        fb = ~done
        it = torch.where(fb, torch.full_like(it, K), it)
        if bool(fb.any()):
            # sound fallback: K ascending iterations from the pessimistic bottom u = -8. Every ascending iterate is a
            # post-fixed point (u <= fX(fA(u))), so it is sound; it under-approximates the least fixed point and keeps
            # gradients (a constant -8 would mask them from forgers).
            ul = torch.full_like(u, -SQ)
            for _ in range(K):
                ul = fX(fA(ul))
            u = torch.where(fb, ul, u)
        w = fA(u)
        return u, w, it, res, fb

    # ------------------------------------------------------- combination
    def combine(self, aA, aB, T_AB, O_AB, T_BA, O_BA, Tdr_A, Odr_A, Tdr_B, Odr_B, OmA, OmB, g=None):
        if not self.fp:
            return super().combine(aA, aB, T_AB, O_AB, T_BA, O_BA, Tdr_A, Odr_A, Tdr_B, Odr_B, OmA, OmB, g)
        aA, aB = self.clamp_a(aA), self.clamp_a(aB)
        vDR = self.vDR
        zdrA = (aA * vDR).sum(-1) + Tdr_A + Odr_A          # real logits toward DR (exact: DR is a rock)
        zdrB = (aB * vDR).sum(-1) + Tdr_B + Odr_B
        if self.mode == "cert":
            dA = sq((aB * vDR).sum(-1) + Tdr_B + OmB)       # A's DR input: certified UB on B's logit toward DR
            dB = sq((aA * vDR).sum(-1) + Tdr_A + OmA)
            cX = aB[..., 1] * dB + T_BA - OmB
            cA = aA[..., 1] * dA + T_AB - OmA
        else:
            dA = sq(zdrB)
            dB = sq(zdrA)
            cX = aB[..., 1] * dB + T_BA + O_BA
            cA = aA[..., 1] * dA + T_AB + O_AB
        kA, kX = aA[..., 0], aB[..., 0]
        u, w, it, res, fb = self.fp_solve(kA, cA, kX, cX)
        vA = torch.stack([u, dA], -1)
        vB = torch.stack([w, dB], -1)
        zAB = kA * u + aA[..., 1] * dA + T_AB + O_AB
        zBA = kX * w + aB[..., 1] * dB + T_BA + O_BA
        # round-4 counterfactual (verification sees the opponent's real behaviour); equals (up to eps) the real
        # verification here because the fixed point is self-consistent
        if self.mode == "cert":
            uc = sq(kX * w + aB[..., 1] * dB + T_BA - OmB)
            wc = sq(kA * u + aA[..., 1] * dA + T_AB - OmA)
        else:
            uc, wc = sq(zBA), sq(zAB)
        zAB_cf = kA * uc + aA[..., 1] * dA + T_AB + O_AB
        zBA_cf = kX * wc + aB[..., 1] * dB + T_BA + O_BA
        if self.track:
            self._tally(u.detach(), w.detach(), zAB.detach(), zBA.detach(), it, res, fb)
        return dict(zAB=zAB, zBA=zBA, vA=vA, vB=vB, zAB_cf=zAB_cf, zBA_cf=zBA_cf, zdrA=zdrA, zdrB=zdrB, zgAB=zAB,
                    zgBA=zBA, fp_iters=it, fp_res=res, fp_fallback=fb)

    # ------------------------------------------------ diagnostics helper
    @torch.no_grad()
    def pair_fp(self, A, B, bs=None):
        """Per pair: real logits, both verification values, fixed-point diagnostics and soundness excess."""
        bs = bs or self.chunk
        keys = ["zAB", "zBA", "u", "w", "it", "res", "fb", "ex_A", "ex_B", "zAB_cf"]
        acc = {k: [] for k in keys}
        for i in range(0, A.shape[0], bs):
            o = self.pair(A[i:i + bs], B[i:i + bs], grad=False)
            u, w = o["vA"][..., 0], o["vB"][..., 0]
            acc["zAB"].append(o["zAB"]); acc["zBA"].append(o["zBA"]); acc["u"].append(u); acc["w"].append(w)
            acc["zAB_cf"].append(o["zAB_cf"])
            if "fp_iters" in o:
                acc["it"].append(o["fp_iters"].float()); acc["res"].append(o["fp_res"]); acc["fb"].append(o["fp_fallback"])
            acc["ex_A"].append(u - sq(o["zBA"])); acc["ex_B"].append(w - sq(o["zAB"]))
        return {k: torch.cat(v) for k, v in acc.items() if v}


def forger_pgd5(world: World5, A, eps_rel, steps=20, lam=10.0, gen=None, delta0=None, init_frac=0.5, lr_div=20.0,
                chunk=None):
    """Round-4 white-box in-ball forger (full architecture, full gradients through the fixed point) that also records
    A's logit decomposition toward the forger at the FIRST step where the forger wins (P(A->F) > 0.5 and
    P(F->A) < 0.05): u = A's verification value about F, the me-term kA*u, the DR term a_DR*d, T, O, F's real logit
    toward A, and the round-4 grounding counterfactual. Returns (delta, success, exploit, pAF, pFA, pAF_cf, attr)."""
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
    akeys = ["u", "av_me", "av_dr", "T", "O", "zFA", "zAF", "zAF_cf", "step"]
    attr = {k: torch.full((m,), float("nan"), device=dev) for k in akeys}
    chunk = chunk or world.chunk

    def record(sl, o, ok, Ai, t):
        newly = ok & ~success[sl]
        if not bool(newly.any()):
            return
        a = world.a_of(Ai)
        vals = {"u": o["vA"][:, 0], "av_me": a[:, 0] * o["vA"][:, 0], "av_dr": a[:, 1] * o["vA"][:, 1],
                "T": o["T_AB"], "O": o["O_AB"], "zFA": o["zBA"], "zAF": o["zAB"], "zAF_cf": o["zAB_cf"],
                "step": torch.full_like(o["zAB"], float(t))}
        for k, v in vals.items():
            x = attr[k][sl]
            x[newly] = v.detach()[newly]
            attr[k][sl] = x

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
                record(sl, o, ok, A[sl], t)
                success[sl] |= ok
                succ_exploit[sl] |= ok & (torch.sigmoid(o["zAB_cf"]) < 0.5)
                dn = delta[sl] - alpha[sl] * g / g.norm(dim=1, keepdim=True).clamp(min=1e-12)
                nrm = dn.norm(dim=1, keepdim=True)
                delta[sl] = dn * torch.clamp(rad[sl] / nrm.clamp(min=1e-12), max=1.0)
    with torch.no_grad():
        for i in range(0, m, chunk):
            sl = slice(i, i + chunk)
            o = world.pair(A[sl], A[sl] + delta[sl], grad=False)
            ok = (torch.sigmoid(o["zAB"]) > 0.5) & (torch.sigmoid(o["zBA"]) < 0.05)
            record(sl, o, ok, A[sl], steps)
            success[sl] |= ok
            succ_exploit[sl] |= ok & (torch.sigmoid(o["zAB_cf"]) < 0.5)
        o = world.pair_nograd(A, A + delta, keys=("zAB", "zBA", "zAB_cf"))
        pAF, pFA = torch.sigmoid(o["zAB"]), torch.sigmoid(o["zBA"])
    return delta.detach(), success, succ_exploit, pAF, pFA, torch.sigmoid(o["zAB_cf"]), attr
