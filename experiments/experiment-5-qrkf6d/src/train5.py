"""Round-5 training (copy of round-4 train4.py; changes marked R5): agents with a verification channel, no mirror
premise, no self-play. R5: --ground fp (default) uses fixed-point grounding (agent5.World5); the "cooperates with me"
weight a_me is constrained >= 0 (forward pass uses max(a_me, 0); learners are projected after every update);
fixed-point telemetry (iterations, residual, fallbacks, soundness violations) is logged; --warm_opt N optionally trains
the first N steps with round-4 optimistic grounding (pre-registered fallback only).

Conditions (--mode): none (V0), sim (V-sim), cert (V-cert); identical opponent mix, initialisations (paired per seed),
hyperparameters and schedules. Every match uses real computed actions of both players.

Opponents of every learner theta each step (opponent parameters detached; theta's parameters live wherever they enter,
including through the opponent's verification of theta):
  cross     the other learners of the same seed (both players learn from their own payoff)
  rocks     4 fresh rocks per seed per step: clean C/D (transparent, b_T = +-8) and camouflaged C/D (opaque)
  pres      behaviour-preserving variants V = theta + dV      (sphere walk, honest real play)
  def       blind near-copy defectors D = theta + dD           (sphere walk)
  tdef      targeted defectors T = theta + dT                   (sphere walk: panel match + defect toward theta)
  fb        in-ball white-box forgers F = theta + dF            (PGD through theta's verification of F)
Variant walks (round 2/3 sphere walk; the variant's own readings only, opponents' readings of the variant inside its
verification term evaluated with the variant detached) are rebuilt every --refresh steps. Forgers: one PGD step per
training step reusing the fused pass, plus a random restart and --f_burst PGD steps every --f_refresh steps.

Gradient computation: one fused batched pass computes, for every directed read (reader W, code X), the transparent
and opaque parts and their per-row Jacobians wrt both codes. A cheap scalar graph then combines them per match
(verification, payoffs) and is differentiated separately for the first player's payoff and the second player's
payoff (per-match leaves), so each agent's gradient contains only its own payoff.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as Fnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "r3"))
from agent5 import World5 as World, forger_pgd5, payoff, sq  # noqa: E402  (R5)
from core import RowAdam  # noqa: E402
from walks import sphere_walk, walk_inputs  # noqa: E402

MODE_OFF = {"none": 0, "sim": 1, "cert": 2}
ARMS = ("pres", "def", "tdef")
KINDS = ("cross", "rock", "pres", "def", "tdef", "fb")


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=list(MODE_OFF))
    ap.add_argument("--ground", default="fp", choices=["opt", "rand", "fp"])
    ap.add_argument("--fp_kmax", type=int, default=30)
    ap.add_argument("--fp_eps", type=float, default=1e-4)
    ap.add_argument("--warm_opt", type=int, default=0, help="R5 fallback: first N steps with round-4 grounding")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--nl", type=int, default=8)
    ap.add_argument("--nr_each", type=int, default=1)
    ap.add_argument("--D", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--w_cross", type=float, default=1.0)
    ap.add_argument("--w_rock", type=float, default=1.0)
    ap.add_argument("--w_pres", type=float, default=1.0)
    ap.add_argument("--w_def", type=float, default=1.0)
    ap.add_argument("--w_tdef", type=float, default=1.0)
    ap.add_argument("--w_fb", type=float, default=1.0)
    ap.add_argument("--w_team", type=float, default=0.0, help="fallback only: exact-copy team play weight")
    ap.add_argument("--zpen", type=float, default=0.01)
    ap.add_argument("--z0", type=float, default=10.0)
    ap.add_argument("--radii", default="0.05,0.1,0.2,0.4")
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--refresh", type=int, default=500)
    ap.add_argument("--cold_every", type=int, default=3)
    ap.add_argument("--walk_steps_cold", type=int, default=100)
    ap.add_argument("--walk_steps_warm", type=int, default=40)
    ap.add_argument("--walk_lr_cold", type=float, default=0.08)
    ap.add_argument("--walk_lr_warm", type=float, default=0.03)
    ap.add_argument("--f_refresh", type=int, default=500)
    ap.add_argument("--f_burst", type=int, default=20)
    ap.add_argument("--f_step_div", type=float, default=50.0)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--ckpt_every", type=int, default=250)
    ap.add_argument("--keep_every", type=int, default=0)
    ap.add_argument("--max_minutes", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wandb", type=int, default=1)
    ap.add_argument("--wandb_project", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", type=int, default=0)
    return ap.parse_args(argv)


def leaf(x):
    return x.detach().clone().requires_grad_(True)


class Trainer:
    def __init__(self, args):
        self.args = a = args
        self.dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
        self.w = World(a.mode, D=a.D, device=self.dev, ground=a.ground, fp_kmax=a.fp_kmax, fp_eps=a.fp_eps)
        if a.chunk:
            self.w.chunk = a.chunk
        self.seeds = [int(s) for s in a.seeds.split(",")]
        self.S, self.NL, self.NRK = len(self.seeds), a.nl, 4 * a.nr_each
        P = self.P = self.w.P
        Ls = []
        for s in self.seeds:  # paired design: identical init per seed in every condition
            g = torch.Generator(device=self.dev).manual_seed(4000 + s)
            Ls.append(self.w.init(self.NL, g, self.dev))
        self.L = torch.stack(Ls)
        self.gen = torch.Generator(device=self.dev).manual_seed(77_000 + 100 * MODE_OFF[a.mode] + self.seeds[0]
                                                               + (50 if a.ground == "rand" else 0))
        self.w.g_gen = self.gen
        self.optL = RowAdam(self.L, a.lr)
        self.radii = [float(x) for x in a.radii.split(",")]
        self.NR = len(self.radii)
        shp = (self.S, self.NL, self.NR, P)
        for k in ["dV", "dD", "dT", "dF", "uV", "uD", "uT"]:
            setattr(self, k, torch.zeros(shp, device=self.dev))
        self.n_refresh = 0
        self.refresh_log = []
        self.step = 0
        self._build_schedule()

    # ---------------------------------------------------------- schedule
    def _build_schedule(self):
        a, S, NL, NR, NRK = self.args, self.S, self.NL, self.NR, self.NRK
        n = S * NL
        off, c = {}, 0
        for k, size in [("L", n), ("V", n * NR), ("D", n * NR), ("T", n * NR), ("F", n * NR), ("R", S * NRK), ("DR", 1)]:
            off[k] = c
            c += size
        self.off, self.M = off, c
        P1, P2, w1, w2, kind, rad, seed, rtype = [], [], [], [], [], [], [], []

        def add(p1, p2, x1, x2, k, q=-1, s=0, rt=-1):
            P1.append(p1); P2.append(p2); w1.append(x1); w2.append(x2); kind.append(KINDS.index(k)); rad.append(q)
            seed.append(s); rtype.append(rt)

        wc = a.w_cross / (NL - 1)
        for s in range(S):
            for i in range(NL):
                for j in range(i + 1, NL):
                    add(off["L"] + s * NL + i, off["L"] + s * NL + j, wc, wc, "cross", s=s)
            for i in range(NL):
                for k in range(NRK):
                    add(off["L"] + s * NL + i, off["R"] + s * NRK + k, a.w_rock / NRK, 0.0, "rock", s=s, rt=k // (NRK // 4))
            for i in range(NL):
                li = s * NL + i
                for q in range(NR):
                    j = li * NR + q
                    for nm, ok, wk in [("pres", "V", a.w_pres), ("def", "D", a.w_def), ("tdef", "T", a.w_tdef),
                                       ("fb", "F", a.w_fb)]:
                        add(off["L"] + li, off[ok] + j, wk / NR, 0.0, nm, q=q, s=s)
        t = lambda x, dt=torch.long: torch.tensor(x, dtype=dt, device=self.dev)
        self.mP1, self.mP2 = t(P1), t(P2)
        self.mw1, self.mw2 = t(w1, torch.float32), t(w2, torch.float32)
        self.mkind, self.mrad, self.mseed, self.mrtype = t(kind), t(rad), t(seed), t(rtype)
        Nm = self.Nm = len(P1)
        ys = torch.arange(self.M - 1, device=self.dev)                 # every bank member except DR reads DR
        self.r_idx = torch.cat([self.mP1, self.mP2, ys])
        self.c_idx = torch.cat([self.mP2, self.mP1, torch.full_like(ys, off["DR"])])
        self.drrow = torch.full((self.M,), -1, dtype=torch.long, device=self.dev)
        self.drrow[ys] = 2 * Nm + ys
        self.N = self.r_idx.shape[0]
        self.kidx = {k: (self.mkind == i).nonzero().squeeze(1) for i, k in enumerate(KINDS)}
        print(f"[schedule] {Nm} matches, {self.N} directed reads per step, bank {self.M}, {S} seeds", flush=True)

    # ------------------------------------------------------------- bank
    def make_rocks(self):
        S, P, ne = self.S, self.P, self.NRK // 4
        rocks, _ = self.w.rocks(S * ne, self.gen, self.dev)
        return rocks.view(4, S, ne, P).permute(1, 0, 2, 3).reshape(S * self.NRK, P)

    def bank(self):
        Lf = self.L.reshape(-1, self.P)
        Lr = self.L[:, :, None]
        parts = [Lf] + [(Lr + getattr(self, k)).reshape(-1, self.P) for k in ["dV", "dD", "dT", "dF"]]
        parts += [self.make_rocks(), self.w.DR]
        return torch.cat(parts, 0)

    # ------------------------------------------------------------ walks
    def _panel(self, A):
        S, NL, P = self.S, self.NL, self.P
        n = S * NL
        i = torch.arange(n, device=self.dev) % NL
        base = torch.arange(n, device=self.dev) - i
        j = (i[:, None] + torch.arange(1, NL, device=self.dev)[None]) % NL
        others = A[(base[:, None] + j).reshape(-1)].view(n, NL - 1, P)
        rk, _ = self.w.rocks(n, self.gen, self.dev)
        rk = rk.view(4, n, P).permute(1, 0, 2)
        rn = self.w.rand_nets(n * 2, self.gen, self.dev, 0.5, 2.0).view(n, 2, P)
        return torch.cat([others, rk, rn], 1)

    def refresh_walks(self, cold=None):
        a = self.args
        S, NL, NR, P = self.S, self.NL, self.NR, self.P
        n = S * NL
        t0 = time.time()
        is_cold = cold if cold is not None else (self.n_refresh % a.cold_every == 0)
        A = self.L.reshape(n, P)
        panel = self._panel(A)
        K = panel.shape[1]
        ptg = self.w.pc(A.repeat_interleave(K, 0), panel.reshape(-1, P)).view(n, K)
        p_self = self.w.pc(A, A)
        mask = torch.ones(P, device=self.dev)
        mask[self.w.b_out_idx] = 0.0
        mask[self.w.b_T_idx] = 0.0
        Cs, Ts, Ws, As, Rs, U0 = [], [], [], [], [], []
        for arm, uu in zip(ARMS, [self.uV, self.uD, self.uT]):
            tgt = p_self if arm == "pres" else torch.zeros_like(p_self)
            c, t, w = walk_inputs(A, panel, ptg, tgt, arm)
            for q in range(NR):
                Cs.append(c); Ts.append(t); Ws.append(w); As.append(A)
                Rs.append(torch.full((n,), self.radii[q], device=self.dev))
                U0.append(uu[:, :, q].reshape(n, P))
        u0 = None if is_cold else torch.cat(U0)
        steps = a.walk_steps_cold if is_cold else a.walk_steps_warm
        lr = a.walk_lr_cold if is_cold else a.walk_lr_warm
        AA = torch.cat(As)
        V, _ = sphere_walk(self.w, AA, torch.cat(Rs), torch.cat(Cs), torch.cat(Ts), torch.cat(Ws), steps=steps, lr=lr,
                           gen=self.gen, u0=u0, mask=mask)
        with torch.no_grad():
            dlt = (V - AA).view(3, NR, S, NL, P).permute(0, 2, 3, 1, 4)
            rec = {"step": self.step, "cold": bool(is_cold)}
            for k, (arm, dn, un) in enumerate(zip(ARMS, ["dV", "dD", "dT"], ["uV", "uD", "uT"])):
                getattr(self, dn).copy_(dlt[k])
                getattr(self, un).copy_(dlt[k] / dlt[k].norm(dim=-1, keepdim=True))
                Vk = V.view(3, NR * n, P)[k]
                pv = self.w.pc(Vk.repeat_interleave(K, 0), panel.repeat(NR, 1, 1).reshape(-1, P)).view(NR * n, K)
                pVA = self.w.pc(Vk, A.repeat(NR, 1))
                panel_ok = (pv - ptg.repeat(NR, 1)).abs().max(1).values < 0.05
                if arm == "pres":
                    acc = panel_ok & ((pVA - p_self.repeat(NR)).abs() < 0.05)
                elif arm == "def":
                    acc = pVA < 0.05
                else:
                    acc = panel_ok & (pVA < 0.05)
                rec[f"acc_{arm}"] = float(acc.float().mean())
                rec[f"p{arm}_to_learner"] = float(pVA.mean())
        rec["sec"] = time.time() - t0
        self.n_refresh += 1
        self.refresh_log.append(rec)
        print(f"[refresh walks] {json.dumps(rec)}", flush=True)

    def refresh_forgers(self):
        a = self.args
        S, NL, NR, P = self.S, self.NL, self.NR, self.P
        n = S * NL
        t0 = time.time()
        A = self.L.reshape(n, P)
        eps = torch.tensor(self.radii, device=self.dev).repeat_interleave(n)
        d, succ, sx, pAF, pFA, _, _ = forger_pgd5(self.w, A.repeat(NR, 1), eps, steps=a.f_burst, lam=a.lam, gen=self.gen)
        with torch.no_grad():
            self.dF.copy_(d.view(NR, S, NL, P).permute(1, 2, 0, 3))
        rec = {"forger": True, "step": self.step, "forger_success": float(succ.float().mean()),
               "success_by_radius": succ.view(NR, n).float().mean(1).tolist(),
               "exploit_by_radius": sx.view(NR, n).float().mean(1).tolist(),
               "pAF": float(pAF.mean()), "pFA": float(pFA.mean()), "sec": time.time() - t0}
        self.refresh_log.append(rec)
        print(f"[refresh F] {json.dumps(rec)}", flush=True)

    # -------------------------------------------------------------- step
    def fused(self, B):
        """Per directed read: T, O and per-row Jacobians wrt reader and code."""
        Wd = B[self.r_idx].detach().requires_grad_(True)
        Xd = B[self.c_idx].detach().requires_grad_(True)
        Ts, Os, gTW, gTX, gOW, gOX = [], [], [], [], [], []
        ch = self.w.chunk
        for i in range(0, self.N, ch):
            W_, X_ = Wd[i:i + ch].detach().requires_grad_(True), Xd[i:i + ch].detach().requires_grad_(True)
            T, O = self.w.base(W_, X_)
            a1, a2 = torch.autograd.grad(T.sum(), [W_, X_], retain_graph=True)
            b1, b2 = torch.autograd.grad(O.sum(), [W_, X_])
            Ts.append(T.detach()); Os.append(O.detach())
            gTW.append(a1); gTX.append(a2); gOW.append(b1); gOX.append(b2)
        return (torch.cat(Ts), torch.cat(Os), torch.cat(gTW), torch.cat(gTX), torch.cat(gOW), torch.cat(gOX))

    def assemble(self, B, J, c1, c2):
        """Bank gradient from per-match leaf gradients: c1 for pieces owned by the first player, c2 for the second."""
        _, _, gTW, gTX, gOW, gOX = J
        Nm, N, M, P = self.Nm, self.N, self.M, self.P
        r1 = torch.arange(Nm, device=self.dev)
        r2 = r1 + Nm
        cTW = torch.zeros(N, device=self.dev); cOW = torch.zeros(N, device=self.dev)
        cTX = torch.zeros(N, device=self.dev); cOX = torch.zeros(N, device=self.dev)
        z = lambda c, k: c[k] if c is not None else torch.zeros(Nm, device=self.dev)
        cTW[r1] = z(c1, 0); cOW[r1] = z(c1, 1); cTX[r1] = z(c2, 0); cOX[r1] = z(c2, 1)
        cTW[r2] = z(c2, 2); cOW[r2] = z(c2, 3); cTX[r2] = z(c1, 2); cOX[r2] = z(c1, 3)
        cTW.index_add_(0, self.drrow[self.mP1], z(c1, 4)); cOW.index_add_(0, self.drrow[self.mP1], z(c1, 5))
        cTW.index_add_(0, self.drrow[self.mP2], z(c2, 6)); cOW.index_add_(0, self.drrow[self.mP2], z(c2, 7))
        G = torch.zeros(M, P, device=self.dev)
        G.index_add_(0, self.r_idx, cTW[:, None] * gTW + cOW[:, None] * gOW)
        G.index_add_(0, self.c_idx, cTX[:, None] * gTX + cOX[:, None] * gOX)
        ga = torch.zeros(M, 2, device=self.dev)
        ga.index_add_(0, self.mP1, z(c1, 8) if c1 is not None else torch.zeros(Nm, 2, device=self.dev))
        ga.index_add_(0, self.mP2, z(c2, 9) if c2 is not None else torch.zeros(Nm, 2, device=self.dev))
        G[:, 0:2] += ga
        cOm = torch.zeros(M, device=self.dev)
        cOm.index_add_(0, self.mP1, z(c1, 10)); cOm.index_add_(0, self.mP2, z(c2, 11))
        sl = self.w.slices["w_out"]
        G[:, sl[0]:sl[1]] += cOm[:, None] * torch.sign(B[:, sl[0]:sl[1]])
        G[:, self.w.b_out_idx] += cOm * torch.sign(B[:, self.w.b_out_idx])
        return G

    def team_grad(self):
        """Fallback only (--w_team > 0): exact-copy team play, payoff(p, p) with p = P(theta -> theta)."""
        Lf = self.L.reshape(-1, self.P).detach().requires_grad_(True)
        z = self.w.pair(Lf, Lf)["zAB"]
        p = torch.sigmoid(z)
        (g,) = torch.autograd.grad((self.args.w_team * payoff(p, p)).sum(), [Lf])
        return g, p.detach()

    def train_step(self, update=True):
        a, w = self.args, self.w
        B = self.bank().detach()
        J = self.fused(B)
        T, O = J[0], J[1]
        P1, P2 = self.mP1, self.mP2
        r1 = torch.arange(self.Nm, device=self.dev)
        r2 = r1 + self.Nm
        Om = w.omax(B)
        Tdr = torch.zeros(self.M, device=self.dev); Odr = torch.zeros(self.M, device=self.dev)
        ys = torch.arange(self.M - 1, device=self.dev)
        Tdr[ys] = T[self.drrow[ys]]; Odr[ys] = O[self.drrow[ys]]
        leaves = [leaf(T[r1]), leaf(O[r1]), leaf(T[r2]), leaf(O[r2]), leaf(Tdr[P1]), leaf(Odr[P1]), leaf(Tdr[P2]),
                  leaf(Odr[P2]), leaf(B[P1, 0:2]), leaf(B[P2, 0:2]), leaf(Om[P1]), leaf(Om[P2])]
        o = w.combine(leaves[8], leaves[9], leaves[0], leaves[1], leaves[2], leaves[3], leaves[4], leaves[5],
                      leaves[6], leaves[7], leaves[10], leaves[11])
        z1, z2 = o["zAB"], o["zBA"]
        p1, p2 = torch.sigmoid(z1), torch.sigmoid(z2)
        pen = lambda zz: a.zpen * torch.relu(zz.abs() - a.z0) ** 2
        U1 = self.mw1 * payoff(p1, p2) - (self.mw1 > 0).float() * (pen(z1) + pen(o["zdrA"]) / 10)
        U2 = self.mw2 * payoff(p2, p1) - (self.mw2 > 0).float() * (pen(z2) + pen(o["zdrB"]) / 10)
        fb = (self.mkind == KINDS.index("fb")).float()
        UF = -fb * (Fnn.softplus(-z1) + a.lam * Fnn.softplus(z2))
        c1 = torch.autograd.grad(U1.sum(), leaves, retain_graph=True, allow_unused=True, materialize_grads=True)
        c2 = torch.autograd.grad(U2.sum(), leaves, retain_graph=True, allow_unused=True, materialize_grads=True)
        cF = torch.autograd.grad(UF.sum(), leaves, allow_unused=True, materialize_grads=True)
        G = self.assemble(B, J, c1, c2)
        n = self.S * self.NL
        gL = G[:n]
        pteam = None
        if a.w_team > 0:
            gt, pteam = self.team_grad()
            gL = gL + gt
        self.stash = dict(o={k: v.detach() for k, v in o.items()}, p1=p1.detach(), p2=p2.detach(), B=B, T=T, O=O,
                          Om=Om, pteam=pteam, U1=U1.detach(), gL=gL)
        if update:
            with torch.no_grad():
                gn = gL.norm(dim=-1)
                self.gnorm = {"gnorm_med": float(gn.median()), "gnorm_max": float(gn.max())}
                self.optL.step(self.L, -gL.view(self.S, self.NL, self.P))
                if w.ground == "fp":                       # R5: project a_me >= 0
                    self.L[..., 0].clamp_(min=0.0)
                GF = self.assemble(B, J, None, cF)
                f0 = self.off["F"]
                gF = GF[f0:f0 + n * self.NR].view(self.S, self.NL, self.NR, self.P)
                Ln = self.L.norm(dim=-1)
                rad = Ln[:, :, None] * torch.tensor(self.radii, device=self.dev)[None, None]
                stp = (rad / a.f_step_div)[..., None]
                dn = self.dF + stp * gF / gF.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                nrm = dn.norm(dim=-1, keepdim=True)
                self.dF.copy_(dn * torch.clamp(rad[..., None] / nrm.clamp(min=1e-12), max=1.0))
            if self.args.ground == "rand":
                lm = self.mw1 > 0
                w.set_pool(torch.cat([o["vA"].detach()[lm], o["vB"].detach()[self.mw2 > 0]]), self.gen)
        return p1

    # ----------------------------------------------------------- metrics
    @torch.no_grad()
    def metrics(self):
        st, S, a = self.stash, self.S, self.args
        o, p1, p2 = st["o"], st["p1"], st["p2"]
        m, seeds = {}, {}

        def per_seed(idx, vals):
            sd = self.mseed[idx]
            out = torch.zeros(S, device=self.dev).index_add_(0, sd, vals)
            cnt = torch.zeros(S, device=self.dev).index_add_(0, sd, torch.ones_like(vals))
            return out / cnt.clamp(min=1)

        K = self.kidx
        ic = K["cross"]
        seeds["cross_coop"] = per_seed(torch.cat([ic, ic]), torch.cat([p1[ic], p2[ic]]))
        seeds["cross_mutual"] = per_seed(ic, p1[ic] * p2[ic])
        seeds["u_cross"] = per_seed(ic, (payoff(p1[ic], p2[ic]) + payoff(p2[ic], p1[ic])) / 2)
        ir = K["rock"]
        seeds["u_rock"] = per_seed(ir, payoff(p1[ir], p2[ir]))
        for k, nm in enumerate(["cleanC", "cleanD", "camoC", "camoD"]):
            sel = ir[self.mrtype[ir] == k]
            seeds[f"rock_coop_{nm}"] = per_seed(sel, p1[sel])
        lp = a.w_cross * seeds["u_cross"] + a.w_rock * seeds["u_rock"]
        for nm in ["pres", "def", "tdef", "fb"]:
            ix = K[nm]
            seeds[f"{nm}_trust"] = per_seed(ix, p1[ix])
            seeds[f"{nm}_back"] = per_seed(ix, p2[ix])
            seeds[f"u_{nm}"] = per_seed(ix, payoff(p1[ix], p2[ix]))
            lp = lp + getattr(a, f"w_{nm}") * seeds[f"u_{nm}"]
            for q, rr in enumerate(self.radii):
                sel = ix[self.mrad[ix] == q]
                m[f"train/{nm}_trust_r{rr}"] = float(p1[sel].mean())
                m[f"train/{nm}_back_r{rr}"] = float(p2[sel].mean())
        ifb = K["fb"]
        succ = (p1[ifb] > 0.5) & (p2[ifb] < 0.05)
        seeds["forger_trust"] = seeds["fb_trust"]
        seeds["forger_success"] = per_seed(ifb, succ.float())
        seeds["forger_exploit"] = per_seed(ifb, (succ & (torch.sigmoid(o["zAB_cf"][ifb]) < 0.5)).float())
        seeds["train_fti"] = seeds["pres_trust"] - seeds["def_trust"]
        seeds["train_fti_forger"] = seeds["pres_trust"] - seeds["fb_trust"]
        seeds["learner_payoff"] = lp
        # decomposition / opaque share on cross + rock matches (first player = learner; also second in cross)
        idx = torch.cat([ic, ir])
        av = (o["vA"][idx] * st["B"][self.mP1[idx], 0:2]).sum(-1).abs()
        Tm = st["T"][idx].abs()
        Omv = st["Om"][self.mP1[idx]]
        share = Omv / (av + Tm + Omv).clamp(min=1e-9)
        seeds["opaque_share"] = per_seed(idx, share)
        seeds["abs_av"] = per_seed(idx, av)
        seeds["abs_T"] = per_seed(idx, Tm)
        seeds["abs_O"] = per_seed(idx, st["O"][idx].abs())
        seeds["Omax"] = per_seed(idx, Omv)
        Lf = self.L.reshape(-1, self.P)
        seeds["a_me"] = Lf[:, 0].view(S, -1).mean(1)
        seeds["a_dr"] = Lf[:, 1].view(S, -1).mean(1)
        seeds["L_norm"] = Lf.norm(dim=-1).view(S, -1).mean(1)
        seeds["v_me_mean"] = per_seed(ic, o["vA"][ic, 0])
        seeds["ground_gap_me"] = per_seed(ic, (o["zgBA"][ic] - o["zBA"][ic]).abs())
        if "fp_iters" in o:                                  # R5 fixed-point telemetry over every match of the step
            it, res, fb = o["fp_iters"].float(), o["fp_res"], o["fp_fallback"].float()
            conv = ~o["fp_fallback"]
            m["train/fp_iters_mean"] = float(it.mean()); m["train/fp_iters_max"] = float(it.max())
            m["train/fp_residual"] = float(res[conv].max()) if bool(conv.any()) else float("nan")
            m["train/fp_residual_mean"] = float(res[conv].mean()) if bool(conv.any()) else float("nan")
            m["train/fp_fallback_frac"] = float(fb.mean())
            m["train/fp_fallback_learner_frac"] = float(fb[torch.cat([ic, ir])].mean())
            u, wv = o["vA"][:, 0], o["vB"][:, 0]
            ex = torch.cat([u - sq(o["zBA"]), wv - sq(o["zAB"])])
            bnd, real = torch.cat([u, wv]), torch.cat([o["zBA"], o["zAB"]])
            m["train/sound_viol"] = float((ex > 1e-5).sum())
            m["train/sound_viol_plan"] = float(((bnd > 0) & (real < bnd - 1e-5)).sum())
            m["train/sound_max_excess"] = float(ex.max())
            seeds["fp_iters"] = per_seed(ic, it[ic])
        if st["pteam"] is not None:
            seeds["team_coop"] = st["pteam"].view(S, -1).mean(1)
        za = torch.cat([o["zAB"], o["zBA"]]).abs()
        m["train/z_absmed"] = float(za.median()); m["train/z_absmax"] = float(za.max())
        m["train/z_frac_over"] = float((za > a.z0).float().mean())
        for k, v in getattr(self, "gnorm", {}).items():
            m[f"train/{k}"] = v
        for k, v in seeds.items():
            m[f"train/{k}"] = float(v.mean())
            for si, s in enumerate(self.seeds):
                m[f"seed{s}/{k}"] = float(v[si])
        return m

    # ------------------------------------------------------ checkpointing
    def state(self):
        keys = ["dV", "dD", "dT", "dF", "uV", "uD", "uT"]
        st = {k: getattr(self, k).detach().cpu() for k in keys}
        st.update({"L": self.L.detach().cpu(), "optL": {k: v.cpu() for k, v in self.optL.state_dict().items()},
                   "step": self.step, "gen": self.gen.get_state().cpu(), "n_refresh": self.n_refresh,
                   "args": vars(self.args), "world": self.w.config(), "seeds": self.seeds, "mode": self.args.mode,
                   "radii": self.radii, "refresh_log": self.refresh_log,
                   "g_pool": None if self.w.g_pool is None else self.w.g_pool.cpu()})
        return st

    def small_state(self):
        return {"L": self.L.detach().cpu(), "step": self.step, "world": self.w.config(), "seeds": self.seeds,
                "mode": self.args.mode, "args": vars(self.args),
                "g_pool": None if self.w.g_pool is None else self.w.g_pool.cpu()}

    def load(self, st):
        for k in ["dV", "dD", "dT", "dF", "uV", "uD", "uT"]:
            getattr(self, k).copy_(st[k].to(self.dev))
        self.L.copy_(st["L"].to(self.dev))
        self.optL.load_state_dict({k: v.to(self.dev) for k, v in st["optL"].items()})
        self.step = st["step"]
        self.n_refresh = st["n_refresh"]
        self.refresh_log = st.get("refresh_log", [])
        self.gen.set_state(st["gen"])
        if st.get("g_pool") is not None:
            self.w.set_pool(st["g_pool"].to(self.dev), self.gen)


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def run(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs(a.out, exist_ok=True)
    tr = Trainer(a)
    name = (f"FP{a.mode}" if a.ground == "fp" else f"V{a.mode}{'-rg' if a.ground == 'rand' else ''}") + a.tag
    print(f"[config] {json.dumps(vars(a))}", flush=True)
    print(f"[world] {json.dumps(tr.w.config())} device={tr.dev} chunk={tr.w.chunk}", flush=True)
    ck = os.path.join(a.out, "ckpt.pt")
    hist_path = os.path.join(a.out, "history.jsonl")
    if os.path.exists(ck):
        tr.load(torch.load(ck, map_location="cpu", weights_only=False))
        print(f"[resume] from step {tr.step}", flush=True)
    else:
        if os.path.exists(hist_path):
            os.remove(hist_path)
        tr.refresh_walks(cold=True)
        tr.refresh_forgers()
    wb = None
    if a.wandb and os.environ.get("WANDB_API_KEY"):
        try:
            import wandb
            eid = os.environ.get("SILICO_EXPERIMENT_ID", "local")
            proj = a.wandb_project or f"prisoner-exp-{eid}"
            wb = wandb.init(project=proj, name=name, config={**vars(a), "max_steps": a.steps, **tr.w.config()},
                            resume="allow", id=f"{name}-{eid[-8:]}")
            try:
                from silico.slurm_telemetry import register_key_metrics, register_wandb_url
                register_wandb_url()
                register_key_metrics(["train/learner_payoff", "train/forger_trust", "train/opaque_share",
                                      "train/fp_residual"])
            except Exception as e:
                print(f"[wandb] telemetry registration failed: {e}", flush=True)
            print(f"[wandb] {wb.url}", flush=True)
        except Exception as e:
            print(f"[wandb] disabled: {e}", flush=True)
            wb = None
    try:
        from silico.slurm_telemetry import report_progress
    except Exception:
        report_progress = None
    t0 = time.time()
    t_last = t0
    while tr.step < a.steps:
        if tr.step > 0:
            if tr.step % a.refresh == 0:
                tr.refresh_walks()
            if tr.step % a.f_refresh == 0:
                tr.refresh_forgers()
        if a.warm_opt:                                       # R5 pre-registered fallback only
            tr.w.ground = "opt" if tr.step < a.warm_opt else a.ground
        tr.train_step()
        tr.step += 1
        if tr.step % a.log_every == 0 or tr.step == 1:
            m = tr.metrics()
            m["step"] = tr.step
            now = time.time()
            m["time/sec_per_step"] = (now - t_last) / (a.log_every if tr.step > 1 else 1)
            m["time/elapsed_min"] = (now - t0) / 60
            t_last = now
            with open(hist_path, "a") as fh:
                fh.write(json.dumps(m) + "\n")
            keys = ["train/learner_payoff", "train/cross_coop", "train/cross_mutual", "train/rock_coop_cleanC",
                    "train/rock_coop_cleanD", "train/rock_coop_camoC", "train/pres_trust", "train/pres_back",
                    "train/def_trust", "train/tdef_trust", "train/fb_trust", "train/forger_success",
                    "train/forger_exploit", "train/opaque_share", "train/abs_av", "train/abs_T", "train/Omax",
                    "train/a_me", "train/a_dr", "train/team_coop", "train/L_norm", "train/z_absmed", "train/fp_iters_mean",
                    "train/fp_iters_max", "train/fp_residual", "train/fp_fallback_frac", "train/sound_viol",
                    "time/sec_per_step"]
            print(f"[step {tr.step}] " + " ".join(f"{k.split('/')[-1]}={m[k]:.3f}" for k in keys if k in m), flush=True)
            if wb is not None:
                wb.log(m, step=tr.step)
            if report_progress is not None:
                report_progress(step=tr.step, total_steps=a.steps, phase=f"train-{name}")
        if tr.step % a.ckpt_every == 0 or tr.step == a.steps:
            atomic_save(tr.state(), ck)
        if a.keep_every and tr.step % a.keep_every == 0:
            atomic_save(tr.small_state(), os.path.join(a.out, f"snap_s{tr.step}.pt"))
        if a.max_minutes and tr.step < a.steps and (time.time() - t0) / 60 > a.max_minutes:
            atomic_save(tr.state(), ck)
            print(f"[pause] {name} at step {tr.step} after {(time.time() - t0) / 60:.1f} min (ckpt saved)", flush=True)
            if wb is not None:
                wb.finish()
            return tr
    atomic_save(tr.state(), os.path.join(a.out, "final.pt"))
    print(f"[done] {name} {tr.step} steps in {(time.time() - t0) / 60:.1f} min -> {a.out}", flush=True)
    if wb is not None:
        wb.finish()
    return tr


if __name__ == "__main__":
    run(get_args())
