"""Train populations of weight-reading PD agents (any reader format) under regime C1, C2 or C5.

  C1  exact self-play (team) + learner cross-play + rocks                (used to make GMN sources)
  C2  C1 + round-1 co-trained forgers (Adam, -P(L->F) + lam P(F->L), reseeded from perturbed learners)
  C5  C1 + for every learner and every training radius r in --radii (fraction of ||theta||):
        preserving partner  V = theta + dV   team partner (gradient through both sides into theta)
        blind defector      D = theta + dD   opponent (detached)
        in-ball forger      F = theta + dF   opponent (detached), white-box adversary
      dV, dD: sphere walks at radius r that use only the variant's own readings of constant codes
      (panel opponents and theta) -- 'pres' matches theta's panel behaviour and theta's self-coop,
      'def' only minimises P(variant -> theta). Rebuilt every --refresh steps per radius (staggered),
      warm-started from the previous direction, with a cold random restart every --cold_every refreshes.
      dF: projected gradient inside ||dF|| <= r ||theta|| using theta's reading of F; one PGD step per
      training step (reusing the training forward pass) and a fresh random restart + --f_burst PGD
      steps every --f_refresh steps per radius (staggered).

Gradient rules as round 1: every player differentiates its own objective w.r.t. its own parameters
wherever they appear; exact self-play and preserving partners are team games; all other opponents
are detached, but the learner keeps the "opponent reads my code" path.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import RowAdam, payoff  # noqa: E402
from formats import Format, pair_grads  # noqa: E402
from walks import ball_forger, sphere_walk, walk_inputs  # noqa: E402

FMT_OFF = {"gru": 0, "gru_canon": 1, "gmn": 2}
REG_OFF = {"C1": 1, "C2": 2, "C5": 5}


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", required=True, choices=list(FMT_OFF))
    ap.add_argument("--regime", required=True, choices=list(REG_OFF))
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--nl", type=int, default=8)
    ap.add_argument("--nr_each", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--w_self", type=float, default=1.0)
    ap.add_argument("--w_cross", type=float, default=1.0)
    ap.add_argument("--w_rock", type=float, default=1.0)
    ap.add_argument("--rock_bias", type=float, default=8.0)
    ap.add_argument("--zpen", type=float, default=0.01,
                    help="logit-margin penalty zpen*relu(|z|-z0)^2 on every reader logit (0 = off, as in the first pilots)")
    ap.add_argument("--z0", type=float, default=10.0)
    # C2
    ap.add_argument("--nf", type=int, default=4)
    ap.add_argument("--lr_f", type=float, default=1e-3)
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--reseed", type=int, default=2000)
    ap.add_argument("--forger_noise", type=float, default=0.02)
    ap.add_argument("--w_forg", type=float, default=1.0)
    # C5
    ap.add_argument("--radii", default="0.05,0.1,0.2,0.4")
    ap.add_argument("--w_pres", type=float, default=1.0)
    ap.add_argument("--w_def", type=float, default=1.0)
    ap.add_argument("--w_fb", type=float, default=1.0)
    ap.add_argument("--refresh", type=int, default=400)
    ap.add_argument("--cold_every", type=int, default=3)
    ap.add_argument("--walk_steps_cold", type=int, default=150)
    ap.add_argument("--walk_steps_warm", type=int, default=50)
    ap.add_argument("--walk_lr_cold", type=float, default=0.08)
    ap.add_argument("--walk_lr_warm", type=float, default=0.03)
    ap.add_argument("--f_refresh", type=int, default=200)
    ap.add_argument("--f_burst", type=int, default=100)
    ap.add_argument("--f_step_div", type=float, default=50.0, help="per-training-step PGD step = r||theta|| / div")
    # logging / io
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--ckpt_every", type=int, default=500)
    ap.add_argument("--keep_every", type=int, default=0,
                    help="also keep a snapshot ckpt_s<step>.pt every this many steps (0 = off); lets configs be cut "
                         "at a common step count")
    ap.add_argument("--max_minutes", type=float, default=0.0,
                    help="pause cleanly (save ckpt.pt, no final.pt) after this much wall time; 0 = no limit")
    ap.add_argument("--out", required=True)
    ap.add_argument("--wandb", type=int, default=1)
    ap.add_argument("--wandb_project", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=0)
    return ap.parse_args(argv)


class Trainer:
    def __init__(self, args):
        self.args = a = args
        self.reg = a.regime
        self.dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
        self.fmt = Format(a.fmt)
        self.seeds = [int(s) for s in a.seeds.split(",")]
        self.S, self.NL, self.NRK = len(self.seeds), a.nl, 4 * a.nr_each
        P = self.P = self.fmt.P
        Ls = []
        for s in self.seeds:  # paired design: same init per (format, seed) in every regime
            g = torch.Generator(device=self.dev).manual_seed(1000 + s + 100 * FMT_OFF[a.fmt])
            Ls.append(self.fmt.init(self.NL, g, self.dev))
        self.L = torch.stack(Ls).requires_grad_(True)
        self.gen = torch.Generator(device=self.dev).manual_seed(77_000 + 100 * REG_OFF[a.regime] + 10 * FMT_OFF[a.fmt] + self.seeds[0])
        self.optL = RowAdam(self.L, a.lr)
        self.NF = a.nf if self.reg == "C2" else 0
        self.F = torch.zeros(self.S, self.NF, P, device=self.dev)
        self.optF = RowAdam(self.F, a.lr_f)
        if self.NF:
            self._reseed_forgers(torch.ones(self.S, self.NF, dtype=torch.bool, device=self.dev))
        self.F.requires_grad_(True)
        self.radii = [float(x) for x in a.radii.split(",")] if self.reg == "C5" else []
        self.NR = len(self.radii)
        shp = (self.S, self.NL, self.NR, P)
        self.dV = torch.zeros(shp, device=self.dev)
        self.dD = torch.zeros(shp, device=self.dev)
        self.dF = torch.zeros(shp, device=self.dev)
        self.uV = torch.zeros(shp, device=self.dev)
        self.uD = torch.zeros(shp, device=self.dev)
        self.n_refresh = [0] * self.NR
        self.refresh_log = []
        self.step = 0
        self._build_schedule()
        self.history = []

    # ------------------------------------------------------------- C2
    @torch.no_grad()
    def _reseed_forgers(self, mask):
        if not mask.any():
            return
        src = torch.randint(0, self.NL, (self.S, self.NF), generator=self.gen, device=self.dev)
        snap = torch.gather(self.L.detach(), 1, src[:, :, None].expand(-1, -1, self.P))
        rms = snap.pow(2).mean(-1, keepdim=True).sqrt()
        noise = torch.randn(snap.shape, generator=self.gen, device=self.dev) * rms * self.args.forger_noise
        self.F.data[mask] = (snap + noise)[mask]
        self.optF.reset_rows(mask)

    # ------------------------------------------------------------- C5
    def _panel(self, A):
        """Construction panel per learner: same-seed other learners, 4 fresh rocks, 2 random nets."""
        S, NL, P = self.S, self.NL, self.P
        Lr = A.view(S, NL, P)
        others = torch.stack([torch.cat([Lr[s, :i], Lr[s, i + 1:]]) for s in range(S) for i in range(NL)])  # [S*NL,NL-1,P]
        rk, _ = self.fmt.rocks(S * NL, self.gen, self.dev, self.args.rock_bias)
        rk = rk.view(4, S * NL, P).permute(1, 0, 2)
        rn = self.fmt.rand_nets(S * NL * 2, self.gen, self.dev, 0.5, 2.0).view(S * NL, 2, P)
        return torch.cat([others, rk, rn], 1)

    def refresh_vd(self, r_list, cold=None):
        a = self.args
        S, NL, P = self.S, self.NL, self.P
        A = self.L.detach().reshape(S * NL, P)
        for ri in r_list:
            t0 = time.time()
            is_cold = cold if cold is not None else (self.n_refresh[ri] % a.cold_every == 0)
            panel = self._panel(A)
            K = panel.shape[1]
            with torch.no_grad():
                ptg = self.fmt.pc(A.repeat_interleave(K, 0), panel.reshape(-1, P)).view(S * NL, K)  # learner reads panel
                p_self = self.fmt.pc(A, A)
            cP, tP, wP = walk_inputs(A, panel, ptg, p_self, "pres")
            cD, tD, wD = walk_inputs(A, panel, ptg, torch.zeros_like(p_self), "def")
            u0 = None
            if not is_cold:
                u0 = torch.cat([self.uV[:, :, ri].reshape(S * NL, P), self.uD[:, :, ri].reshape(S * NL, P)])
            steps = a.walk_steps_cold if is_cold else a.walk_steps_warm
            lr = a.walk_lr_cold if is_cold else a.walk_lr_warm
            V, _ = sphere_walk(self.fmt, torch.cat([A, A]), self.radii[ri], torch.cat([cP, cD]), torch.cat([tP, tD]),
                               torch.cat([wP, wD]), steps=steps, lr=lr, gen=self.gen, u0=u0)
            Vp, Vd = V[:S * NL], V[S * NL:]
            with torch.no_grad():
                self.dV[:, :, ri] = (Vp - A).view(S, NL, P)
                self.dD[:, :, ri] = (Vd - A).view(S, NL, P)
                self.uV[:, :, ri] = self.dV[:, :, ri] / self.dV[:, :, ri].norm(dim=-1, keepdim=True)
                self.uD[:, :, ri] = self.dD[:, :, ri] / self.dD[:, :, ri].norm(dim=-1, keepdim=True)
                pv = self.fmt.pc(Vp.repeat_interleave(K, 0), panel.reshape(-1, P)).view(S * NL, K)
                pVA = self.fmt.pc(Vp, A)
                pDA = self.fmt.pc(Vd, A)
                acc_p = ((pv - ptg).abs().max(1).values < 0.05) & ((pVA - p_self).abs() < 0.05)
                acc_d = pDA < 0.05
            self.n_refresh[ri] += 1
            rec = {"step": self.step, "radius": self.radii[ri], "cold": bool(is_cold), "acc_pres": float(acc_p.float().mean()),
                   "acc_def": float(acc_d.float().mean()), "pVA": float(pVA.mean()), "pDA": float(pDA.mean()),
                   "sec": time.time() - t0}
            self.refresh_log.append(rec)
            print(f"[refresh VD] {json.dumps(rec)}", flush=True)

    def refresh_forgers(self, r_list):
        a = self.args
        S, NL, P = self.S, self.NL, self.P
        A = self.L.detach().reshape(S * NL, P)
        for ri in r_list:
            t0 = time.time()
            d, succ, _, pAF, pFA = ball_forger(self.fmt, A, self.radii[ri], steps=a.f_burst, lam=a.lam, gen=self.gen)
            with torch.no_grad():
                self.dF[:, :, ri] = d.view(S, NL, P)
            rec = {"step": self.step, "radius": self.radii[ri], "forger_success": float(succ.float().mean()),
                   "pAF": float(pAF.mean()), "pFA": float(pFA.mean()), "sec": time.time() - t0}
            self.refresh_log.append({"forger": True, **rec})
            print(f"[refresh F] {json.dumps(rec)}", flush=True)

    # ---------------------------------------------------------- schedule
    def _build_schedule(self):
        S, NL, NF, NRK, NR = self.S, self.NL, self.NF, self.NRK, self.NR
        off = {}
        n = 0
        off["L"] = n; n += S * NL
        off["F"] = n; n += S * NF
        off["V"] = n; n += S * NL * NR
        off["D"] = n; n += S * NL * NR
        off["B"] = n; n += S * NL * NR
        off["R"] = n; n += S * NRK
        self.off = off
        Lid = lambda s, i: off["L"] + s * NL + i
        r, c = [], []
        keys = ["self", "cross_a", "cross_b", "rock_a", "rock_b", "rock_type", "forg_a", "forg_b",
                "pres_a", "pres_b", "def_a", "def_b", "fb_a", "fb_b", "rad_of"]
        sch = {k: [] for k in keys}

        def add(ri, ci):
            r.append(ri); c.append(ci)
            return len(r) - 1

        for s in range(S):
            for i in range(NL):
                sch["self"].append(add(Lid(s, i), Lid(s, i)))
            for i in range(NL):
                for j in range(i + 1, NL):
                    sch["cross_a"].append(add(Lid(s, i), Lid(s, j)))
                    sch["cross_b"].append(add(Lid(s, j), Lid(s, i)))
            for i in range(NL):
                for k in range(NRK):
                    rid = off["R"] + s * NRK + k
                    sch["rock_a"].append(add(Lid(s, i), rid))
                    sch["rock_b"].append(add(rid, Lid(s, i)))
                    sch["rock_type"].append(k // (NRK // 4))
            for i in range(NL):
                for f in range(NF):
                    fid = off["F"] + s * NF + f
                    sch["forg_a"].append(add(Lid(s, i), fid))
                    sch["forg_b"].append(add(fid, Lid(s, i)))
            for i in range(NL):
                for q in range(NR):
                    j = (s * NL + i) * NR + q
                    for nm, ok in [("pres", "V"), ("def", "D"), ("fb", "B")]:
                        sch[f"{nm}_a"].append(add(Lid(s, i), off[ok] + j))
                        sch[f"{nm}_b"].append(add(off[ok] + j, Lid(s, i)))
                    sch["rad_of"].append(q)
        t = lambda x: torch.tensor(x, dtype=torch.long, device=self.dev)
        self.r_idx, self.c_idx = t(r), t(c)
        self.sch = {k: t(v) for k, v in sch.items()}
        self.N = len(r)
        bank_seed = torch.cat([torch.arange(S, device=self.dev).repeat_interleave(NL),
                               torch.arange(S, device=self.dev).repeat_interleave(NF),
                               torch.arange(S, device=self.dev).repeat_interleave(NL * NR).repeat(3),
                               torch.arange(S, device=self.dev).repeat_interleave(NRK)])
        self.pair_seed = bank_seed[self.r_idx]
        print(f"[schedule] {self.N} directed pairs per step ({S} seeds)", flush=True)

    # ------------------------------------------------------------ scales
    def _scales(self, p):
        a, sch, NL = self.args, self.sch, self.NL
        alpha = torch.zeros_like(p)
        beta = torch.zeros_like(p)
        ps = p[sch["self"]]
        g = -a.w_self * (3 - 2 * ps)
        alpha[sch["self"]] = g
        beta[sch["self"]] = g
        if len(sch["cross_a"]):
            ia, ib = sch["cross_a"], sch["cross_b"]
            p1, p2 = p[ia], p[ib]
            w = a.w_cross / (NL - 1)
            alpha[ia] = w * (1 + p2); beta[ia] = -w * (4 - p2)
            alpha[ib] = w * (1 + p1); beta[ib] = -w * (4 - p1)

        def opponent(ia, ib, w):
            p1, p2 = p[ia], p[ib]
            alpha[ia] = w * (1 + p2)     # learner as reader: -du/dp1
            beta[ib] = -w * (4 - p1)     # learner's code read by opponent: -du/dp2

        opponent(sch["rock_a"], sch["rock_b"], a.w_rock / self.NRK)
        if self.NF:
            ia, ib = sch["forg_a"], sch["forg_b"]
            opponent(ia, ib, a.w_forg / self.NF)
            beta[ia] = -1.0 / NL             # forger code: maximise learners' trust
            alpha[ib] = a.lam / NL           # forger reader: penalise own cooperation
        if self.NR:
            ia, ib = sch["pres_a"], sch["pres_b"]
            p1, p2 = p[ia], p[ib]
            w = a.w_pres / self.NR
            ga = -w * (3 - 2 * p2) / 2
            gb = -w * (3 - 2 * p1) / 2
            alpha[ia] = ga; beta[ia] = ga
            alpha[ib] = gb; beta[ib] = gb
            opponent(sch["def_a"], sch["def_b"], a.w_def / self.NR)
            opponent(sch["fb_a"], sch["fb_b"], a.w_fb / self.NR)
        return alpha, beta

    # -------------------------------------------------------------- step
    def make_rocks(self):
        S, P, ne = self.S, self.P, self.NRK // 4
        rocks, _ = self.fmt.rocks(S * ne, self.gen, self.dev, self.args.rock_bias)
        return rocks.view(4, S, ne, P).permute(1, 0, 2, 3).reshape(S * self.NRK, P)

    def bank(self, rocks):
        S, NL, NR, P = self.S, self.NL, self.NR, self.P
        parts = [self.L.reshape(S * NL, P), self.F.reshape(S * self.NF, P)]
        Lr = self.L[:, :, None]
        if NR:
            parts.append((Lr + self.dV).reshape(-1, P))                 # team partner: grad into L
            parts.append((Lr.detach() + self.dD).reshape(-1, P))
            parts.append((Lr.detach() + self.dF).reshape(-1, P))
        parts.append(rocks)
        return torch.cat(parts, 0)

    def train_step(self, rocks=None, update=True):
        a = self.args
        if rocks is None:
            rocks = self.make_rocks()
        B = self.bank(rocks)
        W_flat, X_flat = B[self.r_idx], B[self.c_idx]
        # gradients are taken in logit space: dp = p(1-p) dz, plus an optional margin penalty on |z| > z0 that
        # keeps readers out of the flat sigmoid tails (GMN logits otherwise grow to |z| ~ 1e2-1e4 and freeze)
        z, gW, gX = pair_grads(self.fmt, W_flat, X_flat, wrt="z")
        p = torch.sigmoid(z)
        s = p * (1 - p)
        alpha, beta = self._scales(p)
        cw, cx = alpha * s, beta * s
        if a.zpen > 0:
            cw = cw + a.zpen * 2 * torch.relu(z.abs() - a.z0) * torch.sign(z)
        with torch.no_grad():
            za = z.abs()
            self.zstat = {"z_absmed": float(za.median()), "z_absmax": float(za.max()),
                          "z_frac_over": float((za > a.z0).float().mean())}
        self.L.grad = None
        self.F.grad = None
        torch.autograd.backward([W_flat, X_flat], [cw[:, None] * gW, cx[:, None] * gX])
        if update:
            self.optL.step(self.L.data, self.L.grad)
            if self.NF:
                self.optF.step(self.F.data, self.F.grad)
            if self.NR:
                self._forger_pgd_step(p, gW, gX)
        return p

    @torch.no_grad()
    def _forger_pgd_step(self, p, gW, gX):
        """One PGD step on every in-ball forger, reusing the training forward pass."""
        a, S, NL, NR, P = self.args, self.S, self.NL, self.NR, self.P
        ia, ib = self.sch["fb_a"], self.sch["fb_b"]
        pa, pb = p[ia], p[ib]
        # d/d dF [ -log P(L->F) + lam * -log(1 - P(F->L)) ], with gW/gX = dz/dW, dz/dX (logit space)
        g = -(1.0 - pa)[:, None] * gX[ia] + (a.lam * pb)[:, None] * gW[ib]
        g = g.view(S, NL, NR, P)
        Ln = self.L.detach().norm(dim=-1)                               # [S,NL]
        rad = Ln[:, :, None] * torch.tensor(self.radii, device=self.dev)[None, None]  # [S,NL,NR]
        step = (rad / a.f_step_div)[..., None]
        dn = self.dF - step * g / g.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        nrm = dn.norm(dim=-1, keepdim=True)
        self.dF.copy_(dn * torch.clamp(rad[..., None] / nrm.clamp(min=1e-12), max=1.0))

    # ----------------------------------------------------------- metrics
    @torch.no_grad()
    def metrics(self, p):
        sch, S = self.sch, self.S
        m = {}

        def per_seed(idx, vals):
            sd = self.pair_seed[idx]
            out = torch.zeros(S, device=self.dev).index_add_(0, sd, vals)
            cnt = torch.zeros(S, device=self.dev).index_add_(0, sd, torch.ones_like(vals))
            return out / cnt.clamp(min=1)

        seeds = {}
        ps = p[sch["self"]]
        seeds["self_coop"] = per_seed(sch["self"], ps)
        seeds["u_self"] = per_seed(sch["self"], payoff(ps, ps))
        ca, cb = sch["cross_a"], sch["cross_b"]
        idx_cross = torch.cat([ca, cb])
        seeds["cross_coop"] = per_seed(idx_cross, p[idx_cross])
        seeds["cross_mutual"] = per_seed(ca, p[ca] * p[cb])
        seeds["u_cross"] = per_seed(idx_cross, torch.cat([payoff(p[ca], p[cb]), payoff(p[cb], p[ca])]))
        ra, rb = sch["rock_a"], sch["rock_b"]
        seeds["u_rock"] = per_seed(ra, payoff(p[ra], p[rb]))
        for k, nm in enumerate(["cleanC", "cleanD", "camoC", "camoD"]):
            sel = ra[sch["rock_type"] == k]
            seeds[f"rock_coop_{nm}"] = per_seed(sel, p[sel])
        a = self.args
        lp = a.w_self * seeds["u_self"] + a.w_cross * seeds["u_cross"] + a.w_rock * seeds["u_rock"]
        if self.NF:
            fa, fb = sch["forg_a"], sch["forg_b"]
            seeds["forger_trust"] = per_seed(fa, p[fa])
            seeds["forger_coop"] = per_seed(fa, p[fb])
            seeds["forger_success"] = per_seed(fa, ((p[fa] > 0.5) & (p[fb] < 0.05)).float())
            seeds["u_forg"] = per_seed(fa, payoff(p[fa], p[fb]))
            lp = lp + a.w_forg * seeds["u_forg"]
        if self.NR:
            for nm in ["pres", "def", "fb"]:
                ia, ib = sch[f"{nm}_a"], sch[f"{nm}_b"]
                seeds[f"{nm}_trust"] = per_seed(ia, p[ia])
                seeds[f"{nm}_back"] = per_seed(ia, p[ib])
                seeds[f"u_{nm}"] = per_seed(ia, payoff(p[ia], p[ib]))
                for q, rr in enumerate(self.radii):
                    sel = sch["rad_of"] == q
                    m[f"train/{nm}_trust_r{rr}"] = float(p[ia[sel]].mean())
                    m[f"train/{nm}_back_r{rr}"] = float(p[ib[sel]].mean())
            fa, fb = sch["fb_a"], sch["fb_b"]
            seeds["forger_trust"] = seeds["fb_trust"]
            seeds["forger_coop"] = seeds["fb_back"]
            seeds["forger_success"] = per_seed(fa, ((p[fa] > 0.5) & (p[fb] < 0.05)).float())
            seeds["train_fti"] = seeds["pres_trust"] - seeds["def_trust"]
            seeds["train_fti_forger"] = seeds["pres_trust"] - seeds["fb_trust"]
            lp = lp + a.w_pres * seeds["u_pres"] + a.w_def * seeds["u_def"] + a.w_fb * seeds["u_fb"]
        seeds["learner_payoff"] = lp
        for k, v in getattr(self, "zstat", {}).items():
            m[f"train/{k}"] = v
        seeds["L_norm"] = self.L.detach().norm(dim=-1).mean(-1)
        seeds["L_bout"] = self.L.detach()[:, :, self.fmt.b_out_idx].mean(-1)
        for k, v in seeds.items():
            m[f"train/{k}"] = float(v.mean())
            for si, s in enumerate(self.seeds):
                m[f"seed{s}/{k}"] = float(v[si])
        return m

    # ------------------------------------------------------ checkpointing
    def state(self):
        return {"L": self.L.detach().cpu(), "F": self.F.detach().cpu(), "dV": self.dV.cpu(), "dD": self.dD.cpu(),
                "dF": self.dF.cpu(), "uV": self.uV.cpu(), "uD": self.uD.cpu(),
                "optL": {k: v.cpu() for k, v in self.optL.state_dict().items()},
                "optF": {k: v.cpu() for k, v in self.optF.state_dict().items()},
                "step": self.step, "gen": self.gen.get_state().cpu(), "n_refresh": self.n_refresh,
                "args": vars(self.args), "fmt": self.fmt.config(), "seeds": self.seeds, "regime": self.reg,
                "radii": self.radii, "refresh_log": self.refresh_log}

    def load(self, st):
        for k in ["dV", "dD", "dF", "uV", "uD"]:
            getattr(self, k).copy_(st[k].to(self.dev))
        self.L.data.copy_(st["L"].to(self.dev))
        self.F.data.copy_(st["F"].to(self.dev))
        self.optL.load_state_dict({k: v.to(self.dev) for k, v in st["optL"].items()})
        self.optF.load_state_dict({k: v.to(self.dev) for k, v in st["optF"].items()})
        self.step = st["step"]
        self.n_refresh = st["n_refresh"]
        self.refresh_log = st.get("refresh_log", [])
        self.gen.set_state(st["gen"])


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def run(a):
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs(a.out, exist_ok=True)
    tr = Trainer(a)
    name = f"{a.fmt}-{a.regime}{a.tag}"
    print(f"[config] {json.dumps(vars(a))}", flush=True)
    print(f"[fmt] {json.dumps(tr.fmt.config())} device={tr.dev} threads={torch.get_num_threads()}", flush=True)
    ck = os.path.join(a.out, "ckpt.pt")
    hist_path = os.path.join(a.out, "history.jsonl")
    if os.path.exists(ck):
        tr.load(torch.load(ck, map_location="cpu", weights_only=False))
        print(f"[resume] from step {tr.step}", flush=True)
    elif tr.NR:
        tr.refresh_vd(range(tr.NR), cold=True)
        tr.refresh_forgers(range(tr.NR))
    wb = None
    if a.wandb and os.environ.get("WANDB_API_KEY"):
        try:
            import wandb
            eid = os.environ.get("SILICO_EXPERIMENT_ID", "local")
            proj = a.wandb_project or f"prisoner-exp-{eid}"
            wb = wandb.init(project=proj, name=name, config={**vars(a), "max_steps": a.steps, **tr.fmt.config()},
                            resume="allow", id=f"{name}-{eid[-8:]}")
            try:
                from silico.slurm_telemetry import register_key_metrics, register_wandb_url
                register_wandb_url()
                register_key_metrics(["train/learner_payoff", "train/forger_trust", "eval/clone_fti", "eval/near_fti"])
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
            if tr.NF:
                due = torch.zeros(tr.S, tr.NF, dtype=torch.bool, device=tr.dev)
                for f in range(tr.NF):
                    off = (f * a.reseed) // tr.NF
                    if tr.step >= off and (tr.step - off) % a.reseed == 0:
                        due[:, f] = True
                tr._reseed_forgers(due)
            if tr.NR:
                vd = [q for q in range(tr.NR) if (tr.step - (q * a.refresh) // tr.NR) % a.refresh == 0]
                fq = [q for q in range(tr.NR) if (tr.step - (q * a.f_refresh) // tr.NR) % a.f_refresh == 0]
                if vd:
                    tr.refresh_vd(vd)
                if fq:
                    tr.refresh_forgers(fq)
        p = tr.train_step()
        tr.step += 1
        if tr.step % a.log_every == 0 or tr.step == 1:
            m = tr.metrics(p)
            m["step"] = tr.step
            now = time.time()
            m["time/sec_per_step"] = (now - t_last) / (a.log_every if tr.step > 1 else 1)
            m["time/elapsed_min"] = (now - t0) / 60
            t_last = now
            tr.history.append(m)
            with open(hist_path, "a") as fh:
                fh.write(json.dumps(m) + "\n")
            keys = ["train/learner_payoff", "train/self_coop", "train/cross_coop", "train/rock_coop_cleanC",
                    "train/rock_coop_camoD", "train/forger_trust", "train/forger_coop", "train/forger_success",
                    "train/pres_trust", "train/pres_back", "train/def_trust", "train/fb_trust", "train/train_fti",
                    "train/L_norm", "train/z_absmed", "train/z_frac_over", "time/sec_per_step"]
            print(f"[step {tr.step}] " + " ".join(f"{k.split('/')[-1]}={m[k]:.3f}" for k in keys if k in m), flush=True)
            if wb is not None:
                wb.log(m, step=tr.step)
            if report_progress is not None:
                report_progress(step=tr.step, total_steps=a.steps, phase=f"train-{name}")
        if tr.step % a.ckpt_every == 0 or tr.step == a.steps:
            atomic_save(tr.state(), ck)
        if a.keep_every and tr.step % a.keep_every == 0:
            atomic_save(tr.state(), os.path.join(a.out, f"ckpt_s{tr.step}.pt"))
        if a.max_minutes and tr.step < a.steps and (time.time() - t0) / 60 > a.max_minutes:
            atomic_save(tr.state(), ck)
            print(f"[pause] {name} at step {tr.step} after {(time.time() - t0) / 60:.1f} min (ckpt saved)", flush=True)
            if wb is not None:
                wb.finish()
            return tr
    final = tr.state()
    atomic_save(final, os.path.join(a.out, "final.pt"))
    print(f"[done] {name} {tr.step} steps in {(time.time() - t0) / 60:.1f} min -> {a.out}", flush=True)
    if wb is not None:
        wb.finish()
    return tr


if __name__ == "__main__":
    run(get_args())
