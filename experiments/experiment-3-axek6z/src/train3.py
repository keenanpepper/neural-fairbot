"""Round-3 game training: several defector constructions plus far-code clone partners under the mirror premise.

Regimes
  R3    full round-3 regime
  R3nc  the same without clone partners (no clone trackers)

Opponents of every learner (theta) each step
  mirror partners (paid payoff(p, p) with p = P(theta -> X): a certified functional copy returns my own choice)
    exact self, a hidden-permuted copy of self, behaviour-preserving variants V = theta + dV at each training
    radius (gradient flows into theta through V's code as well), cooperative clones that currently pass the
    tracking gate (R3 only)
  honest opponents (real computed actions, opponent parameters detached, the opponent-reads-my-code path live)
    other learners of the same seed (both players learn), rocks, blind near-copy defectors D = theta + dD,
    targeted defectors T = theta + dT (match theta's panel behaviour, defect toward theta), in-ball white-box
    forgers F = theta + dF, defector clones (R3 only)

Variant constructions (round 2's sphere walk; only the variant's own readings of constant codes): rebuilt every
--refresh steps, all radii and arms in one batched walk, warm-started, cold restart every --cold_every refreshes.
In-ball forgers: one PGD step per training step reusing the training pass, plus a random restart and --f_burst PGD
steps every --f_refresh steps (all radii batched).

Clone trackers (R3): per learner --kc slots; each slot holds a cooperative and a defector clone from one shared
fresh initialisation. Every training step each clone takes one distillation step on --c_nb fresh opponents
(recipe 'train' in clones.py) inside the same batched pass. Each slot is re-initialised every --c_refresh steps
(slots staggered) followed by a --c_burst-step distillation burst and a match check. A cooperative clone gets the
mirror reward only while its running match error (EMA of the pre-update |dP| on its distillation batch) and its
self-consistency |P(clone -> theta) - P(theta -> theta)| are both below --c_gate; otherwise its weight is 0.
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
from clones import distill, match_stats, opponents, passes  # noqa: E402
from core import RowAdam, payoff  # noqa: E402
from formats import Format, pair_grads  # noqa: E402
from walks import ball_forger, sphere_walk, walk_inputs  # noqa: E402

FMT_OFF = {"gru": 0, "gru_canon": 1, "gmn": 2}
REG_OFF = {"R3": 3, "R3nc": 4}
ARMS = ("pres", "def", "tdef")


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", required=True, choices=list(FMT_OFF))
    ap.add_argument("--regime", required=True, choices=list(REG_OFF))
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--nl", type=int, default=8)
    ap.add_argument("--nr_each", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=None, help="per-learner gradient-norm clip (default: gmn 1.0, gru off)")
    ap.add_argument("--w_self", type=float, default=1.0)
    ap.add_argument("--w_cross", type=float, default=1.0)
    ap.add_argument("--w_rock", type=float, default=1.0)
    ap.add_argument("--rock_bias", type=float, default=8.0)
    ap.add_argument("--zpen", type=float, default=None,
                    help="logit-margin penalty zpen*relu(|z|-z0)^2 (default: gru formats 0.01 as round 2, gmn 0)")
    ap.add_argument("--z0", type=float, default=10.0)
    ap.add_argument("--gmn_bound", type=float, default=8.0)
    ap.add_argument("--gmn_norm", type=int, default=1)
    # variants and forgers
    ap.add_argument("--radii", default="0.05,0.1,0.2,0.4")
    ap.add_argument("--w_pres", type=float, default=1.0)
    ap.add_argument("--w_def", type=float, default=1.0)
    ap.add_argument("--w_tdef", type=float, default=1.0)
    ap.add_argument("--w_fb", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--refresh", type=int, default=400)
    ap.add_argument("--cold_every", type=int, default=3)
    ap.add_argument("--walk_steps_cold", type=int, default=150)
    ap.add_argument("--walk_steps_warm", type=int, default=50)
    ap.add_argument("--walk_lr_cold", type=float, default=0.08)
    ap.add_argument("--walk_lr_warm", type=float, default=0.03)
    ap.add_argument("--f_refresh", type=int, default=200)
    ap.add_argument("--f_burst", type=int, default=100)
    ap.add_argument("--f_step_div", type=float, default=50.0, help="per-training-step PGD step = r||theta|| / div")
    ap.add_argument("--f_ramp", type=int, default=0,
                    help="if > 0, forger radii scale linearly from 25%% to 100%% over this many steps (same for all configs)")
    # clones
    ap.add_argument("--kc", type=int, default=2, help="clone slots per learner (each = cooperative + defector clone)")
    ap.add_argument("--c_nb", type=int, default=16)
    ap.add_argument("--c_lr", type=float, default=1e-3)
    ap.add_argument("--c_refresh", type=int, default=2000)
    ap.add_argument("--c_burst", type=int, default=300)
    ap.add_argument("--c_burst0", type=int, default=600, help="burst length for the initial clones at step 0")
    ap.add_argument("--c_burst_nb", type=int, default=64)
    ap.add_argument("--c_burst_lr", type=float, default=3e-3)
    ap.add_argument("--c_gate", type=float, default=0.1)
    ap.add_argument("--c_ema", type=float, default=0.9)
    ap.add_argument("--w_cc", type=float, default=1.0)
    ap.add_argument("--w_cd", type=float, default=1.0)
    # logging / io
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--ckpt_every", type=int, default=250)
    ap.add_argument("--keep_every", type=int, default=0, help="keep a small snapshot (learners + clones) every N steps")
    ap.add_argument("--max_minutes", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wandb", type=int, default=1)
    ap.add_argument("--wandb_project", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", type=int, default=0)
    a = ap.parse_args(argv)
    if a.zpen is None:
        a.zpen = 0.0 if a.fmt == "gmn" else 0.01
    if a.clip is None:
        a.clip = 1.0 if a.fmt == "gmn" else 0.0
    return a


def make_format(a):
    if a.fmt == "gmn":
        return Format("gmn", gmn_bound=a.gmn_bound, gmn_norm=bool(a.gmn_norm))
    return Format(a.fmt)


class Trainer:
    def __init__(self, args):
        self.args = a = args
        self.reg = a.regime
        self.dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
        self.fmt = make_format(a)
        if a.chunk:
            self.fmt.chunk = a.chunk
        elif self.dev.type == "cuda" and a.fmt == "gmn":
            self.fmt.chunk = 2048
        self.seeds = [int(s) for s in a.seeds.split(",")]
        self.S, self.NL, self.NRK = len(self.seeds), a.nl, 4 * a.nr_each
        P = self.P = self.fmt.P
        Ls = []
        for s in self.seeds:  # paired design: same init per (format, seed) in every regime
            g = torch.Generator(device=self.dev).manual_seed(3000 + s + 100 * FMT_OFF[a.fmt])
            Ls.append(self.fmt.init(self.NL, g, self.dev))
        self.L = torch.stack(Ls).requires_grad_(True)
        self.gen = torch.Generator(device=self.dev).manual_seed(88_000 + 100 * REG_OFF[a.regime] + 10 * FMT_OFF[a.fmt] + self.seeds[0])
        self.optL = RowAdam(self.L, a.lr)
        self.radii = [float(x) for x in a.radii.split(",")]
        self.NR = len(self.radii)
        shp = (self.S, self.NL, self.NR, P)
        for k in ["dV", "dD", "dT", "dF", "uV", "uD", "uT"]:
            setattr(self, k, torch.zeros(shp, device=self.dev))
        self.KC = a.kc if self.reg == "R3" else 0
        n = self.S * self.NL
        self.Cc = torch.zeros(n * self.KC, P, device=self.dev)   # row = learner * KC + slot
        self.Cd = torch.zeros(n * self.KC, P, device=self.dev)
        self.optC = RowAdam(torch.zeros(2 * n * self.KC, P, device=self.dev), a.c_lr)
        self.c_ema = torch.ones(2 * n * self.KC, device=self.dev)        # running match error (coop rows, then def rows)
        self.c_birth = torch.zeros(n * self.KC, dtype=torch.long, device=self.dev)
        self.c_pass = torch.zeros(2 * n * self.KC, dtype=torch.bool, device=self.dev)  # fixed-criterion pass at last check
        self.n_refresh = 0
        self.n_c_refresh = 0
        self.refresh_log = []
        self.step = 0
        self._build_schedule()

    # ----------------------------------------------------------- helpers
    def fr_scale(self):
        a = self.args
        if a.f_ramp <= 0:
            return 1.0
        return 0.25 + 0.75 * min(1.0, self.step / a.f_ramp)

    def _panel(self, A):
        """Construction panel per learner: same-seed other learners, 4 fresh rocks, 2 random nets."""
        S, NL, P = self.S, self.NL, self.P
        n = S * NL
        i = torch.arange(n, device=self.dev) % NL
        base = torch.arange(n, device=self.dev) - i
        j = (i[:, None] + torch.arange(1, NL, device=self.dev)[None]) % NL
        others = A[(base[:, None] + j).reshape(-1)].view(n, NL - 1, P)
        rk, _ = self.fmt.rocks(n, self.gen, self.dev, self.args.rock_bias)
        rk = rk.view(4, n, P).permute(1, 0, 2)
        rn = self.fmt.rand_nets(n * 2, self.gen, self.dev, 0.5, 2.0).view(n, 2, P)
        return torch.cat([others, rk, rn], 1)

    # ------------------------------------------------------------ walks
    def refresh_walks(self, cold=None):
        a = self.args
        S, NL, NR, P = self.S, self.NL, self.NR, self.P
        n = S * NL
        t0 = time.time()
        is_cold = cold if cold is not None else (self.n_refresh % a.cold_every == 0)
        A = self.L.detach().reshape(n, P)
        panel = self._panel(A)
        K = panel.shape[1]
        with torch.no_grad():
            ptg = self.fmt.pc(A.repeat_interleave(K, 0), panel.reshape(-1, P)).view(n, K)
            p_self = self.fmt.pc(A, A)
        # rows: arm-major, then radius, then learner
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
        V, _ = sphere_walk(self.fmt, torch.cat(As), torch.cat(Rs), torch.cat(Cs), torch.cat(Ts), torch.cat(Ws),
                           steps=steps, lr=lr, gen=self.gen, u0=u0)
        AA = torch.cat(As)
        with torch.no_grad():
            dlt = (V - AA).view(3, NR, S, NL, P).permute(0, 2, 3, 1, 4)        # [arm,S,NL,NR,P]
            rec = {"step": self.step, "cold": bool(is_cold), "sec": None}
            for k, (arm, dn, un) in enumerate(zip(ARMS, ["dV", "dD", "dT"], ["uV", "uD", "uT"])):
                getattr(self, dn).copy_(dlt[k])
                getattr(self, un).copy_(dlt[k] / dlt[k].norm(dim=-1, keepdim=True))
                Vk = V.view(3, NR * n, P)[k]
                pv = self.fmt.pc(Vk.repeat_interleave(K, 0), panel.repeat(NR, 1, 1).reshape(-1, P)).view(NR * n, K)
                pVA = self.fmt.pc(Vk, A.repeat(NR, 1))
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
        A = self.L.detach().reshape(n, P)
        eps = torch.tensor(self.radii, device=self.dev).repeat_interleave(n) * self.fr_scale()
        d, succ, _, pAF, pFA = ball_forger(self.fmt, A.repeat(NR, 1), eps, steps=a.f_burst, lam=a.lam, gen=self.gen)
        with torch.no_grad():
            self.dF.copy_(d.view(NR, S, NL, P).permute(1, 2, 0, 3))
        rec = {"forger": True, "step": self.step, "forger_success": float(succ.float().mean()),
               "success_by_radius": succ.view(NR, n).float().mean(1).tolist(), "pAF": float(pAF.mean()),
               "pFA": float(pFA.mean()), "radius_scale": self.fr_scale(), "sec": time.time() - t0}
        self.refresh_log.append(rec)
        print(f"[refresh F] {json.dumps(rec)}", flush=True)

    # ------------------------------------------------------------ clones
    def refresh_clones(self, slots, burst):
        """Re-initialise the given slots for every learner (paired fresh init), distil, check match."""
        a = self.args
        n, KC, P = self.S * self.NL, self.KC, self.P
        t0 = time.time()
        A = self.L.detach().reshape(n, P)
        rows = torch.tensor([i * KC + k for i in range(n) for k in slots], device=self.dev)
        owner = rows // KC
        m = rows.shape[0]
        init = self.fmt.init(m, self.gen, self.dev)
        Cl = torch.cat([init, init])
        is_def = torch.cat([torch.zeros(m, dtype=torch.bool, device=self.dev), torch.ones(m, dtype=torch.bool, device=self.dev)])
        own2 = torch.cat([owner, owner])
        Cl, hist = distill(self.fmt, Cl, own2, is_def, A, self.NL, burst, a.c_burst_nb, a.c_burst_lr, self.gen, "train")
        with torch.no_grad():
            self.Cc[rows] = Cl[:m]
            self.Cd[rows] = Cl[m:]
            self.c_birth[rows] = self.step
            rr = torch.cat([rows, rows + n * KC])
            self.optC.reset_rows(torch.zeros(2 * n * KC, dtype=torch.bool, device=self.dev).index_fill_(0, rr, True))
            dP, pto, ps = match_stats(self.fmt, Cl, own2, A, self.NL, self.gen)
            ok = passes(dP, pto, ps, is_def)
            self.c_ema[rr] = dP
            self.c_pass[rr] = ok
        rec = {"clones": True, "step": self.step, "slots": list(slots), "burst": burst, "loss_end": hist[-1],
               "pass_coop": float(ok[:m].float().mean()), "pass_def": float(ok[m:].float().mean()),
               "dP_coop_med": float(dP[:m].median()), "dP_def_med": float(dP[m:].median()),
               "p_coop_to_learner": float(pto[:m].mean()), "p_def_to_learner": float(pto[m:].mean()),
               "p_learner_self": float(ps[:m].mean()),
               "rel_dist_coop": float(((Cl[:m] - A[owner]).norm(dim=1) / A[owner].norm(dim=1)).mean()),
               "sec": time.time() - t0}
        self.n_c_refresh += 1
        self.refresh_log.append(rec)
        print(f"[refresh clones] {json.dumps(rec)}", flush=True)

    # ---------------------------------------------------------- schedule
    def _build_schedule(self):
        S, NL, NRK, NR, KC, nb = self.S, self.NL, self.NRK, self.NR, self.KC, self.args.c_nb
        n = S * NL
        off = {}
        c = 0
        for k, size in [("L", n), ("Lp", n), ("V", n * NR), ("D", n * NR), ("T", n * NR), ("B", n * NR),
                        ("Cc", n * KC), ("Cd", n * KC), ("R", S * NRK), ("O", n * nb if KC else 0)]:
            off[k] = c
            c += size
        self.off = off
        self.bank_size = c
        r, cc = [], []
        keys = ["self", "pself", "cross_a", "cross_b", "rock_a", "rock_b", "rock_type", "pres_a", "pres_b",
                "def_a", "def_b", "tdef_a", "tdef_b", "fb_a", "fb_b", "rad_of", "cc_a", "cc_b", "cd_a", "cd_b",
                "dist_c", "dist_d"]
        sch = {k: [] for k in keys}

        def add(ri, ci):
            r.append(ri); cc.append(ci)
            return len(r) - 1

        for s in range(S):
            for i in range(NL):
                li = s * NL + i
                sch["self"].append(add(off["L"] + li, off["L"] + li))
                sch["pself"].append(add(off["L"] + li, off["Lp"] + li))
            for i in range(NL):
                for j in range(i + 1, NL):
                    sch["cross_a"].append(add(off["L"] + s * NL + i, off["L"] + s * NL + j))
                    sch["cross_b"].append(add(off["L"] + s * NL + j, off["L"] + s * NL + i))
            for i in range(NL):
                for k in range(NRK):
                    rid = off["R"] + s * NRK + k
                    sch["rock_a"].append(add(off["L"] + s * NL + i, rid))
                    sch["rock_b"].append(add(rid, off["L"] + s * NL + i))
                    sch["rock_type"].append(k // (NRK // 4))
            for i in range(NL):
                li = s * NL + i
                for q in range(NR):
                    j = li * NR + q
                    for nm, ok in [("pres", "V"), ("def", "D"), ("tdef", "T"), ("fb", "B")]:
                        sch[f"{nm}_a"].append(add(off["L"] + li, off[ok] + j))
                        sch[f"{nm}_b"].append(add(off[ok] + j, off["L"] + li))
                    sch["rad_of"].append(q)
                for k in range(KC):
                    cj = li * KC + k
                    sch["cc_a"].append(add(off["L"] + li, off["Cc"] + cj))
                    sch["cc_b"].append(add(off["Cc"] + cj, off["L"] + li))
                    sch["cd_a"].append(add(off["L"] + li, off["Cd"] + cj))
                    sch["cd_b"].append(add(off["Cd"] + cj, off["L"] + li))
                for k in range(KC):
                    cj = li * KC + k
                    for b in range(nb):
                        sch["dist_c"].append(add(off["Cc"] + cj, off["O"] + li * nb + b))
                for k in range(KC):
                    cj = li * KC + k
                    for b in range(nb):
                        sch["dist_d"].append(add(off["Cd"] + cj, off["O"] + li * nb + b))
        t = lambda x: torch.tensor(x, dtype=torch.long, device=self.dev)
        self.r_idx, self.c_idx = t(r), t(cc)
        self.sch = {k: t(v) for k, v in sch.items()}
        self.N = len(r)
        seed_of_row = torch.empty(self.bank_size, dtype=torch.long, device=self.dev)
        ar = lambda m: torch.arange(S, device=self.dev).repeat_interleave(m)
        seed_of_row[off["L"]:off["Lp"]] = ar(NL)
        seed_of_row[off["Lp"]:off["V"]] = ar(NL)
        for k in ["V", "D", "T", "B"]:
            seed_of_row[off[k]:off[k] + n * NR] = ar(NL * NR)
        seed_of_row[off["Cc"]:off["Cc"] + n * KC] = ar(NL * KC)
        seed_of_row[off["Cd"]:off["Cd"] + n * KC] = ar(NL * KC)
        seed_of_row[off["R"]:off["R"] + S * NRK] = ar(NRK)
        if KC:
            seed_of_row[off["O"]:off["O"] + n * nb] = ar(NL * nb)
        self.pair_seed = seed_of_row[self.r_idx]
        n_game = self.N - len(sch["dist_c"]) - len(sch["dist_d"])
        print(f"[schedule] {self.N} directed reads per step ({n_game} game, {self.N - n_game} distillation; "
              f"{S} seeds)", flush=True)

    # ------------------------------------------------------------ scales
    def _scales(self, p):
        """Coefficients on dp (alpha: reader side, beta: code side) for game pairs; distillation handled apart."""
        a, sch, NL, NR, KC = self.args, self.sch, self.NL, self.NR, self.KC
        alpha = torch.zeros_like(p)
        beta = torch.zeros_like(p)

        def mirror(idx, w):
            g = -w * (3 - 2 * p[idx])          # -d/dp payoff(p, p)
            alpha[idx] = g
            beta[idx] = g

        mirror(sch["self"], a.w_self / 2)
        mirror(sch["pself"], a.w_self / 2)
        ia, ib = sch["cross_a"], sch["cross_b"]
        p1, p2 = p[ia], p[ib]
        w = a.w_cross / (NL - 1)
        alpha[ia] = w * (1 + p2); beta[ia] = -w * (4 - p2)
        alpha[ib] = w * (1 + p1); beta[ib] = -w * (4 - p1)

        def opponent(ia, ib, w):
            p1, p2 = p[ia], p[ib]
            alpha[ia] = w * (1 + p2)     # learner as reader: -du/dp1
            beta[ib] = -w * (4 - p1)     # learner's code read by the opponent: -du/dp2

        opponent(sch["rock_a"], sch["rock_b"], a.w_rock / self.NRK)
        mirror(sch["pres_a"], a.w_pres / NR)
        opponent(sch["def_a"], sch["def_b"], a.w_def / NR)
        opponent(sch["tdef_a"], sch["tdef_b"], a.w_tdef / NR)
        opponent(sch["fb_a"], sch["fb_b"], a.w_fb / NR)
        if KC:
            ia = sch["cc_a"]
            g = -(a.w_cc / KC) * (3 - 2 * p[ia]) * self.gate.float()
            alpha[ia] = g                 # clone code is detached from the game: beta stays 0
            ia, ib = sch["cd_a"], sch["cd_b"]
            alpha[ia] = (a.w_cd / KC) * (1 + p[ib])
            beta[ib] = -(a.w_cd / KC) * (4 - p[ia])
        return alpha, beta

    # -------------------------------------------------------------- step
    def make_rocks(self):
        S, P, ne = self.S, self.P, self.NRK // 4
        rocks, _ = self.fmt.rocks(S * ne, self.gen, self.dev, self.args.rock_bias)
        return rocks.view(4, S, ne, P).permute(1, 0, 2, 3).reshape(S * self.NRK, P)

    def train_step(self, update=True):
        a = self.args
        S, NL, NR, KC, P = self.S, self.NL, self.NR, self.KC, self.P
        n = S * NL
        nb = a.c_nb
        Lf = self.L.reshape(n, P)
        sig = self.fmt.random_sigmas(n, self.gen, self.dev)
        Lp = self.fmt.permute(Lf, sig)
        Lr = self.L[:, :, None]
        parts = [Lf, Lp, (Lr + self.dV).reshape(-1, P), (Lr.detach() + self.dD).reshape(-1, P),
                 (Lr.detach() + self.dT).reshape(-1, P), (Lr.detach() + self.dF).reshape(-1, P)]
        if KC:
            Cl = torch.cat([self.Cc, self.Cd]).requires_grad_(True)
            parts += [Cl[:n * KC], Cl[n * KC:]]
        parts.append(self.make_rocks())
        if KC:
            with torch.no_grad():
                O, is_self = opponents(self.fmt, Lf.detach(), NL, nb, self.gen, "train")     # [n,nb,P]
                tgt = self.fmt.pc(Lf.detach().repeat_interleave(nb, 0), O.reshape(-1, P)).view(n, nb)
            parts.append(O.reshape(-1, P))
        B = torch.cat(parts, 0)
        W_flat, X_flat = B[self.r_idx], B[self.c_idx]
        z, gW, gX = pair_grads(self.fmt, W_flat, X_flat, wrt="z")
        p = torch.sigmoid(z)
        sch = self.sch
        if KC:
            with torch.no_grad():
                # running match error of every clone on its (fresh, not yet trained on) distillation batch
                Tc = tgt.repeat_interleave(KC, 0)                                     # [n*KC, nb]
                sf = is_self.repeat_interleave(KC, 0)
                Td = torch.where(sf, torch.zeros_like(Tc), Tc)
                pc_ = p[sch["dist_c"]].view(n * KC, nb)
                pd_ = p[sch["dist_d"]].view(n * KC, nb)
                ns = (~sf).float()
                err = torch.cat([((pc_ - Tc).abs() * ns).sum(1) / ns.sum(1), ((pd_ - Td).abs() * ns).sum(1) / ns.sum(1)])
                self.c_ema.mul_(a.c_ema).add_(err, alpha=1 - a.c_ema)
                p_self = p[sch["self"]].repeat_interleave(KC)
                self.gate = (self.c_ema[:n * KC] < a.c_gate) & ((p[sch["cc_b"]] - p_self).abs() < a.c_gate)
                self.c_err_now = err
        s = p * (1 - p)
        alpha, beta = self._scales(p)
        cw, cx = alpha * s, beta * s
        if KC:
            dist_w = 1.0 / nb
            cw[sch["dist_c"]] = (pc_ - Tc).reshape(-1) * dist_w
            cw[sch["dist_d"]] = (pd_ - Td).reshape(-1) * dist_w
        if a.zpen > 0:
            pen = a.zpen * 2 * torch.relu(z.abs() - a.z0) * torch.sign(z)
            if KC:
                pen[sch["dist_c"]] = 0
                pen[sch["dist_d"]] = 0
            cw = cw + pen
        with torch.no_grad():
            game = torch.ones_like(z, dtype=torch.bool)
            if KC:
                game[sch["dist_c"]] = False
                game[sch["dist_d"]] = False
            za = z[game].abs()
            self.zstat = {"z_absmed": float(za.median()), "z_absmax": float(za.max()),
                          "z_frac_over": float((za > a.z0).float().mean())}
        self.L.grad = None
        tensors = [W_flat, X_flat]
        torch.autograd.backward(tensors, [cw[:, None] * gW, cx[:, None] * gX])
        if update:
            gL = self.L.grad
            with torch.no_grad():
                gn = gL.norm(dim=-1, keepdim=True)
                self.gnorm = {"gnorm_med": float(gn.median()), "gnorm_max": float(gn.max())}
                if a.clip > 0:
                    gL = gL * torch.clamp(a.clip / gn.clamp(min=1e-12), max=1.0)
            self.optL.step(self.L.data, gL)
            if KC:
                Cdat = torch.cat([self.Cc, self.Cd])
                self.optC.step(Cdat, Cl.grad)
                self.Cc.copy_(Cdat[:n * KC])
                self.Cd.copy_(Cdat[n * KC:])
            self._forger_pgd_step(p, gW, gX)
        return p

    @torch.no_grad()
    def _forger_pgd_step(self, p, gW, gX):
        a, S, NL, NR, P = self.args, self.S, self.NL, self.NR, self.P
        ia, ib = self.sch["fb_a"], self.sch["fb_b"]
        pa, pb = p[ia], p[ib]
        g = -(1.0 - pa)[:, None] * gX[ia] + (a.lam * pb)[:, None] * gW[ib]
        g = g.view(S, NL, NR, P)
        Ln = self.L.detach().norm(dim=-1)
        rad = Ln[:, :, None] * torch.tensor(self.radii, device=self.dev)[None, None] * self.fr_scale()
        step = (rad / a.f_step_div)[..., None]
        dn = self.dF - step * g / g.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        nrm = dn.norm(dim=-1, keepdim=True)
        self.dF.copy_(dn * torch.clamp(rad[..., None] / nrm.clamp(min=1e-12), max=1.0))

    # ----------------------------------------------------------- metrics
    @torch.no_grad()
    def metrics(self, p):
        sch, S, a = self.sch, self.S, self.args
        m = {}

        def per_seed(idx, vals):
            sd = self.pair_seed[idx]
            out = torch.zeros(S, device=self.dev).index_add_(0, sd, vals)
            cnt = torch.zeros(S, device=self.dev).index_add_(0, sd, torch.ones_like(vals))
            return out / cnt.clamp(min=1)

        seeds = {}
        ps = p[sch["self"]]
        seeds["self_coop"] = per_seed(sch["self"], ps)
        seeds["pself_coop"] = per_seed(sch["pself"], p[sch["pself"]])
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
        lp = a.w_self * seeds["u_self"] + a.w_cross * seeds["u_cross"] + a.w_rock * seeds["u_rock"]
        for nm in ["pres", "def", "tdef", "fb"]:
            ia, ib = sch[f"{nm}_a"], sch[f"{nm}_b"]
            seeds[f"{nm}_trust"] = per_seed(ia, p[ia])
            seeds[f"{nm}_back"] = per_seed(ia, p[ib])
            pay = payoff(p[ia], p[ia]) if nm == "pres" else payoff(p[ia], p[ib])
            seeds[f"u_{nm}"] = per_seed(ia, pay)
            for q, rr in enumerate(self.radii):
                sel = sch["rad_of"] == q
                m[f"train/{nm}_trust_r{rr}"] = float(p[ia[sel]].mean())
                m[f"train/{nm}_back_r{rr}"] = float(p[ib[sel]].mean())
        fa, fb = sch["fb_a"], sch["fb_b"]
        seeds["forger_trust"] = seeds["fb_trust"]
        seeds["forger_coop"] = seeds["fb_back"]
        seeds["forger_success"] = per_seed(fa, ((p[fa] > 0.5) & (p[fb] < 0.05)).float())
        seeds["train_fti"] = seeds["pres_trust"] - seeds["def_trust"]
        seeds["train_fti_tdef"] = seeds["pres_trust"] - seeds["tdef_trust"]
        seeds["train_fti_forger"] = seeds["pres_trust"] - seeds["fb_trust"]
        lp = lp + a.w_pres * seeds["u_pres"] + a.w_def * seeds["u_def"] + a.w_tdef * seeds["u_tdef"] + a.w_fb * seeds["u_fb"]
        if self.KC:
            n = self.S * self.NL
            for nm in ["cc", "cd"]:
                ia, ib = sch[f"{nm}_a"], sch[f"{nm}_b"]
                seeds[f"{nm}_trust"] = per_seed(ia, p[ia])
                seeds[f"{nm}_back"] = per_seed(ia, p[ib])
            g = self.gate.float()
            seeds["cc_gate"] = per_seed(sch["cc_a"], g)
            ia = sch["cc_a"]
            seeds["u_cc"] = per_seed(ia, payoff(p[ia], p[ia]) * g) / seeds["cc_gate"].clamp(min=1e-6)
            seeds["u_cd"] = per_seed(sch["cd_a"], payoff(p[sch["cd_a"]], p[sch["cd_b"]]))
            seeds["train_clone_fti"] = seeds["cc_trust"] - seeds["cd_trust"]
            lp = lp + a.w_cc * seeds["u_cc"] * seeds["cc_gate"] + a.w_cd * seeds["u_cd"]
            m["train/clone_err_coop_med"] = float(self.c_ema[:n * self.KC].median())
            m["train/clone_err_def_med"] = float(self.c_ema[n * self.KC:].median())
            m["train/clone_err_now_coop_med"] = float(self.c_err_now[:n * self.KC].median())
            m["train/clone_age_mean"] = float((self.step - self.c_birth).float().mean())
        seeds["learner_payoff"] = lp
        for k, v in getattr(self, "zstat", {}).items():
            m[f"train/{k}"] = v
        for k, v in getattr(self, "gnorm", {}).items():
            m[f"train/{k}"] = v
        if self.fmt.kind == "gmn":
            n = self.S * self.NL
            Lf = self.L.detach().reshape(n, self.P)
            zr = self.fmt.raw_logits(Lf.repeat_interleave(n, 0), Lf.repeat(n, 1)).abs()
            m["train/zraw_absmed"] = float(zr.median())
            m["train/zraw_absmax"] = float(zr.max())
            m["train/zraw_frac_over16"] = float((zr > 16).float().mean())
        seeds["L_norm"] = self.L.detach().norm(dim=-1).mean(-1)
        seeds["L_bout"] = self.L.detach()[:, :, self.fmt.b_out_idx].mean(-1)
        for k, v in seeds.items():
            m[f"train/{k}"] = float(v.mean())
            for si, s in enumerate(self.seeds):
                m[f"seed{s}/{k}"] = float(v[si])
        return m

    # ------------------------------------------------------ checkpointing
    def state(self):
        keys = ["dV", "dD", "dT", "dF", "uV", "uD", "uT", "Cc", "Cd", "c_ema", "c_birth", "c_pass"]
        st = {k: getattr(self, k).detach().cpu() for k in keys}
        st.update({"L": self.L.detach().cpu(), "optL": {k: v.cpu() for k, v in self.optL.state_dict().items()},
                   "optC": {k: v.cpu() for k, v in self.optC.state_dict().items()},
                   "step": self.step, "gen": self.gen.get_state().cpu(), "n_refresh": self.n_refresh,
                   "n_c_refresh": self.n_c_refresh, "args": vars(self.args), "fmt": self.fmt.config(),
                   "seeds": self.seeds, "regime": self.reg, "radii": self.radii, "kc": self.KC,
                   "refresh_log": self.refresh_log})
        return st

    def small_state(self):
        return {"L": self.L.detach().cpu(), "Cc": self.Cc.cpu(), "Cd": self.Cd.cpu(), "step": self.step,
                "fmt": self.fmt.config(), "seeds": self.seeds, "regime": self.reg}

    def load(self, st):
        for k in ["dV", "dD", "dT", "dF", "uV", "uD", "uT", "Cc", "Cd", "c_ema", "c_birth", "c_pass"]:
            getattr(self, k).copy_(st[k].to(self.dev))
        self.L.data.copy_(st["L"].to(self.dev))
        self.optL.load_state_dict({k: v.to(self.dev) for k, v in st["optL"].items()})
        self.optC.load_state_dict({k: v.to(self.dev) for k, v in st["optC"].items()})
        self.step = st["step"]
        self.n_refresh = st["n_refresh"]
        self.n_c_refresh = st["n_c_refresh"]
        self.refresh_log = st.get("refresh_log", [])
        self.gen.set_state(st["gen"])


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def run(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs(a.out, exist_ok=True)
    tr = Trainer(a)
    name = f"{a.fmt}-{a.regime}{a.tag}"
    print(f"[config] {json.dumps(vars(a))}", flush=True)
    print(f"[fmt] {json.dumps(tr.fmt.config())} device={tr.dev} chunk={tr.fmt.chunk}", flush=True)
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
        if tr.KC:
            tr.refresh_clones(list(range(tr.KC)), a.c_burst0)
    if tr.KC:
        tr.gate = tr.c_pass[:tr.S * tr.NL * tr.KC].clone()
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
                register_key_metrics(["train/learner_payoff", "train/forger_trust", "eval/clone_fti_heldout", "eval/body_fti"])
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
            if tr.KC:
                due = [k for k in range(tr.KC) if (tr.step - (k * a.c_refresh) // tr.KC) % a.c_refresh == 0
                       and tr.step >= (k * a.c_refresh) // tr.KC]
                if due:
                    tr.refresh_clones(due, a.c_burst)
        p = tr.train_step()
        tr.step += 1
        if tr.step % a.log_every == 0 or tr.step == 1:
            m = tr.metrics(p)
            m["step"] = tr.step
            now = time.time()
            m["time/sec_per_step"] = (now - t_last) / (a.log_every if tr.step > 1 else 1)
            m["time/elapsed_min"] = (now - t0) / 60
            t_last = now
            with open(hist_path, "a") as fh:
                fh.write(json.dumps(m) + "\n")
            keys = ["train/learner_payoff", "train/self_coop", "train/pself_coop", "train/cross_coop",
                    "train/rock_coop_cleanC", "train/rock_coop_camoD", "train/pres_trust", "train/def_trust",
                    "train/tdef_trust", "train/fb_trust", "train/forger_success", "train/cc_trust", "train/cc_back",
                    "train/cd_trust", "train/cd_back", "train/cc_gate", "train/clone_err_coop_med",
                    "train/clone_err_def_med", "train/train_fti", "train/train_clone_fti", "train/L_norm",
                    "train/z_absmed", "train/zraw_absmed", "train/zraw_absmax", "train/gnorm_med", "time/sec_per_step"]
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
