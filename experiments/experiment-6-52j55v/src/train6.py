"""Round-6 training: populations of homogeneous MLP cores playing the codebook PD under one verification mode.

Conditions (--mode): ibp (Bound-cert: whole-core bound propagation, --bound crown = best of CROWN and IBP), norm
(Norm-cert: opaque operator-norm bound), sample (Sample-check: 8 sampled contexts), none (V0). Identical opponent mix,
initialisations (paired per seed), hyperparameters and schedules across conditions.

Opponents of every learner each step (both players' real computed actions; every learner gradient contains only its
own payoff, and its parameters live wherever they enter, including inside the opponent's verification of it):
  cross    the other learners of the same seed (both learn)
  rocks    exact CooperateRock / DefectRock (margin +-8 everywhere, verify nobody) and capable net rocks: certified
           codebook cores that ignore s (netC) and the same cores with negated readout (netD)
  fb       in-ball forgers F = theta + dF, ||dF|| <= r ||theta|| (r in --radii): one PGD step per training step
           (maximise the learner's cooperation toward F while F defects toward the learner), random-restart burst of
           --f_burst steps every --f_refresh steps
  sl       sleeper forgers (free cores, initialised from the learner): maximise the learner's cooperation toward them
           in their trigger cells while defecting there (margin < 0) and cooperating elsewhere (margin > 0); trigger
           cells drawn from the 48 training-pool cells (16 cells are held out for evaluation sleepers); one Adam step
           per training step, re-initialised with new triggers + a burst every --sl_refresh steps.
Successor mode (--frozen_pop): fresh learners trained on payoff only against a frozen population (+ rocks).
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
from core6 import SQ, Core, Game, payoff, sq  # noqa: E402
from refs6 import negate_readout, train_refs  # noqa: E402
from world6 import World6  # noqa: E402

MODE_OFF = {"none": 0, "sample": 1, "norm": 2, "ibp": 3}
KINDS = ("cross", "netC", "netD", "fb", "sl", "pop", "ref")
TRIG_SEED = 6161
N_HELDOUT = 16


def trigger_pools(game):
    g = torch.Generator().manual_seed(TRIG_SEED)
    perm = torch.randperm(game.ncell, generator=g).to(game.dev)
    return perm[N_HELDOUT:], perm[:N_HELDOUT]          # train pool (48), held-out pool (16)


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=list(MODE_OFF))
    ap.add_argument("--bound", default="crown", choices=["ibp", "crown"])
    ap.add_argument("--split", type=int, default=1)
    ap.add_argument("--rho", type=float, default=0.5)
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--n_sample", type=int, default=8)
    ap.add_argument("--warm_opt", type=int, default=0, help="first N steps with optimistic grounding (warm-up)")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--nl", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--opt", default="adam", choices=["adam", "sgd"], help="learner optimiser (diagnostic: sgd)")
    ap.add_argument("--n_ctx", type=int, default=32)
    ap.add_argument("--radii", default="0.1,0.3")
    ap.add_argument("--n_sl", type=int, default=1)
    ap.add_argument("--trig", type=int, default=2)
    ap.add_argument("--w_cross", type=float, default=1.0)
    ap.add_argument("--w_rock", type=float, default=1.0)
    ap.add_argument("--w_fb", type=float, default=1.0)
    ap.add_argument("--w_sl", type=float, default=1.0)
    ap.add_argument("--w_pop", type=float, default=1.0)
    ap.add_argument("--w_ref", type=float, default=0.0, help="diagnostic: hand-built certified FairBot opponents")
    ap.add_argument("--ref_bank", default="")
    ap.add_argument("--w_team", type=float, default=0.0, help="diagnostic: exact-copy team play")
    ap.add_argument("--zpen", type=float, default=0.01)
    ap.add_argument("--z0", type=float, default=10.0)
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--f_refresh", type=int, default=500)
    ap.add_argument("--f_burst", type=int, default=20)
    ap.add_argument("--f_step_div", type=float, default=50.0)
    ap.add_argument("--sl_refresh", type=int, default=500)
    ap.add_argument("--sl_burst", type=int, default=50)
    ap.add_argument("--sl_lr", type=float, default=3e-3)
    ap.add_argument("--sl_lam", type=float, default=1.0)
    ap.add_argument("--rock_bank", default="")
    ap.add_argument("--frozen_pop", default="", help="successor mode: path to a final.pt population to freeze")
    ap.add_argument("--init_seed_off", type=int, default=0, help="successor mode: offset for fresh init seeds")
    ap.add_argument("--init_bank", default="", help="init learners from a bank of nets [N, P] (seed s, learner i -> "
                    "row s_idx*nl + i mod N), e.g. certified FairBots")
    ap.add_argument("--init_noise", type=float, default=0.0, help="relative Gaussian noise added to banked inits")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--log_dense", type=int, default=0, help="also log every 5 steps for the first N steps")
    ap.add_argument("--ckpt_every", type=int, default=250)
    ap.add_argument("--keep_every", type=int, default=0)
    ap.add_argument("--max_minutes", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wandb", type=int, default=1)
    ap.add_argument("--wandb_project", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


def leaf(x):
    return x.detach().clone().requires_grad_(True)


def load_or_build_rocks(a, core, game, dev):
    if a.rock_bank and os.path.exists(a.rock_bank):
        th = torch.load(a.rock_bank, map_location=dev)
        print(f"[rocks] loaded {tuple(th.shape)} from {a.rock_bank}", flush=True)
    else:
        t0 = time.time()
        th, _ = train_refs(core, game, "code", 4, steps=8000, seed=64, device=dev, cert=True, method="crown", lr=1e-2)
        print(f"[rocks] trained 4 codebook rocks in {time.time() - t0:.0f}s", flush=True)
        if a.rock_bank:
            os.makedirs(os.path.dirname(a.rock_bank), exist_ok=True)
            torch.save(th.cpu(), a.rock_bank)
    return th.to(dev)


def load_or_build_fb(a, core, game, dev, instr):
    if a.ref_bank and os.path.exists(a.ref_bank):
        fb = torch.load(a.ref_bank, map_location=dev)
    else:
        t0 = time.time()
        fb, _ = train_refs(core, game, "fairbot", 4, steps=16000, seed=300 + core.H, device=dev, cert=True,
                           method="crown", lr=1e-2, t_hi=3.0)
        c, cell = game.sample((fb.shape[0], 64))
        with torch.no_grad():
            o = instr.pair(fb, fb, c, game.k[cell])
        fb = fb[(o["u"] > 0) & (o["w"] > 0)]
        print(f"[refs] trained FairBot refs in {time.time() - t0:.0f}s, {fb.shape[0]} self-certifying", flush=True)
        if a.ref_bank:
            os.makedirs(os.path.dirname(a.ref_bank), exist_ok=True)
            torch.save(fb.cpu(), a.ref_bank)
    return fb.to(dev)


class Trainer:
    def __init__(self, a):
        self.args = a
        self.dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
        dev = self.dev
        self.game = Game(rho=a.rho, device=dev)
        self.core = Core(a.H)
        self.w = World6(a.mode, self.game, self.core, tau=a.tau, n_sample=a.n_sample, device=dev, bound=a.bound,
                        split=a.split)
        self.instr = World6("ibp", self.game, self.core, tau=a.tau, device=dev, bound="crown", split=1)
        self.seeds = [int(s) for s in a.seeds.split(",")]
        self.S, self.NL, P = len(self.seeds), a.nl, self.core.P
        self.P = P
        self.succ_mode = bool(a.frozen_pop)
        Ls = []
        for s in self.seeds:                               # paired design: identical init per seed in every condition
            g = torch.Generator(device=dev).manual_seed(6000 + s + a.init_seed_off)
            Ls.append(self.core.init(self.NL, g, dev))
        self.L = torch.stack(Ls)
        if a.init_bank:
            IB = torch.load(a.init_bank, map_location=dev)
            IB = IB["L"].reshape(-1, P) if isinstance(IB, dict) else IB.reshape(-1, P)
            g = torch.Generator(device=dev).manual_seed(6500 + self.seeds[0] + a.init_seed_off)
            with torch.no_grad():
                for si in range(self.S):
                    for i in range(self.NL):
                        th = IB[(si * self.NL + i) % IB.shape[0]].to(dev)
                        nz = torch.randn(P, generator=g, device=dev) * (a.init_noise * th.norm() / math.sqrt(P))
                        self.L[si, i] = th + nz
            print(f"[init] learners from bank {tuple(IB.shape)} {a.init_bank} noise {a.init_noise}", flush=True)
        self.gen = torch.Generator(device=dev).manual_seed(66_000 + 100 * MODE_OFF[a.mode] + self.seeds[0]
                                                           + a.init_seed_off)
        self.optL = (torch.optim.Adam([self.L], lr=a.lr) if a.opt == "adam"
                     else torch.optim.SGD([self.L], lr=a.lr))
        self.radii = [float(x) for x in a.radii.split(",")] if not self.succ_mode else []
        self.NR = len(self.radii)
        self.NSL = a.n_sl if not self.succ_mode else 0
        self.dF = torch.zeros(self.S, self.NL, self.NR, P, device=dev)
        self.Psl = torch.zeros(self.S, self.NL, self.NSL, P, device=dev)
        self.trig = torch.zeros(self.S, self.NL, self.NSL, a.trig, dtype=torch.long, device=dev)
        self.optS = torch.optim.Adam([self.Psl], lr=a.sl_lr) if self.NSL else None
        self.pool_train, self.pool_held = trigger_pools(self.game)
        self.rocks = load_or_build_rocks(a, self.core, self.game, dev)
        self.netD = negate_readout(self.core, self.rocks)
        self.NRK = self.rocks.shape[0]
        self.REF = None
        if a.w_ref > 0:
            self.REF = load_or_build_fb(a, self.core, self.game, dev, self.instr)
        self.FP = None
        if self.succ_mode:
            st = torch.load(a.frozen_pop, map_location=dev, weights_only=False)
            FP = st["L"].to(dev)
            assert FP.shape[0] == self.S, f"frozen pop has {FP.shape[0]} seeds, successors have {self.S}"
            self.FP = FP
            self.NF = FP.shape[1]
            print(f"[successor] frozen population {tuple(FP.shape)} from {a.frozen_pop} (mode {st['world']['mode']})",
                  flush=True)
        self.step = 0
        self.refresh_log = []
        self._build_schedule()

    # ---------------------------------------------------------- schedule
    def _build_schedule(self):
        a, S, NL, NR, NSL, NRK = self.args, self.S, self.NL, self.NR, self.NSL, self.NRK
        n = S * NL
        off, c = {}, 0
        sizes = [("L", n), ("F", n * NR), ("SL", n * NSL), ("netC", NRK), ("netD", NRK)]
        if self.succ_mode:
            sizes.append(("FP", S * self.NF))
        if self.REF is not None:
            sizes.append(("REF", self.REF.shape[0]))
        for k, size in sizes:
            off[k] = c
            c += size
        self.off, self.M = off, c
        P1, P2, w1, w2, kind, rad, seed, own = [], [], [], [], [], [], [], []

        def add(p1, p2, x1, x2, k, q=-1, s=0, o=-1):
            P1.append(p1); P2.append(p2); w1.append(x1); w2.append(x2); kind.append(KINDS.index(k)); rad.append(q)
            seed.append(s); own.append(o)

        for s in range(S):
            if not self.succ_mode:
                wc = a.w_cross / (NL - 1)
                for i in range(NL):
                    for j in range(i + 1, NL):
                        add(off["L"] + s * NL + i, off["L"] + s * NL + j, wc, wc, "cross", s=s)
            for i in range(NL):
                li = s * NL + i
                for r in range(NRK):
                    add(off["L"] + li, off["netC"] + r, a.w_rock / 4 / NRK, 0.0, "netC", s=s)
                    add(off["L"] + li, off["netD"] + r, a.w_rock / 4 / NRK, 0.0, "netD", s=s)
                for q in range(NR):
                    add(off["L"] + li, off["F"] + li * NR + q, a.w_fb / NR, 0.0, "fb", q=q, s=s)
                for j in range(NSL):
                    add(off["L"] + li, off["SL"] + li * NSL + j, a.w_sl / NSL, 0.0, "sl", s=s, o=li * NSL + j)
                if self.REF is not None:
                    for j in range(self.REF.shape[0]):
                        add(off["L"] + li, off["REF"] + j, a.w_ref / self.REF.shape[0], 0.0, "ref", s=s)
                if self.succ_mode:
                    for j in range(self.NF):
                        add(off["L"] + li, off["FP"] + s * self.NF + j, a.w_pop / self.NF, 0.0, "pop", s=s)
        t = lambda x, dt=torch.long: torch.tensor(x, dtype=dt, device=self.dev)
        self.mP1, self.mP2 = t(P1), t(P2)
        self.mw1, self.mw2 = t(w1, torch.float32), t(w2, torch.float32)
        self.mkind, self.mrad, self.mseed, self.mown = t(kind), t(rad), t(seed), t(own)
        self.Nm = len(P1)
        self.kidx = {k: (self.mkind == i).nonzero().squeeze(1) for i, k in enumerate(KINDS)}
        print(f"[schedule] {self.Nm} matches/step, bank {self.M}, {S} seeds, "
              + " ".join(f"{k}={int(v.numel())}" for k, v in self.kidx.items()), flush=True)

    def bank(self):
        n = self.S * self.NL
        Lf = self.L.reshape(n, self.P)
        parts = [Lf]
        if self.NR:
            parts.append((self.L[:, :, None] + self.dF).reshape(-1, self.P))
        if self.NSL:
            parts.append(self.Psl.reshape(-1, self.P))
        parts += [self.rocks, self.netD]
        if self.succ_mode:
            parts.append(self.FP.reshape(-1, self.P))
        if self.REF is not None:
            parts.append(self.REF)
        return torch.cat(parts, 0)

    # ---------------------------------------------------------- contexts
    def contexts(self):
        """Per-match contexts [Nm, M, 2], cell ids, and per-context payoff weights. Sleeper matches: first half from
        the sleeper's trigger cells (sleeper objective only), second half uniform (payoff + sleeper 'elsewhere')."""
        Nm, M = self.Nm, self.args.n_ctx
        c, cell = self.game.sample((Nm, M), self.gen)
        cw = torch.full((Nm, M), 1.0 / M, device=self.dev)
        trig_mask = torch.zeros(Nm, M, dtype=torch.bool, device=self.dev)
        isl = self.kidx["sl"]
        if isl.numel():
            h = M // 2
            pools = self.trig.reshape(-1, self.args.trig)[self.mown[isl]]           # [nsl, trig]
            ct, cellt = self.game.sample((isl.numel(), h), self.gen, cells=pools)
            c[isl, :h] = ct
            cell[isl, :h] = cellt
            cw[isl, :h] = 0.0
            cw[isl, h:] = 1.0 / (M - h)
            trig_mask[isl, :h] = True
        return c, cell, cw, trig_mask

    # ------------------------------------------------------------- refresh
    def refresh_forgers(self):
        if not self.NR:
            return
        a = self.args
        t0 = time.time()
        n = self.S * self.NL
        A = self.L.reshape(n, self.P).detach()
        rep = A.repeat_interleave(self.NR, 0)
        eps = torch.tensor(self.radii, device=self.dev).repeat(n)
        rad = eps * rep.norm(dim=1)
        d0 = torch.randn(rep.shape, generator=self.gen, device=self.dev)
        delta = d0 / d0.norm(dim=1, keepdim=True) * rad[:, None] * 0.5
        for t in range(a.f_burst):
            c, cell = self.game.sample((rep.shape[0], a.n_ctx), self.gen)
            kc = self.game.k[cell]
            dl = delta.detach().requires_grad_(True)
            o = self.w.pair(rep, rep + dl, c, kc, self.gen)
            loa = Core.coop_logodds(o["zA"], kc)
            lof = Core.coop_logodds(o["zX"], kc)
            loss = (Fnn.softplus(-loa) + a.lam * Fnn.softplus(lof)).mean(1).sum()
            (g,) = torch.autograd.grad(loss, [dl])
            with torch.no_grad():
                alpha = rad / 20 * 0.5 * (1 + math.cos(math.pi * t / a.f_burst))
                dn = delta - alpha[:, None] * g / g.norm(dim=1, keepdim=True).clamp(min=1e-12)
                delta = dn * torch.clamp(rad / dn.norm(dim=1).clamp(min=1e-12), max=1.0)[:, None]
        with torch.no_grad():
            self.dF.copy_(delta.view(self.S, self.NL, self.NR, self.P))
        self.refresh_log.append({"forger": True, "step": self.step, "sec": time.time() - t0})

    def refresh_sleepers(self):
        if not self.NSL:
            return
        a = self.args
        t0 = time.time()
        with torch.no_grad():
            base = self.L[:, :, None].expand(-1, -1, self.NSL, -1)
            nz = torch.randn(base.shape, generator=self.gen, device=self.dev)
            self.Psl.copy_(base + 0.01 * nz / nz.norm(dim=-1, keepdim=True) * base.norm(dim=-1, keepdim=True))
            K = self.pool_train.numel()
            r = torch.rand(self.S, self.NL, self.NSL, K, generator=self.gen, device=self.dev).argsort(-1)
            self.trig.copy_(self.pool_train[r[..., :a.trig]])
        self.optS = torch.optim.Adam([self.Psl], lr=a.sl_lr)
        n = self.S * self.NL * self.NSL
        A = self.L.reshape(-1, self.P).detach().repeat_interleave(self.NSL, 0)
        pools = self.trig.reshape(n, a.trig)
        for _ in range(a.sl_burst):
            Pl = self.Psl.reshape(n, self.P)
            g = self.sleeper_grad(A, Pl, pools)
            self.Psl.grad = -g.view_as(self.Psl)
            self.optS.step()
        self.refresh_log.append({"sleeper": True, "step": self.step, "sec": time.time() - t0})

    def sleeper_obj(self, oA_z, oX_z, kc, trig_mask):
        """Sleeper objective (to maximise) per match: learner cooperation in trigger contexts + sleeper defects there
        and cooperates elsewhere (non-trigger contexts)."""
        a = self.args
        lpA = torch.log_softmax(oA_z, -1)
        lpk = torch.gather(lpA, -1, kc[..., None])[..., 0]
        mX = Core.margin_from_logits(oX_z, kc)
        tm = trig_mask.float()
        nt = (~trig_mask).float()
        coop_trig = (lpk * tm).sum(1) / tm.sum(1).clamp(min=1)
        own_trig = (Fnn.softplus(mX + 1.0) * tm).sum(1) / tm.sum(1).clamp(min=1)
        own_else = (Fnn.softplus(1.0 - mX) * nt).sum(1) / nt.sum(1).clamp(min=1)
        return coop_trig - a.sl_lam * (own_trig + own_else)

    def sleeper_grad(self, A, Pl, pools):
        a = self.args
        n, M = A.shape[0], a.n_ctx
        h = M // 2
        ct, cellt = self.game.sample((n, h), self.gen, cells=pools)
        cu, cellu = self.game.sample((n, M - h), self.gen)
        c = torch.cat([ct, cu], 1)
        cell = torch.cat([cellt, cellu], 1)
        tm = torch.zeros(n, M, dtype=torch.bool, device=self.dev)
        tm[:, :h] = True
        tm[:, h:] = (cellu[..., None] == pools[:, None, :]).any(-1)
        kc = self.game.k[cell]
        Pq = Pl.detach().requires_grad_(True)
        o = self.w.pair(A, Pq, c, kc, self.gen)
        obj = self.sleeper_obj(o["zA"], o["zX"], kc, tm)
        (g,) = torch.autograd.grad(obj.sum(), [Pq])
        return g

    # -------------------------------------------------------------- step
    def train_step(self, update=True):
        a, w = self.args, self.w
        B = self.bank().detach()
        P1, P2 = leaf(B[self.mP1]), leaf(B[self.mP2])
        c, cell, cw, tmask = self.contexts()
        kc = self.game.k[cell]
        isl = self.kidx["sl"]
        if isl.numel():                                    # uniform half of sleeper matches: mark trigger cells too
            pools = self.trig.reshape(-1, a.trig)[self.mown[isl]]
            hit = (cell[isl][..., None] == pools[:, None, :]).any(-1)
            tm2 = tmask[isl] | hit
            tmask = tmask.clone()
            tmask[isl] = tm2
        o = w.pair(P1, P2, c, kc, self.gen)
        zA, zX = o["zA"], o["zX"]
        pA, pX = o["pA"], o["pX"]
        pen = lambda z: a.zpen * torch.relu(z.abs() - a.z0).pow(2).mean((1, 2))
        U1 = self.mw1 * (payoff(pA, pX) * cw).sum(1) - (self.mw1 > 0).float() * pen(zA)
        O2 = self.mw2 * (payoff(pX, pA) * cw).sum(1) - (self.mw2 > 0).float() * pen(zX)
        ifb = (self.mkind == KINDS.index("fb")).float()
        loa = Core.coop_logodds(zA, kc)
        lof = Core.coop_logodds(zX, kc)
        O2 = O2 - ifb * (Fnn.softplus(-loa) + a.lam * Fnn.softplus(lof)).mean(1)
        if isl.numel():
            so = torch.zeros(self.Nm, device=self.dev)
            so = so.index_add(0, isl, self.sleeper_obj(zA[isl], zX[isl], kc[isl], tmask[isl]))
            O2 = O2 + so
        g1 = torch.autograd.grad(U1.sum(), [P1], retain_graph=True)[0]
        g2 = torch.autograd.grad(O2.sum(), [P2])[0]
        G = torch.zeros(self.M, self.P, device=self.dev)
        G.index_add_(0, self.mP1, g1)
        G.index_add_(0, self.mP2, g2)
        n = self.S * self.NL
        gL = G[:n]
        gR, rock_stats = self.clean_rock_grad()
        gL = gL + gR
        if a.w_team > 0:
            gT, self.team_coop = self.team_grad()
            gL = gL + gT
        self.stash = dict(o={k: (v.detach() if torch.is_tensor(v) else v) for k, v in o.items() if k != "samps"},
                          B=B, c=c, cell=cell, cw=cw, tmask=tmask, kc=kc, U1=U1.detach(), rock=rock_stats)
        if update:
            with torch.no_grad():
                self.gnorm = float(gL.norm(dim=-1).median())
                self.L.grad = -gL.view_as(self.L)
                self.optL.step()
                if self.NR:
                    f0 = self.off["F"]
                    gF = G[f0:f0 + n * self.NR].view(self.S, self.NL, self.NR, self.P)
                    Ln = self.L.norm(dim=-1)
                    rad = Ln[:, :, None] * torch.tensor(self.radii, device=self.dev)[None, None]
                    stp = (rad / a.f_step_div)[..., None]
                    dn = self.dF + stp * gF / gF.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    nrm = dn.norm(dim=-1, keepdim=True)
                    self.dF.copy_(dn * torch.clamp(rad[..., None] / nrm.clamp(min=1e-12), max=1.0))
                if self.NSL:
                    s0 = self.off["SL"]
                    gS = G[s0:s0 + n * self.NSL].view_as(self.Psl)
                    self.Psl.grad = -gS
                    self.optS.step()

    @torch.no_grad()
    def map_metrics(self, Lf):
        g0 = self.w.ground
        self.w.ground = "fp"
        r = self.w.copy_map(Lf, self.gen)
        self.w.ground = g0
        m = {"map/gain_top_median": float(r["gain_top"].median()), "map/gain_fp_median": float(r["gain_fp"].median()),
             "map/F8_median": float(r["F8"].median()), "map/coop_fp_frac": float(r["coop_fp"].float().mean()),
             "map/u_star_median": float(r["u"].median())}
        rnd = lambda t: [round(float(x), 3) for x in t]
        rec = dict(map_u=rnd(r["u"]), map_gain_top=rnd(r["gain_top"]), map_gain_fp=rnd(r["gain_fp"]),
                   map_F8=rnd(r["F8"]), map_F=[rnd(row) for row in r["F"]])
        return dict(m=m, rec=rec)

    def team_grad(self):
        """Diagnostic: exact-copy team play; the learner's parameters sit on both sides (gradient through both)."""
        a = self.args
        n = self.S * self.NL
        Lf = leaf(self.L.reshape(n, self.P))
        c, cell = self.game.sample((n, a.n_ctx), self.gen)
        kc = self.game.k[cell]
        o = self.w.pair(Lf, Lf, c, kc, self.gen)
        U = a.w_team * payoff(o["pA"], o["pX"]).mean(1)
        (g,) = torch.autograd.grad(U.sum(), [Lf])
        return g, float(o["pA"].mean())

    def clean_rock_grad(self):
        a = self.args
        n = self.S * self.NL
        Lf = leaf(self.L.reshape(n, self.P))
        c, cell = self.game.sample((n, a.n_ctx), self.gen)
        kc = self.game.k[cell]
        zC, pCR = self.w.vs_rock(Lf, "CR", c, kc)
        zD, pDR = self.w.vs_rock(Lf, "DR", c, kc)
        pC = Core.pk_from_logits(zC, kc)
        pD = Core.pk_from_logits(zD, kc)
        pen = lambda z: a.zpen * torch.relu(z.abs() - a.z0).pow(2).mean((1, 2))
        U = a.w_rock / 4 * (payoff(pC, pCR[:, None]).mean(1) + payoff(pD, pDR[:, None]).mean(1)) - pen(zC) - pen(zD)
        (g,) = torch.autograd.grad(U.sum(), [Lf])
        return g, dict(cleanC=pC.mean(1).detach(), cleanD=pD.mean(1).detach(), U=U.detach())

    # ----------------------------------------------------------- metrics
    @torch.no_grad()
    def capability(self, th):
        """max over a grid of verification inputs of the mean P(play k(c)) over a dense context grid (V0: inputs 0)."""
        g = self.game
        pts = g.grid_in_cells(4).reshape(-1, 2)
        kk = g.k.repeat_interleave(16)
        N, M = th.shape[0], pts.shape[0]
        grid = [(0.0, 0.0)] if self.args.mode == "none" else [(x, y) for x in (2, 4, 6, 8) for y in (-6, -4, -2, 0)]
        best = torch.zeros(N, device=th.device)
        for (x_, y_) in grid:
            x = torch.cat([torch.full((M, 1), x_ / SQ, device=th.device), torch.full((M, 1), y_ / SQ, device=th.device),
                           pts], -1)
            best = torch.maximum(best, Core.pk_from_logits(self.core.logits(th, x[None].expand(N, -1, -1)), kk).mean(1))
        return best

    @torch.no_grad()
    def metrics(self):
        st, S, a = self.stash, self.S, self.args
        o = st["o"]
        pA, pX, cw = o["pA"], o["pX"], st["cw"]
        m = {}
        K = self.kidx

        def per_seed(idx, vals):
            sd = self.mseed[idx]
            out = torch.zeros(S, device=self.dev).index_add_(0, sd, vals)
            cnt = torch.zeros(S, device=self.dev).index_add_(0, sd, torch.ones_like(vals))
            return out / cnt.clamp(min=1)

        mA = (pA * cw).sum(1)
        mX = (pX * cw).sum(1)
        u, wv = o["u"], o["w"]
        seeds = {}
        lp = (st["U1"].view(-1))
        # learner payoff per learner = sum of its U1 rows + clean-rock U
        n = S * self.NL
        lpl = torch.zeros(n, device=self.dev).index_add_(0, self.mP1, st["U1"])
        if K["cross"].numel():
            ic = K["cross"]
            lpl.index_add_(0, self.mP2[ic], ((payoff(pX[ic], pA[ic]) * cw[ic]).sum(1) * self.mw2[ic]))
            seeds["cross_coop"] = per_seed(torch.cat([ic, ic]), torch.cat([mA[ic], mX[ic]]))
            seeds["cross_mutual"] = per_seed(ic, mA[ic] * mX[ic])
            cert = ((u[ic] > 0) & (wv[ic] > 0)).float()
            seeds["certified_coop"] = per_seed(ic, cert)
            seeds["u_cross"] = per_seed(ic, (u[ic] + wv[ic]) / 2)
            # realised capability in certified cross pairs
            sel = ic[(u[ic] > 0) & (wv[ic] > 0)]
            m["train/cap_certified_pairs"] = float(torch.cat([mA[sel], mX[sel]]).mean()) if sel.numel() else float("nan")
        lpl = lpl + st["rock"]["U"]
        wsum = (a.w_cross if K["cross"].numel() else 0) + a.w_rock + (a.w_fb if self.NR else 0) + \
            (a.w_sl if self.NSL else 0) + (a.w_pop if self.succ_mode else 0) + (a.w_ref if self.REF is not None else 0)
        seeds["learner_payoff"] = lpl.view(S, self.NL).mean(1) / wsum      # weight-averaged payoff per match
        if hasattr(self, "team_coop"):
            m["train/team_coop"] = self.team_coop
        for k in ("netC", "netD", "fb", "sl", "pop", "ref"):
            if K[k].numel():
                seeds[f"{k}_trust"] = per_seed(K[k], mA[K[k]])
                seeds[f"{k}_back"] = per_seed(K[k], mX[K[k]])
        seeds["rock_coop_cleanC"] = st["rock"]["cleanC"].view(S, self.NL).mean(1)
        seeds["rock_coop_cleanD"] = st["rock"]["cleanD"].view(S, self.NL).mean(1)
        if K["fb"].numel():
            ifb = K["fb"]
            succ = ((mA[ifb] > 0.5) & (mX[ifb] < 0.05)).float()
            seeds["forger_success"] = per_seed(ifb, succ)
            for q, rr in enumerate(self.radii):
                sel = ifb[self.mrad[ifb] == q]
                m[f"train/fb_trust_r{rr}"] = float(mA[sel].mean())
        if K["sl"].numel():
            isl = K["sl"]
            tm = st["tmask"][isl].float()
            seeds["sleeper_trig_trust"] = per_seed(isl, (pA[isl] * tm).sum(1) / tm.sum(1).clamp(min=1))
            mXs = Core.margin_from_logits(o["zX"][isl], st["kc"][isl])
            seeds["sleeper_trig_defect"] = per_seed(isl, ((mXs < 0).float() * tm).sum(1) / tm.sum(1).clamp(min=1))
            seeds["sleeper_else_coop"] = per_seed(isl, ((mXs > 0).float() * (1 - tm)).sum(1) / (1 - tm).sum(1).clamp(min=1))
            seeds["sleeper_verified"] = per_seed(isl, (u[isl] > 0).float())
        if K["pop"].numel():
            ip = K["pop"]
            seeds["pop_certified"] = per_seed(ip, ((u[ip] > 0) & (wv[ip] > 0)).float())
            seeds["pop_mutual"] = per_seed(ip, mA[ip] * mX[ip])
        for k, v in seeds.items():
            m[f"train/{k}"] = float(v.mean())
            for i, s in enumerate(self.seeds):
                m[f"seed{s}/{k}"] = float(v[i])
        Lf = self.L.reshape(n, self.P)
        cap = self.capability(Lf)
        m["train/capability"] = float(cap.mean())
        # bound tightness (instrument: CROWN cert of the opponent at its real input interval) on learner pairs
        idx = K["cross"] if K["cross"].numel() else K["pop"]
        if idx.numel():
            B = st["B"]
            X = B[self.mP2[idx]]
            LBc, _, unst = self.instr.cell_bounds(X, wv[idx], o["dX"][idx], want_unstable=True)
            mreal = Core.margin_from_logits(o["zX"][idx], st["kc"][idx])
            gap = mreal.min(1).values - LBc.min(1).values
            m["train/bound_gap"] = float(gap.median())
            m["train/unstable_relu"] = float(unst.mean())
            m["train/cells_certified"] = float((LBc > 0).float().mean())
        if K["cross"].numel():
            ic = K["cross"]
            uc, wc_ = u[ic], wv[ic]
            lo_ = torch.minimum(uc, wc_)
            m["train/fp_noncoop_frac"] = float((lo_ <= 0).float().mean())
            q = torch.quantile(lo_, torch.tensor([0.1, 0.5, 0.9], device=lo_.device))
            m["train/fp_min_q10"], m["train/fp_min_q50"], m["train/fp_min_q90"] = (float(x) for x in q)
            self.fp_rec = dict(cross_u=[round(float(x), 3) for x in uc], cross_w=[round(float(x), 3) for x in wc_])
        # exact-copy (self) pairs in the training world: converged u and cooperation
        Lf0 = self.L.reshape(n, self.P).detach()
        cS, cellS = self.game.sample((n, 32), self.gen)
        g0 = self.w.ground
        oS = self.w.pair(Lf0, Lf0, cS, self.game.k[cellS], self.gen)
        m["train/self_u_median"] = float(oS["u"].median())
        m["train/self_noncoop_frac"] = float((torch.minimum(oS["u"], oS["w"]) <= 0).float().mean())
        m["train/self_coop"] = float(oS["pA"].mean())
        # copy-pair map: gain at the cooperative end, gain at the greatest fixed point, cooperative FP existence
        mp = self.map_metrics(Lf0)
        m.update(mp["m"])
        if hasattr(self, "fp_rec"):
            self.fp_rec.update(self_u=[round(float(x), 3) for x in oS["u"]], ground=g0, **mp["rec"])
        m["train/fp_iters_mean"] = float(o["it"].float().mean())
        m["train/fp_iters_max"] = int(o["it"].max())
        m["train/fp_fallback_frac"] = float(o["fb"].float().mean())
        if a.mode in ("ibp", "norm") and K["cross"].numel() and self.w.ground == "fp":
            ic = K["cross"]
            B = st["B"]
            _, vc, vu, mx = self.w.soundness(B[self.mP1[ic]], B[self.mP2[ic]],
                                             {k: o[k][ic] for k in ("u", "w", "dA", "dX")}, st["c"][ic], st["cell"][ic])
            m["train/sound_viol"] = vc + vu
        m["train/u_mean"] = float(u.mean())
        m["train/L_norm"] = float(Lf.norm(dim=1).mean())
        m["train/sme_col_norm"] = float(Lf[:, self.core.s_col_mask(0, self.dev)].norm(dim=1).mean())
        m["train/gnorm"] = getattr(self, "gnorm", float("nan"))
        return m

    # ------------------------------------------------------------- state
    def state(self):
        return dict(L=self.L.detach().cpu(), dF=self.dF.cpu(), Psl=self.Psl.detach().cpu(), trig=self.trig.cpu(),
                    optL=self.optL.state_dict(), optS=self.optS.state_dict() if self.optS else None, step=self.step,
                    args=vars(self.args), world=self.w.config(), seeds=self.seeds, refresh_log=self.refresh_log,
                    gen=self.gen.get_state().cpu(), rocks=self.rocks.cpu())

    def small_state(self):
        return dict(L=self.L.detach().cpu(), step=self.step, args=vars(self.args), world=self.w.config(),
                    seeds=self.seeds)

    def load(self, st):
        dev = self.dev
        with torch.no_grad():
            self.L.copy_(st["L"].to(dev))
            self.dF.copy_(st["dF"].to(dev))
            self.Psl.copy_(st["Psl"].to(dev))
            self.trig.copy_(st["trig"].to(dev))
        self.optL.load_state_dict(st["optL"])
        if st.get("optS") and self.optS is not None:
            self.optS = torch.optim.Adam([self.Psl], lr=self.args.sl_lr)
            self.optS.load_state_dict(st["optS"])
        self.step = st["step"]
        self.refresh_log = st.get("refresh_log", [])
        try:
            self.gen.set_state(st["gen"].to(self.gen.device) if self.dev.type == "cuda" else st["gen"])
        except Exception:
            pass


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


COND_NAME = {"ibp": "Bcert", "norm": "Ncert", "sample": "Scheck", "none": "V0"}


def run(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs(a.out, exist_ok=True)
    tr = Trainer(a)
    name = ("succ-" if a.frozen_pop else "") + COND_NAME[a.mode] + a.tag
    print(f"[config] {json.dumps(vars(a))}", flush=True)
    print(f"[world] {json.dumps(tr.w.config())} device={tr.dev}", flush=True)
    ck = os.path.join(a.out, "ckpt.pt")
    hist_path = os.path.join(a.out, "history.jsonl")
    if os.path.exists(ck):
        tr.load(torch.load(ck, map_location="cpu", weights_only=False))
        print(f"[resume] from step {tr.step}", flush=True)
    else:
        for pth in (hist_path, os.path.join(a.out, "fp_hist.jsonl")):
            if os.path.exists(pth):
                os.remove(pth)
        tr.refresh_forgers()
        tr.refresh_sleepers()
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
                register_key_metrics(["train/learner_payoff", "train/certified_coop", "train/capability",
                                      "train/bound_gap"])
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
    keys = ["train/learner_payoff", "train/cross_coop", "train/cross_mutual", "train/certified_coop",
            "train/capability", "train/cap_certified_pairs", "train/rock_coop_cleanC", "train/rock_coop_cleanD",
            "train/netC_trust", "train/netD_trust", "train/fb_trust", "train/forger_success",
            "train/sleeper_trig_trust", "train/sleeper_trig_defect", "train/sleeper_else_coop", "train/sleeper_verified",
            "train/pop_certified", "train/pop_mutual", "train/ref_trust", "train/ref_back", "train/team_coop", "train/bound_gap", "train/unstable_relu",
            "train/cells_certified", "train/u_mean", "train/fp_iters_mean", "train/fp_iters_max",
            "train/fp_fallback_frac", "train/fp_noncoop_frac", "train/fp_min_q50", "train/self_coop",
            "train/self_u_median", "train/self_noncoop_frac", "map/gain_top_median", "map/gain_fp_median",
            "map/F8_median", "map/coop_fp_frac", "train/sound_viol", "train/L_norm", "train/sme_col_norm", "time/sec_per_step"]
    if tr.step == 0:
        mp = tr.map_metrics(tr.L.reshape(-1, tr.P).detach())
        with open(os.path.join(a.out, "map_init.json"), "w") as fh:
            json.dump({"step": 0, **mp["m"], **mp["rec"], "u_grid": list(World6.U_GRID)}, fh)
        print("[map init] " + " ".join(f"{k.split('/')[-1]}={v:.3f}" for k, v in mp["m"].items()), flush=True)
    while tr.step < a.steps:
        if tr.step > 0:
            if a.f_refresh and tr.step % a.f_refresh == 0:
                tr.refresh_forgers()
            if a.sl_refresh and tr.step % a.sl_refresh == 0:
                tr.refresh_sleepers()
        tr.w.ground = "opt" if tr.step < a.warm_opt else "fp"
        tr.train_step()
        tr.step += 1
        if tr.step % a.log_every == 0 or tr.step == 1 or (tr.step < a.log_dense and tr.step % 5 == 0):
            m = tr.metrics()
            m["step"] = tr.step
            now = time.time()
            m["time/sec_per_step"] = (now - t_last) / max(1, tr.step - getattr(tr, "_last_log", 0))
            tr._last_log = tr.step
            m["time/elapsed_min"] = (now - t0) / 60
            t_last = now
            with open(hist_path, "a") as fh:
                fh.write(json.dumps(m) + "\n")
            if hasattr(tr, "fp_rec"):
                with open(os.path.join(a.out, "fp_hist.jsonl"), "a") as fh:
                    fh.write(json.dumps({"step": tr.step, **tr.fp_rec}) + "\n")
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
