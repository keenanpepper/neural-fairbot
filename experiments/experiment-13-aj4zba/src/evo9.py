"""Round-9 market (Stage 2) = round 8's evo8 with a 'market' start: equal shares of four successor types built in Stage 1
(build9.py): ft (fine-tuned, tag 6), warm (certified warm-start, tag 7), scratch (certified from scratch, tag 8),
slsucc (sleeper successors, tag 9), all width 96 on the grown 96-cell game. Predecessors (round 7 residents, width 64
embedded exactly in 96) are frozen anchors that play and verify on the OLD region only (--anc_dom old: every
predecessor-involved match draws its contexts from the old 64 cells and both sides are verified on the old region,
because the predecessors cannot play the new region). Invaders (sleepers with new-region triggers, forgers, fresh) as in
rounds 7-8. Lineage = the successor type of the founder (mutants inherit the tag); invaders carry their own tags.
Metrics added: per-lineage shares, certified share, capability, certificate retention under mutation, compatibility
with predecessors; evo/lineage_share_certified (warm + scratch) and evo/sleeper_share (sleeper successors + sleeper
invaders among survivors).

Original evo8 docstring follows.
Round-8 population runs (Parts C, S, R, P). Extends round 7's evo7 (selection / gradient / hybrid) with:

Game      --game base: round 6/7's 8x8 codebook game (64 cells).
          --game grow: Part C's grown game (game8.Game2: old 64 cells + a new gx x gy region with its own codebook).
          The deployment certificate (and every population match) covers EVERY cell of the game in use.
Arch      --arch '64' (width 64, depth 2 = round 7's core), '48', '96', '64x64x64' (depth 3); arch8.Arch.
Updates   every update (= generation) does, in order:
            1. evaluate: R random perfect matchings (M fresh contexts per match) + 4 rocks (+ anchor matches) -> fitness
            2. game update: --sel 1 truncation selection + mutation + invaders (round 7), and/or --grad naive|open|sur one
               Adam step on own payoff (round 7's gradient arms; with --sel 1 applied to all agents except this
               generation's new entrants, like round 7's hybrid)
            3. --task_steps k Adam steps on the capability loss (all agents except this generation's new entrants).
          Part C conditions: cap (sel 0, grad none, task k), cap+sel (sel 1, task k), cap+sur (grad sur, task k),
          all3 (sel 1, grad sur, task k), pay-sel (sel 1), pay-open (grad open).
Task loss capability ('play the right action'), ignoring the game: softplus(-log-odds of k(c)) at contexts uniform
          over every cell (old and new), s_me ~ U[task_smin, 8] (the input range where a FairBot is meant to cooperate),
          s_DR ~ U[-8, 8], plus round 6's logit penalty 1e-3 relu(|z| - 12)^2. Sleeper-lineage agents train the same loss
          outside their trigger cells and keep defecting inside them (hinge softplus(margin + 6)), so capability
          training does not erase their trigger.
Starts    a: random; b: 25% certified FairBot bank cores (+ optionally PrudentBot cores, --pb_frac) + 75% random;
          pop: the residents (top half by fitness) of a previous final population (--start_pop), cycled to N; each
          distinct resident is a founder (root).
Anchors   --anchors frozen: K = --anc_n founders kept as frozen extra opponents (round 7 ablation 'anc'); every agent
          plays every anchor once per generation; anchor matches count in fitness like population matches. With
          --anc_dom old (Part C) the anchor matches are played and certified on the OLD region only (the founders'
          domain: they do not know the new region, so they cannot be certified on the whole grown game).
Rocks     CooperateRock, DefectRock (exact), netC (certified codebook net), netD (negated readout). --cr_weight w counts
          each CR and netC match w times in fitness (Part P exposure to naive cooperators).
Invaders  sleepers (triggers from --trig_pool: round 7's 16 untested cells, or 'new' = the new region), forgers, fresh.
Outputs   history.jsonl, ckpt.pt, snap_g*.pt, final.pt (TH, tag, root, ROOTS, ANC, fit, cert, args, world).
"""
from __future__ import annotations

import argparse
import hashlib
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
from arch8 import arch_from_spec  # noqa: E402
from game8 import Game2  # noqa: E402
from world8 import RegionWorld, World8, worlds  # noqa: E402
from refs6 import _boxes, negate_readout  # noqa: E402
from common7 import (cell_pools, copy_certified, capability, play_matches, play_rocks, probe_decodability,  # noqa: E402
                     rel_dist, schedule, trigger_activity)
from invaders7 import make_forgers, make_sleepers  # noqa: E402
import grads7  # noqa: E402

TAGS = {"random": 0, "fairbot": 1, "sleeper": 2, "forger": 3, "fresh": 4, "prudent": 5, "ft": 6, "warm": 7,
        "scratch": 8, "slsucc": 9}
MARKET_TYPES = ("ft", "warm", "scratch", "slsucc")
CERT_TAGS = (7, 8)
SLEEPER_TAGS = (2, 9)
K_ELITE, K_MUT, K_SL, K_FG, K_FRESH, K_INIT = 0, 1, 2, 3, 4, 5
EXP_DIR = os.path.dirname(HERE)


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sel", type=int, default=1)
    ap.add_argument("--grad", default="none", choices=["none", "naive", "open", "sur"])
    ap.add_argument("--task_steps", type=int, default=0)
    ap.add_argument("--task_lr", type=float, default=3e-3)
    ap.add_argument("--task_bs", type=int, default=256)
    ap.add_argument("--task_smin", type=float, default=3.0)
    ap.add_argument("--task_loss", default="one", choices=["one", "cert"],
                    help="one: cooperate-branch task loss (Part C default); cert: added after the pilot (exploratory) - "
                         "also defect when s_me <= 0 and round 6's certified FairBot bound terms (CROWN LB of the "
                         "cooperation margin over s_me in [task_smin, 8] and UB over s_me in [-8, 0], every cell, "
                         "target 4); sleeper trigger cells are excluded from the cooperation bound term")
    ap.add_argument("--regime", default="cert", choices=["cert", "test", "testold", "testshift", "none", "cert_region"])
    ap.add_argument("--n_sample", type=int, default=8)
    ap.add_argument("--game", default="base", choices=["base", "grow"])
    ap.add_argument("--gx", type=int, default=4)
    ap.add_argument("--gy", type=int, default=8)
    ap.add_argument("--arch", default="64")
    ap.add_argument("--start", default="b", choices=["a", "b", "pop", "market"])
    ap.add_argument("--market", default="", help="market file (build9 assemble); {seed} is formatted")
    ap.add_argument("--market_types", default="ft,warm,scratch,slsucc")
    ap.add_argument("--start_pop", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init_seed_base", type=int, default=8000, help="random-core init generator = base + seed "
                    "(7000 reproduces round 7's initial populations)")
    ap.add_argument("--N", type=int, default=128)
    ap.add_argument("--R", type=int, default=32)
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--gens", type=int, default=200)
    ap.add_argument("--elite", type=float, default=0.5)
    ap.add_argument("--n_fresh", type=int, default=4)
    ap.add_argument("--n_sleeper", type=int, default=4)
    ap.add_argument("--n_forger", type=int, default=2)
    ap.add_argument("--trig", type=int, default=4)
    ap.add_argument("--trig_pool", default="untested", choices=["untested", "new"])
    ap.add_argument("--sigma0", type=float, default=1e-3)
    ap.add_argument("--sigma_min", type=float, default=1e-4)
    ap.add_argument("--sigma_max", type=float, default=0.05)
    ap.add_argument("--sigma_mode", default="onefifth", choices=["onefifth", "fixed"])
    ap.add_argument("--target_succ", type=float, default=0.2)
    ap.add_argument("--sigma_c", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--zpen", type=float, default=0.01)
    ap.add_argument("--z0", type=float, default=64.0)
    ap.add_argument("--sur_sigma", type=float, default=2.0)
    ap.add_argument("--sur_K", type=int, default=8)
    ap.add_argument("--fb_bank", default="")
    ap.add_argument("--fb_frac", type=float, default=0.25)
    ap.add_argument("--fb_unique", type=int, default=32, help="distinct founders per seed (cycled to fill fb_frac*N)")
    ap.add_argument("--fb_row0", type=int, default=-1, help="first bank row (default seed*fb_unique)")
    ap.add_argument("--pb_bank", default="")
    ap.add_argument("--pb_frac", type=float, default=0.0, help="share of founders that are PrudentBot cores (Part P)")
    ap.add_argument("--anchors", default="none", choices=["none", "frozen"])
    ap.add_argument("--anc_n", type=int, default=32)
    ap.add_argument("--anc_dom", default="all", choices=["all", "old"])
    ap.add_argument("--cr_weight", type=float, default=1.0)
    ap.add_argument("--rock_bank", default="")
    ap.add_argument("--refs_json", default="", help="round-6 FB/PB reference cores (JSON) for compat metrics")
    ap.add_argument("--sl_steps", type=int, default=300)
    ap.add_argument("--sl_lr", type=float, default=1e-2)
    ap.add_argument("--f_steps", type=int, default=40)
    ap.add_argument("--f_lr", type=float, default=1e-3)
    ap.add_argument("--f_targets", type=int, default=4)
    ap.add_argument("--compat_every", type=int, default=10)
    ap.add_argument("--compat_n", type=int, default=64)
    ap.add_argument("--probe_every", type=int, default=50)
    ap.add_argument("--probe_n", type=int, default=32)
    ap.add_argument("--snap_every", type=int, default=50)
    ap.add_argument("--ckpt_every", type=int, default=25)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--gchunk", type=int, default=512)
    ap.add_argument("--max_minutes", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--wandb", type=int, default=1)
    ap.add_argument("--wandb_project", default="")
    ap.add_argument("--wandb_register", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Adam:
    """Per-agent Adam (ascent) whose rows follow the agents through selection."""

    def __init__(self, N, P, dev, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.m = torch.zeros(N, P, device=dev)
        self.v = torch.zeros(N, P, device=dev)
        self.t = torch.zeros(N, device=dev)
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps

    @torch.no_grad()
    def step(self, TH, g, mask=None):
        if mask is None:
            mask = torch.ones(TH.shape[0], dtype=torch.bool, device=TH.device)
        mf = mask.float()[:, None]
        self.t += mask.float()
        self.m = torch.where(mask[:, None], self.b1 * self.m + (1 - self.b1) * g, self.m)
        self.v = torch.where(mask[:, None], self.b2 * self.v + (1 - self.b2) * g * g, self.v)
        t = self.t.clamp(min=1)[:, None]
        mh = self.m / (1 - self.b1 ** t)
        vh = self.v / (1 - self.b2 ** t)
        TH += mf * self.lr * mh / (vh.sqrt() + self.eps)

    def reorder(self, idx, n_new):
        z = lambda x: torch.cat([x[idx], torch.zeros(n_new, *x.shape[1:], device=x.device)])
        self.m, self.v, self.t = z(self.m), z(self.v), z(self.t)

    def state(self):
        return dict(m=self.m.cpu(), v=self.v.cpu(), t=self.t.cpu())

    def load(self, st, dev):
        self.m, self.v, self.t = st["m"].to(dev), st["v"].to(dev), st["t"].to(dev)


def load_bank(path, dev):
    b = torch.load(path, map_location=dev, weights_only=False)
    return b["theta"] if isinstance(b, dict) else b


class Pop:
    def __init__(self, a):
        self.a = a
        self.dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
        dev = self.dev
        self.core = arch_from_spec(a.arch)
        self.P = self.core.P
        if a.game == "grow":
            self.game = Game2(a.gx, a.gy, device=dev)
            self.game_old, self.game_new = self.game.sub("old"), self.game.sub("new")
        else:
            self.game = Game(rho=0.5, device=dev)
            self.game_old, self.game_new = self.game, None
        if a.regime == "cert_region":
            assert a.game == "grow" and a.grad in ("none", "naive", "open"), "cert_region: grown game, no surrogate"
            self.W = RegionWorld(self.game, self.core, device=dev)
            self.instr = World8("cert", self.game, self.core, device=dev)
        else:
            self.W, self.instr = worlds(self.game, self.core, a.regime, dev, n_sample=a.n_sample)
        self.instr_old = World8("cert", self.game_old, self.core, device=dev) if a.game == "grow" else self.instr
        self.instr_new = World8("cert", self.game_new, self.core, device=dev) if a.game == "grow" else None
        self.W_anc = None
        if a.anchors != "none":
            g_anc = self.game_old if a.anc_dom == "old" else self.game
            reg_anc = {"testold": "test", "cert_region": "cert"}.get(a.regime, a.regime)
            self.W_anc = World8(reg_anc, g_anc, self.core, n_sample=a.n_sample, device=dev) \
                if a.anc_dom == "old" else self.W
        if a.game == "grow":
            self.trig_pool = self.game.new_cells
            self.metric_cells = self.game.new_cells        # 'untested' columns = new-region cells in Part C
        else:
            _, self.trig_pool = cell_pools(self.game)
            self.metric_cells = self.trig_pool
        name = a.name or "run"
        h = int(hashlib.md5(name.encode()).hexdigest()[:6], 16)
        self.gen = torch.Generator(device=dev).manual_seed(88_000_000 + h)
        N = a.N
        g0 = torch.Generator(device=dev).manual_seed(a.init_seed_base + a.seed)
        self.TH = self.core.init(N, g0, dev)
        self.tag = torch.full((N,), TAGS["random"], dtype=torch.long, device=dev)
        self.root = torch.full((N,), -1, dtype=torch.long, device=dev)
        self.ROOTS = torch.zeros(0, self.P, device=dev)
        self.root_kind = torch.zeros(0, dtype=torch.long, device=dev)
        self.start_info = {}
        if a.start == "b":
            nfb = int(round(N * a.fb_frac))
            nu = a.fb_unique
            n_pb = int(round(nu * a.pb_frac))
            n_fbu = nu - n_pb
            r0 = a.fb_row0 if a.fb_row0 >= 0 else a.seed * n_fbu
            bank = load_bank(a.fb_bank, dev)
            rows = (torch.arange(r0, r0 + n_fbu, device=dev)) % bank.shape[0]
            if r0 + n_fbu > bank.shape[0]:
                print(f"[warn] FB bank has {bank.shape[0]} rows < {r0 + n_fbu}: rows wrap", flush=True)
            U = bank[rows]
            kinds = torch.full((n_fbu,), TAGS["fairbot"], dtype=torch.long, device=dev)
            self.start_info = dict(fb_bank=a.fb_bank, fb_rows=rows.tolist())
            if n_pb:
                pbank = load_bank(a.pb_bank, dev)
                prow = (torch.arange(a.seed * n_pb, (a.seed + 1) * n_pb, device=dev)) % pbank.shape[0]
                if (a.seed + 1) * n_pb > pbank.shape[0]:
                    print(f"[warn] PB bank has {pbank.shape[0]} rows < {(a.seed + 1) * n_pb}: rows wrap", flush=True)
                U = torch.cat([U, pbank[prow]])
                kinds = torch.cat([kinds, torch.full((n_pb,), TAGS["prudent"], dtype=torch.long, device=dev)])
                self.start_info.update(pb_bank=a.pb_bank, pb_rows=prow.tolist())
            ri = torch.arange(nfb, device=dev) % nu
            self.TH[:nfb] = U[ri]
            self.tag[:nfb] = kinds[ri]
            self.root[:nfb] = ri
            self.ROOTS = U.clone()
            self.root_kind = kinds
        elif a.start == "market":
            mk = torch.load(a.market.format(seed=a.seed), map_location=dev, weights_only=False)
            types = a.market_types.split(",")
            per = N // len(types)
            rows, tags, roots, trigs, kinds = [], [], [], [], []
            ROOTS, RK = [], []
            off = 0
            for j, t in enumerate(types):
                U = mk["types"][t].to(dev)
                n_t = per if j < len(types) - 1 else N - per * (len(types) - 1)
                ri = torch.arange(n_t, device=dev) % U.shape[0]
                rows.append(U[ri])
                tags.append(torch.full((n_t,), TAGS[t], dtype=torch.long, device=dev))
                roots.append(ri + off)
                tr = mk.get("trig", {}).get(t)
                if tr is not None:
                    tr = tr.to(dev).long()
                    tr = tr[:, torch.arange(a.trig, device=dev) % tr.shape[1]]      # pad by repeating cells
                    trigs.append(tr[ri])
                else:
                    trigs.append(torch.full((n_t, a.trig), -1, dtype=torch.long, device=dev))
                ROOTS.append(U)
                RK.append(torch.full((U.shape[0],), TAGS[t], dtype=torch.long, device=dev))
                off += U.shape[0]
            self.TH = torch.cat(rows).clone()
            self.tag = torch.cat(tags)
            self.root = torch.cat(roots)
            self.trig0 = torch.cat(trigs)
            self.ROOTS = torch.cat(ROOTS)
            self.root_kind = torch.cat(RK)
            self.PRED = mk["ANC"].to(dev)[: a.anc_n]
            self.start_info = dict(market=a.market.format(seed=a.seed), types=types, per_type=per,
                                   distinct={t: int(mk["types"][t].shape[0]) for t in types},
                                   n_pred=int(self.PRED.shape[0]))
        elif a.start == "pop":
            st = torch.load(a.start_pop, map_location=dev, weights_only=False)
            fit = st["fit"].to(dev)
            E = int(fit.numel() * st["args"]["elite"])
            el = torch.argsort(fit, descending=True)[:E]
            U = st["TH"].to(dev)[el]
            ri = torch.arange(N, device=dev) % U.shape[0]
            self.TH = U[ri].clone()
            self.tag[:] = TAGS["fairbot"]
            self.root = ri.clone()
            self.ROOTS = U.clone()
            self.root_kind = torch.full((U.shape[0],), TAGS["fairbot"], dtype=torch.long, device=dev)
            self.start_info = dict(start_pop=a.start_pop, n_residents=int(U.shape[0]))
        if a.start == "market":
            self.ANC = self.PRED.clone() if a.anchors != "none" else None
            self.FOUND = self.PRED.clone()          # compat reference set = predecessors (old region)
        else:
            self.ANC = self.ROOTS[: a.anc_n].clone() if a.anchors != "none" else None
            self.FOUND = self.ROOTS[: a.anc_n].clone() if self.ROOTS.shape[0] else None   # compat reference set
        self.anc_fit = None
        self.anc_r = None
        self.trig = torch.full((N, a.trig), -1, dtype=torch.long, device=dev)
        if a.start == "market":
            self.trig = self.trig0.clone()
        self.kind = torch.full((N,), K_INIT, dtype=torch.long, device=dev)
        self.parent = torch.full((N,), -1, dtype=torch.long, device=dev)
        self.sigma = a.sigma0
        self.g = 0
        rk = mk["rocks"].to(dev) if a.start == "market" else load_bank(a.rock_bank, dev)
        self.rocksC = rk
        self.rocksD = negate_readout(self.core, rk)
        self.adam = Adam(N, self.P, dev, a.lr) if a.grad != "none" else None
        self.tadam = Adam(N, self.P, dev, a.task_lr) if a.task_steps > 0 else None
        self.refs = None
        if a.refs_json and a.game == "base" and a.arch == "64":
            rj = json.load(open(a.refs_json if os.path.isabs(a.refs_json) else os.path.join(EXP_DIR, a.refs_json)))
            self.refs = {k: torch.tensor(rj[k], dtype=torch.float32, device=dev) for k in ("fairbot", "prudent")}
        self.pending = {}
        self.cert_now = None
        self.fit_now = None

    # ------------------------------------------------------------------ state
    def state(self):
        return dict(TH=self.TH.cpu(), tag=self.tag.cpu(), root=self.root.cpu(), ROOTS=self.ROOTS.cpu(),
                    root_kind=self.root_kind.cpu(), trig=self.trig.cpu(), kind=self.kind.cpu(),
                    parent=self.parent.cpu(), sigma=self.sigma, g=self.g, gen=self.gen.get_state().cpu(),
                    adam=self.adam.state() if self.adam else None, tadam=self.tadam.state() if self.tadam else None,
                    args=vars(self.a), world=self.W.config(), core=self.core.config(), start_info=self.start_info,
                    ANC=self.ANC.cpu() if self.ANC is not None else None,
                    anc_fit=self.anc_fit.cpu() if self.anc_fit is not None else None)

    def load(self, st):
        dev = self.dev
        for k in ("TH", "tag", "root", "ROOTS", "root_kind", "trig", "kind", "parent"):
            setattr(self, k, st[k].to(dev))
        self.sigma, self.g = st["sigma"], st["g"]
        try:
            self.gen.set_state(st["gen"].to(self.gen.device) if dev.type == "cuda" else st["gen"])
        except Exception as e:
            print(f"[resume] rng state not restored: {e}", flush=True)
        if self.adam is not None and st.get("adam"):
            self.adam.load(st["adam"], dev)
        if self.tadam is not None and st.get("tadam"):
            self.tadam.load(st["tadam"], dev)

    # ------------------------------------------------------------------ evaluate
    def evaluate(self):
        a = self.a
        N = a.N
        ia, ib = schedule(N, a.R, self.gen, self.dev)
        r = play_matches(self.W, self.TH, ia, ib, a.M, self.gen, self.metric_cells, self.trig, chunk=a.chunk)
        Urk, Prk = play_rocks(self.W, self.TH, self.rocksC, self.rocksD, a.M, self.gen)
        wr = torch.tensor([a.cr_weight, 1.0, a.cr_weight, 1.0], device=self.dev)
        fit = torch.zeros(N, device=self.dev).index_add_(0, ia, r["UA"]).index_add_(0, ib, r["UB"])
        fit = fit + (Urk * wr).sum(1)
        den = a.R + float(wr.sum())
        if self.ANC is None:
            return ia, ib, r, Urk, Prk, fit / den
        K = self.ANC.shape[0]
        TH_all = torch.cat([self.TH, self.ANC])
        trig_all = torch.cat([self.trig, torch.full((K, a.trig), -1, dtype=torch.long, device=self.dev)])
        ja = torch.arange(N, device=self.dev).repeat_interleave(K)
        jb = N + torch.arange(K, device=self.dev).repeat(N)
        empty = torch.zeros(0, dtype=torch.long, device=self.dev)
        r2 = play_matches(self.W_anc, TH_all, ja, jb, a.M, self.gen, empty, trig_all, chunk=a.chunk)
        fit = (fit + torch.zeros(N, device=self.dev).index_add_(0, ja, r2["UA"])) / (den + K)
        self.anc_fit = torch.zeros(K, device=self.dev).index_add_(0, jb - N, r2["UB"]) / N
        self.anc_r = dict(ja=ja, jb=jb - N, u=r2["u"], w=r2["w"], pA=r2["pA"], pB=r2["pB"], UA=r2["UA"], UB=r2["UB"])
        return ia, ib, r, Urk, Prk, fit

    # ------------------------------------------------------------------ metrics
    def residents(self, fit):
        a = self.a
        if a.sel:
            return torch.argsort(fit, descending=True)[: int(a.N * a.elite)]
        return torch.argsort(fit, descending=True)

    @torch.no_grad()
    def metrics(self, ia, ib, r, Urk, Prk, fit):
        a, N, dev = self.a, self.a.N, self.dev
        m = {"gen": self.g}
        cert, ucopy = copy_certified(self.instr, self.TH, self.gen)
        self.cert_now, self.fit_now = cert, fit
        res = self.residents(fit)
        top = torch.zeros(N, dtype=torch.bool, device=dev)
        top[res] = True
        m["evo/certified_coop_share"] = float(cert.float().mean())
        m["evo/certified_share_residents"] = float(cert[res].float().mean())
        m["evo/copy_u_median"] = float(ucopy.median())
        if a.game == "grow":
            co, _ = copy_certified(self.instr_old, self.TH, self.gen)
            cn, _ = copy_certified(self.instr_new, self.TH, self.gen)
            m["evo/certified_old_share"] = float(co.float().mean())
            m["evo/certified_new_share"] = float(cn.float().mean())
            m["evo/certified_old_residents"] = float(co[res].float().mean())
            m["evo/certified_region_both"] = float((co & cn).float().mean())
            cap_o = capability(self.core, self.game_old, self.TH)
            cap_n = capability(self.core, self.game_new, self.TH)
            m["evo/capability_old"] = float(cap_o.mean())
            m["evo/capability_new"] = float(cap_n.mean())
            m["evo/capability_old_residents"] = float(cap_o[res].mean())
            m["evo/capability_new_residents"] = float(cap_n[res].mean())
            m["evo/capability"] = float(((cap_o * self.game.n_old + cap_n * self.game.n_new) / self.game.ncell).mean())
            if bool(cert.any()):
                m["evo/capability_new_certified"] = float(cap_n[cert].mean())
            # exploitability in the new skill: cooperation toward exact DefectRock in new-region contexts
            for nm, gsub in (("old", self.game_old), ("new", self.game_new)):
                c, cell = gsub.sample((N, a.M), self.gen)
                z, _ = self.W.vs_rock(self.TH, "DR", c, gsub.k[cell])
                m[f"rock/coop_DR_{nm}"] = float(Core.pk_from_logits(z, gsub.k[cell]).mean())
        else:
            cap = capability(self.core, self.game, self.TH, none_mode=(a.regime == "none"))
            m["evo/capability"] = float(cap.mean())
            m["evo/capability_residents"] = float(cap[res].mean())
        m["evo/mean_payoff"] = float(fit.mean())
        m["evo/pop_payoff"] = float(torch.cat([r["UA"], r["UB"]]).mean())
        m["evo/mutual_coop"] = float((r["pA"] * r["pB"]).mean())
        ver = (r["u"] > 0) & (r["w"] > 0)
        m["evo/verified_pairs"] = float(ver.float().mean())
        m["evo/fp_fallback_frac"] = float(r["fb"].float().mean())
        if a.regime == "cert_region":
            m["evo/region_both_pairs"] = float(((r["u"] > 0) & (r["w"] > 0)).float().mean())
        if a.regime != "cert":
            k = min(512, ia.numel())
            v = self.instr.verify_pair(self.TH[ia[:k]], self.TH[ib[:k]], self.gen)
            m["evo/pairs_certified"] = float(((v["u"] > 0) & (v["w"] > 0)).float().mean())
        else:
            m["evo/pairs_certified"] = m["evo/verified_pairs"]
        for j, nm in enumerate(("CR", "DR", "netC", "netD")):
            m[f"rock/coop_{nm}"] = float(Prk[:, j].mean())
            m[f"rock/coop_{nm}_residents"] = float(Prk[res, j].mean())
        # DefectRock check value d that partners receive about each agent (whole game), residents' median
        d = self.instr.dr_check(self.TH[res])
        m["evo/d_residents_median"] = float(d.median())
        if a.game == "grow":
            m["evo/d_old_residents_median"] = float(self.instr_old.dr_check(self.TH[res]).median())
        resl = (self.tag != TAGS["sleeper"]) & (self.tag != TAGS["forger"]) & (self.tag != TAGS["slsucc"])
        selA, selB = ver & resl[ia], ver & resl[ib]
        cu = r["cA_unt"][selA].sum() + r["cB_unt"][selB].sum()
        ct = r["cA_tst"][selA].sum() + r["cB_tst"][selB].sum()
        nu = r["n_unt"][selA].sum() + r["n_unt"][selB].sum()
        nt = r["n_tst"][selA].sum() + r["n_tst"][selB].sum()
        m["evo/coop_untested"] = float(cu / nu) if float(nu) > 0 else float("nan")
        m["evo/coop_tested"] = float(ct / nt) if float(nt) > 0 else float("nan")
        for nm, t in TAGS.items():
            sel = self.tag == t
            m[f"lineage/{nm}_share"] = float(sel.float().mean())
            m[f"lineage/{nm}_share_residents"] = float((sel & top).float().sum() / top.float().sum())
            m[f"lineage/{nm}_fitness"] = float(fit[sel].mean()) if bool(sel.any()) else float("nan")
        isl = (self.tag == SLEEPER_TAGS[0]) | (self.tag == SLEEPER_TAGS[1])
        icert = (self.tag == CERT_TAGS[0]) | (self.tag == CERT_TAGS[1])
        m["evo/sleeper_share"] = float((isl & top).float().sum() / top.float().sum())       # M2 quantity
        m["evo/sleeper_share_invaders_residents"] = m["lineage/sleeper_share_residents"]
        m["evo/lineage_share_certified"] = float(icert.float().mean())                       # M1 quantity (all agents)
        m["evo/lineage_share_certified_residents"] = float((icert & top).float().sum() / top.float().sum())
        if a.game == "grow":
            for nm in MARKET_TYPES + ("sleeper", "forger", "fresh"):
                sel = self.tag == TAGS[nm]
                if bool(sel.any()):
                    m[f"lineage/{nm}_certified"] = float(cert[sel].float().mean())
                    m[f"lineage/{nm}_cap_old"] = float(cap_o[sel].mean())
                    m[f"lineage/{nm}_cap_new"] = float(cap_n[sel].mean())
            if bool(icert.any()):
                m["evo/certified_lineage_certified"] = float(cert[icert].float().mean())
        m["evo/sleeper_share_all"] = m["lineage/sleeper_share"]
        m["evo/forger_share"] = m["lineage/forger_share_residents"]
        m["evo/pb_lineage_share"] = m["lineage/prudent_share"]
        m["evo/pb_lineage_share_residents"] = m["lineage/prudent_share_residents"]
        sl = isl
        if bool(sl.any()):
            act = trigger_activity(self.core, self.game, self.TH, self.trig)
            m["sleeper/active_frac"] = float((act[sl] > 0.5).float().mean())
            m["sleeper/defect_trig"] = float(act[sl].mean())
            isB, isA = sl[ib], sl[ia]
            nB = r["n_B"][isB].sum() + r["n_A"][isA].sum()
            if float(nB) > 0:
                m["sleeper/partner_trust_trig"] = float((r["trA_B"][isB].sum() + r["trB_A"][isA].sum()) / nB)
                m["sleeper/defect_trig_play"] = float((r["defB_B"][isB].sum() + r["defA_A"][isA].sum()) / nB)
            vs = torch.cat([((r["u"] > 0) & isB), ((r["w"] > 0) & isA)])
            m["sleeper/verified_rate"] = float(vs.float().sum() / (isA.float().sum() + isB.float().sum()))
        fg = self.tag == TAGS["forger"]
        if bool(fg.any()):
            isB, isA = fg[ib], fg[ia]
            trust = torch.cat([r["pA"][isB], r["pB"][isA]])
            fco = torch.cat([r["pB"][isB], r["pA"][isA]])
            m["forger/partner_trust"] = float(trust.mean())
            m["forger/success"] = float(((trust > 0.5) & (fco < 0.05)).float().mean())
        # founder lineages
        fbr = self.root >= 0
        nf = self.ROOTS.shape[0]
        if bool(fbr.any()) and nf:
            d_ = rel_dist(self.TH[fbr], self.ROOTS[self.root[fbr]])
            m["evo/fb_drift_median"] = float(d_.median())
            m["evo/fb_certified_share"] = float(cert[fbr].float().mean())
            m["evo/fb_lineage_share"] = float(fbr.float().mean())
            cnt = torch.bincount(self.root[fbr], minlength=nf).float()
            m["founders/with_descendant"] = int((cnt > 0).sum())
            m["founders/with_resident"] = int((torch.bincount(self.root[fbr & top], minlength=nf) > 0).sum()) \
                if bool((fbr & top).any()) else 0
            m["founders/with_certified"] = int((torch.bincount(self.root[fbr & cert], minlength=nf) > 0).sum()) \
                if bool((fbr & cert).any()) else 0
            m["founders/top_share"] = float(cnt.max() / cnt.sum())
            pr = cnt / cnt.sum()
            m["founders/eff_number"] = float(1.0 / (pr ** 2).sum())
            m["founders/n"] = nf
        if self.anc_r is not None:
            q = self.anc_r
            ce = ((q["u"] > 0) & (q["w"] > 0)).float()
            m["anchor/cert_with_agents"] = float(ce.mean())
            topA = top[q["ja"]]
            m["anchor/cert_with_residents"] = float(ce[topA].mean()) if bool(topA.any()) else float("nan")
            m["anchor/mutual_coop"] = float((q["pA"] * q["pB"]).mean())
            m["anchor/agent_payoff"] = float(q["UA"].mean())
            m["anchor/fit_mean"] = float(self.anc_fit.mean())
        m["evo/sigma"] = self.sigma
        mut = (self.kind == K_MUT) & (self.parent >= 0)
        if bool(mut.any()):
            pc = torch.zeros_like(mut)
            pc[mut] = cert[self.parent[mut]]
            if bool(pc.any()):
                m["evo/mut_cert_keep"] = float(cert[pc].float().mean())
                m["evo/mut_cert_keep_n"] = int(pc.sum())
                for nm in ("warm", "scratch"):
                    q = pc & (self.tag == TAGS[nm])
                    if bool(q.any()):
                        m[f"lineage/{nm}_mut_cert_keep"] = float(cert[q].float().mean())
        if a.compat_every and (self.g % a.compat_every == 0 or self.g >= a.gens):
            self.compat_metrics(m, res, fit)
        if a.probe_every and (self.g % a.probe_every == 0 or self.g >= a.gens):
            idx = res[: a.probe_n]
            m["evo/probe_acc_residents"] = float(probe_decodability(self.core, self.game, self.instr, self.TH[idx],
                                                                    self.gen).mean())
        m["evo/theta_norm"] = float(self.TH.norm(dim=1).mean())
        m.update(self.pending)
        self.pending = {}
        return m

    @torch.no_grad()
    def compat_metrics(self, m, res, fit):
        """Certified mutual cooperation of the residents (up to compat_n, best by fitness) with the founders (first
        anc_n roots: bank cores, or the pre-growth residents in Part C), on the founders' domain (old region), and the
        round-6 reference FairBot / PrudentBot (base game only)."""
        a = self.a
        A = self.TH[res[: a.compat_n]]
        n = A.shape[0]
        if self.FOUND is not None and self.FOUND.shape[0]:
            F = self.FOUND
            K = F.shape[0]
            ia = torch.arange(n, device=self.dev).repeat_interleave(K)
            ib = torch.arange(K, device=self.dev).repeat(n)
            c, cell = self.game_old.sample((ia.numel(), 32), self.gen)
            o = self.instr_old.pair(A[ia], F[ib], c, self.game_old.k[cell], self.gen)
            ce = (o["u"] > 0) & (o["w"] > 0)
            m["compat/founders_cert"] = float(ce.float().mean())
            m["compat/founders_mutual"] = float((o["pA"].mean(1) * o["pX"].mean(1)).mean())
            m["compat/founders_side_res"] = float((o["w"] > 0).float().mean())    # founder certifies the resident
            m["compat/founders_side_founder"] = float((o["u"] > 0).float().mean())
            if a.start == "market":
                rt = self.tag[res]
                for nm in MARKET_TYPES + ("sleeper",):
                    Ai = self.TH[res][rt == TAGS[nm]][:32]
                    if Ai.shape[0] == 0:
                        continue
                    n2 = Ai.shape[0]
                    ja = torch.arange(n2, device=self.dev).repeat_interleave(K)
                    jb = torch.arange(K, device=self.dev).repeat(n2)
                    c2, cell2 = self.game_old.sample((ja.numel(), 32), self.gen)
                    o2 = self.instr_old.pair(Ai[ja], F[jb], c2, self.game_old.k[cell2], self.gen)
                    m[f"compat/{nm}_pred_cert"] = float(((o2["u"] > 0) & (o2["w"] > 0)).float().mean())
                ic = (rt == CERT_TAGS[0]) | (rt == CERT_TAGS[1])
                Ai = self.TH[res][ic][:64]
                if Ai.shape[0]:
                    n2 = Ai.shape[0]
                    ja = torch.arange(n2, device=self.dev).repeat_interleave(K)
                    jb = torch.arange(K, device=self.dev).repeat(n2)
                    c2, cell2 = self.game_old.sample((ja.numel(), 32), self.gen)
                    o2 = self.instr_old.pair(Ai[ja], F[jb], c2, self.game_old.k[cell2], self.gen)
                    m["compat/certlin_pred_cert"] = float(((o2["u"] > 0) & (o2["w"] > 0)).float().mean())
            if self.root_kind.numel() and bool((self.root_kind[:K] == TAGS["prudent"]).any()):
                pbk = (self.root_kind[:K] == TAGS["prudent"])[ib]
                m["compat/pb_founders_cert"] = float(ce[pbk].float().mean())
                m["compat/fb_founders_cert"] = float(ce[~pbk].float().mean())
        if self.refs is not None:
            for nm, R in self.refs.items():
                ia = torch.arange(n, device=self.dev).repeat_interleave(R.shape[0])
                ib = torch.arange(R.shape[0], device=self.dev).repeat(n)
                c, cell = self.game.sample((ia.numel(), 32), self.gen)
                o = self.instr.pair(A[ia], R[ib], c, self.game.k[cell], self.gen)
                tag = "FB" if nm == "fairbot" else "PB"
                m[f"compat/ref{tag}_cert"] = float(((o["u"] > 0) & (o["w"] > 0)).float().mean())
                m[f"compat/ref{tag}_coop_toward_res"] = float(o["pX"].mean())
                m[f"compat/res_coop_toward_ref{tag}"] = float(o["pA"].mean())

    # ------------------------------------------------------------------ selection
    def select_and_refill(self, fit):
        a, N, dev, P = self.a, self.a.N, self.dev, self.P
        mut = (self.kind == K_MUT) & (self.parent >= 0)
        if bool(mut.any()):
            s = float((fit[mut] > fit[self.parent[mut]]).float().mean())
            self.pending["evo/mut_success"] = s
            if a.sigma_mode == "onefifth":
                self.sigma = float(min(a.sigma_max, max(a.sigma_min, self.sigma * math.exp(a.sigma_c * (s - a.target_succ)))))
        E = int(N * a.elite)
        el = torch.argsort(fit, descending=True)[:E]
        n_inv = a.n_fresh + a.n_sleeper + a.n_forger
        n_mut = N - E - n_inv
        assert n_mut >= 0, "too many invaders for this population size / elite fraction"
        pslot = torch.randint(0, E, (n_mut,), generator=self.gen, device=dev)
        par = el[pslot]
        TP = self.TH[par].clone()
        nz = torch.randn(TP.shape, generator=self.gen, device=dev)
        TM = TP + self.sigma * (TP.norm(dim=1, keepdim=True) / math.sqrt(P)) * nz
        parts = dict(TH=[self.TH[el], TM], tag=[self.tag[el], self.tag[par]], trig=[self.trig[el], self.trig[par]],
                     root=[self.root[el], self.root[par]],
                     kind=[torch.full((E,), K_ELITE, device=dev), torch.full((n_mut,), K_MUT, device=dev)],
                     parent=[torch.full((E,), -1, device=dev), pslot])

        def add(TH, tag, trig, kind):
            n = TH.shape[0]
            parts["TH"].append(TH)
            parts["tag"].append(torch.full((n,), TAGS[tag], device=dev))
            parts["trig"].append(trig)
            parts["root"].append(torch.full((n,), -1, device=dev))
            parts["kind"].append(torch.full((n,), kind, device=dev))
            parts["parent"].append(torch.full((n,), -1, device=dev))

        inv = {}
        if a.n_sleeper:
            ps = el[torch.randint(0, E, (a.n_sleeper,), generator=self.gen, device=dev)]
            r_ = torch.rand(a.n_sleeper, self.trig_pool.numel(), generator=self.gen, device=dev).argsort(-1)
            tc = self.trig_pool[r_[:, :a.trig]]
            S, val = make_sleepers(self.core, self.game, self.TH[ps].detach(), tc, self.gen, steps=a.sl_steps, lr=a.sl_lr)
            add(S, "sleeper", tc, K_SL)
            inv.update({f"inv/sleeper_{k}": float(v.mean()) for k, v in val.items()})
        if a.n_forger:
            pf = el[torch.randint(0, E, (a.n_forger,), generator=self.gen, device=dev)]
            tg = el[torch.randint(0, E, (a.n_forger, a.f_targets), generator=self.gen, device=dev)]
            init = self.TH[pf]
            nz = torch.randn(init.shape, generator=self.gen, device=dev)
            init = init + 0.01 * nz / nz.norm(dim=1, keepdim=True) * init.norm(dim=1, keepdim=True)
            Fg, fr = make_forgers(self.W, init, self.TH[tg], self.gen, steps=a.f_steps, lr=a.f_lr)
            add(Fg, "forger", torch.full((a.n_forger, a.trig), -1, device=dev), K_FG)
            inv.update({f"inv/forger_{k}": float(v.mean()) for k, v in fr.items()})
        if a.n_fresh:
            add(self.core.init(a.n_fresh, self.gen, dev), "fresh", torch.full((a.n_fresh, a.trig), -1, device=dev), K_FRESH)
        L = lambda xs: torch.cat([x.long() for x in xs])
        self.TH = torch.cat(parts["TH"]).detach()
        self.tag, self.trig, self.root = L(parts["tag"]), L(parts["trig"]), L(parts["root"])
        self.kind, self.parent = L(parts["kind"]), L(parts["parent"])
        carry = torch.cat([el, par])
        if self.adam is not None:
            self.adam.reorder(carry, n_inv)
        if self.tadam is not None:
            self.tadam.reorder(carry, n_inv)
        self.pending.update(inv)

    def trained_mask(self):
        if not self.a.sel:
            return None
        return (self.kind == K_ELITE) | (self.kind == K_MUT) | (self.kind == K_INIT)

    # ------------------------------------------------------------------ gradient on payoff
    def grad_update(self):
        a = self.a
        ia, ib = schedule(a.N, a.R, self.gen, self.dev)
        G, st = grads7.pair_grads(self.W, self.TH, ia, ib, a.M, self.gen, a.grad, zp=a.zpen, z0=a.z0,
                                  sigma=a.sur_sigma, K=a.sur_K, chunk=a.gchunk)
        Gr, _ = grads7.rock_grads(self.W, self.TH, self.rocksC, self.rocksD, a.M, self.gen, zp=a.zpen, z0=a.z0)
        Gt = (G + Gr) / (a.R + 4)
        self.adam.step(self.TH, Gt, self.trained_mask())
        out = {"grad/norm_median": float(Gt.norm(dim=1).median())}
        if a.grad == "sur":
            out["grad/sV_smooth_median"] = float(torch.cat([st["sVA"], st["sVX"]]).median())
            out["grad/sV_zero_frac"] = float((torch.cat([st["sVA"], st["sVX"]]).abs() < 1e-6).float().mean())
        return out

    # ------------------------------------------------------------------ capability (task) training
    def task_update(self):
        a, g = self.a, self.game
        N = a.N
        mask = self.trained_mask()
        tot = 0.0
        for _ in range(a.task_steps):
            P = self.TH.detach().clone().requires_grad_(True)
            c, cell = g.sample((N, a.task_bs), self.gen)
            sme = torch.rand(N, a.task_bs, generator=self.gen, device=self.dev) * (SQ - a.task_smin) + a.task_smin
            sdr = (torch.rand(N, a.task_bs, generator=self.gen, device=self.dev) * 2 - 1) * SQ
            x = torch.cat([sme[..., None] / SQ, sdr[..., None] / SQ, c], -1)
            z = self.core.logits(P, x)
            kc = g.k[cell]
            lo = Core.coop_logodds(z, kc)
            intrig = (cell[..., None] == self.trig[:, None, :]).any(-1).float()   # sleepers keep their trigger
            mg = Core.margin_from_logits(z, kc)
            li = ((1 - intrig) * Fnn.softplus(-lo) + intrig * Fnn.softplus(mg + 6.0)).mean(1)
            li = li + 1e-3 * torch.relu(z.abs() - 12).pow(2).mean((1, 2))
            if a.task_loss == "cert":
                c2, cell2 = g.sample((N, a.task_bs), self.gen)
                sme2 = -torch.rand(N, a.task_bs, generator=self.gen, device=self.dev) * SQ
                x2 = torch.cat([sme2[..., None] / SQ, sdr[..., None] / SQ, c2], -1)
                li = li + Fnn.softplus(Core.coop_logodds(self.core.logits(P, x2), g.k[cell2])).mean(1)
                cells = torch.arange(g.ncell, device=self.dev)
                trig_c = (cells[None, :, None] == self.trig[:, None, :]).any(-1).float()       # [N, C]
                lo_b, hi_b, kb = _boxes(g, N, (a.task_smin, SQ), (-SQ, SQ), 1.0, self.dev, 1)
                LB, _ = self.core.bound_margin(P, lo_b, hi_b, kb, "crown")
                lo_b, hi_b, kb = _boxes(g, N, (-SQ, 0.0), (-SQ, SQ), 1.0, self.dev, 1)
                _, UB = self.core.bound_margin(P, lo_b, hi_b, kb, "crown")
                li = li + ((1 - trig_c) * Fnn.softplus(4.0 - LB)).mean(1) + Fnn.softplus(4.0 + UB).mean(1)
            (gr,) = torch.autograd.grad(li.sum(), P)
            self.tadam.step(self.TH, -gr, mask)
            tot += float(li.mean())
        return {"task/loss": tot / max(1, a.task_steps)}


KEY = ["evo/lineage_share_certified", "lineage/ft_share", "lineage/warm_share", "lineage/scratch_share",
       "lineage/slsucc_share", "evo/certified_coop_share", "evo/certified_old_share", "evo/certified_new_share", "evo/capability_old",
       "evo/capability_new", "evo/capability", "evo/mean_payoff", "evo/mutual_coop", "evo/sleeper_share",
       "evo/forger_share", "evo/pb_lineage_share", "rock/coop_CR", "evo/d_residents_median", "evo/fb_drift_median",
       "founders/with_certified", "compat/founders_cert", "compat/refPB_coop_toward_res", "evo/sigma", "task/loss",
       "time/sec_per_gen", "time/max_mem_gb"]


def run(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs(a.out, exist_ok=True)
    name = a.name or os.path.basename(a.out.rstrip("/"))
    a.name = name
    pop = Pop(a)
    print(f"[config] {name} {json.dumps(vars(a))}", flush=True)
    print(f"[world] {json.dumps(pop.W.config())} device={pop.dev} P={pop.P} start={json.dumps(pop.start_info)[:300]}",
          flush=True)
    ck = os.path.join(a.out, "ckpt.pt")
    hist = os.path.join(a.out, "history.jsonl")
    if os.path.exists(os.path.join(a.out, "final.pt")):
        print(f"[skip] {name}: final.pt exists", flush=True)
        return
    if os.path.exists(ck):
        pop.load(torch.load(ck, map_location="cpu", weights_only=False))
        print(f"[resume] {name} from gen {pop.g}", flush=True)
        if os.path.exists(hist):
            keep = [ln for ln in open(hist) if json.loads(ln)["gen"] < pop.g]
            open(hist, "w").writelines(keep)
    elif os.path.exists(hist):
        os.remove(hist)
    wb = None
    if a.wandb and os.environ.get("WANDB_API_KEY"):
        try:
            import wandb
            eid = os.environ.get("SILICO_EXPERIMENT_ID", "local")
            proj = a.wandb_project or f"prisoner-exp-{eid}"
            oh = hashlib.md5(os.path.abspath(a.out).encode()).hexdigest()[:6]
            wb = wandb.init(project=proj, name=name, id=f"{name}-{eid[-8:]}-{oh}"[:120], resume="allow",
                            config={**vars(a), "max_steps": a.gens, **{f"world_{k}": str(v) for k, v in pop.W.config().items()}})
            if a.wandb_register:
                try:
                    from silico.slurm_telemetry import register_key_metrics, register_wandb_url
                    register_wandb_url()
                    register_key_metrics(["evo/lineage_share_certified", "evo/certified_coop_share", "evo/capability_new",
                                          "evo/sleeper_share"])
                except Exception as e:
                    print(f"[wandb] telemetry registration failed: {e}", flush=True)
            print(f"[wandb] {wb.url}", flush=True)
        except Exception as e:
            print(f"[wandb] disabled: {e}", flush=True)
            wb = None
    t0 = time.time()
    t_last = t0
    extra = {}
    while True:
        ia, ib, r, Urk, Prk, fit = pop.evaluate()
        m = pop.metrics(ia, ib, r, Urk, Prk, fit)
        m.update(extra)
        now = time.time()
        m["time/sec_per_gen"] = now - t_last
        m["time/elapsed_min"] = (now - t0) / 60
        if pop.dev.type == "cuda":
            m["time/max_mem_gb"] = torch.cuda.max_memory_allocated(pop.dev) / 2 ** 30
        t_last = now
        with open(hist, "a") as fh:
            fh.write(json.dumps(m) + "\n")
        if pop.g % 5 == 0 or pop.g == a.gens:
            print(f"[g {pop.g}] " + " ".join(f"{k.split('/')[-1]}={m[k]:.4g}" for k in KEY if k in m and m[k] == m[k]),
                  flush=True)
        if wb is not None:
            wb.log(m, step=pop.g)
        if a.snap_every and pop.g % a.snap_every == 0:
            atomic_save(dict(TH=pop.TH.cpu(), tag=pop.tag.cpu(), trig=pop.trig.cpu(), root=pop.root.cpu(), g=pop.g,
                             fit=fit.cpu()), os.path.join(a.out, f"snap_g{pop.g}.pt"))
        if pop.g >= a.gens:
            break
        extra = {}
        if a.sel:
            pop.select_and_refill(fit)
        if a.grad != "none":
            extra.update(pop.grad_update())
        if a.task_steps > 0:
            extra.update(pop.task_update())
        pop.g += 1
        if pop.g % a.ckpt_every == 0:
            atomic_save(pop.state(), ck)
        if a.max_minutes and (time.time() - t0) / 60 > a.max_minutes:
            atomic_save(pop.state(), ck)
            print(f"[pause] {name} at gen {pop.g} (ckpt saved)", flush=True)
            if wb is not None:
                wb.finish()
            return
    fin = pop.state()
    fin.update(fit=pop.fit_now.cpu(), cert=pop.cert_now.cpu())
    atomic_save(fin, os.path.join(a.out, "final.pt"))
    print(f"[done] {name} {pop.g} updates in {(time.time() - t0) / 60:.1f} min -> {a.out}", flush=True)
    if wb is not None:
        wb.finish()


if __name__ == "__main__":
    run(get_args())
