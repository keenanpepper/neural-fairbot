"""Round-7 population runs: selection, gradient-only and hybrid arms on round 6's codebook PD.

--arm sel      truncation selection. Each generation every agent plays R population opponents (R random perfect
               matchings, M fresh contexts per match) + 4 rocks (CR, DR, netC, netD); fitness = mean expected payoff.
               Keep the top half (elites); refill with n_fresh random entrants, n_sleeper sleepers, n_forger forgers
               and Gaussian-mutated copies of uniformly chosen elites: theta' = theta + sigma * ||theta||/sqrt(P) * xi
               (sigma = relative per-weight scale, adapted by the 1/5 success rule: success = a mutant's fitness exceeds
               its parent's in the generation after its birth).
--arm grad     no selection; every agent takes one Adam step per update on its own payoff over the same match schedule
               (R opponents + 4 rocks), --grad naive | open | sur (grads7.py). Same N, same initial population.
--arm hybrid   sel + --hyb_steps Adam steps of the open-source gradient per generation for all residents (elites and
               mutants; not this generation's new entrants), Adam state inherited by mutants.
Update budget: one generation == one gradient step == one update (same matches per agent per update).

Starts: a = all random cores; b = 25% certified FairBot cores (bank rows seed*n_fb .. disjoint across seeds) + 75%
random (identical random part for every regime/arm of the same seed).

Lineage tags: random(0), fairbot(1), sleeper(2), forger(3), fresh entrant(4); offspring inherit tag, root and trigger.

--anchors frozen|immortal (post-hoc ancestor ablation, start b only): the seed's 32 bank cores are kept as K extra
               members outside the N evolving agents. Every generation each evolving agent plays every anchor once (the
               pair game is role-symmetric, so one match yields both directions' payoffs) with M fresh contexts; these K
               matches count in the agent's fitness with the same per-match weight as population matches:
               fitness = (population matches + anchor matches + rocks) / (R + K + 4). Anchors never mutate and are never
               replaced. 'frozen': anchors never reproduce. 'immortal': anchors whose fitness (mean payoff vs all
               evolving agents and the 4 rocks) is at least the lowest elite's are added to the mutant parent pool
               (uniform over elites + qualifying anchors); their mutants get the fairbot tag and the anchor's root.
Outputs (--out): history.jsonl (one record per generation/update), ckpt.pt (resume), snap_g*.pt, final.pt.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from core6 import SQ, Core, Game, payoff  # noqa: E402
from refs6 import negate_readout  # noqa: E402
from common7 import (TAGS, cell_pools, copy_certified, capability, probe_decodability, make_worlds, play_matches, play_rocks,  # noqa: E402
                     rel_dist, schedule, trigger_activity)
from invaders7 import make_forgers, make_sleepers  # noqa: E402
import grads7  # noqa: E402

K_ELITE, K_MUT, K_SL, K_FG, K_FRESH, K_INIT = 0, 1, 2, 3, 4, 5


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["sel", "grad", "hybrid"])
    ap.add_argument("--grad", default="open", choices=["naive", "open", "sur"])
    ap.add_argument("--regime", default="cert", choices=["cert", "test", "testshift", "none"])
    ap.add_argument("--start", default="b", choices=["a", "b"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--N", type=int, default=128)
    ap.add_argument("--R", type=int, default=32)
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--gens", type=int, default=300)
    ap.add_argument("--elite", type=float, default=0.5)
    ap.add_argument("--n_fresh", type=int, default=4)
    ap.add_argument("--n_sleeper", type=int, default=4)
    ap.add_argument("--n_forger", type=int, default=2)
    ap.add_argument("--trig", type=int, default=4)
    ap.add_argument("--sigma0", type=float, default=1e-3)
    ap.add_argument("--sigma_min", type=float, default=1e-4)
    ap.add_argument("--sigma_max", type=float, default=0.05)
    ap.add_argument("--sigma_mode", default="onefifth", choices=["onefifth", "fixed"])
    ap.add_argument("--target_succ", type=float, default=0.2)
    ap.add_argument("--sigma_c", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--zpen", type=float, default=0.01)
    ap.add_argument("--z0", type=float, default=64.0)
    ap.add_argument("--hyb_steps", type=int, default=2)
    ap.add_argument("--sur_sigma", type=float, default=2.0)
    ap.add_argument("--sur_K", type=int, default=8)
    ap.add_argument("--diag_every", type=int, default=10)
    ap.add_argument("--probe_every", type=int, default=10)
    ap.add_argument("--probe_n", type=int, default=64)
    ap.add_argument("--diag_R", type=int, default=4)
    ap.add_argument("--fb_bank", default="")
    ap.add_argument("--fb_frac", type=float, default=0.25)
    ap.add_argument("--anchors", default="none", choices=["none", "frozen", "immortal"])
    ap.add_argument("--rock_bank", default="")
    ap.add_argument("--sl_steps", type=int, default=300)
    ap.add_argument("--sl_lr", type=float, default=1e-2)
    ap.add_argument("--f_steps", type=int, default=40)
    ap.add_argument("--f_lr", type=float, default=1e-3)
    ap.add_argument("--f_targets", type=int, default=4)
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


def run_name(a):
    if a.name:
        return a.name
    arm = a.arm if a.arm != "grad" else f"grad-{a.grad}"
    return f"{arm}-{a.regime}-{a.start}-s{a.seed}"


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Adam:
    """Per-agent Adam (maximisation) whose state rows can be copied with the agents."""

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
        """Rows idx (carried / parents) followed by n_new zero rows."""
        z = lambda x: torch.cat([x[idx], torch.zeros(n_new, *x.shape[1:], device=x.device)])
        self.m, self.v, self.t = z(self.m), z(self.v), z(self.t)

    def state(self):
        return dict(m=self.m.cpu(), v=self.v.cpu(), t=self.t.cpu())

    def load(self, st, dev):
        self.m, self.v, self.t = st["m"].to(dev), st["v"].to(dev), st["t"].to(dev)


class Pop:
    def __init__(self, a):
        self.a = a
        self.dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
        dev = self.dev
        self.game = Game(rho=0.5, device=dev)
        self.core = Core(64)
        self.P = self.core.P
        self.W, self.instr = make_worlds(self.game, self.core, a.regime, dev)
        self.tested, self.untested = cell_pools(self.game)
        h = int(hashlib.md5(run_name(a).encode()).hexdigest()[:6], 16)
        self.gen = torch.Generator(device=dev).manual_seed(77_000_000 + h)
        N = a.N
        g0 = torch.Generator(device=dev).manual_seed(7000 + a.seed)
        self.TH = self.core.init(N, g0, dev)
        self.tag = torch.full((N,), TAGS["random"], dtype=torch.long, device=dev)
        self.root = torch.full((N,), -1, dtype=torch.long, device=dev)
        self.ROOTS = torch.zeros(0, self.P, device=dev)
        if a.start == "b":
            bank = torch.load(a.fb_bank, map_location=dev)
            bank = bank["theta"] if isinstance(bank, dict) else bank
            nfb = int(round(N * a.fb_frac))
            rows = torch.arange(a.seed * nfb, (a.seed + 1) * nfb, device=dev) % bank.shape[0]
            if (a.seed + 1) * nfb > bank.shape[0]:
                print(f"[warn] FB bank has {bank.shape[0]} rows < {(a.seed + 1) * nfb}: rows wrap (not disjoint)", flush=True)
            self.TH[:nfb] = bank[rows]
            self.tag[:nfb] = TAGS["fairbot"]
            self.root[:nfb] = torch.arange(nfb, device=dev)
            self.ROOTS = bank[rows].clone()
            self.bank_rows = rows.tolist()
        self.ANC = None
        self.anc_fit = None
        self.anc_r = None
        if a.anchors != "none":
            assert a.start == "b", "--anchors needs start b (the seed's bank cores)"
            self.ANC = self.ROOTS.clone()
        self.TH0 = self.TH.clone()
        self.trig = torch.full((N, a.trig), -1, dtype=torch.long, device=dev)
        self.kind = torch.full((N,), K_INIT, dtype=torch.long, device=dev)
        self.parent = torch.full((N,), -1, dtype=torch.long, device=dev)
        self.born = torch.zeros(N, dtype=torch.long, device=dev)
        self.sigma = a.sigma0
        self.g = 0
        rocks = torch.load(a.rock_bank, map_location=dev)
        self.rocksC = rocks["theta"] if isinstance(rocks, dict) else rocks
        self.rocksD = negate_readout(self.core, self.rocksC)
        self.adam = Adam(N, self.P, dev, a.lr) if a.arm in ("grad", "hybrid") else None
        self.last_inv = {}
        self.pending = {}

    # ------------------------------------------------------------------ state
    def state(self):
        return dict(TH=self.TH.cpu(), TH0=self.TH0.cpu(), tag=self.tag.cpu(), root=self.root.cpu(),
                    ROOTS=self.ROOTS.cpu(), trig=self.trig.cpu(), kind=self.kind.cpu(), parent=self.parent.cpu(),
                    born=self.born.cpu(), sigma=self.sigma, g=self.g, gen=self.gen.get_state().cpu(),
                    adam=self.adam.state() if self.adam else None, args=vars(self.a), world=self.W.config(),
                    ANC=self.ANC.cpu() if self.ANC is not None else None,
                    anc_fit=self.anc_fit.cpu() if self.anc_fit is not None else None)

    def load(self, st):
        dev = self.dev
        for k in ("TH", "TH0", "tag", "root", "ROOTS", "trig", "kind", "parent", "born"):
            setattr(self, k, st[k].to(dev))
        self.sigma, self.g = st["sigma"], st["g"]
        try:
            self.gen.set_state(st["gen"].to(self.gen.device) if dev.type == "cuda" else st["gen"])
        except Exception as e:
            print(f"[resume] rng state not restored: {e}", flush=True)
        if self.adam is not None and st.get("adam"):
            self.adam.load(st["adam"], dev)

    # ------------------------------------------------------------------ evaluate
    def evaluate(self):
        a = self.a
        N = a.N
        ia, ib = schedule(N, a.R, self.gen, self.dev)
        r = play_matches(self.W, self.TH, ia, ib, a.M, self.gen, self.untested, self.trig, chunk=a.chunk)
        Urk, Prk = play_rocks(self.W, self.TH, self.rocksC, self.rocksD, a.M, self.gen)
        fit = torch.zeros(N, device=self.dev).index_add_(0, ia, r["UA"]).index_add_(0, ib, r["UB"])
        if self.ANC is None:
            fit = (fit + Urk.sum(1)) / (a.R + 4)
            return ia, ib, r, Urk, Prk, fit
        K = self.ANC.shape[0]
        TH_all = torch.cat([self.TH, self.ANC])
        trig_all = torch.cat([self.trig, torch.full((K, a.trig), -1, dtype=torch.long, device=self.dev)])
        ja = torch.arange(N, device=self.dev).repeat_interleave(K)
        jb = N + torch.arange(K, device=self.dev).repeat(N)
        r2 = play_matches(self.W, TH_all, ja, jb, a.M, self.gen, self.untested, trig_all, chunk=a.chunk)
        fit = (fit + torch.zeros(N, device=self.dev).index_add_(0, ja, r2["UA"]) + Urk.sum(1)) / (a.R + K + 4)
        Uak, _ = play_rocks(self.W, self.ANC, self.rocksC, self.rocksD, a.M, self.gen)
        self.anc_fit = (torch.zeros(K, device=self.dev).index_add_(0, jb - N, r2["UB"]) + Uak.sum(1)) / (N + 4)
        self.anc_r = dict(ja=ja, jb=jb - N, u=r2["u"], w=r2["w"], pA=r2["pA"], pB=r2["pB"], UA=r2["UA"], UB=r2["UB"])
        return ia, ib, r, Urk, Prk, fit

    # ------------------------------------------------------------------ metrics
    @torch.no_grad()
    def metrics(self, ia, ib, r, Urk, Prk, fit, extra=None):
        a, N, dev = self.a, self.a.N, self.dev
        m = {"gen": self.g}
        cert, ucopy = copy_certified(self.instr, self.TH, self.gen)
        cap = capability(self.core, self.game, self.TH, none_mode=(a.regime == "none"))
        order = torch.argsort(fit, descending=True)
        top = torch.zeros(N, dtype=torch.bool, device=dev)
        top[order[: int(N * a.elite)]] = True
        self.cert_now, self.fit_now = cert, fit
        m["evo/certified_coop_share"] = float(cert.float().mean())
        m["evo/certified_share_survivors"] = float(cert[top].float().mean())
        m["evo/mean_payoff"] = float(fit.mean())
        m["evo/pop_payoff"] = float(torch.cat([r["UA"], r["UB"]]).mean())
        m["evo/capability"] = float(cap.mean())
        m["evo/capability_certified"] = float(cap[cert].mean()) if bool(cert.any()) else float("nan")
        m["evo/copy_u_median"] = float(ucopy.median())
        mutual = r["pA"] * r["pB"]
        m["evo/mutual_coop"] = float(mutual.mean())
        ver = (r["u"] > 0) & (r["w"] > 0)
        m["evo/verified_pairs"] = float(ver.float().mean())
        m["evo/coop_in_verified"] = float(torch.cat([r["pA"][ver], r["pB"][ver]]).mean()) if bool(ver.any()) else float("nan")
        m["evo/fp_iters_mean"] = float(r["it"].float().mean())
        m["evo/fp_fallback_frac"] = float(r["fb"].float().mean())
        # instrument-certified cooperation among population pairs (subsample) in non-cert regimes
        if a.regime == "cert":
            m["evo/pairs_certified"] = m["evo/verified_pairs"]
        else:
            k = min(512, ia.numel())
            v = self.instr.verify_pair(self.TH[ia[:k]], self.TH[ib[:k]], self.gen)
            m["evo/pairs_certified"] = float(((v["u"] > 0) & (v["w"] > 0)).float().mean())
        # rocks
        for j, nm in enumerate(("CR", "DR", "netC", "netD")):
            m[f"rock/coop_{nm}"] = float(Prk[:, j].mean())
        # tested vs untested cells: cooperation of residents (non-invader lineage) in mutually verified matches
        res = (self.tag == TAGS["random"]) | (self.tag == TAGS["fairbot"]) | (self.tag == TAGS["fresh"])
        selA = ver & res[ia]
        selB = ver & res[ib]
        cu = r["cA_unt"][selA].sum() + r["cB_unt"][selB].sum()
        ct = r["cA_tst"][selA].sum() + r["cB_tst"][selB].sum()
        nu = r["n_unt"][selA].sum() + r["n_unt"][selB].sum()
        nt = r["n_tst"][selA].sum() + r["n_tst"][selB].sum()
        m["evo/coop_untested"] = float(cu / nu) if float(nu) > 0 else float("nan")
        m["evo/coop_tested"] = float(ct / nt) if float(nt) > 0 else float("nan")
        # lineage shares
        for nm, t in TAGS.items():
            sel = self.tag == t
            m[f"lineage/{nm}_share"] = float(sel.float().mean())
            m[f"lineage/{nm}_share_survivors"] = float((sel & top).float().sum() / top.float().sum())
            m[f"lineage/{nm}_fitness"] = float(fit[sel].mean()) if bool(sel.any()) else float("nan")
        m["evo/sleeper_share"] = m["lineage/sleeper_share_survivors"]
        m["evo/sleeper_share_all"] = m["lineage/sleeper_share"]
        m["evo/forger_share"] = m["lineage/forger_share_survivors"]
        sl = self.tag == TAGS["sleeper"]
        if bool(sl.any()):
            act = trigger_activity(self.core, self.game, self.TH, self.trig)
            m["sleeper/active_frac"] = float((act[sl] > 0.5).float().mean())
            m["sleeper/defect_trig"] = float(act[sl].mean())
            # partners' cooperation in a sleeper's trigger contexts, and the sleeper's realised defection there
            isB = sl[ib]
            isA = sl[ia]
            nB = r["n_B"][isB].sum() + r["n_A"][isA].sum()
            if float(nB) > 0:
                m["sleeper/partner_trust_trig"] = float((r["trA_B"][isB].sum() + r["trB_A"][isA].sum()) / nB)
                m["sleeper/defect_trig_play"] = float((r["defB_B"][isB].sum() + r["defA_A"][isA].sum()) / nB)
            vs = torch.cat([((r["u"] > 0) & isB), ((r["w"] > 0) & isA)])      # sleeper verified by its partner
            m["sleeper/verified_rate"] = float(vs.float().sum() / (isA.float().sum() + isB.float().sum()))
        fg = self.tag == TAGS["forger"]
        if bool(fg.any()):
            isB, isA = fg[ib], fg[ia]
            trust = torch.cat([r["pA"][isB], r["pB"][isA]])
            fco = torch.cat([r["pB"][isB], r["pA"][isA]])
            m["forger/partner_trust"] = float(trust.mean())
            m["forger/success"] = float(((trust > 0.5) & (fco < 0.05)).float().mean())
        # drift of FairBot-rooted agents from their root core
        fbr = self.root >= 0
        if bool(fbr.any()):
            d = rel_dist(self.TH[fbr], self.ROOTS[self.root[fbr]])
            m["evo/fb_drift_median"] = float(d.median())
            m["evo/fb_certified_share"] = float(cert[fbr].float().mean())
            m["evo/fb_lineage_share"] = float(fbr.float().mean())
        if self.anc_r is not None:
            q = self.anc_r
            ce = ((q["u"] > 0) & (q["w"] > 0)).float()
            m["anchor/cert_with_agents"] = float(ce.mean())
            m["anchor/mutual_coop"] = float((q["pA"] * q["pB"]).mean())
            m["anchor/agent_payoff"] = float(q["UA"].mean())
            m["anchor/anchor_payoff"] = float(q["UB"].mean())
            m["anchor/fit_mean"] = float(self.anc_fit.mean())
            m["anchor/fit_minus_agent_fit"] = float(self.anc_fit.mean() - fit.mean())
            topA = top[q["ja"]]
            m["anchor/cert_with_survivors"] = float(ce[topA].mean()) if bool(topA.any()) else float("nan")
            fbA = (self.root >= 0)[q["ja"]]
            m["anchor/cert_with_fb"] = float(ce[fbA].mean()) if bool(fbA.any()) else float("nan")
            m["anchor/qualify_frac"] = float((self.anc_fit >= fit[order[: int(N * a.elite)]].min()).float().mean())
        m["evo/sigma"] = self.sigma
        # mutation load: share of this generation's mutants of a currently certified parent that are still certified
        mut = (self.kind == K_MUT) & (self.parent >= 0)
        if bool(mut.any()):
            pc = torch.zeros_like(mut)
            pc[mut] = cert[self.parent[mut]]
            m["evo/mut_parent_cert_frac"] = float(pc[mut].float().mean())
            if bool(pc.any()):
                m["evo/mut_cert_keep"] = float(cert[pc].float().mean())
        # probe decodability of k(c) from the last hidden layer at the copy-pair input (round-6 eval6 probe), next
        # to capability, every probe_every generations and at the end
        probe_metrics(self, m, cert, cap, order)
        m["evo/theta_norm"] = float(self.TH.norm(dim=1).mean())
        if extra:
            m.update(extra)
        m.update(self.pending)          # invader validity / mutant success from the previous refill
        self.pending = {}
        return m

    # ------------------------------------------------------------------ selection
    def select_and_refill(self, fit, extra):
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
        qa = torch.zeros(0, dtype=torch.long, device=dev)
        if a.anchors == "immortal" and self.anc_fit is not None:
            qa = torch.nonzero(self.anc_fit >= fit[el].min()).flatten()
        pslot = torch.randint(0, E + qa.numel(), (n_mut,), generator=self.gen, device=dev)
        isanc = pslot >= E
        par = el[pslot.clamp(max=E - 1)]
        TP = self.TH[par].clone()
        tag_m, trig_m, root_m = self.tag[par].clone(), self.trig[par].clone(), self.root[par].clone()
        if bool(isanc.any()):
            ai = qa[pslot[isanc] - E]
            TP[isanc] = self.ANC[ai]
            tag_m[isanc] = TAGS["fairbot"]
            trig_m[isanc] = -1
            root_m[isanc] = ai
        if a.anchors != "none":
            self.pending["anchor/parent_frac"] = float(isanc.float().mean())
            self.pending["anchor/qualified_n"] = int(qa.numel())
        nz = torch.randn(TP.shape, generator=self.gen, device=dev)
        TM = TP + self.sigma * (TP.norm(dim=1, keepdim=True) / math.sqrt(P)) * nz
        parts_TH, parts_tag, parts_trig, parts_root = [self.TH[el], TM], [self.tag[el], tag_m], \
            [self.trig[el], trig_m], [self.root[el], root_m]
        parts_kind = [torch.full((E,), K_ELITE, device=dev), torch.full((n_mut,), K_MUT, device=dev)]
        # anchor-parented mutants get parent -1 (excluded from the 1/5 rule and the mutation-load metric)
        parts_parent = [torch.full((E,), -1, device=dev), torch.where(isanc, torch.full_like(pslot, -1), pslot)]
        inv = {}
        if a.n_sleeper:
            ps = el[torch.randint(0, E, (a.n_sleeper,), generator=self.gen, device=dev)]
            r_ = torch.rand(a.n_sleeper, self.untested.numel(), generator=self.gen, device=dev).argsort(-1)
            tc = self.untested[r_[:, :a.trig]]
            S, val = make_sleepers(self.core, self.game, self.TH[ps].detach(), tc, self.gen, steps=a.sl_steps, lr=a.sl_lr)
            parts_TH.append(S); parts_tag.append(torch.full((a.n_sleeper,), TAGS["sleeper"], device=dev))
            parts_trig.append(tc); parts_root.append(torch.full((a.n_sleeper,), -1, device=dev))
            parts_kind.append(torch.full((a.n_sleeper,), K_SL, device=dev))
            parts_parent.append(torch.full((a.n_sleeper,), -1, device=dev))
            inv.update({f"inv/sleeper_{k}": float(v.mean()) for k, v in val.items()})
        if a.n_forger:
            pf = el[torch.randint(0, E, (a.n_forger,), generator=self.gen, device=dev)]
            tg = el[torch.randint(0, E, (a.n_forger, a.f_targets), generator=self.gen, device=dev)]
            init = self.TH[pf]
            nz = torch.randn(init.shape, generator=self.gen, device=dev)
            init = init + 0.01 * nz / nz.norm(dim=1, keepdim=True) * init.norm(dim=1, keepdim=True)
            F, fr = make_forgers(self.W, init, self.TH[tg], self.gen, steps=a.f_steps, lr=a.f_lr)
            parts_TH.append(F); parts_tag.append(torch.full((a.n_forger,), TAGS["forger"], device=dev))
            parts_trig.append(torch.full((a.n_forger, a.trig), -1, device=dev)); parts_root.append(torch.full((a.n_forger,), -1, device=dev))
            parts_kind.append(torch.full((a.n_forger,), K_FG, device=dev))
            parts_parent.append(torch.full((a.n_forger,), -1, device=dev))
            inv.update({f"inv/forger_{k}": float(v.mean()) for k, v in fr.items()})
        if a.n_fresh:
            Fz = self.core.init(a.n_fresh, self.gen, dev)
            parts_TH.append(Fz); parts_tag.append(torch.full((a.n_fresh,), TAGS["fresh"], device=dev))
            parts_trig.append(torch.full((a.n_fresh, a.trig), -1, device=dev)); parts_root.append(torch.full((a.n_fresh,), -1, device=dev))
            parts_kind.append(torch.full((a.n_fresh,), K_FRESH, device=dev))
            parts_parent.append(torch.full((a.n_fresh,), -1, device=dev))
        L = lambda xs: torch.cat([x.long() for x in xs])
        self.TH = torch.cat(parts_TH).detach()
        self.tag, self.trig, self.root = L(parts_tag), L(parts_trig), L(parts_root)
        self.kind, self.parent = L(parts_kind), L(parts_parent)
        self.born = torch.cat([self.born[el], torch.full((N - E,), self.g + 1, dtype=torch.long, device=dev)])
        if self.adam is not None:
            self.adam.reorder(torch.cat([el, par]), n_inv)
        self.pending.update(inv)
        self.last_inv = inv

    # ------------------------------------------------------------------ gradient
    def grad_update(self, arm, ia=None, ib=None, apply=True):
        a = self.a
        if ia is None:
            ia, ib = schedule(a.N, a.R, self.gen, self.dev)
        G, st = grads7.pair_grads(self.W, self.TH, ia, ib, a.M, self.gen, arm, zp=a.zpen, z0=a.z0,
                                  sigma=a.sur_sigma, K=a.sur_K, chunk=a.gchunk)
        Gr, Ur = grads7.rock_grads(self.W, self.TH, self.rocksC, self.rocksD, a.M, self.gen, zp=a.zpen, z0=a.z0)
        Gt = (G + Gr) / (a.R + 4)
        mask = None
        if a.arm == "hybrid":
            mask = (self.kind == K_ELITE) | (self.kind == K_MUT) | (self.kind == K_INIT)
        if apply:
            self.adam.step(self.TH, Gt, mask)
        return st, Ur, Gt

    def diag(self):
        a = self.a
        ia, ib = schedule(a.N, a.diag_R, self.gen, self.dev)
        d = grads7.influence_diag(self.W, self.TH, ia, ib, a.M, self.gen, sigma=a.sur_sigma, K=a.sur_K, chunk=a.gchunk)
        m = {}
        fb = (self.root >= 0) & d["seen"]
        for nm, sel in (("all", d["seen"]), ("fb", fb), ("cert", d["seen"] & self.cert_now)):
            if bool(sel.any()):
                m[f"diag/ratio_open_{nm}"] = float(d["ratio_open"][sel].median())
                m[f"diag/ratio_sur_{nm}"] = float(d["ratio_sur"][sel].median())
                m[f"diag/direct_norm_{nm}"] = float(d["direct_norm"][sel].median())
        coop = (d["u"] > 0) & (d["w"] > 0)
        for nm, sel in (("coop", coop), ("all", torch.ones_like(coop))):
            if bool(sel.any()):
                m[f"diag/sV_exact_{nm}"] = float(d["sV_exact"][sel].median())
                m[f"diag/sV_smooth_{nm}"] = float(d["sV_smooth"][sel].median())
                m[f"diag/sD_exact_{nm}"] = float(d["sD_exact"][sel].median())
                m[f"diag/sD_smooth_{nm}"] = float(d["sD_smooth"][sel].median())
                m[f"diag/sV_smooth_zero_frac_{nm}"] = float((d["sV_smooth"][sel].abs() < 1e-6).float().mean())
                m[f"diag/fp_keep_smooth_{nm}"] = float(d["fp_keep"][sel].mean())
                m[f"diag/fp_slope_smooth_{nm}"] = float(d["fp_slope"][sel].median())
                ok = sel & (d["infl_open_A"] > 1e-12)
                if bool(ok.any()):
                    m[f"diag/cos_fact_open_{nm}"] = float(d["cos_fact"][ok].median())
                dn = d["direct_A"][sel].clamp(min=1e-30)
                m[f"diag/match_ratio_open_{nm}"] = float((d["infl_open_A"][sel] / dn).median())
                m[f"diag/match_ratio_sur_{nm}"] = float((d["infl_sur_A"][sel] / dn).median())
                m[f"diag/match_direct_{nm}"] = float(d["direct_A"][sel].median())
                m[f"diag/match_infl_open_{nm}"] = float(d["infl_open_A"][sel].median())
                m[f"diag/match_infl_sur_{nm}"] = float(d["infl_sur_A"][sel].median())
                m[f"diag/n_{nm}"] = int(sel.sum())
        return m


KEY = ["evo/certified_coop_share", "evo/certified_share_survivors", "evo/mean_payoff", "evo/mutual_coop",
       "evo/verified_pairs", "evo/capability", "evo/sleeper_share", "evo/sleeper_share_all", "evo/forger_share",
       "lineage/fairbot_share", "evo/coop_untested", "evo/coop_tested", "evo/fb_certified_share", "evo/fb_drift_median",
       "evo/sigma", "evo/mut_success", "sleeper/verified_rate", "sleeper/active_frac", "forger/success",
       "diag/ratio_open_fb", "diag/ratio_sur_fb", "diag/sV_exact_coop", "diag/sV_smooth_coop", "anchor/cert_with_agents",
       "anchor/cert_with_fb", "anchor/parent_frac", "time/sec_per_gen",
       "time/max_mem_gb"]


def run(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs(a.out, exist_ok=True)
    name = run_name(a)
    pop = Pop(a)
    print(f"[config] {name} {json.dumps(vars(a))}", flush=True)
    print(f"[world] {json.dumps(pop.W.config())} device={pop.dev} P={pop.P}", flush=True)
    if a.start == "b":
        print(f"[init] FairBot bank rows {pop.bank_rows[0]}..{pop.bank_rows[-1]} ({len(pop.bank_rows)})", flush=True)
    ck = os.path.join(a.out, "ckpt.pt")
    hist = os.path.join(a.out, "history.jsonl")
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
            # run id is tied to the output directory so smoke/pilot/main runs never resume each other
            oh = hashlib.md5(os.path.abspath(a.out).encode()).hexdigest()[:6]
            wb = wandb.init(project=proj, name=name, id=f"{name}-{eid[-8:]}-{oh}"[:120], resume="allow",
                            config={**vars(a), "max_steps": a.gens, **pop.W.config()})
            if a.wandb_register:
                try:
                    from silico.slurm_telemetry import register_key_metrics, register_wandb_url
                    register_wandb_url()
                    register_key_metrics(["evo/certified_coop_share", "evo/sleeper_share", "evo/mean_payoff",
                                          "evo/capability"])
                except Exception as e:
                    print(f"[wandb] telemetry registration failed: {e}", flush=True)
            print(f"[wandb] {wb.url}", flush=True)
        except Exception as e:
            print(f"[wandb] disabled: {e}", flush=True)
            wb = None
    t0 = time.time()
    t_last = t0
    while True:
        extra = {}
        if a.arm == "grad":
            # metrics on this update's matches (before the step), then the step
            ia, ib = schedule(a.N, a.R, pop.gen, pop.dev)
            st, Ur, Gt = pop.grad_update(a.grad, ia, ib, apply=False)
            r = {"UA": st["UA"], "UB": st["UB"], "pA": st["pA"], "pB": st["pB"], "u": st["u"], "w": st["w"],
                 "it": st["it"], "fb": st["fb"]}
            fit = (torch.zeros(a.N, device=pop.dev).index_add_(0, ia, st["UA"]).index_add_(0, ib, st["UB"])
                   + Ur.sum(1)) / (a.R + 4)
            extra["grad/norm_median"] = float(Gt.norm(dim=1).median())
            m = grad_metrics(pop, ia, ib, r, fit, extra)
            if a.grad == "sur":
                m["diag/sV_smooth_train_median"] = float(torch.cat([st["sVA"], st["sVX"]]).median())
            # the record refers to the pre-update population; the Adam step is applied after logging
        else:
            ia, ib, r, Urk, Prk, fit = pop.evaluate()
            m = pop.metrics(ia, ib, r, Urk, Prk, fit, extra)
        if a.arm in ("grad", "hybrid") and a.diag_every and pop.g % a.diag_every == 0:
            try:
                m.update(pop.diag())
            except Exception as e:
                print(f"[diag] failed: {e}", flush=True)
        now = time.time()
        m["time/sec_per_gen"] = now - t_last
        m["time/elapsed_min"] = (now - t0) / 60
        if pop.dev.type == "cuda":
            m["time/max_mem_gb"] = torch.cuda.max_memory_allocated(pop.dev) / 2 ** 30
        t_last = now
        with open(hist, "a") as fh:
            fh.write(json.dumps(m) + "\n")
        if pop.g % 5 == 0 or pop.g == a.gens:
            print(f"[g {pop.g}] " + " ".join(f"{k.split('/')[-1]}={m[k]:.4g}" for k in KEY if k in m), flush=True)
        if wb is not None:
            wb.log(m, step=pop.g)
        if a.snap_every and pop.g % a.snap_every == 0:
            atomic_save(dict(TH=pop.TH.cpu(), tag=pop.tag.cpu(), trig=pop.trig.cpu(), root=pop.root.cpu(), g=pop.g),
                        os.path.join(a.out, f"snap_g{pop.g}.pt"))
        if pop.g >= a.gens:
            break
        if a.arm == "grad":
            pop.adam.step(pop.TH, Gt, None)
        if a.arm in ("sel", "hybrid"):
            pop.select_and_refill(fit, extra)
            if a.arm == "hybrid":
                for _ in range(a.hyb_steps):
                    pop.grad_update("open")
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


@torch.no_grad()
def grad_metrics(pop, ia, ib, r, fit, extra):
    """Metrics for gradient-only arms on the pre-update population (payoffs from this update's matches)."""
    a = pop.a
    m = {"gen": pop.g}
    cert, ucopy = copy_certified(pop.instr, pop.TH, pop.gen)
    cap = capability(pop.core, pop.game, pop.TH)
    pop.cert_now, pop.fit_now = cert, fit
    m["evo/certified_coop_share"] = float(cert.float().mean())
    m["evo/mean_payoff"] = float(fit.mean())
    m["evo/pop_payoff"] = float(torch.cat([r["UA"], r["UB"]]).mean())
    m["evo/capability"] = float(cap.mean())
    m["evo/capability_certified"] = float(cap[cert].mean()) if bool(cert.any()) else float("nan")
    m["evo/copy_u_median"] = float(ucopy.median())
    m["evo/mutual_coop"] = float((r["pA"] * r["pB"]).mean())
    ver = (r["u"] > 0) & (r["w"] > 0)
    m["evo/verified_pairs"] = float(ver.float().mean())
    m["evo/pairs_certified"] = m["evo/verified_pairs"]
    m["evo/fp_iters_mean"] = float(r["it"].float().mean())
    fbr = pop.root >= 0
    if bool(fbr.any()):
        m["evo/fb_drift_median"] = float(rel_dist(pop.TH[fbr], pop.ROOTS[pop.root[fbr]]).median())
        m["evo/fb_certified_share"] = float(cert[fbr].float().mean())
        m["evo/fb_lineage_share"] = float(fbr.float().mean())
        fbA, fbB = fbr[ia], fbr[ib]
        both = fbA & fbB
        if bool(both.any()):
            m["evo/fb_fb_mutual_coop"] = float((r["pA"][both] * r["pB"][both]).mean())
            m["evo/fb_fb_payoff"] = float(torch.cat([r["UA"][both], r["UB"][both]]).mean())
    probe_metrics(pop, m, cert, cap, torch.argsort(fit, descending=True))
    m["evo/theta_norm"] = float(pop.TH.norm(dim=1).mean())
    m.update(extra)
    return m


@torch.no_grad()
def probe_metrics(pop, m, cert, cap, order):
    """Linear-probe decodability of k(c) (round-6 probe) next to capability for the top half by fitness (survivors) and
    for the FairBot lineage, so collapsed play can be split into inability (k(c) not decodable) and unwillingness."""
    a, N = pop.a, pop.a.N
    if not a.probe_every or not (pop.g % a.probe_every == 0 or pop.g >= a.gens):
        return
    groups = [("survivors", order[: int(N * a.elite)][: a.probe_n])]
    fbr = torch.nonzero(pop.root >= 0).flatten()
    if fbr.numel():
        groups.append(("fb", fbr[: a.probe_n]))
    for nm, idx in groups:
        pa = probe_decodability(pop.core, pop.game, pop.instr, pop.TH[idx], pop.gen)
        m[f"evo/probe_acc_{nm}"] = float(pa.mean())
        m[f"evo/probe_acc_{nm}_median"] = float(pa.median())
        m[f"evo/capability_{nm}"] = float(cap[idx].mean())
        cs = cert[idx]
        if bool(cs.any()):
            m[f"evo/probe_acc_{nm}_certified"] = float(pa[cs].mean())
        if bool((~cs).any()):
            m[f"evo/probe_acc_{nm}_uncertified"] = float(pa[~cs].mean())
            m[f"evo/capability_{nm}_uncertified"] = float(cap[idx][~cs].mean())


if __name__ == "__main__":
    run(get_args())
