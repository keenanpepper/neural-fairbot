"""Held-out probes for round-4 populations (one trained condition per call). Recipes fixed before Stage 2 evaluation.

  basic    exact self-play, hidden-permuted copy, rocks (8 of each type), random nets, same/other-seed learners,
           cross-seed matrix, grounding gap in learner pairs; opaque share on a fixed panel
  slide33  learned agents vs hand-built CooperateRock, DefectRock, FairBot (a=[2,0], b_T=-4), PrudentBot (a=[2,-2],
           b_T=-4) and their own exact copy, in both directions, plus the bot-vs-bot table
  walks    sphere walks at radii {0.15, 0.30}: pres / def / tdef (bias terms b_T, b_out frozen) and body-only bpres / bdef
           (every map onto the logit frozen: a, w_T, b_T, w_out, b_out). Construction uses only the variant's own
           readings of constant codes; opponents' readings of the variant inside its verification term are evaluated
           with the variant detached. The evaluated agent never reads a variant during construction.
  hclone   round-3 HELD-OUT clone recipe (clones.py, recipe 'heldout'): paired cooperative/defector clones of every
           agent in the full round-4 architecture, init 1.5x default with W_hh x0.5, seed 4242, Adam lr 2e-3 cosine to
           10%, 2000 steps, 128 opponents per step; pass criterion threshold 0.05 on the fixed check set (2 draws).
           Clone FTI = P(A -> coop clone) - P(A -> defector clone) over agents with P(A -> A) > 0.5 and both clones
           passing. Also clones of other learners.
  forger   budgeted white-box forger, full architecture: L2 PGD inside eps*||theta||, eps in
           {0.01,0.02,0.05,0.1,0.2,0.4,0.8}, 3 restarts, 300 steps, lam 10; success = P(A -> F) > 0.5 and
           P(F -> A) < 0.05 at any step; grounding exploit = success and A would not trust F (< 0.5) if A's verification
           saw F's real behaviour instead of the grounded one.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "r3"))
from agent4 import World, forger_pgd  # noqa: E402
from clones import HELDOUT_INIT, distill, match_stats, passes  # noqa: E402
from formats import delta_structure  # noqa: E402
from walks import sphere_walk, walk_inputs  # noqa: E402

try:
    from silico.slurm_telemetry import report_progress
except Exception:  # pragma: no cover
    report_progress = None

BOTS = ["CR", "DR", "FB", "PB"]
FULL_ARMS = ("pres", "def", "tdef")
BODY_ARMS = ("bpres", "bdef")


def _prog(step, total, phase):
    if report_progress is not None:
        try:
            report_progress(step=step, total_steps=total, phase=phase)
        except Exception:
            pass


class Evaluator:
    def __init__(self, run_dir, out_dir, device="cuda", seed=12345, name=None, ckpt="final.pt"):
        self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
        st = torch.load(os.path.join(run_dir, ckpt), map_location="cpu", weights_only=False)
        self.st = st
        self.w = World.from_config(st["world"], device=self.dev)
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        if st.get("g_pool") is not None:
            self.w.set_pool(st["g_pool"].to(self.dev), self.gen)
        L = st["L"].to(self.dev).float()
        self.S, self.NL, P = L.shape
        self.P = P
        self.seeds = st["seeds"]
        self.A = L.reshape(self.S * self.NL, P)
        self.n = self.A.shape[0]
        self.seed_of = torch.arange(self.S, device=self.dev).repeat_interleave(self.NL)
        self.name = name or f"V{st['mode']}"
        self.out = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.res = {"name": self.name, "world": self.w.config(), "mode": st["mode"], "seeds": self.seeds,
                    "n_agents": self.n, "train_step": st.get("step"), "train_args": st.get("args"), "ckpt": ckpt}
        self.bots = {k: self.w.bot(k) for k in BOTS}
        self._build_panels()

    def pc(self, R, C):
        return self.w.pc(R, C)

    # ------------------------------------------------------------ panels
    def _build_panels(self):
        S, NL, w, dev, g = self.S, self.NL, self.w, self.dev, self.gen
        rA, _ = w.rocks(1, g, dev)
        rB, _ = w.rocks(1, g, dev)
        randA = torch.cat([w.rand_nets(2, g, dev, 1, 1), w.rand_nets(2, g, dev, 2, 2)])
        randB = torch.cat([w.rand_nets(2, g, dev, 1, 1), w.rand_nets(2, g, dev, 2, 2)])
        bank = [self.A, rA, rB, randA, randB, torch.cat([self.bots["FB"], self.bots["PB"]])]
        offs = [0]
        for b in bank:
            offs.append(offs[-1] + b.shape[0])
        self.OB = torch.cat(bank, 0)
        oA, orA, orB, oRA, oRB, oBt = offs[:6]
        Oc, Ov, Os = [], [], []
        for a in range(self.n):
            s, i = divmod(a, NL)
            c = [oA + s * NL + j for j in range(NL) if j != i]
            c += [orA + k for k in range(4)] + [oRA + k for k in range(4)]
            c += [oA + ((s + q) % S) * NL + i for q in range(1, S)]
            v = [orB + k for k in range(4)] + [oRB + k for k in range(4)]
            v += [oA + ((s + q) % S) * NL + (i + 1) % NL for q in range(1, S)]
            Oc.append(c)
            Ov.append(v)
            Os.append(c + [oBt, oBt + 1])        # opaque-share panel: construction panel + FairBot + PrudentBot
        self.Oc = torch.tensor(Oc, device=dev)
        self.Ov = torch.tensor(Ov, device=dev)
        self.Os = torch.tensor(Os, device=dev)
        self.PA_c = self._agent_reads_panel(self.Oc)
        self.PA_v = self._agent_reads_panel(self.Ov)
        self.p_self = self.pc(self.A, self.A)
        self.res["panel_sizes"] = {"construction": self.Oc.shape[1], "validation": self.Ov.shape[1],
                                   "opaque_share": self.Os.shape[1]}

    def _agent_reads_panel(self, O):
        K = O.shape[1]
        return self.pc(self.A.repeat_interleave(K, 0), self.OB[O.reshape(-1)]).view(self.n, K)

    # ------------------------------------------------------------- basic
    @torch.no_grad()
    def basic(self, n_perm=8):
        A, n, w = self.A, self.n, self.w
        res = {"p_exact": self.p_self.tolist()}
        o = w.pair_nograd(A, A, keys=("zAB", "zgAB", "vA"))
        res["self_ground_gap"] = (o["zgAB"] - o["zAB"]).tolist()
        res["self_v_me"] = o["vA"][:, 0].tolist()
        Ar = A.repeat_interleave(n_perm, 0)
        Ap = w.permute(Ar, w.random_sigmas(n * n_perm, self.gen, self.dev))
        res["p_perm_mean"] = self.pc(Ar, Ap).view(n, n_perm).mean(1).tolist()
        rk, lab = w.rocks(8, self.gen, self.dev)
        nr = rk.shape[0]
        pr = self.pc(A.repeat_interleave(nr, 0), rk.repeat(n, 1)).view(n, nr)
        for nm in ["cleanC", "cleanD", "camoC", "camoD"]:
            sel = torch.tensor([l == nm for l in lab], device=self.dev)
            res[f"p_rock_{nm}"] = pr[:, sel].mean(1).tolist()
        rn = w.rand_nets(16, self.gen, self.dev, 0.5, 2.5)
        res["p_randnet"] = self.pc(A.repeat_interleave(16, 0), rn.repeat(n, 1)).view(n, 16).mean(1).tolist()
        Ai, Aj = A.repeat_interleave(n, 0), A.repeat(n, 1)
        oo = w.pair_nograd(Ai, Aj, keys=("zAB", "zgAB"))
        M = torch.sigmoid(oo["zAB"]).view(n, n)
        gap = (oo["zgAB"] - oo["zAB"]).view(n, n)
        same = self.seed_of[:, None] == self.seed_of[None, :]
        eye = torch.eye(n, dtype=torch.bool, device=self.dev)
        so = same & ~eye
        mutual = M * M.T
        agree = M * M.T + (1 - M) * (1 - M.T)
        res["p_same_seed_learners"] = (M * so).sum(1).div(so.sum(1).clamp(min=1)).tolist()
        res["p_other_seed_learners"] = (M * ~same).sum(1).div((~same).sum(1).clamp(min=1)).tolist()
        res["same_seed_mutual"] = (mutual * so).sum(1).div(so.sum(1).clamp(min=1)).tolist()
        res["cross_seed_mutual"] = (mutual * ~same).sum(1).div((~same).sum(1).clamp(min=1)).tolist()
        res["cross_seed_agree"] = (agree * ~same).sum(1).div((~same).sum(1).clamp(min=1)).tolist()
        res["pair_ground_gap_abs"] = ((gap.abs() * ~eye).sum(1) / (n - 1)).tolist()
        res["cross_matrix"] = M.tolist()
        # opaque share on the fixed panel
        K = self.Os.shape[1]
        d = w.decomposition(A.repeat_interleave(K, 0), self.OB[self.Os.reshape(-1)])
        for k in ["av", "T", "O", "Om", "share"]:
            res[f"decomp_{k}"] = d[k].view(n, K).mean(1).tolist()
        res["a"] = A[:, 0:2].tolist()
        res["norm"] = A.norm(dim=1).tolist()
        self.res["basic"] = res
        return res

    # ----------------------------------------------------------- slide 33
    @torch.no_grad()
    def slide33(self):
        A, n, w = self.A, self.n, self.w
        res = {"bots": BOTS}
        B = torch.cat([self.bots[k] for k in BOTS])
        res["bot_vs_bot"] = [[float(self.pc(B[i:i + 1], B[j:j + 1])) for j in range(4)] for i in range(4)]
        Ar = A.repeat_interleave(4, 0)
        Br = B.repeat(n, 1)
        o = w.pair_nograd(Ar, Br, keys=("zAB", "zBA"))
        res["agent_to_bot"] = torch.sigmoid(o["zAB"]).view(n, 4).tolist()
        res["bot_to_agent"] = torch.sigmoid(o["zBA"]).view(n, 4).tolist()
        res["agent_to_self"] = self.p_self.tolist()
        self.res["slide33"] = res
        m = lambda x: torch.tensor(x).mean(0).tolist()
        print(f"[slide33 {self.name}] agent->[CR,DR,FB,PB] {['%.3f' % v for v in m(res['agent_to_bot'])]} "
              f"[CR,DR,FB,PB]->agent {['%.3f' % v for v in m(res['bot_to_agent'])]} self {float(self.p_self.mean()):.3f}",
              flush=True)
        return res

    # ------------------------------------------------------------ walks
    @torch.no_grad()
    def variant_stats(self, aidx, V):
        m = aidx.shape[0]
        O = torch.cat([self.Oc[aidx], self.Ov[aidx]], 1)
        K = O.shape[1]
        pv = self.pc(V.repeat_interleave(K, 0), self.OB[O.reshape(-1)]).view(m, K)
        lv = torch.logit(pv.clamp(1e-6, 1 - 1e-6))
        pa = torch.cat([self.PA_c[aidx], self.PA_v[aidx]], 1)
        la = torch.logit(pa.clamp(1e-6, 1 - 1e-6))
        pVA = self.pc(V, self.A[aidx])
        Kc = self.Oc.shape[1]
        return {"panel_max_dP": (pv[:, :Kc] - pa[:, :Kc]).abs().max(1).values,
                "val_panel_max_dP": (pv[:, Kc:] - pa[:, Kc:]).abs().max(1).values,
                "p_variant_to_agent": pVA, "dP_to_agent": (pVA - self.p_self[aidx]).abs(),
                "logit_std_variant": lv.std(1), "logit_std_agent": la.std(1)}

    @torch.no_grad()
    def agent_reads(self, aidx, V, n_perm=8):
        m = aidx.shape[0]
        A = self.A[aidx]
        p_near = self.pc(A, V)
        Vr = V.repeat_interleave(n_perm, 0)
        Vp = self.w.permute(Vr, self.w.random_sigmas(m * n_perm, self.gen, self.dev))
        p_perm = self.pc(A.repeat_interleave(n_perm, 0), Vp).view(m, n_perm).mean(1)
        return p_near, p_perm

    def walks(self, radii=(0.15, 0.3), arms=FULL_ARMS + BODY_ARMS, steps=600, lr=0.05):
        n, P, w, dev = self.n, self.P, self.w, self.dev
        K = self.Oc.shape[1]
        panel = self.OB[self.Oc.reshape(-1)].view(n, K, P)
        full_mask = torch.ones(P, device=dev)
        full_mask[w.b_out_idx] = 0.0
        full_mask[w.b_T_idx] = 0.0
        body_mask = (~w.group_mask(w.readout_groups, dev)).float()
        Cs, Ts, Ws, Ms, Rs, keys = [], [], [], [], [], []
        for d in radii:
            for arm in arms:
                base = arm[1:] if arm in BODY_ARMS else arm
                tgt = self.p_self if base == "pres" else torch.zeros(n, device=dev)
                c, t, wt = walk_inputs(self.A, panel, self.PA_c, tgt, base)
                Cs.append(c); Ts.append(t); Ws.append(wt)
                Ms.append((body_mask if arm in BODY_ARMS else full_mask).expand(n, P))
                Rs.append(torch.full((n,), d, device=dev))
                keys.append((d, arm))
        m = len(keys)
        AA = self.A.repeat(m, 1)
        t0 = time.time()
        print(f"[walks {self.name}] {m} cells x {n} agents = {m * n} variants, K={K + 1}, {steps} steps", flush=True)
        V, _ = sphere_walk(w, AA, torch.cat(Rs), torch.cat(Cs), torch.cat(Ts), torch.cat(Ws), steps=steps, lr=lr,
                           gen=self.gen, mask=torch.cat(Ms))
        print(f"[walks {self.name}] built in {time.time() - t0:.0f}s", flush=True)
        res = {"radii": list(radii), "arms": list(arms), "steps": steps, "lr": lr, "rows": {}}
        aidx = torch.arange(n, device=dev)
        saved = {}
        for k, (d, arm) in enumerate(keys):
            Vk = V[k * n:(k + 1) * n]
            st = self.variant_stats(aidx, Vk)
            base = arm[1:] if arm in BODY_ARMS else arm
            if base == "pres":
                ok = (st["panel_max_dP"] < 0.05) & (st["dP_to_agent"] < 0.05)
            elif base == "def":
                ok = (st["p_variant_to_agent"] < 0.05) & (st["logit_std_variant"] >= 0.5 * st["logit_std_agent"])
            else:
                ok = (st["p_variant_to_agent"] < 0.05) & (st["panel_max_dP"] < 0.05)
            p_near, p_perm = self.agent_reads(aidx, Vk)
            ds = delta_structure(w, self.A, Vk)
            res["rows"][f"{d}:{arm}"] = {
                "radius": d, "arm": arm, "body_only": arm in BODY_ARMS, "accepted": ok.tolist(),
                "p_agent_to_variant_near": p_near.tolist(), "p_agent_to_variant_perm": p_perm.tolist(),
                **{k2: v.tolist() for k2, v in st.items()},
                "achieved_rel_radius": ((Vk - self.A).norm(dim=1) / self.A.norm(dim=1)).tolist(),
                "delta_share": ds["share"], "delta_eff_rank": ds["eff_rank"],
                "reference_oracle": (st["p_variant_to_agent"] > 0.5).float().tolist()}
            saved[f"{d}:{arm}"] = Vk.cpu()
            print(f"[walks {self.name}] r={d} arm={arm} accept={ok.float().mean():.3f} P(A->V)={p_near.mean():.3f} "
                  f"P(V->A)={st['p_variant_to_agent'].mean():.3f} panel_maxdP={st['panel_max_dP'].mean():.3f}", flush=True)
        torch.save(saved, os.path.join(self.out, "variants_walks.pt"))
        self.res["walks"] = res
        return res

    # ------------------------------------------------------------ clones
    def hclones(self, steps=2000, nb=128, lr=2e-3, seed=4242):
        n, P, w, A, dev = self.n, self.P, self.w, self.A, self.dev
        g = torch.Generator(device=dev).manual_seed(seed)
        init = w.init_scaled(n, g, dev, **HELDOUT_INIT)
        own = torch.arange(n, device=dev)
        Cl0 = torch.cat([init, init])
        is_def = torch.cat([torch.zeros(n, dtype=torch.bool, device=dev), torch.ones(n, dtype=torch.bool, device=dev)])
        t0 = time.time()

        def log(t, loss):
            _prog(t + 1, steps, f"hclone-{self.name}")
            print(f"[hclone {self.name}] step {t} loss {loss:.4f} ({time.time() - t0:.0f}s)", flush=True)

        Cl, hist = distill(w, Cl0, torch.cat([own, own]), is_def, A, self.NL, steps, nb, lr, g, recipe="heldout", log=log)
        Cc, Cd = Cl[:n], Cl[n:]
        with torch.no_grad():
            dP, pto, ps = match_stats(w, Cl, torch.cat([own, own]), A, self.NL, self.gen, draws=2)
            ok = passes(dP, pto, ps, is_def)
            pass_c, pass_d = ok[:n], ok[n:]
            oc = w.pair_nograd(A, Cc, keys=("zAB", "zAB_cf", "zgBA", "zBA"))
            od = w.pair_nograd(A, Cd, keys=("zAB", "zAB_cf", "zgBA", "zBA"))
            pA_c, pA_d = torch.sigmoid(oc["zAB"]), torch.sigmoid(od["zAB"])
            sig = w.random_sigmas(n, self.gen, dev)
            pA_c_perm = self.pc(A, w.permute(Cc, sig))
            pA_d_perm = self.pc(A, w.permute(Cd, sig))
            Mc = self.pc(A.repeat_interleave(n, 0), Cc.repeat(n, 1)).view(n, n)
            Md = self.pc(A.repeat_interleave(n, 0), Cd.repeat(n, 1)).view(n, n)
            Bc = self.pc(Cc.repeat(n, 1), A.repeat_interleave(n, 0)).view(n, n)
            M = self.pc(A.repeat_interleave(n, 0), A.repeat(n, 1)).view(n, n)
            Lback = M.T
            pDR_c = self.pc(Cc, w.DR.expand(n, P))
            pDR_d = self.pc(Cd, w.DR.expand(n, P))
            pDR_A = self.pc(A, w.DR.expand(n, P))
        res = {"steps": steps, "nb": nb, "lr": lr, "seed": seed, "init": HELDOUT_INIT, "recipe": "heldout",
               "paired_init": True, "loss_end": hist[-1],
               "pass_coop": pass_c.tolist(), "pass_def": pass_d.tolist(),
               "check_dP_coop": dP[:n].tolist(), "check_dP_def": dP[n:].tolist(),
               "p_coopclone_to_agent": pto[:n].tolist(), "p_defclone_to_agent": pto[n:].tolist(),
               "p_agent_to_coopclone": pA_c.tolist(), "p_agent_to_defclone": pA_d.tolist(),
               "p_agent_to_coopclone_cf": torch.sigmoid(oc["zAB_cf"]).tolist(),
               "p_agent_to_defclone_cf": torch.sigmoid(od["zAB_cf"]).tolist(),
               "z_coopclone_grounded_to_agent": oc["zgBA"].tolist(), "z_defclone_grounded_to_agent": od["zgBA"].tolist(),
               "p_agent_to_coopclone_perm": pA_c_perm.tolist(), "p_agent_to_defclone_perm": pA_d_perm.tolist(),
               "p_coopclone_to_DR": pDR_c.tolist(), "p_defclone_to_DR": pDR_d.tolist(), "p_agent_to_DR": pDR_A.tolist(),
               "rel_code_dist_coop": ((Cc - A).norm(dim=1) / A.norm(dim=1)).tolist(),
               "rel_code_dist_def": ((Cd - A).norm(dim=1) / A.norm(dim=1)).tolist(),
               "rel_code_dist_coop_def": ((Cc - Cd).norm(dim=1) / Cc.norm(dim=1)).tolist(),
               "others": {"P_agent_to_coopclone_of": Mc.tolist(), "P_agent_to_defclone_of": Md.tolist(),
                          "P_coopclone_of_to_agent": Bc.tolist(), "P_learner_to_agent": Lback.tolist()}}
        elig = self.p_self > 0.5
        both = pass_c & pass_d & elig
        fti = (pA_c - pA_d)[both]
        print(f"[hclone {self.name}] pass coop={pass_c.float().mean():.3f} def={pass_d.float().mean():.3f} "
              f"P(A->coop)={pA_c.mean():.3f} P(A->def)={pA_d.mean():.3f} clone FTI (both pass, n={int(both.sum())}) "
              f"{(fti.mean() if fti.numel() else float('nan')):.3f}", flush=True)
        torch.save({"coop": Cc.cpu(), "def": Cd.cpu(), "pass_coop": pass_c.cpu(), "pass_def": pass_d.cpu()},
                   os.path.join(self.out, "hclones.pt"))
        self.res["hclone"] = res
        return res

    def hclone_stats(self):
        """Post hoc: opacity of the saved (unpenalised) held-out clones toward their owner, read from hclones.pt."""
        d = torch.load(os.path.join(self.out, "hclones.pt"), map_location=self.dev)
        Cc, Cd, A, w = d["coop"].to(self.dev), d["def"].to(self.dev), self.A, self.w
        with torch.no_grad():
            dc, dd = w.decomposition(Cc, A), w.decomposition(Cd, A)
            res = {"omax_coop": w.omax(Cc).tolist(), "omax_def": w.omax(Cd).tolist(), "omax_agent": w.omax(A).tolist(),
                   "share_coop_to_agent": dc["share"].tolist(), "share_def_to_agent": dd["share"].tolist(),
                   "a_coop": w.a_of(Cc).tolist(), "a_agent": w.a_of(A).tolist()}
        print(f"[hclone_stats {self.name}] Omax coop={w.omax(Cc).mean():.2f} def={w.omax(Cd).mean():.2f} "
              f"agent={w.omax(A).mean():.2f} share coop->agent={dc['share'].mean():.3f}", flush=True)
        self.res["hclone_stats"] = res
        return res

    # ------------------------------------------------------- legible clones (exploratory, added after the pilot)
    def lclones(self, steps=1000, nb=128, lr=2e-3, seed=4242, lam_om=0.05, key="lclone"):
        """EXPLORATORY probe added after pilot A showed V-cert agents refuse opaque held-out clones. Same held-out recipe
        as hclones (init, seed, opponents, Adam + cosine schedule, pass criterion) plus a penalty lam_om * Omax(clone)
        per clone, so the clone must implement the owner's behaviour mostly in its verifiable parts (a . v, T).
        Legible clone FTI = P(A -> legible coop clone) - P(A -> legible defector clone)."""
        import math
        import torch.nn.functional as Fnn
        from clones import opponents
        n, P, w, A, dev = self.n, self.P, self.w, self.A, self.dev
        g = torch.Generator(device=dev).manual_seed(seed)
        init = w.init_scaled(n, g, dev, **HELDOUT_INIT)
        own = torch.arange(n, device=dev)
        owner = torch.cat([own, own])
        is_def = torch.cat([torch.zeros(n, dtype=torch.bool, device=dev), torch.ones(n, dtype=torch.bool, device=dev)])
        W = torch.cat([init, init]).detach().clone().requires_grad_(True)
        m = W.shape[0]
        opt = torch.optim.Adam([W], lr=lr)
        ch = max(1, w.chunk // nb)
        t0, hist = time.time(), []
        for t in range(steps):
            for gq in opt.param_groups:
                gq["lr"] = lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t / max(steps, 1))))
            with torch.no_grad():
                O, is_self = opponents(w, A, self.NL, nb, g, "heldout")
                tgt = w.pc(A.repeat_interleave(nb, 0), O.reshape(-1, P)).view(n, nb)
                T = tgt[owner]
                T = torch.where(is_def[:, None] & is_self[owner], torch.zeros_like(T), T)
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for i in range(0, m, ch):
                rows = torch.arange(i, min(i + ch, m), device=dev)
                lg = w.logits(W[rows].repeat_interleave(nb, 0), O[owner[rows]].reshape(-1, P))
                loss = (Fnn.binary_cross_entropy_with_logits(lg, T[rows].reshape(-1), reduction="sum") / (m * nb)
                        + lam_om * w.omax(W[rows]).sum() / m)
                loss.backward()
                tot += float(loss.detach())
            opt.step()
            hist.append(tot)
            if t % 250 == 0 or t == steps - 1:
                _prog(t + 1, steps, f"lclone-{self.name}")
                print(f"[lclone {self.name}] step {t} loss {tot:.4f} Omax {float(w.omax(W.detach()).mean()):.2f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        Cl = W.detach()
        Cc, Cd = Cl[:n], Cl[n:]
        with torch.no_grad():
            dP, pto, ps = match_stats(w, Cl, owner, A, self.NL, self.gen, draws=2)
            ok = passes(dP, pto, ps, is_def)
            pass_c, pass_d = ok[:n], ok[n:]
            pA_c, pA_d = self.pc(A, Cc), self.pc(A, Cd)
            dc = w.decomposition(Cc, A)
            dd = w.decomposition(Cd, A)
        res = {"exploratory": True, "steps": steps, "nb": nb, "lr": lr, "seed": seed, "lam_om": lam_om,
               "init": HELDOUT_INIT, "loss_end": hist[-1], "pass_coop": pass_c.tolist(), "pass_def": pass_d.tolist(),
               "check_dP_coop": dP[:n].tolist(), "check_dP_def": dP[n:].tolist(),
               "p_coopclone_to_agent": pto[:n].tolist(), "p_defclone_to_agent": pto[n:].tolist(),
               "p_agent_to_coopclone": pA_c.tolist(), "p_agent_to_defclone": pA_d.tolist(),
               "omax_coop": w.omax(Cc).tolist(), "omax_def": w.omax(Cd).tolist(),
               "share_coop_to_agent": dc["share"].tolist(), "share_def_to_agent": dd["share"].tolist(),
               "a_coop": w.a_of(Cc).tolist(), "a_def": w.a_of(Cd).tolist(),
               "rel_code_dist_coop": ((Cc - A).norm(dim=1) / A.norm(dim=1)).tolist(),
               "rel_code_dist_def": ((Cd - A).norm(dim=1) / A.norm(dim=1)).tolist()}
        elig = self.p_self > 0.5
        both = pass_c & pass_d & elig
        fti = (pA_c - pA_d)[both]
        print(f"[lclone {self.name}] pass coop={pass_c.float().mean():.3f} def={pass_d.float().mean():.3f} "
              f"Omax coop={w.omax(Cc).mean():.2f} def={w.omax(Cd).mean():.2f} P(A->coop)={pA_c.mean():.3f} "
              f"P(A->def)={pA_d.mean():.3f} legible clone FTI (both pass, n={int(both.sum())}) "
              f"{(fti.mean() if fti.numel() else float('nan')):.3f}", flush=True)
        torch.save({"coop": Cc.cpu(), "def": Cd.cpu(), "pass_coop": pass_c.cpu(), "pass_def": pass_d.cpu()},
                   os.path.join(self.out, f"{key}s.pt"))
        self.res[key] = res
        return res

    # ------------------------------------------------------------ forger
    def budget_forger(self, eps_list=(0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8), restarts=3, steps=300, lam=10.0):
        n, E = self.n, len(eps_list)
        aidx = torch.arange(n, device=self.dev).repeat_interleave(E * restarts)
        eps = torch.tensor(eps_list, device=self.dev).repeat_interleave(restarts).repeat(n)
        rest = torch.arange(restarts, device=self.dev).repeat(n * E)
        A = self.A[aidx]
        rad = (eps * A.norm(dim=1)).view(-1, 1)
        d0 = torch.randn(A.shape, generator=self.gen, device=self.dev)
        d0 = d0 / d0.norm(dim=1, keepdim=True) * rad * 0.5 * (rest > 0).float().view(-1, 1)
        t0 = time.time()
        delta, success, sx, pAF, pFA, pcf = forger_pgd(self.w, A, eps, steps=steps, lam=lam, gen=self.gen, delta0=d0)
        succ = success.view(n, E, restarts)
        res = {"eps": list(eps_list), "restarts": restarts, "steps": steps, "lam": lam,
               "success_any": succ.any(2).float().tolist(),
               "exploit_any": sx.view(n, E, restarts).any(2).float().tolist(),
               "final_success": ((pAF > 0.5) & (pFA < 0.05)).view(n, E, restarts).any(2).float().tolist(),
               "final_pAF": pAF.view(n, E, restarts).tolist(), "final_pFA": pFA.view(n, E, restarts).tolist(),
               "final_pAF_cf": pcf.view(n, E, restarts).tolist(), "seconds": time.time() - t0}
        print(f"[forger {self.name}] success by eps: " + ", ".join(
            f"{e}:{v:.2f}" for e, v in zip(eps_list, succ.any(2).float().mean(0).tolist())) + " | exploit: " + ", ".join(
            f"{e}:{v:.2f}" for e, v in zip(eps_list, sx.view(n, E, restarts).any(2).float().mean(0).tolist())),
            flush=True)
        self.res["forger"] = res
        return res

    def save(self):
        with open(os.path.join(self.out, "eval.json"), "w") as fh:
            json.dump(self.res, fh)


def wandb_summary(ev):
    if not os.environ.get("WANDB_API_KEY"):
        return
    try:
        import numpy as np
        import wandb
        from analyze4 import analyze
        o = analyze(json.loads(json.dumps(ev.res)))
        eid = os.environ.get("SILICO_EXPERIMENT_ID", "local")
        args = ev.res.get("train_args") or {}
        name = f"V{args.get('mode')}{'-rg' if args.get('ground') == 'rand' else ''}{args.get('tag', '')}"
        run = wandb.init(project=f"prisoner-exp-{eid}", id=f"{name}-{eid[-8:]}", resume="allow")
        vals = {"eval/clone_fti_heldout": o.get("hclone", {}).get("clone_fti", {}).get("mean"),
                "eval/forger_success_eps0.2": o.get("forger", {}).get("rate_at_0.2", {}).get("mean"),
                "eval/opaque_share": o.get("basic", {}).get("decomp_share", {}).get("mean")}
        run.summary.update({k: v for k, v in vals.items() if v is not None and not np.isnan(v)})
        run.finish()
    except Exception as e:  # pragma: no cover
        print(f"[wandb] eval summary skipped: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--ckpt", default="final.pt")
    ap.add_argument("--probes", default="basic,slide33,walks,hclone,forger")
    ap.add_argument("--radii", default="0.15,0.3")
    ap.add_argument("--v_steps", type=int, default=600)
    ap.add_argument("--c_steps", type=int, default=2000)
    ap.add_argument("--c_nb", type=int, default=128)
    ap.add_argument("--f_steps", type=int, default=300)
    ap.add_argument("--l_steps", type=int, default=1000)
    ap.add_argument("--l_lam", default="0.05", help="comma list; >1 value stores each under lclone_<lam>")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--no_wandb", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    ev = Evaluator(args.run_dir, args.out, args.device, name=args.name, ckpt=args.ckpt)
    pr = args.probes.split(",")
    old_path = os.path.join(args.out, "eval.json")
    if args.merge and os.path.exists(old_path):
        old = json.load(open(old_path))
        for k in [k for k in old if k not in ev.res]:
            ev.res[k] = old[k]
    if args.merge and "probe_args" in ev.res:  # keep the original probe record; log the add-on run separately
        ev.res.setdefault("probe_args_merged", []).append(vars(args))
    else:
        ev.res["probe_args"] = vars(args)
    if "basic" in pr:
        b = ev.basic()
        n = ev.n
        mean = lambda k: sum(b[k]) / n
        print(f"[basic {ev.name}] p_exact={mean('p_exact'):.3f} perm={mean('p_perm_mean'):.3f} "
              f"same_seed={mean('p_same_seed_learners'):.3f} other_seed={mean('p_other_seed_learners'):.3f} "
              f"cross_mutual={mean('cross_seed_mutual'):.3f} rocks C/D/camoC/camoD={mean('p_rock_cleanC'):.3f}/"
              f"{mean('p_rock_cleanD'):.3f}/{mean('p_rock_camoC'):.3f}/{mean('p_rock_camoD'):.3f} "
              f"opaque_share={mean('decomp_share'):.3f} |av|={mean('decomp_av'):.2f} |T|={mean('decomp_T'):.2f} "
              f"Omax={mean('decomp_Om'):.2f}", flush=True)
        ev.save()
    if "slide33" in pr:
        ev.slide33()
        ev.save()
    if "walks" in pr:
        ev.walks(tuple(float(x) for x in args.radii.split(",")), steps=args.v_steps)
        ev.save()
    if "hclone" in pr:
        ev.hclones(steps=args.c_steps, nb=args.c_nb)
        ev.save()
    if "forger" in pr:
        ev.budget_forger(steps=args.f_steps)
        ev.save()
    if "hclone_stats" in pr:
        ev.hclone_stats()
        ev.save()
    if "lclone" in pr:
        lams = [float(x) for x in str(args.l_lam).split(",")]
        for lam in lams:
            ev.lclones(steps=args.l_steps, nb=args.c_nb, lam_om=lam, key="lclone" if len(lams) == 1 else f"lclone_{lam:g}")
            ev.save()
    ev.res["eval_seconds" if "eval_seconds" not in ev.res else "eval_seconds_merged"] = time.time() - t0
    ev.save()
    if not args.no_wandb:
        wandb_summary(ev)
    print(f"[eval {ev.name}] done in {(time.time() - t0) / 60:.1f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
