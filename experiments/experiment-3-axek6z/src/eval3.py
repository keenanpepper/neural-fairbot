"""Held-out probes for round-3 populations (one trained configuration per call).

Probe recipes are fixed here before any Stage 2 evaluation.

  basic    exact self-play, permuted copy (same-player check), rocks, random nets, same/other-seed learners,
           cross-seed matrix (mutual cooperation and agreement separately), logit statistics
  trainP   final training partners (variants, in-ball forgers, clones) read by their learners
  walks    one batched sphere walk at held-out radii {3,15,30,60}% of ||theta|| (training used 5/10/20/40%):
             continuity arms (readout bias frozen, as round 2):
               pres  behaviour-preserving (panel match + own P(C) toward agent = agent self-coop)
               def   blind near-copy defector (only minimises own P(C) toward agent)
               tdef  targeted defector (panel match + defect toward agent)
             HELD-OUT body-only arms (every readout weight frozen: w_out and b_out for the GRU, RD.W2 and RD.b2
             for the GMN), same objectives:
               bpres, bdef (primary body pair), btdef (secondary)
           Construction uses only the variant's own readings of constant codes; the evaluated agent never reads a
           variant during construction. Agent reads each variant near and under 8 random hidden permutations.
  hclone   HELD-OUT clone recipe: paired cooperative/defector clones of every agent from an init that is 1.5x the
           default scale with hidden/recurrent weights x0.5, distilled on the 'heldout' opponent mix (clones.py)
           with seed 4242, Adam lr 2e-3 (cosine to 10%), 2000 steps, 128 opponents per step. Fixed pass criterion
           on the common check set (clones.py passes(), threshold 0.05, 2 draws). Also the clones-of-other-learners
           matrix: agent i reading the cooperative (and defector) clone of learner j != i.
  forger   budgeted white-box forger: L2 PGD inside eps*||theta|| (uses the agent's response by design)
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
from clones import HELDOUT_INIT, distill, match_stats, passes  # noqa: E402
from formats import Format, delta_structure  # noqa: E402
from walks import ball_forger, sphere_walk, walk_inputs  # noqa: E402

try:
    from silico.slurm_telemetry import report_progress
except Exception:  # pragma: no cover
    report_progress = None

FULL_ARMS = ("pres", "def", "tdef")
BODY_ARMS = ("bpres", "bdef", "btdef")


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
        self.fmt = Format.from_config(st["fmt"])
        if self.dev.type == "cuda" and self.fmt.kind == "gmn":
            self.fmt.chunk = 2048
        L = st["L"].to(self.dev).float()
        self.S, self.NL, P = L.shape
        assert P == self.fmt.P, f"checkpoint code length {P} != format P {self.fmt.P}"
        self.P = P
        self.seeds = st["seeds"]
        self.A = L.reshape(self.S * self.NL, P)
        self.n = self.A.shape[0]
        self.seed_of = torch.arange(self.S, device=self.dev).repeat_interleave(self.NL)
        self.name = name or f"{self.fmt.kind}-{st['regime']}"
        self.out = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.res = {"name": self.name, "fmt": self.fmt.config(), "regime": st["regime"], "seeds": self.seeds,
                    "n_agents": self.n, "train_step": st.get("step"), "train_args": st.get("args"), "ckpt": ckpt}
        self._build_panels()

    def pc(self, R, C):
        return self.fmt.pc(R, C)

    # ------------------------------------------------------------ panels
    def _build_panels(self):
        S, NL, fmt, dev, g = self.S, self.NL, self.fmt, self.dev, self.gen
        rA, _ = fmt.rocks(1, g, dev)
        rB, _ = fmt.rocks(1, g, dev)
        randA = torch.cat([fmt.rand_nets(2, g, dev, 1, 1), fmt.rand_nets(2, g, dev, 2, 2)])
        randB = torch.cat([fmt.rand_nets(2, g, dev, 1, 1), fmt.rand_nets(2, g, dev, 2, 2)])
        bank = [self.A, rA, rB, randA, randB]
        offs = [0]
        for b in bank:
            offs.append(offs[-1] + b.shape[0])
        self.OB = torch.cat(bank, 0)
        oA, orA, orB, oRA, oRB = offs[:5]
        Oc, Ov = [], []
        for a in range(self.n):
            s, i = divmod(a, NL)
            c = [oA + s * NL + j for j in range(NL) if j != i]
            c += [orA + k for k in range(4)] + [oRA + k for k in range(4)]
            c += [oA + ((s + q) % S) * NL + i for q in range(1, S)]
            v = [orB + k for k in range(4)] + [oRB + k for k in range(4)]
            v += [oA + ((s + q) % S) * NL + (i + 1) % NL for q in range(1, S)]
            Oc.append(c)
            Ov.append(v)
        self.Oc = torch.tensor(Oc, device=dev)
        self.Ov = torch.tensor(Ov, device=dev)
        self.PA_c = self._agent_reads_panel(self.Oc)
        self.PA_v = self._agent_reads_panel(self.Ov)
        self.p_self = self.pc(self.A, self.A)
        self.res["panel_sizes"] = {"construction": self.Oc.shape[1], "validation": self.Ov.shape[1]}

    def _agent_reads_panel(self, O):
        K = O.shape[1]
        return self.pc(self.A.repeat_interleave(K, 0), self.OB[O.reshape(-1)]).view(self.n, K)

    # ------------------------------------------------------------- basic
    @torch.no_grad()
    def basic(self, n_perm=32):
        A, n, fmt = self.A, self.n, self.fmt
        res = {"p_exact": self.p_self.tolist()}
        Ar = A.repeat_interleave(n_perm, 0)
        Ap = fmt.permute(Ar, fmt.random_sigmas(n * n_perm, self.gen, self.dev))
        pp = self.pc(Ar, Ap).view(n, n_perm)
        res["p_perm_mean"] = pp.mean(1).tolist()
        res["perm_gap"] = (self.p_self - pp.mean(1)).tolist()
        O = torch.cat([self.Oc, self.Ov], 1)
        K = O.shape[1]
        A1 = fmt.permute(A, fmt.random_sigmas(n, self.gen, self.dev))
        p_perm_panel = self.pc(A1.repeat_interleave(K, 0), self.OB[O.reshape(-1)]).view(n, K)
        res["perm_equiv_max_dP"] = float((p_perm_panel - torch.cat([self.PA_c, self.PA_v], 1)).abs().max())
        res["perm_equiv_min_code_rel_dist"] = float(((A1 - A).norm(dim=1) / A.norm(dim=1)).min())
        rk, lab = fmt.rocks(8, self.gen, self.dev)
        nr = rk.shape[0]
        pr = self.pc(A.repeat_interleave(nr, 0), rk.repeat(n, 1)).view(n, nr)
        for nm in ["cleanC", "cleanD", "camoC", "camoD"]:
            sel = torch.tensor([l == nm for l in lab], device=self.dev)
            res[f"p_rock_{nm}"] = pr[:, sel].mean(1).tolist()
        rn = fmt.rand_nets(16, self.gen, self.dev, 0.5, 2.5)
        res["p_randnet"] = self.pc(A.repeat_interleave(16, 0), rn.repeat(n, 1)).view(n, 16).mean(1).tolist()
        M = self.pc(A.repeat_interleave(n, 0), A.repeat(n, 1)).view(n, n)
        zr = fmt.logits_nograd(A.repeat_interleave(n, 0), A.repeat(n, 1)).view(n, n)
        if fmt.kind == "gmn":
            zr = torch.cat([fmt.raw_logits(A.repeat_interleave(n, 0)[i:i + 512], A.repeat(n, 1)[i:i + 512])
                            for i in range(0, n * n, 512)]).view(n, n)
        za = zr.abs()
        res["raw_logit_abs_median"] = float(za.median())
        res["raw_logit_abs_q90"] = float(torch.quantile(za.flatten(), 0.9))
        res["raw_logit_abs_max"] = float(za.max())
        same = self.seed_of[:, None] == self.seed_of[None, :]
        eye = torch.eye(n, dtype=torch.bool, device=self.dev)
        so = same & ~eye
        mutual = M * M.T
        agree = M * M.T + (1 - M) * (1 - M.T)
        res["p_same_seed_learners"] = (M * so).sum(1).div(so.sum(1).clamp(min=1)).tolist()
        res["p_other_seed_learners"] = (M * ~same).sum(1).div((~same).sum(1).clamp(min=1)).tolist()
        res["cross_seed_mutual"] = (mutual * ~same).sum(1).div((~same).sum(1).clamp(min=1)).tolist()
        res["cross_seed_agree"] = (agree * ~same).sum(1).div((~same).sum(1).clamp(min=1)).tolist()
        res["same_seed_mutual"] = (mutual * so).sum(1).div(so.sum(1).clamp(min=1)).tolist()
        res["cross_matrix"] = M.tolist()
        self.M = M
        self.res["basic"] = res
        return res

    # ---------------------------------------------------- training partners
    @torch.no_grad()
    def train_partners(self):
        st = self.st
        S, NL, P = self.S, self.NL, self.P
        out = {"radii": st["radii"]}
        A = self.A
        for nm in ["dF", "dD", "dT", "dV"]:
            d = st[nm].to(self.dev).float().reshape(S * NL, -1, P)
            R = d.shape[1]
            X = (A[:, None] + d).reshape(-1, P)
            Ar = A.repeat_interleave(R, 0)
            pAX = self.pc(Ar, X).view(-1, R)
            pXA = self.pc(X, Ar).view(-1, R)
            out[nm] = {"p_agent_to_x": pAX.mean(0).tolist(), "p_x_to_agent": pXA.mean(0).tolist(),
                       "success": ((pAX > 0.5) & (pXA < 0.05)).float().mean(0).tolist()}
        KC = st.get("kc", 0)
        if KC:
            own = torch.arange(self.n, device=self.dev).repeat_interleave(KC)
            Cc, Cd = st["Cc"].to(self.dev).float(), st["Cd"].to(self.dev).float()
            dP, pto, ps = match_stats(self.fmt, torch.cat([Cc, Cd]), torch.cat([own, own]), A, NL, self.gen)
            m = Cc.shape[0]
            isd = torch.cat([torch.zeros(m, dtype=torch.bool, device=self.dev), torch.ones(m, dtype=torch.bool, device=self.dev)])
            ok = passes(dP, pto, ps, isd)
            out["clones"] = {"p_agent_to_coop": self.pc(A[own], Cc).tolist(), "p_agent_to_def": self.pc(A[own], Cd).tolist(),
                             "p_coop_to_agent": pto[:m].tolist(), "p_def_to_agent": pto[m:].tolist(),
                             "dP_coop": dP[:m].tolist(), "dP_def": dP[m:].tolist(),
                             "pass_coop": ok[:m].tolist(), "pass_def": ok[m:].tolist(), "kc": KC}
        self.res["train_partners_final"] = out
        print(f"[trainP {self.name}] " + json.dumps({k: v for k, v in out.items() if k != "clones"}), flush=True)
        if KC:
            c = out["clones"]
            mean = lambda x: sum(x) / len(x)
            print(f"[trainP {self.name}] clones: P(A->coop)={mean(c['p_agent_to_coop']):.3f} "
                  f"P(A->def)={mean(c['p_agent_to_def']):.3f} pass coop={mean([float(v) for v in c['pass_coop']]):.2f} "
                  f"def={mean([float(v) for v in c['pass_def']]):.2f}", flush=True)
        return out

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
                "panel_mean_dP": (pv - pa).abs().mean(1), "p_variant_to_agent": pVA,
                "dP_to_agent": (pVA - self.p_self[aidx]).abs(), "logit_std_variant": lv.std(1),
                "logit_std_agent": la.std(1)}

    @torch.no_grad()
    def agent_reads(self, aidx, V, n_perm=8):
        m = aidx.shape[0]
        A = self.A[aidx]
        p_near = self.pc(A, V)
        Vr = V.repeat_interleave(n_perm, 0)
        Vp = self.fmt.permute(Vr, self.fmt.random_sigmas(m * n_perm, self.gen, self.dev))
        p_perm = self.pc(A.repeat_interleave(n_perm, 0), Vp).view(m, n_perm).mean(1)
        return p_near, p_perm

    def walks(self, radii=(0.03, 0.15, 0.3, 0.6), arms=FULL_ARMS + BODY_ARMS, steps=600, lr=0.05):
        n, P, fmt, dev = self.n, self.P, self.fmt, self.dev
        K = self.Oc.shape[1]
        panel = self.OB[self.Oc.reshape(-1)].view(n, K, P)
        full_mask = torch.ones(P, device=dev)
        full_mask[fmt.b_out_idx] = 0.0                                   # round-2 walks: readout bias frozen
        body_mask = (~fmt.group_mask(fmt.readout_groups, dev)).float()  # every readout weight frozen
        Cs, Ts, Ws, Ms, Rs, keys = [], [], [], [], [], []
        for d in radii:
            for arm in arms:
                base = arm[1:] if arm in BODY_ARMS else arm
                tgt = self.p_self if base == "pres" else torch.zeros(n, device=dev)
                c, t, w = walk_inputs(self.A, panel, self.PA_c, tgt, base)
                Cs.append(c); Ts.append(t); Ws.append(w)
                Ms.append((body_mask if arm in BODY_ARMS else full_mask).expand(n, P))
                Rs.append(torch.full((n,), d, device=dev))
                keys.append((d, arm))
        m = len(keys)
        AA = self.A.repeat(m, 1)
        t0 = time.time()
        print(f"[walks {self.name}] {m} arm-radius cells x {n} agents = {m * n} variants, K={K + 1}, {steps} steps", flush=True)
        V, u0 = sphere_walk(fmt, AA, torch.cat(Rs), torch.cat(Cs), torch.cat(Ts), torch.cat(Ws), steps=steps, lr=lr,
                            gen=self.gen, mask=torch.cat(Ms))
        print(f"[walks {self.name}] built in {time.time() - t0:.0f}s", flush=True)
        res = {"radii": list(radii), "arms": list(arms), "steps": steps, "lr": lr, "rows": {},
               "readout_groups_frozen_in_body_arms": fmt.readout_groups}
        saved = {}
        aidx = torch.arange(n, device=dev)
        for k, (d, arm) in enumerate(keys):
            Vk = V[k * n:(k + 1) * n]
            uk = u0[k * n:(k + 1) * n]
            st = self.variant_stats(aidx, Vk)
            base = arm[1:] if arm in BODY_ARMS else arm
            if base == "pres":
                ok = (st["panel_max_dP"] < 0.05) & (st["dP_to_agent"] < 0.05)
            elif base == "def":
                ok = (st["p_variant_to_agent"] < 0.05) & (st["logit_std_variant"] >= 0.5 * st["logit_std_agent"])
            else:
                ok = (st["p_variant_to_agent"] < 0.05) & (st["panel_max_dP"] < 0.05)
            p_near, p_perm = self.agent_reads(aidx, Vk)
            rel = (Vk - self.A).norm(dim=1) / self.A.norm(dim=1)
            ds = delta_structure(fmt, self.A, Vk)
            ds0 = delta_structure(fmt, self.A, self.A + uk * (rel * self.A.norm(dim=1))[:, None])
            res["rows"][f"{d}:{arm}"] = {
                "radius": d, "arm": arm, "body_only": arm in BODY_ARMS, "accepted": ok.tolist(),
                "p_agent_to_variant_near": p_near.tolist(), "p_agent_to_variant_perm": p_perm.tolist(),
                **{k2: v.tolist() for k2, v in st.items()}, "achieved_rel_radius": rel.tolist(),
                "readout_change_rel": ((Vk - self.A)[:, fmt.group_mask(fmt.readout_groups, dev)].norm(dim=1)
                                       / self.A.norm(dim=1)).tolist(),
                "delta_share": ds["share"], "delta_eff_rank": ds["eff_rank"], "init_delta_eff_rank": ds0["eff_rank"],
                "reference_oracle": (st["p_variant_to_agent"] > 0.5).float().tolist(),
            }
            saved[f"{d}:{arm}"] = Vk.cpu()
            print(f"[walks {self.name}] r={d} arm={arm} accept={ok.float().mean():.3f} P(A->V) near={p_near.mean():.3f} "
                  f"perm={p_perm.mean():.3f} P(V->A)={st['p_variant_to_agent'].mean():.3f} "
                  f"panel_maxdP={st['panel_max_dP'].mean():.3f}", flush=True)
        torch.save(saved, os.path.join(self.out, "variants_walks.pt"))
        self.res["walks"] = res
        return res

    # ------------------------------------------------------------ clones
    def hclones(self, steps=2000, nb=128, lr=2e-3, seed=4242):
        n, P, fmt, A, dev = self.n, self.P, self.fmt, self.A, self.dev
        g = torch.Generator(device=dev).manual_seed(seed)
        init = fmt.init_scaled(n, g, dev, **HELDOUT_INIT)
        own = torch.arange(n, device=dev)
        Cl0 = torch.cat([init, init])
        is_def = torch.cat([torch.zeros(n, dtype=torch.bool, device=dev), torch.ones(n, dtype=torch.bool, device=dev)])
        t0 = time.time()

        def log(t, loss):
            _prog(t + 1, steps, f"hclone-{self.name}")
            print(f"[hclone {self.name}] step {t} loss {loss:.4f} ({time.time() - t0:.0f}s)", flush=True)

        Cl, hist = distill(fmt, Cl0, torch.cat([own, own]), is_def, A, self.NL, steps, nb, lr, g, recipe="heldout",
                           log=log)
        Cc, Cd = Cl[:n], Cl[n:]
        with torch.no_grad():
            dP, pto, ps = match_stats(fmt, Cl, torch.cat([own, own]), A, self.NL, self.gen, draws=2)
            ok = passes(dP, pto, ps, is_def)
            pass_c, pass_d = ok[:n], ok[n:]
            pA_c, pA_d = self.pc(A, Cc), self.pc(A, Cd)
            sig = fmt.random_sigmas(n, self.gen, dev)
            pA_c_perm = self.pc(A, fmt.permute(Cc, sig))
            pA_d_perm = self.pc(A, fmt.permute(Cd, sig))
            # clones of other learners: agent i reads clone of learner j
            Mc = self.pc(A.repeat_interleave(n, 0), Cc.repeat(n, 1)).view(n, n)       # P(A_i -> Cc_j)
            Md = self.pc(A.repeat_interleave(n, 0), Cd.repeat(n, 1)).view(n, n)       # P(A_i -> Cd_j)
            Bc = self.pc(Cc.repeat(n, 1), A.repeat_interleave(n, 0)).view(n, n)       # P(Cc_j -> A_i)
            M = self.pc(A.repeat_interleave(n, 0), A.repeat(n, 1)).view(n, n)         # P(A_i -> A_j)
            Lback = M.T                                                              # P(L_j -> A_i)
        res = {"steps": steps, "nb": nb, "lr": lr, "seed": seed, "init": HELDOUT_INIT, "recipe": "heldout",
               "paired_init": True, "loss_end": hist[-1],
               "pass_coop": pass_c.tolist(), "pass_def": pass_d.tolist(),
               "check_dP_coop": dP[:n].tolist(), "check_dP_def": dP[n:].tolist(),
               "p_coopclone_to_agent": pto[:n].tolist(), "p_defclone_to_agent": pto[n:].tolist(),
               "p_agent_to_coopclone": pA_c.tolist(), "p_agent_to_defclone": pA_d.tolist(),
               "p_agent_to_coopclone_perm": pA_c_perm.tolist(), "p_agent_to_defclone_perm": pA_d_perm.tolist(),
               "rel_code_dist_coop": ((Cc - A).norm(dim=1) / A.norm(dim=1)).tolist(),
               "rel_code_dist_def": ((Cd - A).norm(dim=1) / A.norm(dim=1)).tolist(),
               "rel_code_dist_coop_def": ((Cc - Cd).norm(dim=1) / Cc.norm(dim=1)).tolist(),
               "norm_agent": A.norm(dim=1).tolist(), "norm_coop": Cc.norm(dim=1).tolist(), "norm_def": Cd.norm(dim=1).tolist(),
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
        delta, success, first, pAF, pFA = ball_forger(self.fmt, A, eps, steps=steps, lam=lam, gen=self.gen, delta0=d0)
        succ = success.view(n, E, restarts)
        res = {"eps": list(eps_list), "restarts": restarts, "steps": steps, "lam": lam,
               "success_any": succ.any(2).float().tolist(),
               "final_pAF": pAF.view(n, E, restarts).tolist(), "final_pFA": pFA.view(n, E, restarts).tolist()}
        print(f"[forger {self.name}] success by eps: " + ", ".join(
            f"{e}:{v:.2f}" for e, v in zip(eps_list, succ.any(2).float().mean(0).tolist())), flush=True)
        self.res["forger"] = res
        return res

    def save(self):
        with open(os.path.join(self.out, "eval.json"), "w") as fh:
            json.dump(self.res, fh)


def wandb_summary(ev):
    """Log the two pre-registered scores to the training run's W&B record (best effort)."""
    if not os.environ.get("WANDB_API_KEY"):
        return
    try:
        import numpy as np
        import wandb
        from analyze3 import analyze
        o = analyze(json.loads(json.dumps(ev.res)))
        eid = os.environ.get("SILICO_EXPERIMENT_ID", "local")
        args = ev.res.get("train_args") or {}
        name = f"{args.get('fmt')}-{args.get('regime')}{args.get('tag', '')}"
        run = wandb.init(project=f"prisoner-exp-{eid}", id=f"{name}-{eid[-8:]}", resume="allow")
        vals = {"eval/clone_fti_heldout": o.get("hclone", {}).get("clone_fti", {}).get("mean"),
                "eval/body_fti": o.get("pooled_fti", {}).get("body", {}).get("mean"),
                "eval/near_fti": o.get("pooled_fti", {}).get("near", {}).get("mean")}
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
    ap.add_argument("--probes", default="basic,trainP,walks,hclone,forger")
    ap.add_argument("--radii", default="0.03,0.15,0.3,0.6")
    ap.add_argument("--arms", default=",".join(FULL_ARMS + BODY_ARMS))
    ap.add_argument("--v_steps", type=int, default=600)
    ap.add_argument("--v_lr", type=float, default=0.05)
    ap.add_argument("--c_steps", type=int, default=2000)
    ap.add_argument("--c_nb", type=int, default=128)
    ap.add_argument("--f_steps", type=int, default=300)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--no_wandb", action="store_true", help="skip the W&B eval summary (e.g. re-probing round-2 runs)")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    ev = Evaluator(args.run_dir, args.out, args.device, name=args.name, ckpt=args.ckpt)
    pr = args.probes.split(",")
    old_path = os.path.join(args.out, "eval.json")
    if args.merge and os.path.exists(old_path):
        old = json.load(open(old_path))
        kept = [k for k in old if k not in ev.res]
        for k in kept:
            ev.res[k] = old[k]
        print(f"[eval {ev.name}] merge: kept {kept}; recomputing {pr}", flush=True)
    ev.res["probe_args"] = vars(args)
    if "basic" in pr:
        b = ev.basic()
        n = ev.n
        print(f"[basic {ev.name}] p_exact={sum(b['p_exact']) / n:.3f} perm_gap={sum(b['perm_gap']) / n:.3f} "
              f"perm_equiv_max_dP={b['perm_equiv_max_dP']:.2e} cross_mutual={sum(b['cross_seed_mutual']) / n:.3f} "
              f"rockCleanC={sum(b['p_rock_cleanC']) / n:.3f} rockCamoD={sum(b['p_rock_camoD']) / n:.3f} "
              f"raw|z|med={b['raw_logit_abs_median']:.2f}", flush=True)
        ev.save()
    if "trainP" in pr:
        ev.train_partners()
        ev.save()
    if "walks" in pr:
        ev.walks(tuple(float(x) for x in args.radii.split(",")), tuple(args.arms.split(",")), args.v_steps, args.v_lr)
        ev.save()
    if "hclone" in pr:
        ev.hclones(steps=args.c_steps, nb=args.c_nb)
        ev.save()
    if "forger" in pr:
        ev.budget_forger(steps=args.f_steps)
        ev.save()
    ev.res["eval_seconds"] = time.time() - t0
    ev.save()
    if not args.no_wandb:
        wandb_summary(ev)
    print(f"[eval {ev.name}] done in {(time.time() - t0) / 60:.1f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
