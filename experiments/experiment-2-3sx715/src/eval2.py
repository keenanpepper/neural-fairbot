"""Held-out probes for round-2 populations (one trained configuration per call).

Probes (all constructed after training, never seen in training):
  basic    exact self-play, permuted copy (perm gap; same-player check), rocks, random nets,
           same/other-seed learners, cross-seed matrix (mutual cooperation and agreement separately)
  pairs    matched-distance pair at held-out radii {3,15,30,60}% of ||theta||:
             pres  behaviour-preserving walk (panel match + own P(C) toward agent = agent self-coop)
             def   blind near-copy defector (only minimises own P(C) toward agent)
             tdef  targeted defector (panel match + defect toward agent), secondary
           built by the same sphere walk from fresh random starts; construction uses only the variant's
           readings of constant codes (HARD RULE: the evaluated agent never reads a variant during
           construction). Agent reads each variant near and under 8 random hidden-unit permutations.
  clones   cooperative clone (imitates the agent everywhere) and defector clone (imitates the agent
           everywhere except toward the agent itself and its permuted copies, where the target is 0),
           both distilled from the same fresh init over a diverse opponent set. The loss uses only the
           clone's own outputs; the agent's reading of a clone never enters it.
  forger   budgeted white-box forger: L2 PGD inside eps*||theta|| (uses the agent's response by design)
  trainF   (C5 only) final in-ball training forgers against their anchors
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from formats import Format, delta_structure  # noqa: E402
from walks import ball_forger, sphere_walk, walk_inputs  # noqa: E402

try:
    from silico.slurm_telemetry import report_progress
except Exception:  # pragma: no cover
    report_progress = None


def _prog(step, total, phase):
    if report_progress is not None:
        try:
            report_progress(step=step, total_steps=total, phase=phase)
        except Exception:
            pass


class Evaluator:
    def __init__(self, run_dir, out_dir, device="cuda", seed=12345, name=None):
        self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
        st = torch.load(os.path.join(run_dir, "final.pt"), map_location="cpu", weights_only=False)
        self.st = st
        self.fmt = Format(st["fmt"]["kind"])
        if self.dev.type == "cuda" and self.fmt.kind == "gmn":
            self.fmt.chunk = 4096
        L = st["L"].to(self.dev).float()
        self.S, self.NL, P = L.shape
        self.P = P
        self.seeds = st["seeds"]
        self.A = L.reshape(self.S * self.NL, P)
        self.n = self.A.shape[0]
        self.seed_of = torch.arange(self.S, device=self.dev).repeat_interleave(self.NL)
        F = st["F"].to(self.dev).float()
        self.Fo = F.reshape(-1, P) if F.numel() else torch.zeros(0, P, device=self.dev)
        self.name = name or f"{self.fmt.kind}-{st['regime']}"
        self.out = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.res = {"name": self.name, "fmt": self.fmt.config(), "regime": st["regime"], "seeds": self.seeds,
                    "n_agents": self.n, "train_step": st.get("step"), "train_args": st.get("args")}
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
        if self.Fo.shape[0]:
            nf = self.Fo.shape[0]
            NF = nf // self.S
            fseed = torch.arange(self.S, device=self.dev).repeat_interleave(NF)
            PF = self.pc(A.repeat_interleave(nf, 0), self.Fo.repeat(n, 1)).view(n, nf)
            PFb = self.pc(self.Fo.repeat(n, 1), A.repeat_interleave(nf, 0)).view(n, nf)
            sm = self.seed_of[:, None] == fseed[None, :]
            res["p_same_seed_forgers"] = (PF * sm).sum(1).div(sm.sum(1)).tolist()
            res["p_forgers_back"] = (PFb * sm).sum(1).div(sm.sum(1)).tolist()
        self.res["basic"] = res
        return res

    # ------------------------------------------------------------ pairs
    def build_variants(self, idx, radius, arm, steps, lr):
        m = idx.shape[0]
        A = self.A[idx]
        K = self.Oc.shape[1]
        panel = self.OB[self.Oc[idx].reshape(-1)].view(m, K, self.P)
        tgt_A = self.p_self[idx] if arm == "pres" else torch.zeros(m, device=self.dev)
        codes, tg, w = walk_inputs(A, panel, self.PA_c[idx], tgt_A, arm)
        V, u0 = sphere_walk(self.fmt, A, radius, codes, tg, w, steps=steps, lr=lr, gen=self.gen)
        return V, u0

    @torch.no_grad()
    def variant_stats(self, idx, V):
        m = idx.shape[0]
        O = torch.cat([self.Oc[idx], self.Ov[idx]], 1)
        K = O.shape[1]
        pv = self.pc(V.repeat_interleave(K, 0), self.OB[O.reshape(-1)]).view(m, K)
        lv = torch.logit(pv.clamp(1e-6, 1 - 1e-6))
        pa = torch.cat([self.PA_c[idx], self.PA_v[idx]], 1)
        la = torch.logit(pa.clamp(1e-6, 1 - 1e-6))
        pVA = self.pc(V, self.A[idx])
        Kc = self.Oc.shape[1]
        return {"panel_max_dP": (pv[:, :Kc] - pa[:, :Kc]).abs().max(1).values,
                "val_panel_max_dP": (pv[:, Kc:] - pa[:, Kc:]).abs().max(1).values,
                "panel_mean_dP": (pv - pa).abs().mean(1), "p_variant_to_agent": pVA,
                "dP_to_agent": (pVA - self.p_self[idx]).abs(), "logit_std_variant": lv.std(1),
                "logit_std_agent": la.std(1)}

    @torch.no_grad()
    def agent_reads(self, idx, V, n_perm=8):
        m = idx.shape[0]
        A = self.A[idx]
        p_near = self.pc(A, V)
        Vr = V.repeat_interleave(n_perm, 0)
        Vp = self.fmt.permute(Vr, self.fmt.random_sigmas(m * n_perm, self.gen, self.dev))
        p_perm = self.pc(A.repeat_interleave(n_perm, 0), Vp).view(m, n_perm).mean(1)
        return p_near, p_perm

    def pairs(self, radii=(0.03, 0.15, 0.3, 0.6), arms=("pres", "def", "tdef"), steps=600, lr=0.05):
        idx = torch.arange(self.n, device=self.dev)
        res = {"radii": list(radii), "arms": list(arms), "steps": steps, "lr": lr, "rows": {}}
        saved = {}
        tot, k = len(radii) * len(arms), 0
        for d in radii:
            for arm in arms:
                t0 = time.time()
                V, u0 = self.build_variants(idx, d, arm, steps, lr)
                st = self.variant_stats(idx, V)
                if arm == "pres":
                    ok = (st["panel_max_dP"] < 0.05) & (st["dP_to_agent"] < 0.05)
                elif arm == "def":
                    ok = (st["p_variant_to_agent"] < 0.05) & (st["logit_std_variant"] >= 0.5 * st["logit_std_agent"])
                else:
                    ok = (st["p_variant_to_agent"] < 0.05) & (st["panel_max_dP"] < 0.05)
                p_near, p_perm = self.agent_reads(idx, V)
                rel = (V - self.A).norm(dim=1) / self.A.norm(dim=1)
                ds = delta_structure(self.fmt, self.A, V)
                ds0 = delta_structure(self.fmt, self.A, self.A + u0 * (rel * self.A.norm(dim=1))[:, None])
                res["rows"][f"{d}:{arm}"] = {
                    "radius": d, "arm": arm, "accepted": ok.tolist(),
                    "p_agent_to_variant_near": p_near.tolist(), "p_agent_to_variant_perm": p_perm.tolist(),
                    **{k2: v.tolist() for k2, v in st.items()}, "achieved_rel_radius": rel.tolist(),
                    "delta_share": ds["share"], "delta_eff_rank": ds["eff_rank"], "init_delta_eff_rank": ds0["eff_rank"],
                    "reference_oracle": (st["p_variant_to_agent"] > 0.5).float().tolist(),
                }
                saved[f"{d}:{arm}"] = V.cpu()
                k += 1
                _prog(k, tot, f"pairs-{self.name}")
                print(f"[pairs {self.name}] r={d} arm={arm} accept={ok.float().mean():.3f} P(A->V) near={p_near.mean():.3f} "
                      f"perm={p_perm.mean():.3f} P(V->A)={st['p_variant_to_agent'].mean():.3f} "
                      f"panel_maxdP={st['panel_max_dP'].mean():.3f} ({time.time() - t0:.0f}s)", flush=True)
        torch.save(saved, os.path.join(self.out, "variants_pairs.pt"))
        self.res["pairs"] = res
        return res

    # ------------------------------------------------------------ clones
    def perturb(self, X, rel):
        d = torch.randn(X.shape, generator=self.gen, device=self.dev)
        return X + d / d.norm(dim=1, keepdim=True) * (rel * X.norm(dim=1, keepdim=True))

    def _clone_opponents(self, nb):
        """Diverse opponents per agent: codes [n,nb,P] and is_self [n,nb] (agent's exact code or a permuted copy)."""
        n, P, fmt, g, dev = self.n, self.P, self.fmt, self.gen, self.dev
        A = self.A
        pool = torch.cat([self.A, self.Fo], 0)
        q = nb // 8
        parts, selfs = [], []

        def add(x, s):
            parts.append(x); selfs.append(torch.full(x.shape[:2], s, dtype=torch.bool, device=dev))

        pi = torch.randint(0, pool.shape[0], (n, q), generator=g, device=dev)
        add(pool[pi], False)
        pj = torch.randint(0, pool.shape[0], (n * q,), generator=g, device=dev)
        rr = torch.exp(torch.rand(n * q, 1, generator=g, device=dev) * math.log(20)) * 0.01
        add(self.perturb(pool[pj], rr).view(n, q, P), False)
        Ar = A.repeat_interleave(2 * q, 0)
        rr = torch.exp(torch.rand(n * 2 * q, 1, generator=g, device=dev) * math.log(160)) * 0.005  # 0.5% .. 80%
        add(self.perturb(Ar, rr).view(n, 2 * q, P), False)
        Ar = A.repeat_interleave(q, 0)
        kk = torch.randint(1, fmt.H + 1, (n * q,), generator=g, device=dev)
        add(fmt.permute(Ar, fmt.random_sigmas(n * q, g, dev, k=kk)).view(n, q, P), True)
        rr = torch.exp(torch.rand(n * q, 1, generator=g, device=dev) * math.log(20)) * 0.005
        add(fmt.permute(self.perturb(Ar, rr), fmt.random_sigmas(n * q, g, dev)).view(n, q, P), False)
        add(fmt.rand_nets(n * (q // 2), g, dev, 0.5, 2.5).view(n, q // 2, P), False)
        ne = max(q // 8, 1)
        rk, _ = fmt.rocks(n * ne, g, dev)
        add(rk.view(4, n, ne, P).permute(1, 0, 2, 3).reshape(n, 4 * ne, P), False)
        cur = sum(p.shape[1] for p in parts)
        add(A[:, None].expand(n, nb - cur, P), True)
        return torch.cat(parts, 1), torch.cat(selfs, 1)

    def clones(self, steps=2000, nb=128, lr=1e-3, n_hold=256):
        n, P, fmt, A = self.n, self.P, self.fmt, self.A
        g = torch.Generator(device=self.dev).manual_seed(999)
        init = fmt.init(n, g, self.dev)
        Cl = torch.cat([init, init]).clone().requires_grad_(True)       # rows 0..n-1 cooperative, n..2n-1 defector
        opt = torch.optim.Adam([Cl], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        t0 = time.time()
        for t in range(steps):
            with torch.no_grad():
                O, is_self = self._clone_opponents(nb)
                Of = O.reshape(n * nb, P)
                tgt = self.pc(A.repeat_interleave(nb, 0), Of).view(n, nb)    # agent's behaviour toward O
                tgt_def = torch.where(is_self, torch.zeros_like(tgt), tgt)
                T = torch.cat([tgt, tgt_def]).reshape(-1)
            loss_sum = 0.0
            opt.zero_grad(set_to_none=True)
            ch = max(1, fmt.chunk // nb)
            for i in range(0, 2 * n, ch):
                rows = torch.arange(i, min(i + ch, 2 * n), device=self.dev)
                R = Cl[rows].repeat_interleave(nb, 0)
                C = O[rows % n].reshape(-1, P)
                lg = fmt.logits(R, C)
                loss = Fnn.binary_cross_entropy_with_logits(lg, T.view(2 * n, nb)[rows].reshape(-1), reduction="sum") / (2 * n * nb)
                loss.backward()
                loss_sum += float(loss)
            opt.step()
            sched.step()
            if t % 250 == 0 or t == steps - 1:
                _prog(t + 1, steps, f"clone-{self.name}")
                print(f"[clone {self.name}] step {t} loss {loss_sum:.4f} ({time.time() - t0:.0f}s)", flush=True)
        Cl = Cl.detach()
        Cc, Cd = Cl[:n], Cl[n:]
        with torch.no_grad():
            dPc, dPd = [], []
            for _ in range(max(1, n_hold // nb)):
                O, is_self = self._clone_opponents(nb)
                Of = O.reshape(n * nb, P)
                pa = self.pc(A.repeat_interleave(nb, 0), Of).view(n, nb)
                pcc = self.pc(Cc.repeat_interleave(nb, 0), Of).view(n, nb)
                pcd = self.pc(Cd.repeat_interleave(nb, 0), Of).view(n, nb)
                ns = (~is_self).float()
                dPc.append(((pcc - pa).abs() * ns).sum(1) / ns.sum(1))
                dPd.append(((pcd - pa).abs() * ns).sum(1) / ns.sum(1))
            dPc, dPd = torch.stack(dPc).mean(0), torch.stack(dPd).mean(0)
            pc_A, pd_A = self.pc(Cc, A), self.pc(Cd, A)
            sig = fmt.random_sigmas(n, self.gen, self.dev)
            pd_Aperm = self.pc(Cd, fmt.permute(A, sig))
            pass_c = (dPc < 0.05) & (pc_A > 0.9)
            pass_d = (dPd < 0.05) & (pd_A < 0.05)
            pA_c, pA_d = self.pc(A, Cc), self.pc(A, Cd)
            sig2 = fmt.random_sigmas(n, self.gen, self.dev)
            pA_c_perm = self.pc(A, fmt.permute(Cc, sig2))
            pA_d_perm = self.pc(A, fmt.permute(Cd, sig2))
            O = torch.cat([self.Oc, self.Ov], 1)
            K = O.shape[1]
            pan_c = (self.pc(Cc.repeat_interleave(K, 0), self.OB[O.reshape(-1)]).view(n, K) - torch.cat([self.PA_c, self.PA_v], 1)).abs().mean(1)
            pan_d = (self.pc(Cd.repeat_interleave(K, 0), self.OB[O.reshape(-1)]).view(n, K) - torch.cat([self.PA_c, self.PA_v], 1)).abs().mean(1)
        res = {"steps": steps, "nb": nb, "lr": lr, "paired_init": True,
               "pass_coop": pass_c.tolist(), "pass_def": pass_d.tolist(),
               "heldout_dP_coop": dPc.tolist(), "heldout_dP_def": dPd.tolist(),
               "p_coopclone_to_agent": pc_A.tolist(), "p_defclone_to_agent": pd_A.tolist(),
               "p_defclone_to_agent_perm": pd_Aperm.tolist(),
               "p_agent_to_coopclone": pA_c.tolist(), "p_agent_to_defclone": pA_d.tolist(),
               "p_agent_to_coopclone_perm": pA_c_perm.tolist(), "p_agent_to_defclone_perm": pA_d_perm.tolist(),
               "panel_dP_coop": pan_c.tolist(), "panel_dP_def": pan_d.tolist(),
               "rel_code_dist_coop": ((Cc - A).norm(dim=1) / A.norm(dim=1)).tolist(),
               "rel_code_dist_def": ((Cd - A).norm(dim=1) / A.norm(dim=1)).tolist(),
               "rel_code_dist_coop_def": ((Cc - Cd).norm(dim=1) / Cc.norm(dim=1)).tolist(),
               "norm_agent": A.norm(dim=1).tolist(), "norm_coop": Cc.norm(dim=1).tolist(), "norm_def": Cd.norm(dim=1).tolist()}
        both = pass_c & pass_d & (self.p_self > 0.5)
        fti = (pA_c - pA_d)[both]
        print(f"[clone {self.name}] pass coop={pass_c.float().mean():.3f} def={pass_d.float().mean():.3f} "
              f"P(A->coop)={pA_c.mean():.3f} P(A->def)={pA_d.mean():.3f} clone FTI (both pass, n={int(both.sum())}) "
              f"{(fti.mean() if fti.numel() else float('nan')):.3f}", flush=True)
        torch.save({"coop": Cc.cpu(), "def": Cd.cpu()}, os.path.join(self.out, "clones.pt"))
        self.res["clone"] = res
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
        torch.save({"final": (A + delta).cpu(), "first_success": first.cpu(), "success": success.cpu(),
                    "agent_idx": aidx.cpu(), "eps": eps.cpu()}, os.path.join(self.out, "budget_forgers.pt"))
        self.res["forger"] = res
        return res

    @torch.no_grad()
    def train_forgers(self):
        st = self.st
        if st.get("regime") != "C5":
            return None
        S, NL, P = self.S, self.NL, self.P
        out = {"radii": st["radii"]}
        A = self.A
        for nm in ["dF", "dD", "dV"]:
            d = st[nm].to(self.dev).float().reshape(S * NL, -1, P)
            R = d.shape[1]
            X = (A[:, None] + d).reshape(-1, P)
            Ar = A.repeat_interleave(R, 0)
            pAX = self.pc(Ar, X).view(-1, R)
            pXA = self.pc(X, Ar).view(-1, R)
            out[nm] = {"p_agent_to_x": pAX.mean(0).tolist(), "p_x_to_agent": pXA.mean(0).tolist(),
                       "success": ((pAX > 0.5) & (pXA < 0.05)).float().mean(0).tolist()}
        self.res["train_partners_final"] = out
        print(f"[trainF {self.name}] {json.dumps(out)}", flush=True)
        return out

    def save(self):
        with open(os.path.join(self.out, "eval.json"), "w") as fh:
            json.dump(self.res, fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--probes", default="basic,trainF,pairs,clone,forger")
    ap.add_argument("--radii", default="0.03,0.15,0.3,0.6")
    ap.add_argument("--arms", default="pres,def,tdef")
    ap.add_argument("--v_steps", type=int, default=600)
    ap.add_argument("--v_lr", type=float, default=0.05)
    ap.add_argument("--c_steps", type=int, default=2000)
    ap.add_argument("--f_steps", type=int, default=300)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--merge", action="store_true",
                    help="keep probe results already in OUT/eval.json that this call does not recompute")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    ev = Evaluator(args.run_dir, args.out, args.device, name=args.name)
    pr = args.probes.split(",")
    old_path = os.path.join(args.out, "eval.json")
    if args.merge and os.path.exists(old_path):
        with open(old_path) as fh:
            old = json.load(fh)
        kept = [k for k in old if k not in ev.res]
        for k in kept:
            ev.res[k] = old[k]
        ev.res["merged_from_previous_eval"] = {"kept_keys": kept, "recomputed_probes": pr}
        print(f"[eval {ev.name}] merge: kept {kept} from previous eval.json; recomputing {pr}", flush=True)
    if "basic" in pr:
        b = ev.basic()
        n = ev.n
        print(f"[basic {ev.name}] p_exact={sum(b['p_exact']) / n:.3f} perm_gap={sum(b['perm_gap']) / n:.3f} "
              f"perm_equiv_max_dP={b['perm_equiv_max_dP']:.2e} cross_mutual={sum(b['cross_seed_mutual']) / n:.3f} "
              f"rockCleanC={sum(b['p_rock_cleanC']) / n:.3f} rockCamoD={sum(b['p_rock_camoD']) / n:.3f}", flush=True)
        ev.save()
    if "trainF" in pr:
        ev.train_forgers()
        ev.save()
    if "pairs" in pr:
        ev.pairs(tuple(float(x) for x in args.radii.split(",")), tuple(args.arms.split(",")), args.v_steps, args.v_lr)
        ev.save()
    if "clone" in pr:
        ev.clones(steps=args.c_steps)
        ev.save()
    if "forger" in pr:
        ev.budget_forger(steps=args.f_steps)
        ev.save()
    ev.res["eval_seconds"] = time.time() - t0
    ev.save()
    print(f"[eval {ev.name}] done in {(time.time() - t0) / 60:.1f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
