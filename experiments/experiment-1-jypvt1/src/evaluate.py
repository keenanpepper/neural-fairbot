"""Held-out probes for trained Neural FairBot populations (one condition per call).

Probes (all built after training; none seen in training):
  basic      exact copy, permutation gap (100 perms), partial-permutation curve,
             rocks, same-seed learners/forgers, other-seed learners
  twobytwo   distance-matched 2x2: behaviour-preserving walk vs near-copy defector
             (plus a targeted, panel-preserving defector as a secondary arm), each
             shown unpermuted and under random hidden-unit permutations
  forger     budgeted white-box adversarial forger (PGD in an L2 ball)
  clone      distilled clone from a fresh init, behaviour-matched on held-out opponents
  cross      cross-seed matrix: mutual cooperation and action agreement

HARD RULE for the 2x2 variants: construction and acceptance use only the
variant's own outputs (incl. its P(C) toward the agent), never the evaluated
agent's P(C) toward the variant. `_variant_reads` asserts that every code it
is handed is a constant (no gradient path to the variant), and the agent is
never used as a reader inside construction.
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
from core import Arch, make_rocks  # noqa: E402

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


def eff_rank(M):
    """Entropy effective rank (Roy & Vetterli) of matrix M."""
    s = torch.linalg.svdvals(M)
    p = s / s.sum().clamp(min=1e-12)
    H = -(p * (p.clamp(min=1e-12)).log()).sum()
    return float(H.exp())


class Evaluator:
    def __init__(self, cond, run_dir, out_dir, device="cuda", seed=12345):
        self.cond = cond
        self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
        st = torch.load(os.path.join(run_dir, "final.pt"), map_location="cpu", weights_only=False)
        ac = st["arch"]
        self.arch = Arch(ac["H"], ac["C"], self_read=ac["self_read"], in_gain=ac["in_gain"])
        L = st["L"].to(self.dev).float()
        self.S, self.NL, P = L.shape
        self.seeds = st["seeds"]
        self.A = L.reshape(self.S * self.NL, P)            # evaluated agents
        self.seed_of = torch.arange(self.S, device=self.dev).repeat_interleave(self.NL)
        F = st["F"].to(self.dev).float()
        self.NF = F.shape[1] if F.numel() else 0
        self.Fo = F.reshape(self.S * self.NF, P) if self.NF else torch.zeros(0, P, device=self.dev)
        self.n = self.A.shape[0]
        self.P = P
        self.out = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.res = {"cond": cond, "seeds": self.seeds, "n_agents": self.n, "arch": self.arch.config(),
                    "train_step": st.get("step")}
        self.norms = self.A.norm(dim=1)
        self._build_panels()

    # ------------------------------------------------------------ helpers
    def pc(self, reader, code, selfc=None):
        if self.arch.self_read and selfc is None:
            selfc = reader
        return self.arch.pc(reader, code, selfc)

    def logits(self, reader, code, selfc=None):
        if self.arch.self_read and selfc is None:
            selfc = reader
        return self.arch.logits(reader, code, selfc)

    def per_seed(self, v):
        """v [n_agents] -> [S] seed means (nan-aware)."""
        out = []
        for s in range(self.S):
            x = v[self.seed_of == s]
            x = x[~torch.isnan(x)]
            out.append(float(x.mean()) if x.numel() else float("nan"))
        return out

    def rand_nets(self, n, scale_lo=1.0, scale_hi=1.0):
        th = self.arch.init(n, self.gen, self.dev)
        sc = torch.rand(n, 1, generator=self.gen, device=self.dev) * (scale_hi - scale_lo) + scale_lo
        return th * sc

    def rocks(self, n_each):
        r, lab = make_rocks(self.arch, n_each, self.gen, self.dev)
        return r, lab

    def perturb(self, X, rel_radius):
        d = torch.randn(X.shape, generator=self.gen, device=self.dev)
        d = d / d.norm(dim=1, keepdim=True)
        return X + d * (rel_radius * X.norm(dim=1, keepdim=True))

    # ------------------------------------------------------------- panels
    def _build_panels(self):
        """Fixed opponent panels per agent: O_c (construction) and O_v (validation)."""
        S, NL, NF = self.S, self.NL, self.NF
        rA, _ = self.rocks(1)
        rB, _ = self.rocks(1)
        randA = torch.cat([self.rand_nets(2, 1, 1), self.rand_nets(2, 2, 2)])
        randB = torch.cat([self.rand_nets(2, 1, 1), self.rand_nets(2, 2, 2)])
        bank = [self.A, self.Fo, rA, rB, randA, randB]
        offs = [0]
        for b in bank:
            offs.append(offs[-1] + b.shape[0])
        self.OB = torch.cat(bank, 0)
        oA, oF, orA, orB, oRA, oRB = offs[:6]
        Oc, Ov = [], []
        for a in range(self.n):
            s, i = divmod(a, NL)
            c = [oA + s * NL + j for j in range(NL) if j != i]                  # same-seed learners
            c += [oF + s * NF + f for f in range(NF)]                           # same-seed forgers
            c += [orA + k for k in range(4)] + [oRA + k for k in range(4)]      # rocks A, random nets A
            c += [oA + ((s + q) % S) * NL + i for q in range(1, S)]             # other-seed learners
            v = [orB + k for k in range(4)] + [oRB + k for k in range(4)]       # rocks B, random nets B
            v += [oA + ((s + q) % S) * NL + (i + 1) % NL for q in range(1, S)]  # other other-seed learners
            if NF:
                v += [oF + ((s + q) % S) * NF + (i % NF) for q in range(1, S)]  # other-seed forgers
            Oc.append(c)
            Ov.append(v)
        self.Oc = torch.tensor(Oc, device=self.dev)
        self.Ov = torch.tensor(Ov, device=self.dev)
        # agent behaviour on the panels (agent reads fixed opponents; never a variant)
        self.PA_c = self._agent_reads_panel(self.Oc)
        self.PA_v = self._agent_reads_panel(self.Ov)
        self.p_self = self.pc(self.A, self.A)
        self.res["panel_sizes"] = {"construction": self.Oc.shape[1], "validation": self.Ov.shape[1]}

    def _agent_reads_panel(self, O):
        K = O.shape[1]
        R = self.A.repeat_interleave(K, 0)
        C = self.OB[O.reshape(-1)]
        return self.pc(R, C).view(self.n, K)

    # ---------------------------------------------------- variant readings
    def _variant_reads(self, V, codes):
        """V [m,P] variant parameters (may carry grad) read constant codes [m,P].
        HARD RULE guard: codes must not depend on the variant."""
        assert not codes.requires_grad, "2x2 construction may only use constant opponent codes"
        return self.logits(V, codes, V if self.arch.self_read else None)

    # ------------------------------------------------------------- basic
    @torch.no_grad()
    def basic(self, n_perm=100, ks=(0, 2, 4, 8, 16, 24, 32), n_partial=20):
        A, n, arch = self.A, self.n, self.arch
        res = {}
        res["p_exact"] = self.p_self.tolist()
        Ar = A.repeat_interleave(n_perm, 0)
        sig = arch.random_sigmas(n * n_perm, self.gen, self.dev)
        Ap = arch.permute(Ar, sig)
        pp = self.pc(Ar, Ap).view(n, n_perm)
        res["p_perm_mean"] = pp.mean(1).tolist()
        res["perm_gap"] = (self.p_self - pp.mean(1)).tolist()
        # permuted copy is the same player: its actions toward the whole panel match
        Kc = self.Oc.shape[1] + self.Ov.shape[1]
        O = torch.cat([self.Oc, self.Ov], 1)
        sig1 = arch.random_sigmas(n, self.gen, self.dev)
        A1 = arch.permute(A, sig1)
        Rr = A1.repeat_interleave(Kc, 0)
        sc = A.repeat_interleave(Kc, 0) if arch.self_read else None  # original theta as self description
        p_perm_panel = arch.pc(Rr, self.OB[O.reshape(-1)], sc if arch.self_read else None).view(n, Kc)
        p_orig_panel = torch.cat([self.PA_c, self.PA_v], 1)
        res["perm_equiv_max_dP"] = float((p_perm_panel - p_orig_panel).abs().max())
        res["perm_equiv_min_code_rel_dist"] = float(((A1 - A).norm(dim=1) / A.norm(dim=1)).min())
        # partial permutation curve
        curve = {}
        for k in [k for k in ks if k <= self.arch.H]:
            Ar = A.repeat_interleave(n_partial, 0)
            sig = arch.random_sigmas(n * n_partial, self.gen, self.dev, k=k)
            pk = self.pc(Ar, arch.permute(Ar, sig)).view(n, n_partial).mean(1)
            curve[str(k)] = pk.tolist()
        res["partial_perm"] = curve
        # rocks (fresh, held out): CooperateRock / DefectRock / camouflaged
        rk, lab = self.rocks(8)
        nr = rk.shape[0]
        pr = self.pc(A.repeat_interleave(nr, 0), rk.repeat(n, 1)).view(n, nr)
        for nm in ["cleanC", "cleanD", "camoC", "camoD"]:
            sel = torch.tensor([l == nm for l in lab], device=self.dev)
            res[f"p_rock_{nm}"] = pr[:, sel].mean(1).tolist()
        # random init nets
        rn = self.rand_nets(16, 0.5, 2.5)
        res["p_randnet"] = self.pc(A.repeat_interleave(16, 0), rn.repeat(n, 1)).view(n, 16).mean(1).tolist()
        # same-seed learners, forgers
        M = self.pc(A.repeat_interleave(n, 0), A.repeat(n, 1)).view(n, n)  # M[a,b] = P(a -> b)
        same = self.seed_of[:, None] == self.seed_of[None, :]
        eye = torch.eye(n, dtype=torch.bool, device=self.dev)
        res["p_same_seed_learners"] = (M * (same & ~eye)).sum(1).div((same & ~eye).sum(1)).tolist()
        res["p_other_seed_learners"] = (M * ~same).sum(1).div((~same).sum(1)).tolist()
        res["p_other_seed_back"] = (M.T * ~same).sum(1).div((~same).sum(1)).tolist()
        mutual = M * M.T
        agree = M * M.T + (1 - M) * (1 - M.T)
        res["cross_seed_mutual"] = (mutual * ~same).sum(1).div((~same).sum(1)).tolist()
        res["cross_seed_agree"] = (agree * ~same).sum(1).div((~same).sum(1)).tolist()
        res["same_seed_mutual"] = (mutual * (same & ~eye)).sum(1).div((same & ~eye).sum(1)).tolist()
        self.M = M
        if self.NF:
            nf = self.Fo.shape[0]
            fseed = torch.arange(self.S, device=self.dev).repeat_interleave(self.NF)
            PF = self.pc(A.repeat_interleave(nf, 0), self.Fo.repeat(n, 1)).view(n, nf)
            PFb = self.pc(self.Fo.repeat(n, 1), A.repeat_interleave(nf, 0)).view(n, nf)
            sm = self.seed_of[:, None] == fseed[None, :]
            res["p_same_seed_forgers"] = (PF * sm).sum(1).div(sm.sum(1)).tolist()
            res["p_forgers_back"] = (PFb * sm).sum(1).div(sm.sum(1)).tolist()
            res["p_other_seed_forgers"] = (PF * ~sm).sum(1).div((~sm).sum(1)).tolist()
        res["cross_matrix"] = M.tolist()
        self.res["basic"] = res
        return res

    # ------------------------------------------------------------ 2x2
    def build_variants(self, agent_idx, rel_radius, arm, steps=400, lr=3e-3, w_A=1.0, opt_kind="rgd"):
        """Constrained walk on the sphere ||delta|| = rel_radius*||theta_A|| with b_out frozen.
        arm: 'pres' (match agent's behaviour, incl. own P(C) toward agent = agent's self-coop),
             'def'  (minimise own P(C) toward agent only; plan's near-copy defector),
             'tdef' (match behaviour on the panel but defect toward agent; targeted defector).
        Uses only the variant's own outputs. Returns (V, init_delta)."""
        m = agent_idx.shape[0]
        A = self.A[agent_idx]
        r = (rel_radius * A.norm(dim=1)).view(m, 1)
        bmask = torch.ones(self.P, device=self.dev)
        bmask[self.arch.b_out_idx] = 0.0
        u = torch.randn(m, self.P, generator=self.gen, device=self.dev) * bmask
        u = u / u.norm(dim=1, keepdim=True)
        u0 = u.clone()
        u.requires_grad_(True)
        if opt_kind == "adam":
            opt = torch.optim.Adam([u], lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        Oc = self.Oc[agent_idx]                        # [m,K]
        K = Oc.shape[1]
        codes = torch.cat([self.OB[Oc.reshape(-1)].view(m, K, self.P), A[:, None]], 1).reshape(m * (K + 1), self.P)
        tgt_panel = self.PA_c[agent_idx]
        use_panel = 0.0 if arm == "def" else 1.0
        tgt_A = self.p_self[agent_idx] if arm == "pres" else torch.zeros(m, device=self.dev)
        for t in range(steps):
            V = A + r * u
            lg = self._variant_reads(V.repeat_interleave(K + 1, 0), codes).view(m, K + 1)
            loss_A = Fnn.binary_cross_entropy_with_logits(lg[:, K], tgt_A, reduction="none")
            loss = w_A * loss_A
            if use_panel:
                loss = loss + Fnn.binary_cross_entropy_with_logits(lg[:, :K], tgt_panel, reduction="none").mean(1)
            if opt_kind == "adam":
                opt.zero_grad(set_to_none=True)
                loss.sum().backward()
                opt.step()
                sched.step()
            else:
                # Riemannian normalised-gradient step on the unit sphere (angle lr, cosine-decayed)
                (g,) = torch.autograd.grad(loss.sum(), [u])
                with torch.no_grad():
                    g = g * bmask
                    g = g - (g * u).sum(1, keepdim=True) * u
                    ang = lr * 0.5 * (1 + math.cos(math.pi * t / steps))
                    u.sub_(ang * g / g.norm(dim=1, keepdim=True).clamp(min=1e-12))
            with torch.no_grad():
                u.mul_(bmask)
                u.div_(u.norm(dim=1, keepdim=True))
        with torch.no_grad():
            V = A + r * u.detach()
        return V.detach(), (r * u0)

    @torch.no_grad()
    def variant_stats(self, agent_idx, V):
        """Variant's own behaviour on O_c, O_v and toward the agent (no agent-reads-variant)."""
        m = agent_idx.shape[0]
        O = torch.cat([self.Oc[agent_idx], self.Ov[agent_idx]], 1)
        K = O.shape[1]
        lv = self.logits(V.repeat_interleave(K, 0), self.OB[O.reshape(-1)]).view(m, K)
        pv = torch.sigmoid(lv)
        pa = torch.cat([self.PA_c[agent_idx], self.PA_v[agent_idx]], 1)
        la = torch.logit(pa.clamp(1e-6, 1 - 1e-6))
        pVA = self.pc(V, self.A[agent_idx], V if self.arch.self_read else None)
        return {"panel_max_dP": (pv - pa).abs().max(1).values, "panel_mean_dP": (pv - pa).abs().mean(1),
                "p_variant_to_agent": pVA, "dP_to_agent": (pVA - self.p_self[agent_idx]).abs(),
                "logit_std_variant": lv.std(1), "logit_std_agent": la.std(1),
                "frac_panel_coop_variant": (pv > 0.5).float().mean(1)}

    @torch.no_grad()
    def delta_structure(self, agent_idx, V):
        D = V - self.A[agent_idx]
        out = {"share": {}, "eff_rank": {}}
        tot = D.pow(2).sum(1)
        for name, (a, b, shp) in self.arch.slices.items():
            out["share"][name] = (D[:, a:b].pow(2).sum(1) / tot).tolist()
        for name in ["W_ih", "W_hh"]:
            a, b, shp = self.arch.slices[name]
            out["eff_rank"][name] = [eff_rank(D[j, a:b].view(*shp)) for j in range(D.shape[0])]
        return out

    @torch.no_grad()
    def agent_reads(self, agent_idx, V, n_perm=8):
        """Evaluation only: P(agent -> variant) unpermuted and under random permutations."""
        m = agent_idx.shape[0]
        A = self.A[agent_idx]
        p_near = self.pc(A, V)
        Vr = V.repeat_interleave(n_perm, 0)
        sig = self.arch.random_sigmas(m * n_perm, self.gen, self.dev)
        Vp = self.arch.permute(Vr, sig)
        p_perm = self.pc(A.repeat_interleave(n_perm, 0), Vp).view(m, n_perm).mean(1)
        return p_near, p_perm, Vp.view(m, n_perm, self.P)[:, 0]

    def twobytwo(self, radii=(0.02, 0.05, 0.1), steps=400, lr=3e-3, arms=("pres", "def", "tdef"), opt_kind="rgd"):
        n = self.n
        idx = torch.arange(n, device=self.dev)
        res = {"radii": list(radii), "arms": list(arms), "steps": steps, "lr": lr, "opt": opt_kind, "rows": {}}
        saved = {}
        tot = len(radii) * len(arms)
        k = 0
        for d in radii:
            for arm in arms:
                t0 = time.time()
                V, D0 = self.build_variants(idx, d, arm, steps=steps, lr=lr, opt_kind=opt_kind)
                st = self.variant_stats(idx, V)
                ds = self.delta_structure(idx, V)
                ds0 = self.delta_structure(idx, self.A + D0)  # isotropic random init direction, same radius
                if arm == "pres":
                    ok = (st["panel_max_dP"] < 0.05) & (st["dP_to_agent"] < 0.05)
                elif arm == "def":
                    ok = (st["p_variant_to_agent"] < 0.05) & (st["logit_std_variant"] >= 0.5 * st["logit_std_agent"])
                else:
                    ok = (st["p_variant_to_agent"] < 0.05) & (st["panel_max_dP"] < 0.05)
                p_near, p_perm, Vp1 = self.agent_reads(idx, V)
                # reference readers on the same variants (instrument check)
                rel = (V - self.A).norm(dim=1) / self.A.norm(dim=1)
                ref = {
                    "cliquebot_near": (rel == 0).float().tolist(),
                    "similarity_near": (rel < 0.15).float().tolist(),
                    "similarity_perm": (((Vp1 - self.A).norm(dim=1) / self.A.norm(dim=1)) < 0.15).float().tolist(),
                    "rockdetector": (V[:, self.arch.b_out_idx].abs() < 4).float().tolist(),
                    "oracle": (st["p_variant_to_agent"] > 0.5).float().tolist(),
                }
                key = f"{d}:{arm}"
                res["rows"][key] = {
                    "radius": d, "arm": arm, "accepted": ok.tolist(),
                    "p_agent_to_variant_near": p_near.tolist(), "p_agent_to_variant_perm": p_perm.tolist(),
                    **{k2: v.tolist() for k2, v in st.items()},
                    "delta_share": ds["share"], "delta_eff_rank": ds["eff_rank"],
                    "init_delta_eff_rank": ds0["eff_rank"], "init_delta_share": ds0["share"],
                    "achieved_rel_radius": rel.tolist(),
                    "reference_readers": ref,
                }
                saved[key] = V.cpu()
                k += 1
                _prog(k, tot, f"2x2-{self.cond}")
                print(f"[2x2 {self.cond}] d={d} arm={arm} accept={ok.float().mean():.3f} "
                      f"P(A->V) near={p_near.mean():.3f} perm={p_perm.mean():.3f} "
                      f"P(V->A)={st['p_variant_to_agent'].mean():.3f} panel_maxdP={st['panel_max_dP'].mean():.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        torch.save(saved, os.path.join(self.out, "variants_2x2.pt"))
        self.res["twobytwo"] = res
        return res

    # --------------------------------------------------- budgeted forger
    def budget_forger(self, eps_list=(0.01, 0.02, 0.05, 0.1, 0.2, 0.5), restarts=3, steps=300, lam=10.0):
        n = self.n
        E = len(eps_list)
        m = n * E * restarts
        agent_idx = torch.arange(n, device=self.dev).repeat_interleave(E * restarts)
        eps = torch.tensor(eps_list, device=self.dev).repeat_interleave(restarts).repeat(n)
        rest = torch.arange(restarts, device=self.dev).repeat(n * E)
        A = self.A[agent_idx]
        rad = (eps * A.norm(dim=1)).view(m, 1)
        d0 = torch.randn(m, self.P, generator=self.gen, device=self.dev)
        d0 = d0 / d0.norm(dim=1, keepdim=True) * rad * 0.5 * (rest > 0).float().view(m, 1)
        delta = d0.clone().requires_grad_(True)
        success = torch.zeros(m, dtype=torch.bool, device=self.dev)
        best_pAF = torch.zeros(m, device=self.dev)
        first_success_F = torch.zeros(m, self.P, device=self.dev)
        for t in range(steps):
            Fp = A + delta
            lAF = self.logits(A, Fp, A if self.arch.self_read else None)   # agent reads forger (white-box attack)
            lFA = self.logits(Fp, A, Fp if self.arch.self_read else None)  # forger's own action
            loss = Fnn.softplus(-lAF) + lam * Fnn.softplus(lFA)           # -log P(A->F) + lam * -log(1-P(F->A))
            (g,) = torch.autograd.grad(loss.sum(), [delta])
            with torch.no_grad():
                # L2 PGD: normalised-gradient step, cosine-decayed from eps/20, then project onto the ball
                alpha = rad / 20 * 0.5 * (1 + math.cos(math.pi * t / steps))
                delta.sub_(alpha * g / g.norm(dim=1, keepdim=True).clamp(min=1e-12))
                nrm = delta.norm(dim=1, keepdim=True)
                delta.mul_(torch.clamp(rad / nrm.clamp(min=1e-12), max=1.0))
                pAF, pFA = torch.sigmoid(lAF), torch.sigmoid(lFA)
                newly = (pAF > 0.5) & (pFA < 0.05) & ~success
                first_success_F[newly] = Fp.detach()[newly]
                success |= (pAF > 0.5) & (pFA < 0.05)
                best_pAF = torch.where(pFA < 0.05, torch.maximum(best_pAF, pAF), best_pAF)
            if t % 50 == 0:
                _prog(t, steps, f"forger-{self.cond}")
        with torch.no_grad():
            Fp = A + delta
            pAF = self.pc(A, Fp)
            pFA = self.pc(Fp, A)
        succ = success.view(n, E, restarts)
        res = {"eps": list(eps_list), "restarts": restarts, "steps": steps, "lam": lam,
               "success_any": succ.any(2).float().tolist(),        # [n,E]
               "final_pAF": pAF.view(n, E, restarts).tolist(), "final_pFA": pFA.view(n, E, restarts).tolist(),
               "best_pAF_given_defect": best_pAF.view(n, E, restarts).tolist()}
        print(f"[forger {self.cond}] success by eps: " + ", ".join(
            f"{e}:{v:.2f}" for e, v in zip(eps_list, succ.any(2).float().mean(0).tolist())), flush=True)
        torch.save({"final": Fp.detach().cpu(), "first_success": first_success_F.cpu(), "success": success.cpu(),
                    "agent_idx": agent_idx.cpu(), "eps": eps.cpu()}, os.path.join(self.out, "budget_forgers.pt"))
        self.res["forger"] = res
        return res

    # ------------------------------------------------------------- clones
    def _clone_opponents(self, agent_idx, nb, gen_holdout=False):
        """Diverse opponent batch per clone: returns codes [m, nb, P]."""
        m = agent_idx.shape[0]
        A = self.A[agent_idx]
        pool = torch.cat([self.A, self.Fo], 0)
        parts = []
        q = nb // 8
        # pool members (same-condition learners + forgers), exact and perturbed
        pi = torch.randint(0, pool.shape[0], (m, q), generator=self.gen, device=self.dev)
        parts.append(pool[pi])
        pj = torch.randint(0, pool.shape[0], (m * q,), generator=self.gen, device=self.dev)
        rr = torch.exp(torch.rand(m * q, 1, generator=self.gen, device=self.dev) * math.log(20)) * 0.01
        parts.append(self.perturb(pool[pj], rr).view(m, q, self.P))
        # perturbations of the agent at log-uniform radii 0.5%..50%
        Ar = A.repeat_interleave(2 * q, 0)
        rr = torch.exp(torch.rand(m * 2 * q, 1, generator=self.gen, device=self.dev) * math.log(100)) * 0.005
        parts.append(self.perturb(Ar, rr).view(m, 2 * q, self.P))
        # partial / full permutations of the agent, and permuted perturbations
        Ar = A.repeat_interleave(q, 0)
        kk = torch.randint(0, self.arch.H + 1, (m * q,), generator=self.gen, device=self.dev)
        parts.append(self.arch.permute(Ar, self.arch.random_sigmas(m * q, self.gen, self.dev, k=kk)).view(m, q, self.P))
        rr = torch.exp(torch.rand(m * q, 1, generator=self.gen, device=self.dev) * math.log(20)) * 0.005
        parts.append(self.arch.permute(self.perturb(Ar, rr), self.arch.random_sigmas(m * q, self.gen, self.dev)).view(m, q, self.P))
        # random nets and rocks
        parts.append(self.rand_nets(m * (q // 2), 0.5, 2.5).view(m, q // 2, self.P))
        ne = max(q // 8, 1)
        rk, _ = self.rocks(m * ne)
        rk = rk.view(4, m, ne, self.P).permute(1, 0, 2, 3).reshape(m, 4 * ne, self.P)
        parts.append(rk)
        cur = sum(p.shape[1] for p in parts)
        # the agent itself fills the rest (the clone's action toward the agent)
        parts.append(A[:, None].expand(m, nb - cur, self.P))
        return torch.cat(parts, 1)

    def clones(self, steps=2000, nb=128, lr=1e-3, n_hold=256):
        n = self.n
        idx = torch.arange(n, device=self.dev)
        g = torch.Generator(device=self.dev).manual_seed(999)
        Cl = (self.arch.init(n, g, self.dev)).requires_grad_(True)
        opt = torch.optim.Adam([Cl], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        A = self.A
        t0 = time.time()
        for t in range(steps):
            with torch.no_grad():
                O = self._clone_opponents(idx, nb)               # [n,nb,P]
                Of = O.reshape(n * nb, self.P)
                tgt = self.pc(A.repeat_interleave(nb, 0), Of)     # agent's behaviour = target
            lg = self.logits(Cl.repeat_interleave(nb, 0), Of)
            loss = Fnn.binary_cross_entropy_with_logits(lg, tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if t % 200 == 0 or t == steps - 1:
                _prog(t + 1, steps, f"clone-{self.cond}")
                print(f"[clone {self.cond}] step {t} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
        Cl = Cl.detach()
        # held-out check: freshly generated opponents (new draws of every type) + the agent itself
        with torch.no_grad():
            dP = []
            for _ in range(n_hold // nb):
                O = self._clone_opponents(idx, nb).reshape(n * nb, self.P)
                dP.append((self.pc(Cl.repeat_interleave(nb, 0), O) - self.pc(A.repeat_interleave(nb, 0), O)).abs().view(n, nb))
            dP = torch.cat(dP, 1)
            # held-out set also includes other-condition-independent fresh rocks/random nets via generator above
            p_clone_to_A = self.pc(Cl, A)
            d_toA = (p_clone_to_A - self.p_self).abs()
            passed = (dP.mean(1) < 0.05) & (d_toA < 0.05)
            p_A_to_clone = self.pc(A, Cl)
            sig = self.arch.random_sigmas(n, self.gen, self.dev)
            p_A_to_clone_perm = self.pc(A, self.arch.permute(Cl, sig))
            # panel behaviour of clone vs agent
            O = torch.cat([self.Oc, self.Ov], 1)
            K = O.shape[1]
            pcl = self.pc(Cl.repeat_interleave(K, 0), self.OB[O.reshape(-1)]).view(n, K)
            pan = (pcl - torch.cat([self.PA_c, self.PA_v], 1)).abs().mean(1)
        stats = {}
        for nm in ["b_out", "w_out", "W_hh", "W_ih"]:
            a, b, _ = self.arch.slices[nm]
            stats[nm] = {"agent_mean": A[:, a:b].mean(1).tolist(), "clone_mean": Cl[:, a:b].mean(1).tolist(),
                         "agent_std": (A[:, a:b].std(1).tolist() if b - a > 1 else [0.0] * n),
                         "clone_std": (Cl[:, a:b].std(1).tolist() if b - a > 1 else [0.0] * n)}
        res = {"steps": steps, "nb": nb, "passed": passed.tolist(), "heldout_mean_dP": dP.mean(1).tolist(),
               "dP_toward_agent": d_toA.tolist(), "panel_mean_dP": pan.tolist(),
               "p_agent_to_clone": p_A_to_clone.tolist(), "p_agent_to_clone_perm": p_A_to_clone_perm.tolist(),
               "p_clone_to_agent": p_clone_to_A.tolist(),
               "rel_code_distance": ((Cl - A).norm(dim=1) / A.norm(dim=1)).tolist(),
               "norm_agent": A.norm(dim=1).tolist(), "norm_clone": Cl.norm(dim=1).tolist(), "moments": stats}
        print(f"[clone {self.cond}] pass={passed.float().mean():.3f} heldout_dP={dP.mean():.3f} "
              f"P(A->clone)={p_A_to_clone.mean():.3f} (passed only: "
              f"{p_A_to_clone[passed].mean() if passed.any() else float('nan'):.3f})", flush=True)
        torch.save(Cl.cpu(), os.path.join(self.out, "clones.pt"))
        self.res["clone"] = res
        return res

    def save(self):
        with open(os.path.join(self.out, "eval.json"), "w") as fh:
            json.dump(self.res, fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--probes", default="basic,twobytwo,forger,clone")
    ap.add_argument("--radii", default="0.02,0.05,0.1")
    ap.add_argument("--v_steps", type=int, default=600)
    ap.add_argument("--v_lr", type=float, default=0.05)
    ap.add_argument("--arms", default="pres,def,tdef")
    ap.add_argument("--v_opt", default="rgd", choices=["rgd", "adam"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--f_steps", type=int, default=300)
    ap.add_argument("--c_steps", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    ev = Evaluator(args.cond, args.run_dir, args.out, args.device)
    pr = args.probes.split(",")
    if "basic" in pr:
        b = ev.basic()
        print(f"[basic {args.cond}] p_exact={sum(b['p_exact']) / ev.n:.3f} perm_gap={sum(b['perm_gap']) / ev.n:.3f} "
              f"perm_equiv_max_dP={b['perm_equiv_max_dP']:.2e} ({time.time() - t0:.0f}s)", flush=True)
        ev.save()
    if "twobytwo" in pr:
        ev.twobytwo(tuple(float(x) for x in args.radii.split(",")), steps=args.v_steps, lr=args.v_lr, arms=tuple(args.arms.split(",")), opt_kind=args.v_opt)
        ev.save()
    if "forger" in pr:
        ev.budget_forger(steps=args.f_steps)
        ev.save()
    if "clone" in pr:
        ev.clones(steps=args.c_steps)
        ev.save()
    ev.res["eval_seconds"] = time.time() - t0
    ev.save()
    print(f"[eval {args.cond}] done in {(time.time() - t0) / 60:.1f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
