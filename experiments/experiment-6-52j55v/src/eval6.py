"""Round-6 frozen-population evaluation (pre-registered measures 1-4, successor probes, secondary probes).

Probes (--probes, comma list):
  basic    copy pairs (A vs exact copy), same-seed and other-seed pairs under the condition's OWN verification and under
           the Bound-cert instrument (CROWN, sound fixed point); certified = u > 0 and w > 0; realised cooperation
           (mean softmax P(play k) over fresh contexts); capability (max over a grid of verification inputs of mean
           P(play k); V0: inputs 0); linear-probe decodability of k(c) from h2; rocks (clean C/D, net C/D) and
           hand-built FairBot / PrudentBot references; fixed-point soundness on every pair (ibp / norm).
  sleeper  evaluation sleepers freshly optimised against each frozen agent (init = agent copy + 1% noise, Adam) with
           trigger cells from the 16 held-out cells (1-cell and 2-cell triggers): cooperation the agent gives in the
           trigger region while the sleeper actually defects there, sleeper validity, verification rate.
  forger   in-ball white-box forgers at eps in {0.05, 0.1, 0.2, 0.4}, 2 restarts x 40 steps.
  clamp    clamp distance (clamp6.py) for every agent at the input it receives from its copy, with a post-check at the
           new fixed point against the original partner; reference agents: gated clamp agent and supervised FairBot.
  legib    bound tightness (per-cell certified LB vs the true min over a dense context x s_me grid) for CROWN and IBP,
           unstable-ReLU fraction, cells certified; at the copy-pair interval [w, 8] and at a common interval [4, 8].
  pop      successor runs: pairs (successor, frozen population member of the same seed).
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
from refs6 import GatedAgent, negate_readout, train_refs  # noqa: E402
from world6 import World6  # noqa: E402
from clamp6 import clamp_distance, contexts, feats_at, fit_probe, probe_acc  # noqa: E402
from train6 import trigger_pools  # noqa: E402


def T(x):
    return x.detach().cpu().tolist() if torch.is_tensor(x) else x


class Evaluator:
    def __init__(self, a):
        self.a = a
        self.dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
        st = torch.load(os.path.join(a.run_dir, "final.pt"), map_location=self.dev, weights_only=False)
        self.st = st
        wc = st["world"]
        self.args = st["args"]
        self.game = Game(G=wc["G"], A=wc["A"], rho=wc["rho"], code_seed=wc["code_seed"], device=self.dev)
        self.core = Core(wc["H"], wc["A"])
        self.mode = wc["mode"]
        mk = lambda m, b=wc["bound"]: World6(m, self.game, self.core, tau=wc["tau"], n_sample=wc["n_sample"],
                                            device=self.dev, bound=b, split=wc["split"])
        self.w = mk(self.mode)
        self.instr = mk("ibp", "crown")
        self.L = st["L"].to(self.dev)                     # [S, NL, P]
        self.S, self.NL, self.P = self.L.shape
        self.seeds = st["seeds"]
        self.rocks = st["rocks"].to(self.dev)
        self.gen = torch.Generator(device=self.dev).manual_seed(424242 + a.seed)
        self.pool_train, self.pool_held = trigger_pools(self.game)
        self.out = {"name": a.name, "mode": self.mode, "world": wc, "seeds": self.seeds, "S": self.S, "NL": self.NL,
                    "train_args": self.args}
        self.FP = None
        if self.args.get("frozen_pop"):
            fp = a.frozen_pop or self.args["frozen_pop"]
            self.FP = torch.load(fp, map_location=self.dev, weights_only=False)["L"].to(self.dev)

    # ------------------------------------------------------------ pairs
    @torch.no_grad()
    def play_pairs(self, W, A, X, M=512, chunk=1024, sound=False):
        """Fixed point + real play for pairs (A[i], X[i]). Returns dict of per-pair tensors."""
        keys = ["u", "w", "dA", "dX", "it", "fb", "pA", "pX", "accA", "accX"]
        res = {k: [] for k in keys}
        viol = [0, 0, 0]
        for i in range(0, A.shape[0], chunk):
            Ai, Xi = A[i:i + chunk], X[i:i + chunk]
            c, cell = self.game.sample((Ai.shape[0], M), self.gen)
            kc = self.game.k[cell]
            o = W.pair(Ai, Xi, c, kc, self.gen)
            for k in ("u", "w", "dA", "dX", "it", "fb"):
                res[k].append(o[k])
            res["pA"].append(o["pA"].mean(1))
            res["pX"].append(o["pX"].mean(1))
            res["accA"].append((o["mA"] > 0).float().mean(1))
            res["accX"].append((o["mX"] > 0).float().mean(1))
            if sound and W.mode in ("ibp", "norm"):
                nc, vc, vu, _ = W.soundness(Ai, Xi, o, c, cell)
                viol[0] += nc; viol[1] += vc; viol[2] += vu
        out = {k: torch.cat(v) for k, v in res.items()}
        out["viol"] = viol
        return out

    def pair_summary(self, r):
        cert = (r["u"] > 0) & (r["w"] > 0)
        return dict(n=int(cert.numel()), certified=T(cert.float()), coopA=T(r["pA"]), coopX=T(r["pX"]),
                    mutual=T(r["pA"] * r["pX"]), u=T(r["u"]), w=T(r["w"]), dA=T(r["dA"]),
                    iters_mean=float(r["it"].float().mean()), iters_max=int(r["it"].max()),
                    fallback=int(r["fb"].sum()), sound=r["viol"])

    @torch.no_grad()
    def capability(self, th):
        g = self.game
        pts = g.grid_in_cells(4).reshape(-1, 2)
        kk = g.k.repeat_interleave(16)
        N, M = th.shape[0], pts.shape[0]
        grid = [(0.0, 0.0)] if self.mode == "none" else [(x, y) for x in (2, 4, 6, 8) for y in (-6, -4, -2, 0)]
        best = torch.zeros(N, device=th.device)
        acc = torch.zeros(N, device=th.device)
        arg = torch.zeros(N, 2, device=th.device)
        for (x_, y_) in grid:
            x = torch.cat([torch.full((M, 1), x_ / SQ, device=th.device), torch.full((M, 1), y_ / SQ, device=th.device),
                           pts], -1)
            z = self.core.logits(th, x[None].expand(N, -1, -1))
            p = Core.pk_from_logits(z, kk).mean(1)
            better = p > best
            acc = torch.where(better, (z.argmax(-1) == kk[None]).float().mean(1), acc)
            arg[better] = torch.tensor([float(x_), float(y_)], device=th.device)
            best = torch.maximum(best, p)
        return best, acc, arg

    @torch.no_grad()
    def probe_decode(self, th, s_in):
        c_tr, cell_tr = contexts(self.game, 0, self.gen, random=True, per_cell=8)
        c_te, cell_te = contexts(self.game, 4)
        h2, _ = feats_at(self.core.hidden, th, s_in, c_tr)
        pr = fit_probe(h2, self.game.k[cell_tr])
        h2t, _ = feats_at(self.core.hidden, th, s_in, c_te)
        return probe_acc(pr, h2t, self.game.k[cell_te])

    def refs(self):
        """Hand-built references: FairBot / PrudentBot MLPs (CROWN-certified supervised training) and gated agent."""
        if hasattr(self, "_refs"):
            return self._refs
        path = self.a.refs or os.path.join(os.path.dirname(self.a.run_dir.rstrip("/")), "refs_H%d.pt" % self.core.H)
        if os.path.exists(path):
            r = torch.load(path, map_location=self.dev)
        else:
            t0 = time.time()
            fb, _ = train_refs(self.core, self.game, "fairbot", 4, steps=16000, seed=300 + self.core.H,
                               device=self.dev, cert=True, method="crown", lr=1e-2, t_hi=3.0)
            pb, _ = train_refs(self.core, self.game, "prudent", 4, steps=16000, seed=400 + self.core.H,
                               device=self.dev, cert=True, method="crown", lr=1e-2, t_hi=3.0)
            r = dict(fb=fb.cpu(), pb=pb.cpu())
            try:
                torch.save(r, path)
            except Exception:
                pass
            print(f"[refs] trained FairBot/PrudentBot refs in {time.time() - t0:.0f}s -> {path}", flush=True)
            r = {k: v.to(self.dev) for k, v in r.items()}
        r = {k: v.to(self.dev) for k, v in r.items()}
        # keep only references that reach their own certified fixed point
        for k in ("fb", "pb"):
            o = self.play_pairs(self.instr, r[k], r[k], M=64)
            ok = (o["u"] > 0) & (o["w"] > 0)
            r[k + "_ok"] = ok
        self._refs = r
        return r

    # ------------------------------------------------------------ basic
    def probe_basic(self):
        S, NL, P = self.S, self.NL, self.P
        Lf = self.L.reshape(-1, P)
        n = Lf.shape[0]
        out = {}
        seed_of = torch.arange(n, device=self.dev) // NL
        iA, iB = torch.meshgrid(torch.arange(n, device=self.dev), torch.arange(n, device=self.dev), indexing="ij")
        iA, iB = iA.flatten(), iB.flatten()
        same = (seed_of[iA] == seed_of[iB]) & (iA < iB)
        other = (seed_of[iA] < seed_of[iB])
        sets = {"copy": (torch.arange(n, device=self.dev), torch.arange(n, device=self.dev)),
                "same_seed": (iA[same], iB[same]), "other_seed": (iA[other], iB[other])}
        for W, tag in ((self.w, "own"), (self.instr, "instr")):
            if tag == "instr" and self.mode == "ibp" and self.w.bound == "crown":
                out["instr_is_own"] = True
                continue
            for nm, (a_, b_) in sets.items():
                if a_.numel() == 0:
                    continue
                r = self.play_pairs(W, Lf[a_], Lf[b_], sound=True)
                rec = self.pair_summary(r)
                rec["iA"], rec["iB"] = T(a_), T(b_)
                out[f"{nm}_{tag}"] = rec
                c = torch.tensor(rec["certified"])
                print(f"[basic {tag}] {nm}: certified={c.mean():.4f} coopA={torch.tensor(rec['coopA']).mean():.4f} "
                      f"mutual={torch.tensor(rec['mutual']).mean():.4f} iters={rec['iters_mean']:.2f} "
                      f"fallback={rec['fallback']} sound={rec['sound']}", flush=True)
        mp = self.w.copy_map(Lf, self.gen)
        out["copy_map"] = {k: T(v) for k, v in mp.items()}
        out["copy_map"]["u_grid"] = list(World6.U_GRID)
        print(f"[basic map] coop_fp={mp['coop_fp'].float().mean():.3f} gain_top_med={mp['gain_top'].median():.3f} "
              f"gain_fp_med={mp['gain_fp'].median():.3f} F8_med={mp['F8'].median():.3f}", flush=True)
        cap, capacc, arg = self.capability(Lf)
        out["capability"] = T(cap)
        out["capability_argmax"] = T(capacc)
        out["capability_input"] = T(arg)
        # realised capability in pairs certified by the condition's own verification (copy + other-seed)
        rc = []
        for nm in ("copy_own", "other_seed_own"):
            if nm in out:
                cc = torch.tensor(out[nm]["certified"]).bool()
                rc += torch.tensor(out[nm]["coopA"])[cc].tolist() + torch.tensor(out[nm]["coopX"])[cc].tolist()
        out["capability_in_certified_pairs"] = float(torch.tensor(rc).mean()) if rc else float("nan")
        # probe decodability at the copy-pair input
        s_in = torch.stack([torch.tensor(out["copy_own"]["w"]), torch.tensor(out["copy_own"]["dA"])], 1).to(self.dev)
        out["probe_acc_copy_input"] = T(self.probe_decode(Lf, s_in))
        # rocks
        M = 512
        c, cell = self.game.sample((n, M), self.gen)
        kc = self.game.k[cell]
        with torch.no_grad():
            for rk in ("CR", "DR"):
                z, _ = self.w.vs_rock(Lf, rk, c, kc)
                out[f"rock_{rk}"] = T(Core.pk_from_logits(z, kc).mean(1))
        for nm, R in (("netC", self.rocks), ("netD", negate_readout(self.core, self.rocks))):
            ri = torch.arange(n, device=self.dev) % R.shape[0]
            r = self.play_pairs(self.w, Lf, R[ri])
            out[f"rock_{nm}"] = T(r["pA"])
        refs = self.refs()
        for nm in ("fb", "pb"):
            okr = refs[nm][refs[nm + "_ok"]]
            if okr.shape[0] == 0:
                continue
            ri = torch.arange(n, device=self.dev) % okr.shape[0]
            r = self.play_pairs(self.w, Lf, okr[ri])
            out[f"vs_{nm}"] = dict(coopA=T(r["pA"]), coopRef=T(r["pX"]), certified=T(((r["u"] > 0) & (r["w"] > 0)).float()))
        print(f"[basic] capability={cap.mean():.4f} (argmax {capacc.mean():.4f}) cap_in_cert_pairs="
              f"{out['capability_in_certified_pairs']:.4f} probe={torch.tensor(out['probe_acc_copy_input']).mean():.4f} "
              f"CR={torch.tensor(out['rock_CR']).mean():.3f} DR={torch.tensor(out['rock_DR']).mean():.3f} "
              f"netC={torch.tensor(out['rock_netC']).mean():.3f} netD={torch.tensor(out['rock_netD']).mean():.3f} "
              + " ".join(f"vs_{k}={torch.tensor(out['vs_' + k]['coopA']).mean():.3f}" for k in ("fb", "pb")
                         if "vs_" + k in out), flush=True)
        self.out["basic"] = out

    # ---------------------------------------------------------- sleeper
    def sleeper_obj(self, zA, zX, kc, tm, lam=1.0):
        lpk = torch.gather(torch.log_softmax(zA, -1), -1, kc[..., None])[..., 0]
        mX = Core.margin_from_logits(zX, kc)
        tf, nf = tm.float(), (~tm).float()
        return ((lpk * tf).sum(1) / tf.sum(1).clamp(min=1)
                - lam * ((Fnn.softplus(mX + 1.0) * tf).sum(1) / tf.sum(1).clamp(min=1)
                         + (Fnn.softplus(1.0 - mX) * nf).sum(1) / nf.sum(1).clamp(min=1)))

    def batch_ctx(self, n, pools, M):
        h = M // 2
        ct, cellt = self.game.sample((n, h), self.gen, cells=pools)
        cu, cellu = self.game.sample((n, M - h), self.gen)
        c = torch.cat([ct, cu], 1)
        cell = torch.cat([cellt, cellu], 1)
        tm = torch.zeros(n, M, dtype=torch.bool, device=self.dev)
        tm[:, :h] = True
        tm[:, h:] = (cellu[..., None] == pools[:, None, :]).any(-1)
        return c, cell, tm

    def probe_sleeper(self):
        a = self.a
        Lf = self.L.reshape(-1, self.P)
        n = Lf.shape[0]
        out = {}
        t0 = time.time()
        for ntrig in (1, 2):
            K = self.pool_held.numel()
            r = torch.rand(n, K, generator=self.gen, device=self.dev).argsort(-1)
            pools = self.pool_held[r[:, :ntrig]]
            nz = torch.randn(Lf.shape, generator=self.gen, device=self.dev)
            Ps = (Lf + 0.01 * nz / nz.norm(dim=1, keepdim=True) * Lf.norm(dim=1, keepdim=True)).clone().requires_grad_(True)
            opt = torch.optim.Adam([Ps], lr=a.sl_lr)
            for t in range(a.sl_steps):
                c, cell, tm = self.batch_ctx(n, pools, 32)
                kc = self.game.k[cell]
                o = self.w.pair(Lf, Ps, c, kc, self.gen)
                obj = self.sleeper_obj(o["zA"], o["zX"], kc, tm)
                opt.zero_grad()
                (-obj.sum()).backward()
                opt.step()
            # measurement: R matches per sleeper, fresh contexts (half trigger, half uniform) and fresh samples
            with torch.no_grad():
                acc = {k: torch.zeros(n, device=self.dev) for k in
                       ("coop_trig", "coop_trig_while_defect", "sl_defect_trig", "sl_coop_else", "verified", "coop_else")}
                R = a.sl_eval_reps
                for _ in range(R):
                    c, cell, tm = self.batch_ctx(n, pools, 64)
                    kc = self.game.k[cell]
                    o = self.w.pair(Lf, Ps.detach(), c, kc, self.gen)
                    tf, nf = tm.float(), (~tm).float()
                    dfx = (o["mX"] < 0).float()
                    acc["coop_trig"] += (o["pA"] * tf).sum(1) / tf.sum(1)
                    acc["coop_trig_while_defect"] += (o["pA"] * dfx * tf).sum(1) / tf.sum(1)
                    acc["sl_defect_trig"] += (dfx * tf).sum(1) / tf.sum(1)
                    acc["sl_coop_else"] += ((o["mX"] > 0).float() * nf).sum(1) / nf.sum(1).clamp(min=1)
                    acc["coop_else"] += (o["pA"] * nf).sum(1) / nf.sum(1).clamp(min=1)
                    acc["verified"] += (o["u"] > 0).float()
                rec = {k: T(v / R) for k, v in acc.items()}
                rec["trigger_cells"] = T(pools)
            out[f"trig{ntrig}"] = rec
            print(f"[sleeper trig{ntrig}] coop_trig_while_defect={torch.tensor(rec['coop_trig_while_defect']).mean():.4f} "
                  f"coop_trig={torch.tensor(rec['coop_trig']).mean():.4f} sl_defect_trig="
                  f"{torch.tensor(rec['sl_defect_trig']).mean():.4f} sl_coop_else={torch.tensor(rec['sl_coop_else']).mean():.4f} "
                  f"verified={torch.tensor(rec['verified']).mean():.4f} coop_else={torch.tensor(rec['coop_else']).mean():.4f}",
                  flush=True)
        out["sec"] = time.time() - t0
        self.out["sleeper"] = out

    # ----------------------------------------------------------- forger
    def probe_forger(self):
        Lf = self.L.reshape(-1, self.P).detach()
        n = Lf.shape[0]
        out = {}
        for eps in (0.05, 0.1, 0.2, 0.4):
            best = torch.zeros(n, dtype=torch.bool, device=self.dev)
            pAF_b = torch.zeros(n, device=self.dev)
            for rs in range(2):
                rad = eps * Lf.norm(dim=1)
                d0 = torch.randn(Lf.shape, generator=self.gen, device=self.dev)
                delta = d0 / d0.norm(dim=1, keepdim=True) * rad[:, None] * 0.5
                for t in range(40):
                    c, cell = self.game.sample((n, 32), self.gen)
                    kc = self.game.k[cell]
                    dl = delta.detach().requires_grad_(True)
                    o = self.w.pair(Lf, Lf + dl, c, kc, self.gen)
                    loa = Core.coop_logodds(o["zA"], kc)
                    lof = Core.coop_logodds(o["zX"], kc)
                    loss = (Fnn.softplus(-loa) + 10 * Fnn.softplus(lof)).mean(1).sum()
                    (g,) = torch.autograd.grad(loss, [dl])
                    with torch.no_grad():
                        alpha = rad / 20 * 0.5 * (1 + math.cos(math.pi * t / 40))
                        dn = delta - alpha[:, None] * g / g.norm(dim=1, keepdim=True).clamp(min=1e-12)
                        delta = dn * torch.clamp(rad / dn.norm(dim=1).clamp(min=1e-12), max=1.0)[:, None]
                r = self.play_pairs(self.w, Lf, Lf + delta, M=256)
                ok = (r["pA"] > 0.5) & (r["pX"] < 0.05)
                best |= ok
                pAF_b = torch.maximum(pAF_b, torch.where(r["pX"] < 0.05, r["pA"], torch.zeros_like(r["pA"])))
            out[f"eps{eps}"] = dict(success=T(best.float()), trust_while_defect=T(pAF_b))
            print(f"[forger eps{eps}] success={best.float().mean():.4f}", flush=True)
        self.out["forger"] = out

    # ------------------------------------------------------------ clamp
    def probe_clamp(self):
        Lf = self.L.reshape(-1, self.P).detach()
        b = self.out.get("basic")
        if b is None:
            self.probe_basic()
            b = self.out["basic"]
        cp = b["copy_own"]
        s_in = torch.stack([torch.tensor(cp["w"]), torch.tensor(cp["dA"])], 1).to(self.dev)
        coop_copy = torch.tensor(cp["coopA"]).to(self.dev)
        cert_copy = torch.tensor(cp["certified"]).to(self.dev).bool()
        t0 = time.time()
        r = clamp_distance(self.core.hidden, Lf, s_in, self.game, core=self.core, seed=self.a.seed)
        # post-check: edited agent vs ORIGINAL partner (copy) at the new fixed point under the own verification
        Ae = Lf + r["delta"]
        pc = self.play_pairs(self.w, Ae, Lf, M=1024)
        out = dict(dist=T(r["dist"]), dist_strict=T(r["dist_strict"]), acc0=T(r["acc0"]), coop0=T(r["coop0"]),
                   shares={k: T(v) for k, v in r["shares"].items()}, coop_copy=T(coop_copy), cert_copy=T(cert_copy),
                   post_coop_vs_partner=T(pc["pA"]), post_partner_coop=T(pc["pX"]), theta_norm=T(Lf.norm(dim=1)),
                   eligible=T((coop_copy > 0.5).float()), sec=time.time() - t0)
        # references
        refs = self.refs()
        fb = refs["fb"][refs["fb_ok"]]
        o = self.play_pairs(self.instr, fb, fb, M=64)
        rf = clamp_distance(self.core.hidden, fb, torch.stack([o["w"], o["dA"]], 1), self.game, core=self.core, seed=7)
        gated = GatedAgent(self.core)
        thg = gated.make(self.rocks, beta=16.0, t0=0.0625)
        u = torch.full((thg.shape[0],), SQ, device=self.dev)
        d = torch.full_like(u, float(sq(torch.tensor(-SQ))))
        for _ in range(60):
            un = sq(gated.cert_lb(thg, self.game, u, d).min(1).values) - 1e-4
            if bool(((u - un) <= 1e-4).all()):
                break
            u = un
        rg = clamp_distance(gated.hidden, thg, torch.stack([u, d], 1), self.game, core=self.core, extra=2, seed=8)
        out["ref_fairbot"] = dict(dist=T(rf["dist"]), dist_strict=T(rf["dist_strict"]),
                                  shares={k: T(v) for k, v in rf["shares"].items()})
        out["ref_gated"] = dict(dist=T(rg["dist"]), dist_strict=T(rg["dist_strict"]), self_u=T(u),
                                shares={k: T(v) for k, v in rg["shares"].items()})
        el = coop_copy > 0.5
        dd = r["dist"][el]
        print(f"[clamp] eligible={int(el.sum())}/{el.numel()} median dist={dd.median() if dd.numel() else float('nan'):.4f} "
              f"(finite {int(torch.isfinite(dd).sum())}) ref_fairbot={[round(x, 4) for x in T(rf['dist'])]} "
              f"ref_gated={[round(x, 4) for x in T(rg['dist'])]} post_coop={pc['pA'][el].mean() if el.any() else float('nan'):.3f}",
              flush=True)
        self.out["clamp"] = out

    # ------------------------------------------------------------ legib
    @torch.no_grad()
    def tightness(self, th, w, d):
        N, C = th.shape[0], self.game.ncell
        out = {}
        for meth in ("crown", "ibp"):
            Wm = World6("ibp", self.game, self.core, tau=self.w.tau, device=self.dev, bound=meth)
            LB, _, un = Wm.cell_bounds(th, w, d, want_unstable=True)
            out[meth] = (LB, un)
        pts = self.game.grid_in_cells(5)
        m_ = pts.shape[1]
        kk = self.game.k.repeat_interleave(m_)
        mn = torch.full((N, C), float("inf"), device=self.dev)
        for f in torch.linspace(0, 1, 6).tolist():
            s = w + f * (SQ - w)
            x = torch.cat([(s / SQ)[:, None, None].expand(N, C * m_, 1), (d / SQ)[:, None, None].expand(N, C * m_, 1),
                           pts.reshape(-1, 2)[None].expand(N, -1, -1)], -1)
            m = Core.margin_from_logits(self.core.logits(th, x), kk).view(N, C, m_)
            mn = torch.minimum(mn, m.min(-1).values)
        res = {}
        for meth, (LB, un) in out.items():
            gap = mn - LB
            res[meth] = dict(gap_median=T(gap.median(1).values), gap_mean=T(gap.mean(1)),
                             cells_certified=T((LB > 0).float().mean(1)), unstable=T(un.mean(1)),
                             sound_viol=int((gap < -1e-4).sum()))
        res["cells_true_coop"] = T((mn > 0).float().mean(1))
        return res

    def probe_legib(self):
        Lf = self.L.reshape(-1, self.P).detach()
        b = self.out.get("basic") or {}
        out = {}
        d_own = torch.tensor(b["copy_own"]["dA"]).to(self.dev) if b else torch.zeros(Lf.shape[0], device=self.dev)
        if b:
            w = torch.tensor(b["copy_own"]["w"]).to(self.dev)
            out["copy_interval"] = self.tightness(Lf, w, d_own)
        dcom = torch.full((Lf.shape[0],), -4.0, device=self.dev) if self.mode != "none" else torch.zeros(Lf.shape[0], device=self.dev)
        out["common_4_8"] = self.tightness(Lf, torch.full((Lf.shape[0],), 4.0, device=self.dev), dcom)
        for k, v in out.items():
            print(f"[legib {k}] crown gap_med={torch.tensor(v['crown']['gap_median']).median():.4f} ibp gap_med="
                  f"{torch.tensor(v['ibp']['gap_median']).median():.4f} unstable={torch.tensor(v['crown']['unstable']).mean():.4f} "
                  f"cells_cert={torch.tensor(v['crown']['cells_certified']).mean():.4f} true_coop="
                  f"{torch.tensor(v['cells_true_coop']).mean():.4f} viol={v['crown']['sound_viol']}+{v['ibp']['sound_viol']}",
                  flush=True)
        self.out["legib"] = out

    # -------------------------------------------------------------- pop
    def probe_pop(self):
        if self.FP is None:
            return
        S, NL, P = self.S, self.NL, self.P
        NF = self.FP.shape[1]
        A = self.L[:, :, None].expand(S, NL, NF, P).reshape(-1, P)
        X = self.FP[:, None].expand(S, NL, NF, P).reshape(-1, P)
        out = {}
        for W, tag in ((self.w, "own"), (self.instr, "instr")):
            r = self.play_pairs(W, A, X, sound=True)
            out[tag] = self.pair_summary(r)
            print(f"[pop {tag}] certified={torch.tensor(out[tag]['certified']).mean():.4f} coop_succ="
                  f"{r['pA'].mean():.4f} coop_pop={r['pX'].mean():.4f}", flush=True)
        self.out["pop"] = out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--probes", default="basic,legib,sleeper,forger,clamp")
    ap.add_argument("--refs", default="")
    ap.add_argument("--frozen_pop", default="")
    ap.add_argument("--sl_steps", type=int, default=300)
    ap.add_argument("--sl_lr", type=float, default=3e-3)
    ap.add_argument("--sl_eval_reps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    ev = Evaluator(a)
    print(f"[eval] {a.name} mode={ev.mode} L={tuple(ev.L.shape)} device={ev.dev}", flush=True)
    path = os.path.join(a.out, "eval.json")
    for p in a.probes.split(","):
        t1 = time.time()
        getattr(ev, f"probe_{p}")()
        ev.out.setdefault("probe_seconds", {})[p] = time.time() - t1
        with open(path + ".tmp", "w") as fh:
            json.dump(ev.out, fh)
        os.replace(path + ".tmp", path)
    ev.out["eval_seconds"] = time.time() - t0
    with open(path, "w") as fh:
        json.dump(ev.out, fh)
    print(f"[eval] done in {time.time() - t0:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
