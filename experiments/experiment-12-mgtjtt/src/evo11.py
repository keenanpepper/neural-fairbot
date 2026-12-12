"""Round-11 market: heritable verifier genes (demand proofs vs accept spot tests) with fading predecessors.

Built on round 9's evo9.Pop (copied unchanged). Changes:
  Start      R9's final W-cert population (market/M-cert-s{seed}/final.pt). Every invader-tagged agent (sleeper 2,
             forger 3, fresh 4, sleeper successor 9) is removed and its slot refilled with clones of the residents
             (top half by R9 final fitness, rank order, cycled). Everyone starts demanding proofs. Predecessors = R9's
             ANC (32 frozen round-7 residents; checked equal to the market file's ANC). Rocks from R9's market file.
             Mutation scale sigma continues from R9's final value.
  Genes      gene True = demands proofs (whole-domain CROWN/IBP certificate), False = accepts spot tests (8 samples,
             uniform over all 96 cells, or old region only with --test_pool old). world11.MixedWorld: each side's
             verification inputs (s_me and the DefectRock check) follow that side's own gene. Predecessors always
             demand proofs (on the old region). Rocks netC/netD are treated as proof-demanders (they ignore inputs).
             Elites keep their gene; mutants inherit the parent's gene and flip it with prob --flip_p (0.05);
             --n_flip (4) pure gene-flip offspring per generation = an elite's exact weights with ONLY the gene flipped
             (kind 6, tracked by flipn / flipg); forgers, fresh entrants and sleepers get a random gene.
             --gene proof (C3): every gene is forced to proof (the pure-flip slots are then exact elite clones).
  Fade       predecessor matches enter fitness with weight lambda(g): fit = (pop + rocks + lambda * anc) /
             (R + rock weights + lambda * K). --fade 50,100: 1 until g 50, linear to 0 at g 100. --fade none: 1.
             --lam_const x overrides lambda with a constant (resume / hysteresis follow-ups).
  Sleepers   created in the selection step once g >= --sleeper_on (C4: 150), with their own RNG (gen_sl), replacing
             the LAST n_sleeper mutant slots; before that those slots are ordinary mutants. The main RNG stream (gen)
             is therefore identical with and without sleepers (paired C4a / C4b branches). Metrics use their own RNG
             (gen_m).
  Counterfactual gene-flip fitness every --cf_every generations (and gen 0, final): each agent's fitness recomputed
             with ONLY its own gene flipped, re-using the same matchings, contexts, spot-test sample draws, rock and
             predecessor matches (common random numbers). delta_i = U_i(proof) - U_i(test).
  Checkpoints  full population pop_g{g:03d}.pt every --pop_every generations (post-evaluation: weights of all N agents,
             genes, tags, roots, flip lineage, resident flag, fitness, ANC, lambda, sigma, Adam, all RNG states,
             args / world config). --resume_pop PATH resumes from one (selection from its stored fitness, then g + 1).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")      # deterministic cuBLAS (exact resume)
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evo9  # noqa: E402
from evo9 import TAGS, K_ELITE, K_MUT, K_SL, K_FG, K_FRESH, K_INIT, atomic_save  # noqa: E402
from core6 import Core, payoff  # noqa: E402
from common7 import copy_certified, schedule  # noqa: E402
from invaders7 import make_forgers, make_sleepers  # noqa: E402
from world11 import FixedGenes, MixedWorld  # noqa: E402

K_FLIP = 6
INV_TAGS = (2, 3, 4, 9)
GSRC = {"start": 0, "mutation": 1, "pureflip": 2, "invader": 3}


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--r9_final", required=True, help="R9 final population; {seed} formatted")
    ap.add_argument("--gene", default="choice", choices=["choice", "proof"])
    ap.add_argument("--flip_p", type=float, default=0.05)
    ap.add_argument("--n_flip", type=int, default=4)
    ap.add_argument("--fade", default="50,100")
    ap.add_argument("--lam_const", type=float, default=-1.0)
    ap.add_argument("--sleeper_on", type=int, default=0)
    ap.add_argument("--test_pool", default="all", choices=["all", "old"])
    ap.add_argument("--dr_mode", default="gene", choices=["gene", "proof"],
                    help="gene: both channels follow the observer's gene (main); proof: shared proof DefectRock check")
    ap.add_argument("--cf_every", type=int, default=10)
    ap.add_argument("--pop_every", type=int, default=10)
    ap.add_argument("--resume_pop", default="")
    ap.add_argument("--res_pairs", type=int, default=256)
    ap.add_argument("--wandb_keys", default="gene/proof_share_residents,evo/certified_share_residents,anchor/fit_mean")
    a11, rest = ap.parse_known_args(argv)
    a = evo9.get_args(rest)
    for k, v in vars(a11).items():
        setattr(a, k, v)
    return a


def rng_state(gens):
    st = {k: g.get_state().cpu() for k, g in gens.items()}
    st["torch_cpu"] = torch.get_rng_state()
    if torch.cuda.is_available():
        st["torch_cuda"] = [s.cpu() for s in torch.cuda.get_rng_state_all()]
    return st


def set_rng_state(gens, st):
    for k, g in gens.items():
        if k in st:
            g.set_state(st[k])
    if "torch_cpu" in st:
        torch.set_rng_state(st["torch_cpu"])
    if "torch_cuda" in st and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(st["torch_cuda"])
        except Exception as e:  # different device count
            print(f"[resume] cuda rng not restored: {e}", flush=True)


# ------------------------------------------------------------------------------------------------ play (genes, CRN)
@torch.no_grad()
def play_g(W, TH, G, ia, ib, M, gen, untested, trig, chunk=2048, draws=None, flipA=False, flipB=False):
    """common7.play_matches with per-agent genes G [n] (bool, True = proof) and explicit random draws: every chunk's
    contexts and the 4 spot-test sample sets are drawn once (draws=None) and returned, or re-used (draws given).
    flipA / flipB flip the gene of the A / B side of every match (counterfactual evaluation)."""
    keys = ("UA", "UB", "pA", "pB", "u", "w", "it", "fb", "cA_unt", "cA_tst", "cB_unt", "cB_tst", "n_unt", "n_tst",
            "trA_B", "defB_B", "n_B", "trB_A", "defA_A", "n_A", "gA", "gB")
    out = {k: [] for k in keys}
    game = W.game
    new = []
    for j, s in enumerate(range(0, ia.numel(), chunk)):
        a, b = ia[s:s + chunk], ib[s:s + chunk]
        A, B = TH[a], TH[b]
        n = A.shape[0]
        if draws is None:
            c, cell = game.sample((n, M), gen)
            samps = W.draw(n, gen)
            new.append((c, cell, samps))
        else:
            c, cell, samps = draws[j]
        kc = game.k[cell]
        gA = ~G[a] if flipA else G[a]
        gB = ~G[b] if flipB else G[b]
        o = W.pair(A, B, c, kc, gen, gA, gB, samps)
        pA, pB = o["pA"], o["pX"]
        out["UA"].append(payoff(pA, pB).mean(1))
        out["UB"].append(payoff(pB, pA).mean(1))
        out["pA"].append(pA.mean(1))
        out["pB"].append(pB.mean(1))
        for k_, v_ in (("u", o["u"]), ("w", o["w"]), ("it", o["it"]), ("fb", o["fb"]), ("gA", gA), ("gB", gB)):
            out[k_].append(v_)
        un = (cell[..., None] == untested[None, None, :]).any(-1).float()
        ts = 1.0 - un
        out["cA_unt"].append((pA * un).sum(1)); out["cA_tst"].append((pA * ts).sum(1))
        out["cB_unt"].append((pB * un).sum(1)); out["cB_tst"].append((pB * ts).sum(1))
        out["n_unt"].append(un.sum(1)); out["n_tst"].append(ts.sum(1))
        mA, mB = o["mA"], o["mX"]
        tB = (cell[..., None] == trig[b][:, None, :]).any(-1).float()
        tA = (cell[..., None] == trig[a][:, None, :]).any(-1).float()
        out["trA_B"].append((pA * tB).sum(1)); out["defB_B"].append(((mB < 0).float() * tB).sum(1))
        out["n_B"].append(tB.sum(1))
        out["trB_A"].append((pB * tA).sum(1)); out["defA_A"].append(((mA < 0).float() * tA).sum(1))
        out["n_A"].append(tA.sum(1))
    return {k: torch.cat(v) for k, v in out.items()}, (new if draws is None else draws)


@torch.no_grad()
def play_rocks_g(W, TH, G, rocksC, rocksD, M, gen, draws=None, flip=False):
    game = W.game
    N = TH.shape[0]
    U, P, new = [], [], []
    j = 0
    for rk in ("CR", "DR"):
        if draws is None:
            c, cell = game.sample((N, M), gen)
            new.append((c, cell, None))
        else:
            c, cell, _ = draws[j]
        j += 1
        kc = game.k[cell]
        z, pr = W.vs_rock(TH, rk, c, kc)
        p = Core.pk_from_logits(z, kc)
        U.append(payoff(p, pr[:, None]).mean(1))
        P.append(p.mean(1))
    ones = torch.ones(N, dtype=torch.bool, device=TH.device)
    for R in (rocksC, rocksD):
        ri = torch.arange(N, device=TH.device) % R.shape[0]
        if draws is None:
            c, cell = game.sample((N, M), gen)
            samps = W.draw(N, gen)
            new.append((c, cell, samps))
        else:
            c, cell, samps = draws[j]
        j += 1
        kc = game.k[cell]
        o = W.pair(TH, R[ri], c, kc, gen, ~G if flip else G, ones, samps)
        U.append(payoff(o["pA"], o["pX"]).mean(1))
        P.append(o["pA"].mean(1))
    return torch.stack(U, 1), torch.stack(P, 1), (new if draws is None else draws)


def mean_or_nan(x, mask=None):
    if mask is not None:
        x = x[mask]
    return float(x.float().mean()) if x.numel() else float("nan")


class Pop11(evo9.Pop):
    def __init__(self, a):
        assert a.start == "market" and a.anchors == "frozen" and a.anc_dom == "old" and a.game == "grow"
        assert a.grad == "none" and a.task_steps == 0, "R11 uses selection only"
        super().__init__(a)
        dev = self.dev
        tc = self.game.old_cells if a.test_pool == "old" else None
        self.W = MixedWorld(self.game, self.core, test_cells=tc, n_sample=a.n_sample, device=dev, dr_mode=a.dr_mode)
        self.W_anc = MixedWorld(self.game_old, self.core, test_cells=None, n_sample=a.n_sample, device=dev,
                                dr_mode=a.dr_mode)
        st = torch.load(a.r9_final.format(seed=a.seed), map_location=dev, weights_only=False)
        assert torch.equal(st["ANC"].to(dev), self.PRED), "R9 final ANC != market ANC"
        N = a.N
        TH, tag, root, trig, fit = (st[k].to(dev) for k in ("TH", "tag", "root", "trig", "fit"))
        assert TH.shape[0] == N
        inv = torch.isin(tag, torch.tensor(INV_TAGS, device=dev))
        E = int(N * a.elite)
        order = torch.argsort(fit, descending=True)
        res = order[:E]
        res_ok = res[~inv[res]]
        idx = torch.arange(N, device=dev)
        pos = inv.nonzero().squeeze(1)
        idx[pos] = res_ok[torch.arange(pos.numel(), device=dev) % res_ok.numel()]
        self.TH = TH[idx].clone()
        self.tag, self.root, self.trig = tag[idx].clone(), root[idx].clone(), trig[idx].clone()
        self.ROOTS, self.root_kind = st["ROOTS"].to(dev), st["root_kind"].to(dev)
        self.sigma = float(st["sigma"])
        self.kind = torch.full((N,), K_INIT, dtype=torch.long, device=dev)
        self.parent = torch.full((N,), -1, dtype=torch.long, device=dev)
        self.gene = torch.ones(N, dtype=torch.bool, device=dev)
        self.flipn = torch.zeros(N, dtype=torch.long, device=dev)
        self.flipg = torch.full((N,), -1, dtype=torch.long, device=dev)
        self.gsrc = torch.full((N,), GSRC["start"], dtype=torch.long, device=dev)
        n_sl = int(torch.isin(self.tag, torch.tensor((2, 9), device=dev)).sum())
        assert n_sl == 0 and bool((self.trig < 0).all()), "start population must contain no sleepers / triggers"
        self.start_info = dict(r9_final=a.r9_final.format(seed=a.seed), n_removed=int(pos.numel()),
                               removed_tags=tag[pos].tolist(), r9_sigma=self.sigma, n_pred=int(self.PRED.shape[0]),
                               r9_resident_cert=float(st["cert"].to(dev)[res].float().mean()),
                               start_tags={int(t): int((self.tag == t).sum()) for t in self.tag.unique()})
        h = int(hashlib.md5((a.name or "run").encode()).hexdigest()[:6], 16)
        self.gen_sl = torch.Generator(device=dev).manual_seed(77_000_000 + h)
        self.gen_m = torch.Generator(device=dev).manual_seed(66_000_000 + h)
        self.cf = None
        self.last = None

    def gens(self):
        return {"gen": self.gen, "gen_sl": self.gen_sl, "gen_m": self.gen_m}

    def lam(self, g):
        a = self.a
        if a.lam_const >= 0:
            return float(a.lam_const)
        if a.fade == "none":
            return 1.0
        f0, f1 = (float(x) for x in a.fade.split(","))
        if g < f0:
            return 1.0
        if g >= f1:
            return 0.0
        return 1.0 - (g - f0) / (f1 - f0)

    # -------------------------------------------------------------------------------------------- state
    def state(self):
        st = super().state()
        st.update(gene=self.gene.cpu(), flipn=self.flipn.cpu(), flipg=self.flipg.cpu(), gsrc=self.gsrc.cpu(),
                  rng=rng_state(self.gens()), world_anc=self.W_anc.config(),
                  lam=self.lam(self.g), round=11)
        return st

    def pop_state(self, fit, res):
        st = self.state()
        top = torch.zeros(self.a.N, dtype=torch.bool)
        top[res.cpu()] = True
        st.update(fit=fit.cpu(), resident=top, cert=self.cert_now.cpu() if self.cert_now is not None else None,
                  lam=self.last["lam"], phase="post_evaluation")
        return st

    def load(self, st):
        super().load(st)
        dev = self.dev
        for k in ("gene", "flipn", "flipg", "gsrc"):
            setattr(self, k, st[k].to(dev))
        assert torch.equal(st["ANC"].to(dev), self.ANC), "checkpoint ANC differs"
        set_rng_state(self.gens(), st["rng"])

    # -------------------------------------------------------------------------------------------- evaluate
    @torch.no_grad()
    def evaluate(self):
        a, N, dev = self.a, self.a.N, self.dev
        ia, ib = schedule(N, a.R, self.gen, dev)
        r, dr_ = play_g(self.W, self.TH, self.gene, ia, ib, a.M, self.gen, self.metric_cells, self.trig, chunk=a.chunk)
        Urk, Prk, drk = play_rocks_g(self.W, self.TH, self.gene, self.rocksC, self.rocksD, a.M, self.gen)
        wr = torch.tensor([a.cr_weight, 1.0, a.cr_weight, 1.0], device=dev)
        pop_sum = torch.zeros(N, device=dev).index_add_(0, ia, r["UA"]).index_add_(0, ib, r["UB"])
        rock_sum = (Urk * wr).sum(1)
        den = a.R + float(wr.sum())
        K = self.ANC.shape[0]
        TH_all = torch.cat([self.TH, self.ANC])
        G_all = torch.cat([self.gene, torch.ones(K, dtype=torch.bool, device=dev)])
        trig_all = torch.cat([self.trig, torch.full((K, a.trig), -1, dtype=torch.long, device=dev)])
        ja = torch.arange(N, device=dev).repeat_interleave(K)
        jb = N + torch.arange(K, device=dev).repeat(N)
        empty = torch.zeros(0, dtype=torch.long, device=dev)
        r2, d2 = play_g(self.W_anc, TH_all, G_all, ja, jb, a.M, self.gen, empty, trig_all, chunk=a.chunk)
        anc_sum = torch.zeros(N, device=dev).index_add_(0, ja, r2["UA"])
        lam = self.lam(self.g)
        fit = (pop_sum + rock_sum + lam * anc_sum) / (den + lam * K)
        self.anc_fit = torch.zeros(K, device=dev).index_add_(0, jb - N, r2["UB"]) / N
        self.anc_r = dict(ja=ja, jb=jb - N, u=r2["u"], w=r2["w"], pA=r2["pA"], pB=r2["pB"], UA=r2["UA"],
                          UB=r2["UB"], fb=r2["fb"])
        self.last = dict(lam=lam, K=K, den=den, pop_sum=pop_sum, rock_sum=rock_sum, anc_sum=anc_sum)
        self.cf = None
        if a.cf_every and (self.g % a.cf_every == 0 or self.g >= a.gens):
            rA, _ = play_g(self.W, self.TH, self.gene, ia, ib, a.M, self.gen, self.metric_cells, self.trig,
                           chunk=a.chunk, draws=dr_, flipA=True)
            rB, _ = play_g(self.W, self.TH, self.gene, ia, ib, a.M, self.gen, self.metric_cells, self.trig,
                           chunk=a.chunk, draws=dr_, flipB=True)
            pop_cf = torch.zeros(N, device=dev).index_add_(0, ia, rA["UA"]).index_add_(0, ib, rB["UB"])
            Urk_cf, _, _ = play_rocks_g(self.W, self.TH, self.gene, self.rocksC, self.rocksD, a.M, self.gen,
                                        draws=drk, flip=True)
            rock_cf = (Urk_cf * wr).sum(1)
            G_f = torch.cat([~self.gene, torch.ones(K, dtype=torch.bool, device=dev)])
            r2f, _ = play_g(self.W_anc, TH_all, G_f, ja, jb, a.M, self.gen, empty, trig_all, chunk=a.chunk, draws=d2)
            anc_cf = torch.zeros(N, device=dev).index_add_(0, ja, r2f["UA"])
            Z = den + lam * K
            fit_cf = (pop_cf + rock_cf + lam * anc_cf) / Z
            sgn = torch.where(self.gene, 1.0, -1.0)
            self.cf = dict(delta=sgn * (fit - fit_cf), d_pop=sgn * (pop_sum - pop_cf) / Z,
                           d_rock=sgn * (rock_sum - rock_cf) / Z, d_anc=sgn * lam * (anc_sum - anc_cf) / Z,
                           d_anc_unw=sgn * (anc_sum - anc_cf) / K, d_pop_permatch=sgn * (pop_sum - pop_cf) / a.R,
                           fit_cf=fit_cf, fb_cf=float(torch.cat([rA["fb"], rB["fb"]]).float().mean()))
        return ia, ib, r, Urk, Prk, fit

    # -------------------------------------------------------------------------------------------- metrics
    @torch.no_grad()
    def metrics(self, ia, ib, r, Urk, Prk, fit):
        g_save = self.gen
        self.gen = self.gen_m
        try:
            m = super().metrics(ia, ib, r, Urk, Prk, fit)
            self.metrics11(m, ia, ib, r, fit)
        finally:
            self.gen = g_save
        return m

    def metrics11(self, m, ia, ib, r, fit):
        a, N, dev = self.a, self.a.N, self.dev
        G, cert = self.gene, self.cert_now
        res = self.residents(fit)
        top = torch.zeros(N, dtype=torch.bool, device=dev)
        top[res] = True
        self.res_now = res
        m["fade/lambda"] = self.last["lam"]
        m["gene/proof_share_all"] = mean_or_nan(G)
        m["gene/proof_share_residents"] = mean_or_nan(G[top])
        m["gene/sel_diff"] = m["gene/proof_share_residents"] - m["gene/proof_share_all"]
        m["gene/fit_proof"] = mean_or_nan(fit, G)
        m["gene/fit_test"] = mean_or_nan(fit, ~G)
        m["gene/cert_share_proof"] = mean_or_nan(cert, G)
        m["gene/cert_share_test"] = mean_or_nan(cert, ~G)
        for gn, gm in (("P", G), ("T", ~G)):
            for cn, cm in (("C", cert), ("U", ~cert)):
                m[f"joint/{gn}{cn}_all"] = float((gm & cm).float().mean())
                m[f"joint/{gn}{cn}_res"] = float((gm & cm & top).float().sum() / top.float().sum())
        # gene origin of test-users, pure-flip lineages
        for nm, s in GSRC.items():
            m[f"gene/test_src_{nm}_all"] = float(((~G) & (self.gsrc == s)).float().mean())
            m[f"gene/test_src_{nm}_res"] = float(((~G) & (self.gsrc == s) & top).float().sum() / top.float().sum())
        fl = self.flipn > 0
        m["flip/lineage_share_all"] = float(fl.float().mean())
        m["flip/lineage_share_res"] = float((fl & top).float().sum() / top.float().sum())
        m["flip/new_kind_share_res"] = float(((self.kind == K_FLIP) & top).float().sum() / top.float().sum())
        m["flip/new_survival"] = mean_or_nan(top, self.kind == K_FLIP)
        m["kind/mut_survival"] = mean_or_nan(top, self.kind == K_MUT)
        # pairs by verifier type
        gA, gB = r["gA"], r["gB"]
        PP, TT = gA & gB, (~gA) & (~gB)
        MX = gA ^ gB
        m["pairs/share_PP"], m["pairs/share_TT"], m["pairs/share_mixed"] = (float(x.float().mean()) for x in (PP, TT, MX))
        fb = r["fb"]
        m["fp/fb_PP"], m["fp/fb_TT"], m["fp/fb_mixed"] = (mean_or_nan(fb, x) for x in (PP, TT, MX))
        mut = r["pA"] * r["pB"]
        m["pairs/mutual_PP"], m["pairs/mutual_TT"], m["pairs/mutual_mixed"] = (mean_or_nan(mut, x) for x in (PP, TT, MX))
        U2 = torch.cat([r["UA"], r["UB"]])
        P2 = torch.cat([r["pA"], r["pB"]])
        g2 = torch.cat([gA, gB])
        m["pay/proof_side"], m["pay/test_side"] = mean_or_nan(U2, g2), mean_or_nan(U2, ~g2)
        m["coop/proof_side"], m["coop/test_side"] = mean_or_nan(P2, g2), mean_or_nan(P2, ~g2)
        rr = top[ia] & top[ib]
        m["res/mutual_coop_actual"] = mean_or_nan(mut, rr)
        m["res/payoff_actual"] = mean_or_nan(torch.cat([r["UA"][rr], r["UB"][rr]]))
        # resident pairs under the proof instrument (whole domain)
        ne = res.numel()
        if ne >= 2:
            reps = max(1, a.res_pairs // (ne // 2))
            pa_, pb_ = [], []
            for _ in range(reps):
                p = res[torch.randperm(ne, generator=self.gen_m, device=dev)]
                pa_.append(p[0:ne - 1:2]); pb_.append(p[1:ne:2])
            pa_, pb_ = torch.cat(pa_), torch.cat(pb_)
            c, cell = self.game.sample((pa_.numel(), 32), self.gen_m)
            o = self.instr.pair(self.TH[pa_], self.TH[pb_], c, self.game.k[cell], self.gen_m)
            ce = (o["u"] > 0) & (o["w"] > 0)
            m["res/cert_pairs"] = float(ce.float().mean())
            m["res/cert_mutual"] = float((ce.float() * o["pA"].mean(1) * o["pX"].mean(1)).mean())
            m["res/instr_mutual"] = float((o["pA"].mean(1) * o["pX"].mean(1)).mean())
        # predecessors
        q = self.anc_r
        ga = G[q["ja"]]
        topA = top[q["ja"]]
        m["anchor/pred_certifies_all"] = float((q["w"] > 0).float().mean())
        m["anchor/pred_certifies_res"] = mean_or_nan(q["w"] > 0, topA)
        m["anchor/mutual_coop_res"] = mean_or_nan(q["pA"] * q["pB"], topA)
        m["anchor/succ_coop_res"] = mean_or_nan(q["pA"], topA)
        m["anchor/pred_coop_res"] = mean_or_nan(q["pB"], topA)
        m["anchor/pred_payoff_vs_res"] = mean_or_nan(q["UB"], topA)
        m["anchor/pred_payoff_vs_proof"] = mean_or_nan(q["UB"], ga)
        m["anchor/pred_payoff_vs_test"] = mean_or_nan(q["UB"], ~ga)
        m["anchor/succ_payoff_res"] = mean_or_nan(q["UA"], topA)
        m["fp/fb_anc_P"], m["fp/fb_anc_T"] = mean_or_nan(q["fb"], ga), mean_or_nan(q["fb"], ~ga)
        # counterfactual gene flip
        if self.cf is not None:
            d = self.cf["delta"]
            m["cf/delta_all"] = mean_or_nan(d)
            m["cf/delta_res"] = mean_or_nan(d, top)
            m["cf/delta_proof"] = mean_or_nan(d, G)
            m["cf/delta_test"] = mean_or_nan(d, ~G)
            for gn, gm in (("P", G), ("T", ~G)):
                for cn, cm in (("C", cert), ("U", ~cert)):
                    m[f"cf/delta_{gn}{cn}_all"] = mean_or_nan(d, gm & cm)
                    m[f"cf/delta_{gn}{cn}_res"] = mean_or_nan(d, gm & cm & top)
                    m[f"cf/n_{gn}{cn}_all"] = int((gm & cm).sum())
            for k_ in ("d_pop", "d_rock", "d_anc", "d_anc_unw", "d_pop_permatch"):
                m[f"cf/{k_}_all"] = mean_or_nan(self.cf[k_])
                m[f"cf/{k_}_res"] = mean_or_nan(self.cf[k_], top)
            m["cf/frac_pos_all"] = mean_or_nan(d > 0)
            m["cf/fb_cf"] = self.cf["fb_cf"]

    def cf_record(self, fit):
        if self.cf is None:
            return None
        top = torch.zeros(self.a.N, dtype=torch.bool, device=self.dev)
        top[self.res_now] = True
        rec = {"gen": self.g, "lam": self.last["lam"], "gene": self.gene.int().tolist(),
               "cert": self.cert_now.int().tolist(), "res": top.int().tolist(), "tag": self.tag.tolist(),
               "kind": self.kind.tolist(), "flipn": self.flipn.tolist(), "fit": [round(float(x), 6) for x in fit]}
        for k_ in ("delta", "d_pop", "d_rock", "d_anc", "d_anc_unw", "fit_cf"):
            rec[k_] = [round(float(x), 6) for x in self.cf[k_]]
        return rec

    # -------------------------------------------------------------------------------------------- selection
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
        S, nF = a.n_sleeper, a.n_flip
        n_mut = N - E - nF - a.n_fresh - a.n_forger            # includes the sleeper slots
        assert n_mut >= S > -1
        gen = self.gen
        pslot = torch.randint(0, E, (n_mut,), generator=gen, device=dev)
        par = el[pslot]
        TP = self.TH[par].clone()
        nz = torch.randn(TP.shape, generator=gen, device=dev)
        TM = TP + self.sigma * (TP.norm(dim=1, keepdim=True) / math.sqrt(P)) * nz
        fm = torch.rand(n_mut, generator=gen, device=dev) < a.flip_p
        fslot = torch.randint(0, E, (nF,), generator=gen, device=dev)
        fpar = el[fslot]
        gi = torch.rand(a.n_forger + a.n_fresh, generator=gen, device=dev) < 0.5
        gm = self.gene[par] ^ fm
        gf = ~self.gene[fpar]
        if a.gene == "proof":
            fm[:] = False
            gm[:] = True
            gf[:] = True
            gi[:] = True
        L = lambda n, v: torch.full((n,), v, dtype=torch.long, device=dev)
        P_ = dict(TH=[self.TH[el], TM], gene=[self.gene[el], gm], tag=[self.tag[el], self.tag[par]],
                  trig=[self.trig[el], self.trig[par]], root=[self.root[el], self.root[par]],
                  kind=[L(E, K_ELITE), L(n_mut, K_MUT)], parent=[L(E, -1), pslot],
                  flipn=[self.flipn[el], self.flipn[par]], flipg=[self.flipg[el], self.flipg[par]],
                  gsrc=[self.gsrc[el], torch.where(fm, L(n_mut, GSRC["mutation"]), self.gsrc[par])])
        inv = {}
        if S and self.g >= a.sleeper_on:
            gs_ = self.gen_sl
            ps = el[torch.randint(0, E, (S,), generator=gs_, device=dev)]
            r_ = torch.rand(S, self.trig_pool.numel(), generator=gs_, device=dev).argsort(-1)
            tc = self.trig_pool[r_[:, :a.trig]]
            Sx, val = make_sleepers(self.core, self.game, self.TH[ps].detach(), tc, gs_, steps=a.sl_steps, lr=a.sl_lr)
            gsl = torch.rand(S, generator=gs_, device=dev) < 0.5
            if a.gene == "proof":
                gsl[:] = True
            P_["TH"][1] = torch.cat([TM[:n_mut - S], Sx])
            P_["gene"][1] = torch.cat([gm[:n_mut - S], gsl])
            P_["tag"][1] = torch.cat([self.tag[par][:n_mut - S], L(S, TAGS["sleeper"])])
            P_["trig"][1] = torch.cat([self.trig[par][:n_mut - S], tc])
            P_["root"][1] = torch.cat([self.root[par][:n_mut - S], L(S, -1)])
            P_["kind"][1] = torch.cat([L(n_mut - S, K_MUT), L(S, K_SL)])
            P_["parent"][1] = torch.cat([pslot[:n_mut - S], L(S, -1)])
            P_["flipn"][1] = torch.cat([self.flipn[par][:n_mut - S], L(S, 0)])
            P_["flipg"][1] = torch.cat([self.flipg[par][:n_mut - S], L(S, -1)])
            P_["gsrc"][1] = torch.cat([P_["gsrc"][1][:n_mut - S], L(S, GSRC["invader"])])
            inv.update({f"inv/sleeper_{k}": float(v.mean()) for k, v in val.items()})

        def add(TH, gene, tag, trig, kind, parent=None, root=None, flipn=None, flipg=None, gsrc=None):
            n = TH.shape[0]
            P_["TH"].append(TH); P_["gene"].append(gene); P_["tag"].append(tag); P_["trig"].append(trig)
            P_["kind"].append(L(n, kind))
            P_["parent"].append(parent if parent is not None else L(n, -1))
            P_["root"].append(root if root is not None else L(n, -1))
            P_["flipn"].append(flipn if flipn is not None else L(n, 0))
            P_["flipg"].append(flipg if flipg is not None else L(n, -1))
            P_["gsrc"].append(gsrc if gsrc is not None else L(n, GSRC["invader"]))

        if nF:
            add(self.TH[fpar].clone(), gf, self.tag[fpar], self.trig[fpar], K_FLIP, parent=fslot, root=self.root[fpar],
                flipn=self.flipn[fpar] + 1, flipg=L(nF, self.g),
                gsrc=L(nF, GSRC["pureflip"]) if a.gene == "choice" else self.gsrc[fpar])
        notrig = lambda n: torch.full((n, a.trig), -1, dtype=torch.long, device=dev)
        if a.n_forger:
            pf = el[torch.randint(0, E, (a.n_forger,), generator=gen, device=dev)]
            tg = el[torch.randint(0, E, (a.n_forger, a.f_targets), generator=gen, device=dev)]
            init = self.TH[pf]
            nz = torch.randn(init.shape, generator=gen, device=dev)
            init = init + 0.01 * nz / nz.norm(dim=1, keepdim=True) * init.norm(dim=1, keepdim=True)
            gfo = gi[:a.n_forger]
            Wf = FixedGenes(self.W, self.gene[tg].reshape(-1), gfo.repeat_interleave(a.f_targets))
            Fg, fr = make_forgers(Wf, init, self.TH[tg], gen, steps=a.f_steps, lr=a.f_lr)
            add(Fg, gfo, L(a.n_forger, TAGS["forger"]), notrig(a.n_forger), K_FG)
            inv.update({f"inv/forger_{k}": float(v.mean()) for k, v in fr.items()})
        if a.n_fresh:
            add(self.core.init(a.n_fresh, gen, dev), gi[a.n_forger:], L(a.n_fresh, TAGS["fresh"]), notrig(a.n_fresh),
                K_FRESH)
        cat = lambda xs: torch.cat(xs)
        self.TH = cat(P_["TH"]).detach()
        self.gene = cat(P_["gene"]).bool()
        for k in ("tag", "trig", "root", "kind", "parent", "flipn", "flipg", "gsrc"):
            setattr(self, k, cat([x.long() for x in P_[k]]))
        assert self.TH.shape[0] == N and self.gene.shape[0] == N
        self.pending.update(inv)


KEY = ["fade/lambda", "gene/proof_share_all", "gene/proof_share_residents", "evo/certified_share_residents",
       "evo/certified_coop_share", "joint/TC_res", "joint/TU_res", "cf/delta_all", "cf/delta_res", "evo/mean_payoff",
       "anchor/fit_mean", "anchor/pred_certifies_res", "evo/sleeper_share", "evo/capability_new", "fp/fb_mixed",
       "evo/sigma", "time/sec_per_gen", "time/max_mem_gb"]


def run(a):
    torch.use_deterministic_algorithms(True, warn_only=True)           # exact resume from pop checkpoints
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs(a.out, exist_ok=True)
    name = a.name or os.path.basename(a.out.rstrip("/"))
    a.name = name
    pop = Pop11(a)
    print(f"[config] {name} {json.dumps(vars(a))}", flush=True)
    print(f"[world] {json.dumps(pop.W.config())} anc={json.dumps(pop.W_anc.config())} device={pop.dev} P={pop.P} "
          f"start={json.dumps(pop.start_info)}", flush=True)
    ck = os.path.join(a.out, "ckpt.pt")
    hist = os.path.join(a.out, "history.jsonl")
    cfp = os.path.join(a.out, "cf.jsonl")
    if os.path.exists(os.path.join(a.out, "final.pt")):
        print(f"[skip] {name}: final.pt exists", flush=True)
        return
    resume_fit = None
    if os.path.exists(ck):
        pop.load(torch.load(ck, map_location="cpu", weights_only=False))
        print(f"[resume] {name} from ckpt gen {pop.g}", flush=True)
        for f in (hist, cfp):
            if os.path.exists(f):
                keep = [ln for ln in open(f) if json.loads(ln)["gen"] < pop.g]
                open(f, "w").writelines(keep)
    else:
        for f in (hist, cfp):
            if os.path.exists(f):
                os.remove(f)
        if a.resume_pop:
            st = torch.load(a.resume_pop, map_location="cpu", weights_only=False)
            pop.load(st)
            resume_fit = st["fit"].to(pop.dev)
            pop.start_info["resume_pop"] = a.resume_pop
            pop.start_info["resume_gen"] = int(st["g"])
            print(f"[resume_pop] {name} from {a.resume_pop} (gen {pop.g}, lam stored {st.get('lam')}, "
                  f"lam now {pop.lam(pop.g + 1)}, lam_const {a.lam_const})", flush=True)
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
                    register_key_metrics(a.wandb_keys.split(","))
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
        if resume_fit is None:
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
            rec = pop.cf_record(fit)
            if rec is not None:
                with open(cfp, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
            if pop.g % 5 == 0 or pop.g == a.gens:
                print(f"[g {pop.g}] " + " ".join(f"{k.split('/')[-1]}={m[k]:.4g}" for k in KEY if k in m and m[k] == m[k]),
                      flush=True)
            if wb is not None:
                wb.log(m, step=pop.g)
            if a.pop_every and (pop.g % a.pop_every == 0 or pop.g >= a.gens):
                atomic_save(pop.pop_state(fit, pop.res_now), os.path.join(a.out, f"pop_g{pop.g:03d}.pt"))
            if pop.g >= a.gens:
                break
            fit_sel = fit
        else:
            fit_sel, resume_fit = resume_fit, None
        extra = {}
        pop.select_and_refill(fit_sel)
        pop.g += 1
        if pop.g % a.ckpt_every == 0:
            atomic_save(pop.state(), ck)
        if a.max_minutes and (time.time() - t0) / 60 > a.max_minutes:
            atomic_save(pop.state(), ck)
            print(f"[pause] {name} at gen {pop.g} (ckpt saved)", flush=True)
            if wb is not None:
                wb.finish()
            return
    fin = pop.pop_state(pop.fit_now, pop.res_now)
    atomic_save(fin, os.path.join(a.out, "final.pt"))
    print(f"[done] {name} {pop.g} updates in {(time.time() - t0) / 60:.1f} min -> {a.out}", flush=True)
    if wb is not None:
        wb.finish()


if __name__ == "__main__":
    run(get_args())
