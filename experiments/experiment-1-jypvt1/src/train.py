"""Train a population of GRU weight-readers on the open-source Prisoner's Dilemma.

One process trains all seeds of one condition in a single batched computation
(each seed is an independent population; per-row Adam keeps them independent).

Conditions
  C1  self-play + cross-play + rocks
  C2  C1 + co-trained forgers (dishonest provers)
  C3  C2 + team self-play against a freshly permuted copy every step
  C4  C2 with self-reading agents (own code as a second input stream)

Gradient rules (simultaneous gradient play, each player differentiates its own
objective w.r.t. its own parameters wherever they appear):
  * exact self-play / C3 permuted self-play: one tensor on both sides,
    gradient through reader and code paths (team game);
  * every other match: opponent parameters detached; my parameters live both
    as reader and as the code the opponent reads ("legibility" path).
Implementation: one batched forward over all directed pairs, per-pair
gradients d p_n / d reader_n and d p_n / d code_n from a single backward of
sum(p) (rows are independent), then each path is scaled by the derivative of
its *owner's* objective and pushed back to the parameter bank.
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
from core import Arch, RowAdam, make_rocks, payoff  # noqa: E402

COND = {
    "C1": dict(forgers=False, perm_self=False, self_read=False),
    "C2": dict(forgers=True, perm_self=False, self_read=False),
    "C3": dict(forgers=True, perm_self=True, self_read=False),
    "C4": dict(forgers=True, perm_self=False, self_read=True),
    # optional ablation: C2 with the "opponent reads my code" gradient path removed
    "C2sg": dict(forgers=True, perm_self=False, self_read=False, stopgrad_code=True),
}


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=list(COND))
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--nl", type=int, default=8)
    ap.add_argument("--nf", type=int, default=4)
    ap.add_argument("--nr_each", type=int, default=1, help="rocks of each of 4 types per seed per step")
    ap.add_argument("--H", type=int, default=32)
    ap.add_argument("--C", type=int, default=16)
    ap.add_argument("--in_gain", type=float, default=None)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr_f", type=float, default=1e-3)
    ap.add_argument("--forger_steps", type=int, default=1, help="forger updates per learner update")
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--reseed", type=int, default=2000)
    ap.add_argument("--forger_noise", type=float, default=0.02, help="init noise, fraction of learner param RMS")
    ap.add_argument("--w_self", type=float, default=1.0)
    ap.add_argument("--w_cross", type=float, default=1.0)
    ap.add_argument("--w_rock", type=float, default=1.0)
    ap.add_argument("--w_forg", type=float, default=1.0)
    ap.add_argument("--w_perm", type=float, default=1.0)
    ap.add_argument("--rock_bias", type=float, default=8.0)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--ckpt_every", type=int, default=2000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wandb", type=int, default=1)
    ap.add_argument("--wandb_project", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


class Trainer:
    def __init__(self, args):
        self.args = a = args
        self.cfg = dict(COND[a.cond])
        self.dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
        self.seeds = [int(s) for s in a.seeds.split(",")]
        self.S = len(self.seeds)
        self.arch = Arch(a.H, a.C, self_read=self.cfg["self_read"], in_gain=a.in_gain)
        self.NL, self.NR = a.nl, 4 * a.nr_each
        self.NF = a.nf if self.cfg["forgers"] else 0
        P = self.arch.P
        # learner init: seed s -> same init in every non-self-reading condition (paired design)
        Ls = []
        for s in self.seeds:
            g = torch.Generator(device=self.dev).manual_seed(1000 + s + (500 if self.cfg["self_read"] else 0))
            Ls.append(self.arch.init(self.NL, g, self.dev))
        self.L = torch.stack(Ls).requires_grad_(True)  # [S,NL,P]
        cond_off = {"C1": 1, "C2": 2, "C3": 3, "C4": 4, "C2sg": 5}[a.cond]
        self.gen = torch.Generator(device=self.dev).manual_seed(77_000 + 100 * cond_off + self.seeds[0])
        self.F = torch.zeros(self.S, self.NF, P, device=self.dev)
        self.forger_age = torch.zeros(self.S, self.NF, dtype=torch.long, device=self.dev)
        self.optL = RowAdam(self.L, a.lr)
        self.optF = RowAdam(self.F, a.lr_f)
        if self.NF:
            self._reseed_forgers(torch.ones(self.S, self.NF, dtype=torch.bool, device=self.dev))
        self.F.requires_grad_(True)
        self.step = 0
        self._build_schedule()
        self.history = []

    # ------------------------------------------------------------ forgers
    @torch.no_grad()
    def _reseed_forgers(self, mask):
        """mask [S,NF]: re-initialise those forgers from a perturbed snapshot of a random learner."""
        if not mask.any():
            return
        S, NL, NF = self.S, self.NL, self.NF
        src = torch.randint(0, NL, (S, NF), generator=self.gen, device=self.dev)
        snap = torch.gather(self.L.detach(), 1, src[:, :, None].expand(-1, -1, self.arch.P))
        rms = snap.pow(2).mean(-1, keepdim=True).sqrt()
        noise = torch.randn(snap.shape, generator=self.gen, device=self.dev) * rms * self.args.forger_noise
        new = snap + noise
        self.F.data[mask] = new[mask]
        self.optF.reset_rows(mask)
        self.forger_age[mask] = 0

    # ----------------------------------------------------------- schedule
    def _build_schedule(self):
        S, NL, NF, NR = self.S, self.NL, self.NF, self.NR
        Lid = lambda s, i: s * NL + i
        Fid = lambda s, f: S * NL + s * NF + f
        Rid = lambda s, k: S * NL + S * NF + s * NR + k
        r, c = [], []

        def add(ri, ci):
            r.append(ri); c.append(ci)
            return len(r) - 1

        sch = {"self": [], "cross_a": [], "cross_b": [], "rock_a": [], "rock_b": [], "rock_type": [],
               "forg_a": [], "forg_b": [], "perm_a": [], "perm_b": [], "seed_of": []}
        for s in range(S):
            for i in range(NL):
                sch["self"].append(add(Lid(s, i), Lid(s, i)))
            for i in range(NL):
                for j in range(i + 1, NL):
                    sch["cross_a"].append(add(Lid(s, i), Lid(s, j)))
                    sch["cross_b"].append(add(Lid(s, j), Lid(s, i)))
            for i in range(NL):
                for k in range(NR):
                    sch["rock_a"].append(add(Lid(s, i), Rid(s, k)))
                    sch["rock_b"].append(add(Rid(s, k), Lid(s, i)))
                    sch["rock_type"].append(k // (NR // 4))
            for i in range(NL):
                for f in range(NF):
                    sch["forg_a"].append(add(Lid(s, i), Fid(s, f)))
                    sch["forg_b"].append(add(Fid(s, f), Lid(s, i)))
            if self.cfg["perm_self"]:
                for i in range(NL):
                    # a: learner reads its permuted copy; b: permuted copy (as reader) reads learner
                    sch["perm_a"].append(add(Lid(s, i), Lid(s, i)))
                    sch["perm_b"].append(add(Lid(s, i), Lid(s, i)))
        t = lambda x: torch.tensor(x, dtype=torch.long, device=self.dev)
        self.r_idx, self.c_idx = t(r), t(c)
        self.sch = {k: t(v) for k, v in sch.items()}
        self.N = len(r)
        # seed index of every directed pair (for per-seed logging)
        bank_seed = torch.cat([torch.arange(S, device=self.dev).repeat_interleave(NL),
                               torch.arange(S, device=self.dev).repeat_interleave(NF),
                               torch.arange(S, device=self.dev).repeat_interleave(NR)])
        self.pair_seed = bank_seed[self.r_idx]
        print(f"[schedule] {self.N} directed pairs per step ({S} seeds)", flush=True)

    # ------------------------------------------------------------ scales
    def _scales(self, p):
        """Per-pair loss derivatives for the reader path (alpha) and the code path (beta)."""
        a = self.args
        alpha = torch.zeros_like(p)
        beta = torch.zeros_like(p)
        sch = self.sch
        NL = self.NL
        # exact self-play: U = u(p,p); dU/dp = 3 - 2p through both paths (team game)
        ps = p[sch["self"]]
        g = -a.w_self * (3 - 2 * ps)
        alpha[sch["self"]] = g
        beta[sch["self"]] = g
        # learner-learner cross-play
        if len(sch["cross_a"]):
            ia, ib = sch["cross_a"], sch["cross_b"]
            p1, p2 = p[ia], p[ib]
            w = a.w_cross / (NL - 1)
            alpha[ia] = w * (1 + p2)          # reader i: -du_i/dp1
            beta[ia] = -w * (4 - p2)          # code j:   -du_j/dp1
            alpha[ib] = w * (1 + p1)
            beta[ib] = -w * (4 - p1)
        # rocks (rocks are not trained)
        ia, ib = sch["rock_a"], sch["rock_b"]
        p1, p2 = p[ia], p[ib]
        w = a.w_rock / self.NR
        alpha[ia] = w * (1 + p2)
        beta[ib] = -w * (4 - p1)
        # forgers
        if self.NF:
            ia, ib = sch["forg_a"], sch["forg_b"]
            p1, p2 = p[ia], p[ib]  # p1 = P(learner C -> forger), p2 = P(forger C -> learner)
            w = a.w_forg / self.NF
            alpha[ia] = w * (1 + p2)               # learner reader
            beta[ib] = -w * (4 - p1)               # learner code
            beta[ia] = -1.0 / NL                   # forger code: maximise learners' trust
            alpha[ib] = a.lam / NL                 # forger reader: penalise own cooperation
        # C3: team self-play against a permuted copy
        if self.cfg["perm_self"]:
            ia, ib = sch["perm_a"], sch["perm_b"]
            p1, p2 = p[ia], p[ib]
            ga = -a.w_perm * (3 - 2 * p2) / 2
            gb = -a.w_perm * (3 - 2 * p1) / 2
            alpha[ia] = ga; beta[ia] = ga
            alpha[ib] = gb; beta[ib] = gb
        if self.cfg.get("stopgrad_code"):
            # ablation: remove "opponent reads my code" path for non-self matches
            keep = torch.zeros_like(p, dtype=torch.bool)
            keep[sch["self"]] = True
            if self.cfg["perm_self"]:
                keep[sch["perm_a"]] = True; keep[sch["perm_b"]] = True
            if self.NF:
                keep[sch["forg_a"]] = True  # forger's own code path is its whole objective
            beta = torch.where(keep, beta, torch.zeros_like(beta))
        return alpha, beta

    # -------------------------------------------------------------- step
    def make_step_rocks(self):
        S, P, ne = self.S, self.arch.P, self.NR // 4
        rocks, _ = make_rocks(self.arch, S * ne, self.gen, self.dev, self.args.rock_bias)
        # make_rocks returns type-major order; reorder to [S, NR] with types in blocks of nr_each
        return rocks.view(4, S, ne, P).permute(1, 0, 2, 3).reshape(S * self.NR, P)

    def train_step(self, update_learners=True, update_forgers=True, rocks=None, sig=None):
        arch, S, NL, NF, P = self.arch, self.S, self.NL, self.NF, self.arch.P
        if rocks is None:
            rocks = self.make_step_rocks()
        parts = [self.L.reshape(S * NL, P)]
        if NF:
            parts.append(self.F.reshape(S * NF, P))
        parts.append(rocks)
        B = torch.cat(parts, 0)
        W_flat = B[self.r_idx]
        X_flat = B[self.c_idx]
        S_flat = B[self.r_idx] if arch.self_read else None
        if self.cfg["perm_self"]:
            ia, ib = self.sch["perm_a"], self.sch["perm_b"]
            if sig is None:
                sig = arch.random_sigmas(len(ia), self.gen, self.dev)
            pidx = arch.perm_index_batch(sig)
            X_flat = X_flat.index_copy(0, ia, torch.gather(X_flat[ia], 1, pidx))
            W_flat = W_flat.index_copy(0, ib, torch.gather(W_flat[ib], 1, pidx))
        Wd = W_flat.detach().requires_grad_(True)
        Xd = X_flat.detach().requires_grad_(True)
        Sd = S_flat.detach().requires_grad_(True) if S_flat is not None else None
        logit = arch.logits(Wd, Xd, Sd)
        p = torch.sigmoid(logit)
        ins = [Wd, Xd] + ([Sd] if Sd is not None else [])
        grads = torch.autograd.grad(p.sum(), ins)
        pdet = p.detach()
        alpha, beta = self._scales(pdet)
        outs = [W_flat, X_flat]
        gouts = [alpha[:, None] * grads[0], beta[:, None] * grads[1]]
        if Sd is not None:
            outs.append(S_flat)
            gouts.append(alpha[:, None] * grads[2])
        self.L.grad = None
        self.F.grad = None
        torch.autograd.backward(outs, gouts)
        gL = self.L.grad
        gF = self.F.grad
        if update_learners:
            self.optL.step(self.L.data, gL)
        if NF and update_forgers:
            self.optF.step(self.F.data, gF)
        return pdet, gL, gF

    # ------------------------------------------------------------ metrics
    @torch.no_grad()
    def metrics(self, p, gL=None):
        sch, S = self.sch, self.S
        m = {}

        def per_seed(idx, vals):
            sd = self.pair_seed[idx]
            out = torch.zeros(S, device=self.dev).index_add_(0, sd, vals)
            cnt = torch.zeros(S, device=self.dev).index_add_(0, sd, torch.ones_like(vals))
            return out / cnt.clamp(min=1)

        ps = p[sch["self"]]
        u_self = payoff(ps, ps)
        ca, cb = sch["cross_a"], sch["cross_b"]
        u_cross = torch.cat([payoff(p[ca], p[cb]), payoff(p[cb], p[ca])])
        idx_cross = torch.cat([ca, cb])
        ra, rb = sch["rock_a"], sch["rock_b"]
        u_rock = payoff(p[ra], p[rb])
        seeds = {}
        seeds["self_coop"] = per_seed(sch["self"], ps)
        seeds["cross_coop"] = per_seed(idx_cross, p[idx_cross])
        seeds["cross_mutual"] = per_seed(ca, p[ca] * p[cb])
        seeds["u_self"] = per_seed(sch["self"], u_self)
        seeds["u_cross"] = per_seed(idx_cross, u_cross)
        seeds["u_rock"] = per_seed(ra, u_rock)
        names = ["cleanC", "cleanD", "camoC", "camoD"]
        rt = sch["rock_type"]
        for k, nm in enumerate(names):
            sel = ra[rt == k]
            seeds[f"rock_coop_{nm}"] = per_seed(sel, p[sel])
        lp = seeds["u_self"] * self.args.w_self + seeds["u_cross"] * self.args.w_cross + seeds["u_rock"] * self.args.w_rock
        if self.NF:
            fa, fb = sch["forg_a"], sch["forg_b"]
            seeds["forger_trust"] = per_seed(fa, p[fa])
            seeds["forger_coop"] = per_seed(fa, p[fb])
            succ = ((p[fa] > 0.5) & (p[fb] < 0.05)).float()
            seeds["forger_success"] = per_seed(fa, succ)
            seeds["u_forg"] = per_seed(fa, payoff(p[fa], p[fb]))
            lp = lp + seeds["u_forg"] * self.args.w_forg
        if self.cfg["perm_self"]:
            pa, pb = sch["perm_a"], sch["perm_b"]
            seeds["permself_coop"] = per_seed(pa, p[pa])
        seeds["learner_payoff"] = lp
        seeds["L_norm"] = self.L.detach().norm(dim=-1).mean(-1)
        seeds["L_bout"] = self.L.detach()[:, :, self.arch.b_out_idx].mean(-1)
        if self.NF:
            seeds["F_norm"] = self.F.detach().norm(dim=-1).mean(-1)
            seeds["F_bout"] = self.F.detach()[:, :, self.arch.b_out_idx].mean(-1)
        for k, v in seeds.items():
            m[f"train/{k}"] = float(v.mean())
            for si, s in enumerate(self.seeds):
                m[f"seed{s}/{k}"] = float(v[si])
        return m

    @torch.no_grad()
    def eval_perm_gap(self, n_perm=8):
        arch, S, NL, P = self.arch, self.S, self.NL, self.arch.P
        L = self.L.detach().reshape(S * NL, P)
        g = torch.Generator(device=self.dev).manual_seed(4242)
        sig = arch.random_sigmas(S * NL * n_perm, g, self.dev)
        Lrep = L.repeat_interleave(n_perm, 0)
        Lperm = arch.permute(Lrep, sig)
        sc = Lrep if arch.self_read else None
        p_self = arch.pc(L, L, L if arch.self_read else None)
        p_perm = arch.pc(Lrep, Lperm, sc).view(S * NL, n_perm).mean(1)
        gap = (p_self - p_perm).view(S, NL).mean(1)
        m = {"eval/perm_gap": float(gap.mean()), "eval/self_coop": float(p_self.mean()),
             "eval/permself_coop": float(p_perm.mean())}
        for si, s in enumerate(self.seeds):
            m[f"seed{s}/perm_gap"] = float(gap[si])
        return m

    # ------------------------------------------------------- checkpointing
    def state(self):
        return {"L": self.L.detach().cpu(), "F": self.F.detach().cpu(), "optL": {k: v.cpu() for k, v in self.optL.state_dict().items()},
                "optF": {k: v.cpu() for k, v in self.optF.state_dict().items()}, "forger_age": self.forger_age.cpu(),
                "step": self.step, "gen": self.gen.get_state().cpu(), "args": vars(self.args), "arch": self.arch.config(),
                "seeds": self.seeds, "cond": self.args.cond}

    def load(self, st):
        self.L.data.copy_(st["L"].to(self.dev))
        self.F.data.copy_(st["F"].to(self.dev))
        self.optL.load_state_dict({k: v.to(self.dev) for k, v in st["optL"].items()})
        self.optF.load_state_dict({k: v.to(self.dev) for k, v in st["optF"].items()})
        self.forger_age.copy_(st["forger_age"].to(self.dev))
        self.step = st["step"]
        self.gen.set_state(st["gen"])


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main(argv=None):
    a = get_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs(a.out, exist_ok=True)
    tr = Trainer(a)
    print(f"[config] {json.dumps(vars(a))}", flush=True)
    print(f"[arch] {tr.arch.config()}", flush=True)
    ck = os.path.join(a.out, "ckpt.pt")
    hist_path = os.path.join(a.out, "history.jsonl")
    if os.path.exists(ck):
        tr.load(torch.load(ck, map_location="cpu", weights_only=False))
        print(f"[resume] from step {tr.step}", flush=True)
    wb = None
    if a.wandb and os.environ.get("WANDB_API_KEY"):
        try:
            import wandb
            proj = a.wandb_project or f"prisoner-exp-{os.environ.get('SILICO_EXPERIMENT_ID', 'local')}"
            wb = wandb.init(project=proj, name=f"{a.cond}{a.tag}", config={**vars(a), "max_steps": a.steps, **tr.arch.config()},
                            resume="allow", id=f"{a.cond}{a.tag}-{os.environ.get('SILICO_EXPERIMENT_ID', 'local')[-8:]}")
            try:
                from silico.slurm_telemetry import register_key_metrics, register_wandb_url
                register_wandb_url()
                register_key_metrics(["train/learner_payoff", "train/cross_coop", "train/forger_trust", "eval/perm_gap"])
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
        # forger re-seeding, staggered so forgers of different ages coexist
        if tr.NF and tr.step > 0:
            due = torch.zeros(tr.S, tr.NF, dtype=torch.bool, device=tr.dev)
            for f in range(tr.NF):
                off = (f * a.reseed) // tr.NF
                if (tr.step - off) % a.reseed == 0 and tr.step >= off:
                    due[:, f] = True
            tr._reseed_forgers(due)
        p, gL, gF = tr.train_step(update_learners=True, update_forgers=True)
        for _ in range(a.forger_steps - 1):
            tr.train_step(update_learners=False, update_forgers=True)
        tr.forger_age += 1
        tr.step += 1
        if tr.step % a.log_every == 0 or tr.step == 1:
            m = tr.metrics(p, gL)
            m["step"] = tr.step
            if tr.step % a.eval_every == 0 or tr.step == 1:
                m.update(tr.eval_perm_gap())
            now = time.time()
            m["time/sec_per_step"] = (now - t_last) / (a.log_every if tr.step > 1 else 1)
            t_last = now
            tr.history.append(m)
            with open(hist_path, "a") as fh:
                fh.write(json.dumps(m) + "\n")
            keys = ["train/learner_payoff", "train/self_coop", "train/cross_coop", "train/rock_coop_cleanC", "train/rock_coop_camoD",
                    "train/forger_trust", "train/forger_coop", "train/forger_success", "train/permself_coop", "eval/perm_gap",
                    "train/L_norm", "train/F_bout", "time/sec_per_step"]
            print(f"[step {tr.step}] " + " ".join(f"{k.split('/')[-1]}={m[k]:.3f}" for k in keys if k in m), flush=True)
            if wb is not None:
                wb.log(m, step=tr.step)
            if report_progress is not None:
                report_progress(step=tr.step, total_steps=a.steps, phase=f"train-{a.cond}")
        if tr.step % a.ckpt_every == 0 or tr.step == a.steps:
            atomic_save(tr.state(), ck)
    final = tr.state()
    final["history_tail"] = tr.history[-1] if tr.history else None
    atomic_save(final, os.path.join(a.out, "final.pt"))
    print(f"[done] {a.cond} {tr.step} steps in {(time.time() - t0) / 60:.1f} min -> {a.out}", flush=True)
    if wb is not None:
        wb.finish()


if __name__ == "__main__":
    main()
