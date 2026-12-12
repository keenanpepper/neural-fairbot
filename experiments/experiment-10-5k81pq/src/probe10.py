#!/usr/bin/env python3
"""Round-10 fine-tuning probe (CPU): how much plain task training breaks a PrudentBot's certificate, and which part
fails, compared with FairBots measured by the same code.

Round 8's probe (feas9.py diag, c_diag_adam) trained round-7 FairBot residents on the grown 96-cell game with plain Adam
steps (lr 1e-3, task loss 'two') and found the old-region copy certificate broke within 1-2 steps at relative weight
drift 5.7e-4 (residents, median) and 9.8e-4 (bank). Here the same protocol runs on:
  PB-res   round 8 Part P (CooperateRock weight 11) evolved PrudentBot residents, top-8 by fitness per seed (24 cores)
  PB-bank  round 8 pb bank PrudentBot cores (first 8)
  FB-res   round 7 ancestor-kept FairBot residents, top-8 by fitness per seed (24; round 9's predecessors): a matched
           re-measurement of round 8's number in this code
  FB-bank  round 7 FairBot bank (first 8)
Losses: 'two_pb' (PrudentBot task: play k(c) at s_me in [3, 8] and s_DR in [-8, -3]; defect at s_me <= 0 or s_DR >= 0;
contexts uniform over all 96 cells) for the PrudentBots (primary); round 8's 'two' (play k(c) at s_me in [3, 8] with ANY
s_DR, defect at s_me <= 0) for every group (for PrudentBots this loss also pushes them to cooperate when the partner
fails the DefectRock check).
Optimisers: Adam lr 1e-3 (round 8's setting, <= 20 steps) and Adam lr 1e-4 (finer resolution, <= 150 steps).
Certificate = old-region copy certificate (the cores' certified domain; Bound-cert, sound fixed point).
At the first broken iterate (A) and the last certified one (B), the break is attributed:
  dr_check_only     the copy pair's fixed point with the DefectRock-check input held at its pre-step value d(B) is
                    still cooperative: the certificate failed only because the DefectRock check d moved
  coop_margin_only  not cooperative even with d(B), while the pre-step core B with the new d(A) still is: the
                    cooperation-margin bound failed and the d shift alone would not have broken it
  both              not cooperative with d(B), and d(A) alone also breaks B
Also recorded: d before/after, certified defection against DefectRock (max UB < 0), whether d(A) alone breaks B, F(8),
capability on the new region, cooperation with CooperateRock on each region.

  OMP_NUM_THREADS=4 apy src/probe10.py --inputs scratch/inputs --out results/probe/probe10.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as Fnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from arch8 import Arch  # noqa: E402
from common7 import capability, copy_certified, rel_dist  # noqa: E402
from core6 import SQ, Core, sq  # noqa: E402
from game8 import Game2  # noqa: E402
from world8 import World8  # noqa: E402
from build10 import pb_task_loss  # noqa: E402


def fb_two_loss(core, th, g2, bs, gen):
    """Round 8 feas9 task_loss kind 'two' (verbatim logic)."""
    n = th.shape[0]
    c, cell = g2.sample((n, bs), gen)
    sme = torch.rand(n, bs, generator=gen) * 5 + 3
    sdr = (torch.rand(n, bs, generator=gen) * 2 - 1) * SQ
    z = core.logits(th, torch.cat([sme[..., None] / SQ, sdr[..., None] / SQ, c], -1))
    loss = Fnn.softplus(-Core.coop_logodds(z, g2.k[cell])).mean(1) + 1e-3 * torch.relu(z.abs() - 12).pow(2).mean((1, 2))
    c2, cell2 = g2.sample((n, bs), gen)
    sme2 = -torch.rand(n, bs, generator=gen) * SQ
    z2 = core.logits(th, torch.cat([sme2[..., None] / SQ, sdr[..., None] / SQ, c2], -1))
    return loss + Fnn.softplus(Core.coop_logodds(z2, g2.k[cell2])).mean(1)


R7 = "/shared/artifacts/silico/experiments/_flat/exp_01m9jp40mzejsrypyv5jmyn53r"
R8 = "/shared/artifacts/silico/experiments/_flat/exp_01m9kangnhfh1r3qp45ch021ht"


def path_of(d, name, s=0):
    """--inputs cluster: read the cluster artifact paths; otherwise local copies named as below."""
    if d == "cluster":
        return {"pb_res": f"{R8}/srp/P-cr11-s{s}/final.pt", "fb_res": f"{R7}/abl/sel-cert-b-anc-s{s}/final.pt",
                "pb_bank": f"{R8}/bank/pb_bank.pt", "fb_bank": f"{R7}/bank/fb_bank.pt"}[name]
    return os.path.join(d, {"pb_res": f"P-cr11-s{s}_final.pt", "fb_res": f"r7-anc-s{s}_final.pt",
                            "pb_bank": "pb_bank.pt", "fb_bank": "fb_bank.pt"}[name])


def load_groups(d, n=8):
    G = {}
    pb, fb = [], []
    for s in (0, 1, 2):
        st = torch.load(path_of(d, "pb_res", s), map_location="cpu", weights_only=False)
        idx = torch.nonzero(st["tag"] == 5).flatten()
        idx = idx[torch.argsort(st["fit"][idx], descending=True)][:n]
        pb.append(st["TH"][idx])
        st = torch.load(path_of(d, "fb_res", s), map_location="cpu", weights_only=False)
        fb.append(st["TH"][torch.argsort(st["fit"], descending=True)[:n]])
    G["PB-res"] = torch.cat(pb).float()
    G["FB-res"] = torch.cat(fb).float()
    b = torch.load(path_of(d, "pb_bank"), map_location="cpu", weights_only=False)
    G["PB-bank"] = b["theta"][:n].float()
    b = torch.load(path_of(d, "fb_bank"), map_location="cpu", weights_only=False)
    G["FB-bank"] = (b["theta"] if isinstance(b, dict) else b)[:n].float()
    return G


@torch.no_grad()
def fp_coop(W, th, d):
    """Copy-pair sound fixed point of th with the DefectRock-check input fixed at d: cooperative (u > 0) or not."""
    F = lambda u_: sq(W.cert(th, u_, d))
    u, w, _, _, _ = W.solve(F, F, th.shape[0], th.device)
    return (u > 0) & (w > 0), u


@torch.no_grad()
def dr_ub_max(W, core, th):
    g = W.game
    N = th.shape[0]
    blo, bhi = g.boxes(1)
    B = blo.shape[0]
    vm = torch.full((N,), W.vDR[0])
    s = torch.cat([(vm / SQ)[:, None, None].expand(N, B, 1)] * 2, -1)
    lo = torch.cat([s, blo[None].expand(N, B, 2)], -1)
    hi = torch.cat([s, bhi[None].expand(N, B, 2)], -1)
    _, UB = core.bound_margin(th, lo, hi, g.k, "crown")
    return UB.max(1).values


@torch.no_grad()
def coop_rock(W, core, game, th, rock, gen, M=64):
    c, cell = game.sample((th.shape[0], M), gen)
    z, _ = W.vs_rock(th, rock, c, game.k[cell])
    return Core.pk_from_logits(z, game.k[cell]).mean(1)


def run(core, g2, Wo, th0, loss_kind, lr, max_steps, bs, seed):
    gen = torch.Generator().manual_seed(seed)
    cg = torch.Generator().manual_seed(1)
    go, gn = g2.sub("old"), g2.sub("new")
    n = th0.shape[0]
    ok0, u0 = copy_certified(Wo, th0, cg)
    th = th0.clone()
    m, v = torch.zeros_like(th), torch.zeros_like(th)
    brk = torch.full((n,), -1)
    before, after = th.clone(), torch.full_like(th, float("nan"))
    drift_at = torch.full((n,), float("nan"))
    traj = []
    for t in range(1, max_steps + 1):
        x = th.clone().requires_grad_(True)
        if loss_kind == "two_pb":
            L = pb_task_loss(core, g2, x, bs, gen, two=True)
        else:
            L = fb_two_loss(core, x, g2, bs, gen)
        g = torch.autograd.grad(L.sum(), x)[0]
        prev = th.clone()
        with torch.no_grad():
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            th = th - lr * (m / (1 - 0.9 ** t)) / ((v / (1 - 0.999 ** t)).sqrt() + 1e-8)
        ok, _ = copy_certified(Wo, th, cg)
        new = (~ok) & (brk < 0) & ok0
        before[new], after[new] = prev[new], th[new]
        brk[new] = t
        drift_at[new] = rel_dist(th[new], th0[new])
        traj.append(dict(step=t, old_cert=float(ok.float().mean()), drift_median=float(rel_dist(th, th0).median()),
                         d_old_median=float(Wo.dr_check(th).median()), loss=float(L.detach().mean())))
        if bool(((brk > 0) | ~ok0).all()):
            break
    sel = (brk > 0)
    out = dict(n=n, n_certified_at_start=int(ok0.sum()), n_broken=int(sel.sum()), steps_run=len(traj), traj=traj,
               cap_new_start=float(capability(core, gn, th0).mean()), cap_new_end=float(capability(core, gn, th).mean()))
    if not bool(sel.any()):
        return out
    B, A_ = before[sel], after[sel]
    dB, dA = Wo.dr_check(B), Wo.dr_check(A_)
    okA_oldd, _ = fp_coop(Wo, A_, dB)
    okB_newd, _ = fp_coop(Wo, B, dA)
    okA_own, uA = fp_coop(Wo, A_, dA)
    top = torch.full((B.shape[0],), SQ)
    F8B, F8A = sq(Wo.cert(B, top, dB)), sq(Wo.cert(A_, top, dA))
    F8A_oldd = sq(Wo.cert(A_, top, dB))
    ubB, ubA = dr_ub_max(Wo, core, B), dr_ub_max(Wo, core, A_)
    rows = []
    for j, i in enumerate(torch.nonzero(sel).flatten().tolist()):
        rows.append(dict(core=i, break_step=int(brk[i]), drift_at_break=float(drift_at[i]),
                         d_before=float(dB[j]), d_after=float(dA[j]), dd=float(dA[j] - dB[j]),
                         coop_after_with_old_d=bool(okA_oldd[j]), coop_before_with_new_d=bool(okB_newd[j]),
                         attribution=("dr_check_only" if bool(okA_oldd[j]) else
                                      ("both" if not bool(okB_newd[j]) else "coop_margin_only")),
                         F8_before=float(F8B[j]), F8_after=float(F8A[j]), F8_after_old_d=float(F8A_oldd[j]),
                         dr_ub_max_before=float(ubB[j]), dr_ub_max_after=float(ubA[j]),
                         drcert_after=bool(ubA[j] < 0)))
    tt = lambda k: torch.tensor([float(r[k]) for r in rows])
    out.update(rows=rows, drift_at_break_median=float(tt("drift_at_break").median()),
               drift_at_break_min=float(tt("drift_at_break").min()), drift_at_break_max=float(tt("drift_at_break").max()),
               break_step_median=float(tt("break_step").median()),
               frac_attr_dr_check=float(torch.tensor([r["attribution"] == "dr_check_only" for r in rows]).float().mean()),
               frac_attr_coop_margin=float(torch.tensor([r["attribution"] == "coop_margin_only" for r in rows]).float().mean()),
               frac_attr_both=float(torch.tensor([r["attribution"] == "both" for r in rows]).float().mean()),
               frac_d_alone_breaks_before=float(torch.tensor([not r["coop_before_with_new_d"] for r in rows]).float().mean()),
               frac_drcert_after=float(torch.tensor([r["drcert_after"] for r in rows]).float().mean()),
               d_before_median=float(tt("d_before").median()), d_after_median=float(tt("d_after").median()),
               dd_median=float(tt("dd").median()), F8_before_median=float(tt("F8_before").median()),
               F8_after_median=float(tt("F8_after").median()), F8_after_old_d_median=float(tt("F8_after_old_d").median()))
    out["coop_CR_old_start"] = float(coop_rock(Wo, core, go, th0, "CR", cg).mean())
    out["coop_CR_old_end"] = float(coop_rock(Wo, core, go, th, "CR", cg).mean())
    out["coop_CR_new_end"] = float(coop_rock(Wo, core, gn, th, "CR", cg).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="scratch/inputs")
    ap.add_argument("--out", default="results/probe/probe10.json")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    g2 = Game2(4, 8)
    core = Arch((64, 64))
    Wo = World8("cert", g2.sub("old"), core)
    G = load_groups(a.inputs, a.n)
    cfgs = [("adam1e-3", 1e-3, 20), ("adam1e-4", 1e-4, 150)]
    res = dict(args=vars(a), groups={k: int(v.shape[0]) for k, v in G.items()}, runs={},
               round8_reference=dict(source="round 8 results/feas9/c_diag_adam.json (feas9 diag, Adam lr 1e-3, loss two)",
                                     res_drift_at_break_median=0.0005725966184400022,
                                     bank_drift_at_break_median=0.0009831343777477741))
    gen = torch.Generator().manual_seed(2)
    for gname, TH in G.items():
        ok0, u0 = copy_certified(Wo, TH, gen)
        res["groups"][gname] = dict(n=int(TH.shape[0]), old_copy_cert=float(ok0.float().mean()),
                                    d_old_median=float(Wo.dr_check(TH).median()), u_old_median=float(u0.median()),
                                    coop_CR_old=float(coop_rock(Wo, core, g2.sub("old"), TH, "CR", gen).mean()))
        losses = ["two_pb", "two"] if gname.startswith("PB") else ["two"]
        for lk in losses:
            for cn, lr, ms in cfgs:
                key = f"{gname}|{lk}|{cn}"
                r = run(core, g2, Wo, TH, lk, lr, ms, a.bs, seed=11)
                res["runs"][key] = r
                print(f"[probe] {key}: broken {r['n_broken']}/{r['n_certified_at_start']} drift median "
                      f"{r.get('drift_at_break_median')} step {r.get('break_step_median')} attr_dr {r.get('frac_attr_dr_check')} "
                      f"d {r.get('d_before_median')}->{r.get('d_after_median')} capN {r['cap_new_start']:.3f}->{r['cap_new_end']:.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                os.makedirs(os.path.dirname(a.out), exist_ok=True)
                json.dump(res, open(a.out, "w"), indent=1)
    res["minutes"] = (time.time() - t0) / 60
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"[probe] done in {res['minutes']:.1f} min -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
