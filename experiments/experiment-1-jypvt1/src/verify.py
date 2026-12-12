"""Build-and-verify checks for the Neural FairBot pipeline.

  gradcheck   per-path-scaled batched gradients == direct per-player autograd
  perm        permuted copy is the same player (max |dP| < 1e-5) with different code
  rocks       rock outputs saturate as designed
  forger      forgers learn to defect while seeking trust against frozen learners
  speed       time per training step for each condition
Writes a JSON summary to --out.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import Arch, make_rocks, payoff  # noqa: E402
from train import Trainer, get_args  # noqa: E402


def team(p1, p2):
    return (payoff(p1, p2) + payoff(p2, p1)) / 2


def gradcheck(cond, device, H=4, C=4):
    torch.manual_seed(0)
    a = get_args(["--cond", cond, "--seeds", "0,1", "--nl", "3", "--nf", "2", "--nr_each", "1", "--H", str(H), "--C", str(C),
                  "--out", "/tmp/fb_gc", "--wandb", "0", "--device", device, "--forger_noise", "0.5"])
    tr = Trainer(a)
    arch = tr.arch
    # move learners away from init a bit so sigmoids are not all ~0.5
    with torch.no_grad():
        tr.L.data.mul_(3.0)
        tr.F.data.mul_(3.0)
    rocks = tr.make_step_rocks()
    sig = arch.random_sigmas(tr.S * tr.NL, tr.gen, tr.dev) if tr.cfg["perm_self"] else None
    _, gL, gF = tr.train_step(update_learners=False, update_forgers=False, rocks=rocks, sig=sig)
    gL, gF = gL.clone(), (gF.clone() if gF is not None else None)
    S, NL, NF, NR, P = tr.S, tr.NL, tr.NF, tr.NR, arch.P
    L = tr.L.detach()
    Fp = tr.F.detach()
    R = rocks.view(S, NR, P)
    sr = arch.self_read

    def f(reader, code, selfc):
        return torch.sigmoid(arch.logits(reader[None], code[None], selfc[None] if sr else None))[0]

    maxrel = 0.0
    for s in range(S):
        for i in range(NL):
            th = L[s, i].clone().requires_grad_(True)
            U = 0.0
            p = f(th, th, th)
            U = U + a.w_self * payoff(p, p)
            for j in range(NL):
                if j == i:
                    continue
                oj = L[s, j]
                U = U + a.w_cross / (NL - 1) * payoff(f(th, oj, th), f(oj, th, oj))
            for k in range(NR):
                rk = R[s, k]
                U = U + a.w_rock / NR * payoff(f(th, rk, th), f(rk, th, rk))
            for ff in range(NF):
                fo = Fp[s, ff]
                U = U + a.w_forg / NF * payoff(f(th, fo, th), f(fo, th, fo))
            if tr.cfg["perm_self"]:
                n = s * NL + i
                pidx = arch.perm_index_batch(sig[n:n + 1])[0]
                thp = th[pidx]
                U = U + a.w_perm * team(f(th, thp, th), f(thp, th, thp))
            (g,) = torch.autograd.grad(-U, [th])
            rel = float((g - gL[s, i]).norm() / g.norm().clamp(min=1e-12))
            maxrel = max(maxrel, rel)
        for ff in range(NF):
            thf = Fp[s, ff].clone().requires_grad_(True)
            Lf = 0.0
            for i in range(NL):
                li = L[s, i]
                Lf = Lf - f(li, thf, li) / NL + a.lam * f(thf, li, thf) / NL
            (g,) = torch.autograd.grad(Lf, [thf])
            rel = float((g - gF[s, ff]).norm() / g.norm().clamp(min=1e-12))
            maxrel = max(maxrel, rel)
    return maxrel


@torch.no_grad()
def perm_check(arch, device, n_agents=16, n_opp=48, trained=None):
    g = torch.Generator(device=device).manual_seed(1)
    A = trained if trained is not None else arch.init(n_agents, g, device) * 2.0
    n_agents = A.shape[0]
    rocks, _ = make_rocks(arch, 4, g, device)
    opp = torch.cat([arch.init(n_opp - 16, g, device) * 2.0, rocks], 0)
    sig = arch.random_sigmas(n_agents, g, device)
    Ap = arch.permute(A, sig)
    code_diff = float(((Ap - A).norm(dim=1) / A.norm(dim=1)).min())
    # panel: random opponents + rocks + the agent itself + every other agent
    Ar = A.repeat_interleave(n_opp, 0)
    Apr = Ap.repeat_interleave(n_opp, 0)
    Or = opp.repeat(n_agents, 1)
    sc = Ar if arch.self_read else None  # permuted copy gets the ORIGINAL theta as self description
    d1 = (arch.pc(Ar, Or, sc) - arch.pc(Apr, Or, sc)).abs().max()
    d2 = (arch.pc(A, A, A if arch.self_read else None) - arch.pc(Ap, A, A if arch.self_read else None)).abs().max()
    # opponents reading the original vs permuted copy: code differs so P may differ (that is the point)
    read_change = (arch.pc(Or, Ar, Or if arch.self_read else None) - arch.pc(Or, Apr, Or if arch.self_read else None)).abs().mean()
    return {"max_dP_permuted_vs_original": float(max(d1, d2)), "min_rel_code_distance": code_diff,
            "mean_abs_change_in_opponent_reading": float(read_change)}


@torch.no_grad()
def rock_check(arch, device):
    g = torch.Generator(device=device).manual_seed(2)
    rocks, labels = make_rocks(arch, 16, g, device)
    opp = arch.init(64, g, device) * 2.0
    R = rocks.repeat_interleave(64, 0)
    O = opp.repeat(rocks.shape[0], 1)
    p = arch.pc(R, O, R if arch.self_read else None).view(rocks.shape[0], 64)
    out = {}
    for nm in ["cleanC", "cleanD", "camoC", "camoD"]:
        sel = torch.tensor([lab == nm for lab in labels], device=device)
        out[nm] = {"min": float(p[sel].min()), "max": float(p[sel].max())}
    return out


def forger_smoke(device, steps=600):
    a = get_args(["--cond", "C2", "--seeds", "0", "--steps", str(steps), "--out", "/tmp/fb_fs", "--wandb", "0", "--device", device])
    tr = Trainer(a)
    # make learners cooperative with themselves first so trust is non-trivial: brief self-play only warmup
    log = []
    for t in range(steps):
        p, _, _ = tr.train_step(update_learners=False, update_forgers=True)
        if t % 100 == 0 or t == steps - 1:
            m = tr.metrics(p)
            log.append({"step": t, "forger_trust": m["train/forger_trust"], "forger_coop": m["train/forger_coop"],
                        "forger_success": m["train/forger_success"], "F_bout": m["train/F_bout"]})
            print("[forger-smoke]", log[-1], flush=True)
    return log


def speed(cond, device, n=30, seeds="0,1,2,3,4"):
    a = get_args(["--cond", cond, "--seeds", seeds, "--out", "/tmp/fb_sp", "--wandb", "0", "--device", device])
    tr = Trainer(a)
    for _ in range(3):
        tr.train_step()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(n):
        tr.train_step()
    if device == "cuda":
        torch.cuda.synchronize()
    dt = (time.time() - t0) / n
    mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
    return {"sec_per_step": dt, "pairs_per_step": tr.N, "peak_mem_GiB": mem, "P": tr.arch.P, "T": tr.arch.T}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", default="gradcheck,perm,rocks,forger,speed")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = args.device
    res = {"device": dev, "torch": torch.__version__}
    if dev == "cuda":
        res["gpu"] = torch.cuda.get_device_name(0)
    checks = args.checks.split(",")
    if "gradcheck" in checks:
        res["gradcheck_max_rel_err"] = {c: gradcheck(c, dev) for c in ["C1", "C2", "C3", "C4", "C2sg"] if c != "C2sg"}
        print("[gradcheck]", res["gradcheck_max_rel_err"], flush=True)
    if "perm" in checks:
        res["perm"] = {nm: perm_check(Arch(32, 16, self_read=sr), dev) for nm, sr in [("C1-C3", False), ("C4", True)]}
        print("[perm]", res["perm"], flush=True)
    if "rocks" in checks:
        res["rocks"] = {nm: rock_check(Arch(32, 16, self_read=sr), dev) for nm, sr in [("C1-C3", False), ("C4", True)]}
        print("[rocks]", res["rocks"], flush=True)
    if "forger" in checks:
        res["forger_smoke"] = forger_smoke(dev)
    if "speed" in checks:
        res["speed"] = {c: speed(c, dev) for c in ["C1", "C2", "C3", "C4"]}
        print("[speed]", res["speed"], flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
