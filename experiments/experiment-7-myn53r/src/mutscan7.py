"""Mutation-load scan: how often a Gaussian mutant of a certified FairBot core is still a certified cooperator.

Mutation as in evo7: theta' = theta + sigma * ||theta|| / sqrt(P) * xi, so sigma is the relative L2 edit size.
For each sigma, n_cores certified bank cores x n_mut mutants: share whose exact-copy pair is still certified
(instrument W-cert), share certified with the unmutated parent, capability, and the relative edit realised.
Reference scales from round 6: FairBot-initialised learners lost copy cooperation after a median relative GRADIENT
drift of 0.000471; a deliberate edit that removes the commitment (clamp distance) needs a median 0.07159.
Also records the round-6 linear-probe decodability of k(c) for bank cores, mutants, and freshly initialised random cores
(the chance-level reference for the probe, which round 6 did not report).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from core6 import Core, Game  # noqa: E402
from common7 import capability, copy_certified, make_worlds, probe_decodability  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fb_bank", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sigmas", default="1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,0.1")
    ap.add_argument("--n_cores", type=int, default=64)
    ap.add_argument("--n_mut", type=int, default=16)
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    game, core = Game(rho=0.5, device=dev), Core(64)
    W, instr = make_worlds(game, core, "cert", dev)
    bank = torch.load(a.fb_bank, map_location=dev)
    bank = bank["theta"] if isinstance(bank, dict) else bank
    th = bank[: a.n_cores].to(dev)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    c0, _ = copy_certified(instr, th, gen)
    P = th.shape[1]
    par = th.repeat_interleave(a.n_mut, 0)
    rnd = core.init(a.n_cores, torch.Generator(device=dev).manual_seed(a.seed + 1), dev)
    pr_bank = probe_decodability(core, game, instr, th, gen)
    pr_rnd = probe_decodability(core, game, instr, rnd, gen)
    res = dict(n_cores=int(th.shape[0]), n_mut=a.n_mut, parents_certified=float(c0.float().mean()),
               ref_round6=dict(erosion_gradient_drift_median=0.000471, clamp_distance_median=0.07159),
               probe=dict(bank_mean=float(pr_bank.mean()), bank_min=float(pr_bank.min()),
                          random_init_mean=float(pr_rnd.mean()), random_init_min=float(pr_rnd.min()),
                          random_init_max=float(pr_rnd.max()),
                          random_init_capability_mean=float(capability(core, game, rnd).mean())),
               rows=[])
    print(f"[mutscan] probe acc: bank {float(pr_bank.mean()):.4f}, random init {float(pr_rnd.mean()):.4f}", flush=True)
    for sg in [float(x) for x in a.sigmas.split(",")]:
        nz = torch.randn(par.shape, generator=gen, device=dev)
        M = par + sg * (par.norm(dim=1, keepdim=True) / math.sqrt(P)) * nz
        rel = ((M - par).norm(dim=1) / par.norm(dim=1))
        cert, u = copy_certified(instr, M, gen)
        vp = instr.verify_pair(M, par, gen)
        withpar = (vp["u"] > 0) & (vp["w"] > 0)
        cap = capability(core, game, M)
        per_core = cert.float().reshape(-1, a.n_mut).mean(1)
        pm = probe_decodability(core, game, instr, M[:: a.n_mut], gen)
        row = dict(sigma=sg, rel_edit_mean=float(rel.mean()), copy_certified=float(cert.float().mean()),
                   certified_with_parent=float(withpar.float().mean()), capability_mean=float(cap.mean()),
                   capability_min=float(cap.min()), u_median=float(u.median()),
                   per_core_keep_min=float(per_core.min()), per_core_keep_max=float(per_core.max()),
                   probe_acc_mean=float(pm.mean()))
        res["rows"].append(row)
        print(f"[mutscan] sigma={sg:g} rel={row['rel_edit_mean']:.3g} copy_cert={row['copy_certified']:.4f} "
              f"with_parent={row['certified_with_parent']:.4f} cap={row['capability_mean']:.4f}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "mutscan.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
