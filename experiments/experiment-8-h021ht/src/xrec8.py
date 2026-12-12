#!/usr/bin/env python3
"""Part S / cross-population evaluator: certified mutual cooperation between agent sets that may have different
architectures (heterogeneous sound fixed point, world8.HetPair) on the base 64-cell game, with each set's DefectRock-check
value d and its top bound F(8) as a function of the d it receives.

--set label=arch:path[:rows|res|fb]   one agent set per flag:
        path ends with _bank.pt / fb_bank.pt  -> bank cores; ':a-b' selects rows a..b-1 (default all)
        path is a final.pt / run directory      -> ':res' final residents (top half by fitness, default),
                                                   ':fb' FairBot-lineage agents (root >= 0)
--max_n     cap agents per set (fixed subsample)
--zero_sdr  also recompute the matrix with every agent's s_DR input weights zeroed (diagnostic only)
Writes <out>/<name>.json: labels, archs, n, cert / mutual / payoff matrices, per-set d (median, quartiles), F(8)(d)
(median over agents on a d grid), copy-certified share, and the matrices with s_DR zeroed if requested. Within-set
cells exclude self-pairs.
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
from core6 import Game  # noqa: E402
from arch8 import arch_from_spec  # noqa: E402
from world8 import World8, top_bound_vs_d, xplay_het  # noqa: E402
from common7 import copy_certified  # noqa: E402

D_GRID = (-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0)


def load_set(spec, dev, max_n, seed=0):
    label, rest = spec.split("=", 1)
    arch, path, *sel = rest.split(":")
    sel = sel[0] if sel else ""
    path = os.path.expandvars(path)
    if os.path.isdir(path):
        path = os.path.join(path, "final.pt")
    unfinished = None
    if not os.path.exists(path) and path.endswith("final.pt"):
        d = os.path.dirname(path)  # unfinished run: latest snapshot (TH, fit) + config from ckpt.pt
        snaps = [f for f in os.listdir(d) if f.startswith("snap_g")] if os.path.isdir(d) else []
        if not snaps or not os.path.exists(os.path.join(d, "ckpt.pt")):
            return label, arch, None, None
        unfinished = max(int(f[6:-3]) for f in snaps)
        st = torch.load(os.path.join(d, "ckpt.pt"), map_location=dev, weights_only=False)
        sn = torch.load(os.path.join(d, f"snap_g{unfinished}.pt"), map_location=dev, weights_only=False)
        st.update(TH=sn["TH"], root=sn["root"], fit=sn["fit"])
    else:
        st = torch.load(path, map_location=dev, weights_only=False)
    if path.endswith("bank.pt"):
        TH = st["theta"] if isinstance(st, dict) else st
        if sel:
            a, b = (int(x) for x in sel.split("-"))
            TH = TH[a:b]
    else:
        TH = st["TH"].to(dev)
        if sel == "fb":
            TH = TH[st["root"].to(dev) >= 0]
        else:
            fit = st["fit"].to(dev)
            E = int(fit.numel() * st["args"]["elite"]) if st["args"].get("sel", 1) else fit.numel()
            TH = TH[torch.argsort(fit, descending=True)[:E]]
    TH = TH.to(dev).float()
    if max_n and TH.shape[0] > max_n:
        g = torch.Generator().manual_seed(seed)
        TH = TH[torch.randperm(TH.shape[0], generator=g)[:max_n].to(dev)]
    return label, arch, TH, unfinished


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="xrec8")
    ap.add_argument("--max_n", type=int, default=32)
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--zero_sdr", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    game = Game(rho=0.5, device=dev)
    gen = torch.Generator(device=dev).manual_seed(4848)
    t0 = time.time()
    labels, archs, sets, info = [], [], [], {}
    for i, spec in enumerate(a.set):
        lab, arch, TH, unf = load_set(spec, dev, a.max_n, seed=i)
        if TH is None:
            print(f"[xrec8] {lab}: missing (not run / no output), skipped", flush=True)
            info.setdefault("_missing", []).append(lab)
            continue
        core = arch_from_spec(arch)
        W = World8("cert", game, core, device=dev)
        labels.append(lab)
        archs.append(arch)
        sets.append((TH, W))
        cert, u = copy_certified(W, TH, gen)
        d = W.dr_check(TH)
        F = top_bound_vs_d(W, TH, D_GRID)
        info[lab] = dict(arch=arch, n=int(TH.shape[0]), copy_cert=float(cert.float().mean()), u_median=float(u.median()),
                         d_median=float(d.median()), d_q25=float(d.quantile(0.25)), d_q75=float(d.quantile(0.75)),
                         F8_vs_d_median=[float(x) for x in F.median(0).values], d_grid=list(D_GRID),
                         sdr_weight_norm=float(TH[:, core.s_col_mask(1, dev)].norm(dim=1).median()),
                         unfinished_gen=unf)
        print(f"[xrec8] {lab} {arch} n={TH.shape[0]} copy-cert={info[lab]['copy_cert']:.3f} d={info[lab]['d_median']:+.2f} "
              f"F8(d)={[round(x, 2) for x in info[lab]['F8_vs_d_median']]}", flush=True)
    C, Mu, U = xplay_het(None, sets, a.M, gen, game)
    out = dict(labels=labels, archs=archs, info=info, cert=C.tolist(), mutual=Mu.tolist(), payoff=U.tolist(), M=a.M,
               note="cell (i, j) = fraction of ordered agent pairs (a in set i, b in set j; a != b within a set) with a "
                    "sound certified cooperative fixed point (Bound-cert, each side bounded with its own architecture)")
    print("[xrec8] cert matrix:", flush=True)
    for lab, row in zip(labels, C.tolist()):
        print(f"  {lab:14s} " + " ".join(f"{x:.3f}" for x in row), flush=True)
    if a.zero_sdr:
        z_sets = []
        for (TH, W) in sets:
            Z = TH.clone()
            Z[:, W.core.s_col_mask(1, dev)] = 0.0
            z_sets.append((Z, W))
        Cz, Muz, _ = xplay_het(None, z_sets, a.M, gen, game)
        out.update(cert_zero_sdr=Cz.tolist(), mutual_zero_sdr=Muz.tolist())
        print("[xrec8] cert matrix with s_DR weights zeroed:", flush=True)
        for lab, row in zip(labels, Cz.tolist()):
            print(f"  {lab:14s} " + " ".join(f"{x:.3f}" for x in row), flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, a.name + ".json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"[xrec8] done in {time.time() - t0:.0f}s -> {a.out}/{a.name}.json", flush=True)


if __name__ == "__main__":
    main()
