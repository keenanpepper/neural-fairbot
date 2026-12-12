#!/usr/bin/env python3
"""Round-8 final-population evaluation of Part C groups (grown game) and base-game groups (Parts R / S / P).

--group label=<root>:<run>,<run>,...    runs of one condition (one per seed), in seed order
For each group and each run's residents (top half by fitness for selection runs, all agents for gradient-only runs):
  xseed       cross-seed matrix of certified mutual cooperation between the runs' residents (whole-game Bound-cert;
              for grown-game groups also on the old region only) -> off-diagonal mean with population bootstrap
  founders    certified mutual cooperation with the run's founders (pre-growth residents for Part C, bank cores for base
              runs; all founders), on the founders' domain (old region), with which side's certificate fails, and the
              same after zeroing the residents' s_DR input weights (diagnostic only); for Part C also with the round 7
              bank founders of the start population's seed (--r7_bank, rows 32*seed..)
  d / F8      residents' DefectRock-check value d (whole game and old region) and the top bound F(8) on the old region as
              a function of the d received (median over residents); founders' d
  clamp       (--clamp_n > 0) clamp distance (round 6 clamp6, probe on every cell of the run's game) of up to clamp_n
              copy-certified residents (whole game; if none, old-region-certified residents on the old region, flagged)
  refs        (base 64-wide groups) cooperation and certified rate of the round 6 reference FairBot / PrudentBot with the
              residents, and residents' cooperation with CooperateRock / DefectRock (slide-33 row)
Writes <out>/eval8c.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from core6 import Core, Game  # noqa: E402
from arch8 import arch_from_spec  # noqa: E402
from game8 import Game2  # noqa: E402
from world8 import World8, top_bound_vs_d  # noqa: E402
from common7 import capability, copy_certified  # noqa: E402
from eval7 import boot_offdiag, xplay  # noqa: E402
from clamp6 import clamp_distance  # noqa: E402

EXP_DIR = os.path.dirname(HERE)
T = lambda x: x.detach().cpu().tolist() if torch.is_tensor(x) else x


def available(root, run, allow_snap):
    d = os.path.join(os.path.expandvars(root), run)
    if os.path.exists(os.path.join(d, "final.pt")):
        return True
    return allow_snap and os.path.exists(os.path.join(d, "ckpt.pt")) and any(
        f.startswith("snap_g") for f in os.listdir(d))


def load(root, run, dev):
    d = os.path.join(os.path.expandvars(root), run)
    if os.path.exists(os.path.join(d, "final.pt")):
        st = torch.load(os.path.join(d, "final.pt"), map_location=dev, weights_only=False)
    else:  # unfinished run (paused at the time limit): latest snapshot population + fitness, config from ckpt.pt
        st = torch.load(os.path.join(d, "ckpt.pt"), map_location=dev, weights_only=False)
        gs = max(int(f[6:-3]) for f in os.listdir(d) if f.startswith("snap_g") and f.endswith(".pt"))
        sn = torch.load(os.path.join(d, f"snap_g{gs}.pt"), map_location=dev, weights_only=False)
        st.update(TH=sn["TH"], tag=sn["tag"], root=sn["root"], fit=sn["fit"], unfinished_gen=gs)
    fit = st["fit"].to(dev)
    sel = st["args"].get("sel", 1)
    E = int(fit.numel() * st["args"]["elite"]) if sel else fit.numel()
    res = torch.argsort(fit, descending=True)[:E]
    return st, st["TH"].to(dev), res


@torch.no_grad()
def pair_stats(W, A, B, gen, M=32, chunk=4096):
    ia = torch.arange(A.shape[0], device=A.device).repeat_interleave(B.shape[0])
    ib = torch.arange(B.shape[0], device=A.device).repeat(A.shape[0])
    ce, sa, sb, mu = [], [], [], []
    for s in range(0, ia.numel(), chunk):
        x, y = A[ia[s:s + chunk]], B[ib[s:s + chunk]]
        c, cell = W.game.sample((x.shape[0], M), gen)
        o = W.pair(x, y, c, W.game.k[cell], gen)
        ce.append(((o["u"] > 0) & (o["w"] > 0)).float())
        sa.append((o["w"] > 0).float())        # B (the other side) certifies A
        sb.append((o["u"] > 0).float())        # A certifies B
        mu.append(o["pA"].mean(1) * o["pX"].mean(1))
    f = lambda L: float(torch.cat(L).mean())
    return dict(cert=f(ce), other_certifies_res=f(sa), res_certifies_other=f(sb), mutual=f(mu), n_pairs=int(ia.numel()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="eval8c")
    ap.add_argument("--max_res", type=int, default=48)
    ap.add_argument("--clamp_n", type=int, default=12)
    ap.add_argument("--clamp_steps", type=int, default=300)
    ap.add_argument("--r7_bank", default="")
    ap.add_argument("--refs_json", default="results/r6_nets/slide33_refs.json")
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--allow_snap", type=int, default=1, help="evaluate unfinished runs from their latest snapshot")
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=dev).manual_seed(8484)
    t0 = time.time()
    out = {}
    rj = json.load(open(a.refs_json if os.path.isabs(a.refs_json) else os.path.join(EXP_DIR, a.refs_json)))
    refs = {k: torch.tensor(rj[k], dtype=torch.float32, device=dev) for k in ("fairbot", "prudent")}
    r7bank = None
    if a.r7_bank:
        b = torch.load(os.path.expandvars(a.r7_bank), map_location=dev, weights_only=False)
        r7bank = b["theta"] if isinstance(b, dict) else b
    for spec in a.group:
        label, rest = spec.split("=", 1)
        root, runs = rest.rsplit(":", 1)
        runs_all = runs.split(",")
        runs = [r for r in runs_all if available(root, r, a.allow_snap)]
        missing = [r for r in runs_all if r not in runs]
        if missing:
            print(f"[eval8c] {label}: missing (not run / no output) {missing}", flush=True)
        if not runs:
            out[label] = {"runs": [], "missing": missing}
            continue
        loaded = [load(root, r, dev) for r in runs]
        args0 = loaded[0][0]["args"]
        core = arch_from_spec(args0.get("arch", "64"))
        grow = args0.get("game", "base") == "grow"
        if grow:
            game = Game2(args0["gx"], args0["gy"], device=dev)
            g_old = game.sub("old")
        else:
            game = g_old = Game(rho=0.5, device=dev)
        Wall = World8("cert", game, core, device=dev)
        Wold = World8("cert", g_old, core, device=dev) if grow else Wall
        g = {"runs": runs, "missing": missing, "grow": grow, "arch": core.tag, "per_run": [],
             "unfinished": {r: int(st["unfinished_gen"]) for (st, _, _), r in zip(loaded, runs)
                            if "unfinished_gen" in st}}
        sets = []
        for (st, TH, res), run in zip(loaded, runs):
            Rs = TH[res][: a.max_res]
            sets.append(Rs)
            pr = {"run": run, "n_res": int(Rs.shape[0])}
            cw, uw = copy_certified(Wall, Rs, gen)
            pr["copy_cert_whole"] = float(cw.float().mean())
            if grow:
                co, _ = copy_certified(Wold, Rs, gen)
                pr["copy_cert_old"] = float(co.float().mean())
                pr["cap_old"] = float(capability(core, g_old, Rs).mean())
                pr["cap_new"] = float(capability(core, game.sub("new"), Rs).mean())
            else:
                pr["capability"] = float(capability(core, game, Rs).mean())
            d_all = Wall.dr_check(Rs)
            pr["d_whole_median"] = float(d_all.median())
            pr["d_old_median"] = float(Wold.dr_check(Rs).median())
            pr["F8_old_vs_d_median"] = T(top_bound_vs_d(Wold, Rs).median(0).values)
            pr["sdr_weight_norm_median"] = float(Rs[:, core.s_col_mask(1, dev)].norm(dim=1).median())
            F = st["ROOTS"].to(dev)
            if F.shape[0]:
                pr["founders_n"] = int(F.shape[0])
                pr["founders_d_old_median"] = float(Wold.dr_check(F).median())
                pr["founders"] = pair_stats(Wold, Rs, F, gen, a.M)
                Z = Rs.clone()
                Z[:, core.s_col_mask(1, dev)] = 0.0
                pr["founders_zero_sdr"] = pair_stats(Wold, Z, F, gen, a.M)
                rk = st.get("root_kind")
                if rk is not None and bool((rk == 5).any()):
                    rk = rk.to(dev)
                    pr["founders_pb"] = pair_stats(Wold, Rs, F[rk == 5], gen, a.M)
                    pr["founders_fb"] = pair_stats(Wold, Rs, F[rk != 5], gen, a.M)
                    tag = st["tag"].to(dev)[res][: a.max_res]
                    pr["res_pb_lineage_share"] = float((tag == 5).float().mean())
            if grow and r7bank is not None:
                sp = st["args"].get("start_pop", "")
                mm = re.findall(r"-s(\d+)", sp)
                s7 = int(mm[-1]) if mm else None
                if s7 is not None:
                    pr["r7_founders"] = pair_stats(Wold, Rs, r7bank[32 * s7: 32 * s7 + 32], gen, a.M)
                    pr["r7_founders_seed"] = s7
            if core.P == Core(64).P and not grow:
                for nm, Rf in refs.items():
                    pr[f"ref_{nm}"] = pair_stats(Wall, Rs, Rf, gen, a.M)
                    c, cell = game.sample((Rs.shape[0], a.M), gen)
                    o = Wall.pair(Rs, Rf.expand(Rs.shape[0], -1), c, game.k[cell], gen)
                    pr[f"ref_{nm}_coop_toward_res"] = float(o["pX"].mean())
                    pr[f"res_coop_toward_ref_{nm}"] = float(o["pA"].mean())
                for rk_ in ("CR", "DR"):
                    c, cell = game.sample((Rs.shape[0], a.M), gen)
                    z, _ = Wall.vs_rock(Rs, rk_, c, game.k[cell])
                    pr[f"res_coop_{rk_}"] = float(Core.pk_from_logits(z, game.k[cell]).mean())
            if a.clamp_n:
                use, gcl, Wcl, flag = None, game, Wall, "whole"
                if bool(cw.any()):
                    use = Rs[cw][: a.clamp_n]
                elif grow:
                    co_, _ = copy_certified(Wold, Rs, gen)
                    if bool(co_.any()):
                        use, gcl, Wcl, flag = Rs[co_][: a.clamp_n], g_old, Wold, "old_region_fallback"
                if use is not None and use.shape[0]:
                    v = Wcl.verify_pair(use, use, gen)
                    s_in = torch.stack([v["w"], v["dA"]], 1)
                    r = clamp_distance(core.hidden, use, s_in, gcl, steps=a.clamp_steps, core=core, seed=8)
                    pr["clamp"] = dict(n=int(use.shape[0]), domain=flag, dist=T(r["dist"]),
                                       median=float(r["dist"].median()), acc0=T(r["acc0"]))
                else:
                    pr["clamp"] = dict(n=0, domain="none certified")
            g["per_run"].append(pr)
            print(f"[eval8c] {label} {run}: copy-cert whole={pr['copy_cert_whole']:.3f} d={pr['d_whole_median']:+.2f} "
                  f"founders={pr.get('founders', {}).get('cert', float('nan')):.3f} "
                  f"zero-sdr={pr.get('founders_zero_sdr', {}).get('cert', float('nan')):.3f} "
                  f"clamp={pr.get('clamp', {}).get('median', float('nan'))} ({time.time() - t0:.0f}s)", flush=True)
        if len(sets) > 1:
            C, Mu, U = xplay(Wall, sets, a.M, gen)
            g["xseed_whole"] = dict(cert=T(C), mutual=T(Mu), cert_offdiag=boot_offdiag(C),
                                    cert_diag_mean=float(C.diagonal().mean()))
            if grow:
                C2, Mu2, _ = xplay(Wold, sets, a.M, gen)
                g["xseed_old"] = dict(cert=T(C2), mutual=T(Mu2), cert_offdiag=boot_offdiag(C2),
                                      cert_diag_mean=float(C2.diagonal().mean()))
            print(f"[eval8c] {label} xseed whole off-diag {g['xseed_whole']['cert_offdiag']}", flush=True)
        out[label] = g
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, a.name + ".json"), "w") as fh:
            json.dump(out, fh)
    print(f"[eval8c] done in {time.time() - t0:.0f}s -> {a.out}/{a.name}.json", flush=True)


if __name__ == "__main__":
    main()
