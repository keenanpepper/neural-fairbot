#!/usr/bin/env python3
"""(round 11b, cluster-side, POST HOC) Mutational robustness of predecessor compatibility.

Question: why does restoration recover only through surviving compatible lineages? Two quantities, measured with the
same mutation operator the market uses (TM = TP + sigma * |TP| / sqrt(P) * z, the state's own sigma, parent gene and
trigger copied):
  retention      : for a compatible resident (compat >= 0.5), the share of its N one-step mutants that stay compatible;
  reacquisition  : for an incompatible resident (compat < 0.5), the share of its N one-step mutants that are compatible.
compat = share of the K predecessors whose sound check certifies the agent (w > 0), from Pop11b.anc_side (the same
instrument as the market's r11b/compat_res_share). A sigma = 0 batch (N copies of one parent) measures instrument noise.

States per (condition, seed): Round 11 gens 40 (pre-fade), 150, 250 and the restore / restore-early finals when present.
Parents: up to NP compatible and NP incompatible residents, highest stored fitness first.
Writes $SILICO_EXPERIMENT_ARTIFACTS_DIR/analysis11b/posthoc_mut11b_<conds>_<seeds>.json.
Mutation scales: compatible parents at the state's own sigma and at fixed sigma 0.01, 0.003, 0.001 (the market's
one-fifth rule moves sigma between about 0.001 and 0.014 in these runs); incompatible parents at own sigma, 0.01, 0.03.
Usage: posthoc_mut11b.py [conds=C1,C1sd] [seeds=0,1,2] [NP=4] [states=all|r11_250]
       posthoc_mut11b.py task <i> <group=r11|fin> [NP=3]   (fan-out: one (cond, seed, state) per task index)
"""
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from evo11b import Pop11b, get_args  # noqa: E402

ART = os.environ["SILICO_EXPERIMENT_ARTIFACTS_DIR"]
R11 = "/shared/artifacts/silico/experiments/_flat/exp_01m9mtq09tfzprzaxg4ymgtjtt/market11"
M11B = os.path.join(ART, "market11b")
OUT = os.path.join(ART, "analysis11b")
THR = 0.5
SEED = 777
SIG_C = (0.01, 0.003, 0.001)
SIG_I = (0.01, 0.03)
GROUPS = {"r11": [f"R11 gen {g}" for g in (40, 150, 250)], "fin": ["restore final", "restore-early final"]}


def states_for(cond, s, which):
    if which == "r11_250":
        out = [("R11 gen 250", os.path.join(R11, f"{cond}-s{s}", "pop_g250.pt"))]
    else:
        out = [(f"R11 gen {g}", os.path.join(R11, f"{cond}-s{s}", f"pop_g{g:03d}.pt")) for g in (40, 150, 250)]
        out += [("restore final", os.path.join(M11B, f"R-{cond}-s{s}", "final.pt")),
                ("restore-early final", os.path.join(M11B, f"E-{cond}-s{s}", "final.pt"))]
    return [(lab, p) for lab, p in out if os.path.exists(p)]


@torch.no_grad()
def batch_compat(pop, TP, gene, trig, sigma, gen):
    N, P = pop.a.N, TP.numel()
    TP = TP.unsqueeze(0).expand(N, -1)
    nz = torch.randn(TP.shape, generator=gen, device=pop.dev)
    pop.TH = TP + sigma * (TP.norm(dim=1, keepdim=True) / math.sqrt(P)) * nz
    pop.gene = gene.expand(N).clone()
    pop.trig = trig.unsqueeze(0).expand(N, -1).clone()
    c, m, _, _ = pop.anc_side()
    return c, m


def main():
    only = None
    if len(sys.argv) > 1 and sys.argv[1] == "task":
        grp = GROUPS[sys.argv[3]]
        jobs = [(c, sd, lab) for c in ("C1", "C1sd") for sd in (0, 1, 2) for lab in grp]
        cond_, seed_, only = jobs[int(sys.argv[2])]
        conds, seeds = [cond_], [seed_]
        NP = int(sys.argv[4]) if len(sys.argv) > 4 else 3
        which = "all"
        tag = f"{cond_}-s{seed_}_{only.replace(' ', '_')}"
    else:
        conds = sys.argv[1].split(",") if len(sys.argv) > 1 else ["C1", "C1sd"]
        seeds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1, 2]
        NP = int(sys.argv[3]) if len(sys.argv) > 3 else 4
        which = sys.argv[4] if len(sys.argv) > 4 else "all"
        tag = f"{which}_{'-'.join(conds)}_{'-'.join(map(str, seeds))}"
    os.makedirs(OUT, exist_ok=True)
    outp = os.path.join(OUT, f"posthoc_mut11b_{tag}.json")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res_all = {"NP": NP, "thr": THR, "device": dev, "runs": {}}
    t0 = time.time()
    for cond in conds:
        for s in seeds:
            key = f"{cond}-s{s}"
            a, _ = get_args(["--resume_pop", os.path.join(R11, key, "pop_g250.pt"), "--lam_const", "0", "--gens", "0",
                             "--out", "/tmp/posthoc_mut11b", "--device", dev])
            a.wandb = 0
            pop = Pop11b(a)
            res_all["runs"][key] = {}
            for lab, path in states_for(cond, s, which):
                if only is not None and lab != only:
                    continue
                st = torch.load(path, map_location="cpu", weights_only=False)
                # set only what anc_side reads (pop.load would also restore RNG states saved on another device)
                pop.TH = st["TH"].to(pop.dev)
                pop.gene = st["gene"].to(pop.dev).bool()
                pop.trig = st["trig"].to(pop.dev)
                a0 = st["a0"] if "a0" in st else None
                sigma = float(st["sigma"])
                TH0, G0, T0 = pop.TH.clone(), pop.gene.clone(), pop.trig.clone()
                c0, m0, _, _ = pop.anc_side()
                resid = st["resident"].bool().nonzero().squeeze(1).tolist()
                fit = st["fit"].float()
                order = sorted(resid, key=lambda i: -float(fit[i]))
                comp = [i for i in order if float(c0[i]) >= THR][:NP]
                inc = [i for i in order if float(c0[i]) < THR][:NP]
                gen = torch.Generator(device=pop.dev).manual_seed(SEED)
                rec = {"path": path, "gen": int(st["g"]), "sigma": sigma, "n_res": len(resid),
                       "n_compat_res": int(sum(float(c0[i]) >= THR for i in resid)),
                       "compat_res_mean": float(c0[resid].mean()), "parents": []}
                if comp:   # instrument noise: sigma = 0 copies of the fittest compatible parent
                    c, _ = batch_compat(pop, TH0[comp[0]], G0[comp[0]], T0[comp[0]], 0.0, gen)
                    rec["noise_check"] = {"parent": comp[0], "parent_compat": float(c0[comp[0]]),
                                          "copies_compat_share": float((c >= THR).float().mean()),
                                          "copies_compat_mean": float(c.mean())}
                for kind, lst, grid in (("compatible", comp, SIG_C), ("incompatible", inc, SIG_I)):
                    for i in lst:
                      for sg_lab, sg in [("own", sigma)] + [(f"{x:g}", x) for x in grid]:
                        c, m = batch_compat(pop, TH0[i], G0[i], T0[i], sg, gen)
                        rec["parents"].append({"idx": i, "kind": kind, "sigma_label": sg_lab, "sigma": sg,
                                               "parent_compat": float(c0[i]),
                                               "a0": int(a0[i]) if a0 is not None else None,
                                               "mut_compat_share": float((c >= THR).float().mean()),
                                               "mut_compat_mean": float(c.mean()), "mut_any_share": float((c > 0).float().mean()),
                                               "mut_mutual_mean": float(m.mean())})
                def avg(kind, sl, key="mut_compat_share"):
                    v = [p[key] for p in rec["parents"] if p["kind"] == kind and p["sigma_label"] == sl]
                    return sum(v) / len(v) if v else None
                rec["retention"] = {sl: avg("compatible", sl) for sl in ["own"] + [f"{x:g}" for x in SIG_C]}
                rec["reacq"] = {sl: avg("incompatible", sl) for sl in ["own"] + [f"{x:g}" for x in SIG_I]}
                rec["reacq_any"] = {sl: avg("incompatible", sl, "mut_any_share") for sl in ["own"] + [f"{x:g}" for x in SIG_I]}
                rec["retention_mean"] = rec["retention"]["own"]
                rec["reacq_mean"] = rec["reacq"]["own"]
                pop.TH, pop.gene, pop.trig = TH0, G0, T0
                res_all["runs"][key][lab] = rec
                print(f"{key} {lab:20s} sigma {sigma:.4f} n_compat_res {rec['n_compat_res']:2d} "
                      f"retention {rec['retention']} reacq {rec['reacq']} "
                      f"noise {rec.get('noise_check', {}).get('copies_compat_share')} [{time.time() - t0:.0f}s]", flush=True)
                json.dump(res_all, open(outp, "w"))
    print("wrote", outp, flush=True)


if __name__ == "__main__":
    main()
