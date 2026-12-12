#!/usr/bin/env python3
"""(round 11b, cluster-side, POST HOC) Willingness vs legibility of successors toward their predecessors.

Question: when predecessors stop cooperating with a successor, is it because the successor would no longer cooperate
even when the predecessor's cooperation is proven to it (lost willingness), or because the predecessor can no longer
prove the successor cooperates (lost legibility)?

For each (condition, seed):
  1 Historical inputs. In Round 11's pre-fade population (gen 40, predecessor weight 1), play every resident against
    every predecessor with the predecessor world (old region, sound fixed point). From certified pairs (u > 0 and
    w > 0) record, per predecessor k, the median s_me input u_k and s_DR input dA_k that the successor received.
  2 For each test population (Round 11 gens 40/100/150/250, restore / control / restore-early / purged finals), for
    each resident A and predecessor k:
      legible_Ak  = predecessor k certifies A in the actual sound check (w > 0, A's own gene; same instrument as
                    anchor/pred_certifies_res);
      willing_Ak  = A's cooperation probability on old-region contexts when fed the historical inputs (u_k, dA_k),
                    i.e. core.logits(A, xin(u_k, dA_k, c)), mean over 32 contexts;
      actual_Ak   = A's cooperation probability in the actual match, and mutual = pA * pX.
    Per resident: willing = mean_k willing_Ak >= 0.5; legible = mean_k legible_Ak >= 0.5; 2x2 shares over residents.
Writes $SILICO_EXPERIMENT_ARTIFACTS_DIR/analysis11b/posthoc11b.json. Runs on CPU or GPU.
Usage: posthoc11b.py [conds=C1,C1sd] [seeds=0,1,2] [which=all|r11|fin]
  which=r11: Round 11 gens only; fin: round-11b finals only; all: both. Output analysis11b/posthoc11b_<which>_<conds>_<seeds>.json
  (posthoc11b.json for the default full call).
"""
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from evo11b import Pop11b, get_args  # noqa: E402
from core6 import Core  # noqa: E402

ART = os.environ["SILICO_EXPERIMENT_ARTIFACTS_DIR"]
R11 = "/shared/artifacts/silico/experiments/_flat/exp_01m9mtq09tfzprzaxg4ymgtjtt/market11"
M11B = os.path.join(ART, "market11b")
OUT = os.path.join(ART, "analysis11b")
MCTX = 32
SEED = 424242
PRE = 40


def pops_for(cond, s, which):
    out = []
    if which in ("all", "r11"):
        out += [(f"R11 gen {g}", os.path.join(R11, f"{cond}-s{s}", f"pop_g{g:03d}.pt")) for g in (PRE, 100, 150, 250)]
    if which in ("all", "fin"):
        for arm, lab in (("R", "restore"), ("K", "control"), ("E", "restore-early"), ("P", "purged")):
            out.append((f"{lab} final", os.path.join(M11B, f"{arm}-{cond}-s{s}", "final.pt")))
    return [(lab, p) for lab, p in out if os.path.exists(p)]


@torch.no_grad()
def play(pop, TH, G, res, gen, hist=None, chunk=1024):
    W, ANC, core, game = pop.W_anc, pop.ANC, pop.core, pop.game_old
    A, GA = TH[res], G[res]
    n, K = A.shape[0], ANC.shape[0]
    ia = torch.arange(n, device=pop.dev).repeat_interleave(K)
    ib = torch.arange(K, device=pop.dev).repeat(n)
    ones = torch.ones(ia.numel(), dtype=torch.bool, device=pop.dev)
    acc = {k: [] for k in ("u", "w", "dA", "pA", "pX", "will")}
    for s0 in range(0, ia.numel(), chunk):
        a_, b_ = ia[s0:s0 + chunk], ib[s0:s0 + chunk]
        m = a_.numel()
        samps = W.draw(m, gen)
        v = W.verify_pair(A[a_], ANC[b_], gen, GA[a_], ones[:m], samps)
        c, cell = game.sample((m, MCTX), gen)
        kc = game.k[cell]
        zA = core.logits(A[a_], W.xin(v["u"], v["dA"], c))
        zX = core.logits(ANC[b_], W.xin(v["w"], v["dX"], c))
        acc["u"].append(v["u"]); acc["w"].append(v["w"]); acc["dA"].append(v["dA"])
        acc["pA"].append(Core.pk_from_logits(zA, kc).mean(1)); acc["pX"].append(Core.pk_from_logits(zX, kc).mean(1))
        if hist is not None:
            uh, dh = hist["u"][b_], hist["dA"][b_]
            zH = core.logits(A[a_], W.xin(uh, dh, c))
            acc["will"].append(Core.pk_from_logits(zH, kc).mean(1))
    o = {k: torch.cat(v).view(n, K) for k, v in acc.items() if v}
    return o


def main():
    conds = sys.argv[1].split(",") if len(sys.argv) > 1 else ["C1", "C1sd"]
    seeds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1, 2]
    which = sys.argv[3] if len(sys.argv) > 3 else "all"
    os.makedirs(OUT, exist_ok=True)
    default = len(sys.argv) <= 1
    tag = f"posthoc11b_{which}_{'-'.join(conds)}_{'-'.join(map(str, seeds))}.json"
    outp = os.path.join(OUT, "posthoc11b.json" if default else tag)
    res_all = {}
    t0 = time.time()
    for cond in conds:
        for s in seeds:
            pre = os.path.join(R11, f"{cond}-s{s}", f"pop_g{PRE:03d}.pt")
            a, st_pre = get_args(["--resume_pop", pre, "--lam_const", "0", "--gens", "0", "--out", "/tmp/posthoc11b",
                                  "--device", "cuda" if torch.cuda.is_available() else "cpu"])
            a.wandb = 0
            pop = Pop11b(a)
            assert torch.equal(st_pre["ANC"].to(pop.dev), pop.ANC)
            K = pop.ANC.shape[0]
            gen = torch.Generator(device=pop.dev).manual_seed(SEED)
            TH, G = st_pre["TH"].to(pop.dev), st_pre["gene"].to(pop.dev).bool()
            res = st_pre["resident"].to(pop.dev).bool().nonzero().squeeze(1)
            o = play(pop, TH, G, res, gen)
            ok = (o["u"] > 0) & (o["w"] > 0)
            u_med = torch.zeros(K, device=pop.dev)
            d_med = torch.zeros(K, device=pop.dev)
            for k in range(K):
                sel = ok[:, k]
                if bool(sel.any()):
                    u_med[k] = o["u"][sel, k].median()
                    d_med[k] = o["dA"][sel, k].median()
                else:
                    u_med[k] = o["u"][ok].median()
                    d_med[k] = o["dA"][ok].median()
            hist = {"u": u_med, "dA": d_med}
            key = f"{cond}-s{s}"
            res_all[key] = {"hist": {"n_cert_pairs": int(ok.sum()), "n_pairs": int(ok.numel()),
                                     "u_med": [round(float(x), 4) for x in u_med],
                                     "dA_med": [round(float(x), 4) for x in d_med],
                                     "u_all_med": float(o["u"][ok].median()) if bool(ok.any()) else None},
                            "pops": {}}
            for lab, path in pops_for(cond, s, which):
                st = torch.load(path, map_location=pop.dev, weights_only=False)
                assert torch.equal(st["ANC"].to(pop.dev), pop.ANC), path
                TH, G = st["TH"].to(pop.dev), st["gene"].to(pop.dev).bool()
                res = st["resident"].to(pop.dev).bool().nonzero().squeeze(1)
                gen = torch.Generator(device=pop.dev).manual_seed(SEED)
                o = play(pop, TH, G, res, gen, hist=hist)
                will = o["will"].mean(1)
                leg = (o["w"] > 0).float().mean(1)
                W_, L_ = will >= 0.5, leg >= 0.5
                r = {"path": path, "gen": int(st["g"]), "n_res": int(res.numel()),
                     "willing_share": float(W_.float().mean()), "legible_share": float(L_.float().mean()),
                     "WL": float((W_ & L_).float().mean()), "WnL": float((W_ & ~L_).float().mean()),
                     "nWL": float((~W_ & L_).float().mean()), "nWnL": float((~W_ & ~L_).float().mean()),
                     "will_mean": float(will.mean()), "leg_mean": float(leg.mean()),
                     "actual_coop_mean": float(o["pA"].mean()), "pred_coop_mean": float(o["pX"].mean()),
                     "mutual_mean": float((o["pA"] * o["pX"]).mean()),
                     "succ_certifies_pred": float((o["u"] > 0).float().mean()),
                     "proof_gene_share": float(G[res].float().mean()),
                     "will_per_res": [round(float(x), 4) for x in will],
                     "leg_per_res": [round(float(x), 4) for x in leg]}
                res_all[key]["pops"][lab] = r
                print(f"{key} {lab:22s} gen {r['gen']:3d} willing {r['willing_share']:.3f} legible {r['legible_share']:.3f} "
                      f"WL {r['WL']:.3f} WnL {r['WnL']:.3f} nWL {r['nWL']:.3f} nWnL {r['nWnL']:.3f} "
                      f"mutual {r['mutual_mean']:.3f} proofgene {r['proof_gene_share']:.2f} "
                      f"[{time.time() - t0:.0f}s]", flush=True)
            json.dump(res_all, open(outp, "w"))
    print("wrote", outp, flush=True)


if __name__ == "__main__":
    main()
