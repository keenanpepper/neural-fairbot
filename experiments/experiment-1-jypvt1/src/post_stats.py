"""Post-hoc descriptive statistics computed pod-side (CPU) from final weights and eval outputs.

1. Code distance of partial permutations: mean relative L2 distance ||theta_sigma - theta|| / ||theta||
   for k hidden units moved (same k-cycle construction as the evaluated partial-permutation probe),
   so the partial-permutation P(C) curve can be placed on the same code-distance axis as the 2x2 variants.
2. Seed-bootstrap intervals for the budgeted-forger eps50 per condition and for the
   pre-registered C2-vs-C1 comparison (ratio of eps50).

Usage: python src/post_stats.py --weights DIR_WITH_final_<COND>.pt --raw results/raw --out results
These are descriptive additions computed after the final evaluation; they do not change any
pre-registered probe or score.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from core import Arch  # noqa: E402
from analyze import eps50  # noqa: E402

CONDS = ["C1", "C2", "C3", "C4", "C2sg"]
KS = [0, 2, 4, 8, 16, 24, 32]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n_perm", type=int, default=64)
    a = ap.parse_args()
    gen = torch.Generator().manual_seed(777)
    rng = np.random.default_rng(778)
    out = {"partial_perm_distance": {}, "eps50_bootstrap": {}, "note": __doc__.split("\n")[0]}
    pp = {}
    for c in CONDS:
        st = torch.load(os.path.join(a.weights, f"final_{c}.pt"), map_location="cpu", weights_only=False)
        ac = st["arch"]
        arch = Arch(ac["H"], ac["C"], self_read=ac["self_read"], in_gain=ac["in_gain"])
        L = st["L"].float()
        A = L.reshape(-1, L.shape[-1])
        n = A.shape[0]
        d = {}
        for k in KS:
            Ar = A.repeat_interleave(a.n_perm, 0)
            sig = arch.random_sigmas(n * a.n_perm, gen, "cpu", k=k)
            Ap = arch.permute(Ar, sig)
            rel = ((Ap - Ar).norm(dim=1) / Ar.norm(dim=1)).view(n, a.n_perm).mean(1)
            d[str(k)] = {"mean": float(rel.mean()), "min": float(rel.min()), "max": float(rel.max())}
        sig = arch.random_sigmas(n * a.n_perm, gen, "cpu")
        Ar = A.repeat_interleave(a.n_perm, 0)
        rel = ((arch.permute(Ar, sig) - Ar).norm(dim=1) / Ar.norm(dim=1))
        d["full_random"] = {"mean": float(rel.mean()), "min": float(rel.min()), "max": float(rel.max())}
        out["partial_perm_distance"][c] = d
        # eps50 bootstrap over seeds
        ev = json.load(open(os.path.join(a.raw, f"eval_{c}.json")))
        fg = ev["forger"]
        succ = np.array(fg["success_any"], float)
        S = len(ev["seeds"])
        nl = succ.shape[0] // S
        seed_curves = np.stack([succ[s * nl:(s + 1) * nl].mean(0) for s in range(S)])  # [S,E]
        pp[c] = seed_curves
        bs = []
        for _ in range(10000):
            idx = rng.integers(0, S, S)
            bs.append(eps50(fg["eps"], seed_curves[idx].mean(0))["value"])
        bs = np.array(bs)
        point = eps50(fg["eps"], seed_curves.mean(0))
        out["eps50_bootstrap"][c] = {"point": point["value"], "censored": point["censored"],
                                     "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                                     "eps": fg["eps"], "seed_curves": seed_curves.tolist()}
    # pre-registered relative comparison: eps50(C2) / eps50(C1), independent seed resampling per condition
    eps = out["eps50_bootstrap"]["C1"]["eps"]
    ratios = []
    for _ in range(10000):
        i1 = rng.integers(0, pp["C1"].shape[0], pp["C1"].shape[0])
        i2 = rng.integers(0, pp["C2"].shape[0], pp["C2"].shape[0])
        e1 = eps50(eps, pp["C1"][i1].mean(0))["value"]
        e2 = eps50(eps, pp["C2"][i2].mean(0))["value"]
        ratios.append(e2 / e1)
    ratios = np.array(ratios)
    pt = out["eps50_bootstrap"]["C2"]["point"] / out["eps50_bootstrap"]["C1"]["point"]
    out["eps50_ratio_C2_over_C1"] = {"point": pt, "lo": float(np.percentile(ratios, 2.5)),
                                    "hi": float(np.percentile(ratios, 97.5)),
                                    "p_ratio_gt_1": float((ratios > 1).mean())}
    json.dump(out, open(os.path.join(a.out, "post_stats.json"), "w"), indent=1)
    for c in CONDS:
        d = out["partial_perm_distance"][c]
        e = out["eps50_bootstrap"][c]
        print(c, {k: round(v["mean"], 3) for k, v in d.items()}, "eps50", round(e["point"], 4), [round(e["lo"], 4), round(e["hi"], 4)])
    print("ratio C2/C1", out["eps50_ratio_C2_over_C1"])


if __name__ == "__main__":
    main()
