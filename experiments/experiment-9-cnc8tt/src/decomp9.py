"""Post hoc (exploratory): where does the warm lineage's payoff edge over the scratch lineage come from?
Rebuilds each market run's generation-0 population (start=market, same args as the run) and averages, over --reps
independent evaluations, each agent's payoff split into population matches (by opponent lineage), the four rocks and
the frozen predecessors (anchors). Reports warm-minus-scratch means per component, per run.

    PYTHONPATH=src uv run python src/decomp9.py --root $ART/market --runs M-cert-s0,... --out $ART/market/decomp9.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from evo9 import TAGS, Pop, get_args  # noqa: E402


@torch.no_grad()
def decompose(run_dir, reps, dev):
    st = torch.load(os.path.join(run_dir, "final.pt"), map_location="cpu", weights_only=False)
    a = get_args(["--out", "/tmp/decomp9"])
    for k, v in st["args"].items():
        setattr(a, k, v)
    a.wandb, a.device = 0, dev
    pop = Pop(a)
    N, R = a.N, a.R
    tag = pop.tag
    names = {v: k for k, v in TAGS.items()}
    acc = {}
    for rep in range(reps):
        ia, ib, r, Urk, Prk, fit = pop.evaluate()
        # population matches: payoff per agent, split by opponent lineage
        comp = {}
        for t_opp in torch.unique(tag).tolist():
            u = torch.zeros(N, device=pop.dev)
            mA = tag[ib] == t_opp
            mB = tag[ia] == t_opp
            u.index_add_(0, ia[mA], r["UA"][mA]).index_add_(0, ib[mB], r["UB"][mB])
            comp[f"pop_vs_{names[t_opp]}"] = u / R
        for j, nm in enumerate(("CR", "DR", "netC", "netD")):
            comp[f"rock_{nm}"] = Urk[:, j]
        q = pop.anc_r
        K = pop.ANC.shape[0]
        ua = torch.zeros(N, device=pop.dev).index_add_(0, q["ja"], q["UA"]) / K
        comp["anchors"] = ua
        ce = ((q["u"] > 0) & (q["w"] > 0)).float()
        comp["anchors_verified"] = torch.zeros(N, device=pop.dev).index_add_(0, q["ja"], ce) / K
        comp["fitness"] = fit
        for k, v in comp.items():
            acc[k] = acc.get(k, 0) + v / reps
    out = {"n": {names[t]: int((tag == t).sum()) for t in torch.unique(tag).tolist()}, "by_lineage": {}}
    for t in torch.unique(tag).tolist():
        sel = tag == t
        out["by_lineage"][names[t]] = {k: float(v[sel].mean()) for k, v in acc.items()}
    if "warm" in out["by_lineage"] and "scratch" in out["by_lineage"]:
        w, s = out["by_lineage"]["warm"], out["by_lineage"]["scratch"]
        out["warm_minus_scratch"] = {k: w[k] - s[k] for k in w}
    # weights used in fitness: (R population matches + rocks with cr_weight + K anchors) / (R + sum w + K)
    out["fitness_weights"] = dict(R=R, rocks=[a.cr_weight, 1.0, a.cr_weight, 1.0], K=K)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    res = {"note": "generation-0 market populations, mean over reps evaluations; exploratory post hoc", "runs": {}}
    for run in a.runs.split(","):
        res["runs"][run] = decompose(os.path.join(a.root, run), a.reps, a.device)
        d = res["runs"][run].get("warm_minus_scratch", {})
        print(run, json.dumps({k: round(v, 4) for k, v in d.items()}), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("->", a.out)


if __name__ == "__main__":
    main()
