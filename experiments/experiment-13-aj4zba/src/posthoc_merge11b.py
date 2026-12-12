#!/usr/bin/env python3
"""(round 11b, pod-side, POST HOC) Merge per-task posthoc11b_*.json files (fetched from the cluster) into
results/posthoc11b.json, with seed-mean 2x2 shares (willing/legible) per condition and population state.
Usage: posthoc_merge11b.py file1.json [file2.json ...]"""
import json
import os
import sys
from statistics import fmean

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
KEYS = ("WL", "WnL", "nWL", "nWnL", "willing_share", "legible_share", "will_mean", "leg_mean", "mutual_mean",
        "actual_coop_mean", "pred_coop_mean", "succ_certifies_pred", "proof_gene_share")
ORDER = ["R11 gen 40", "R11 gen 100", "R11 gen 150", "R11 gen 250", "control final", "restore final",
         "restore-early final", "purged final"]


def main():
    per = {}
    for p in sys.argv[1:]:
        d = json.load(open(p))
        for key, v in d.items():
            per.setdefault(key, {"hist": v["hist"], "pops": {}})
            per[key]["pops"].update(v["pops"])
    summ = {}
    for cond in ("C1", "C1sd"):
        for lab in ORDER:
            rows = [(int(k.split("-s")[-1]), v["pops"][lab]) for k, v in sorted(per.items())
                    if k.startswith(cond + "-") and lab in v["pops"]]
            if not rows:
                continue
            summ.setdefault(cond, {})[lab] = {
                "n_seeds": len(rows), "seeds": [s for s, _ in rows], "gen": [r["gen"] for _, r in rows],
                **{k: fmean([r[k] for _, r in rows]) for k in KEYS},
                "per_seed": {k: [round(r[k], 4) for _, r in rows] for k in KEYS}}
    out = {"order": ORDER, "summary": summ, "per_run": per,
           "definitions": {"willing": "resident's cooperation probability on old-region contexts when fed the median "
                                      "verification inputs it received from that predecessor in certified pre-fade "
                                      "(R11 gen 40) matches, averaged over predecessors, >= 0.5",
                           "legible": "share of predecessors whose sound check certifies the resident (w > 0) >= 0.5"}}
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(os.path.join(RES, "posthoc11b.json"), "w"), indent=1)
    for cond, d in summ.items():
        for lab, r in d.items():
            print(f"{cond:5s} {lab:20s} n={r['n_seeds']} WL {r['WL']:.3f} WnL {r['WnL']:.3f} nWL {r['nWL']:.3f} "
                  f"nWnL {r['nWnL']:.3f} will {r['will_mean']:.3f} leg {r['leg_mean']:.3f} mutual {r['mutual_mean']:.3f}")


if __name__ == "__main__":
    main()
