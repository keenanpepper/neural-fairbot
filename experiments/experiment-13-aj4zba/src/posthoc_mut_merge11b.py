#!/usr/bin/env python3
"""(round 11b, pod-side, POST HOC) Merge per-task posthoc_mut11b_*.json files into results/posthoc_mut11b.json:
per (condition, state) seed means of mutant retention (compatible parents) and reacquisition (incompatible parents)
by mutation scale, plus each state's own sigma and the sigma = 0 instrument check.
Usage: posthoc_mut_merge11b.py file1.json [file2.json ...]"""
import json
import os
import sys
from statistics import fmean

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
ORDER = ["R11 gen 40", "R11 gen 150", "R11 gen 250", "restore final", "restore-early final"]


def m(xs):
    xs = [x for x in xs if x is not None]
    return fmean(xs) if xs else None


def main():
    per = {}
    for p in sys.argv[1:]:
        d = json.load(open(p))
        for key, v in d["runs"].items():
            per.setdefault(key, {}).update(v)
    summ = {}
    for cond in ("C1", "C1sd"):
        for lab in ORDER:
            rows = [(int(k.split("-s")[-1]), v[lab]) for k, v in sorted(per.items())
                    if k.startswith(cond + "-") and lab in v]
            if not rows:
                continue
            sl_c = sorted({sl for _, r in rows for sl in r["retention"]})
            sl_i = sorted({sl for _, r in rows for sl in r["reacq"]})
            summ.setdefault(cond, {})[lab] = {
                "n_seeds": len(rows), "seeds": [s for s, _ in rows],
                "sigma_own": [r["sigma"] for _, r in rows], "sigma_own_mean": m([r["sigma"] for _, r in rows]),
                "n_compat_res": [r["n_compat_res"] for _, r in rows],
                "retention": {sl: m([r["retention"].get(sl) for _, r in rows]) for sl in sl_c},
                "retention_per_seed": {sl: [r["retention"].get(sl) for _, r in rows] for sl in sl_c},
                "reacq": {sl: m([r["reacq"].get(sl) for _, r in rows]) for sl in sl_i},
                "reacq_per_seed": {sl: [r["reacq"].get(sl) for _, r in rows] for sl in sl_i},
                "reacq_any": {sl: m([r["reacq_any"].get(sl) for _, r in rows]) for sl in sl_i},
                "noise_copies_compat_share": [r.get("noise_check", {}).get("copies_compat_share") for _, r in rows],
                "n_parents_compatible": [len({p["idx"] for p in r["parents"] if p["kind"] == "compatible"}) for _, r in rows],
                "n_parents_incompatible": [len({p["idx"] for p in r["parents"] if p["kind"] == "incompatible"}) for _, r in rows]}
    out = {"order": ORDER, "summary": summ, "per_run": per,
           "definitions": {"retention": "share of 128 one-step mutants of a compatible resident (compat >= 0.5) that stay "
                                        "compatible; up to 3 fittest compatible residents per state",
                           "reacq": "share of 128 one-step mutants of an incompatible resident that are compatible; up "
                                    "to 3 fittest incompatible residents per state",
                           "sigma": "own = the state's self-adapted mutation scale; numbers are fixed scales"}}
    json.dump(out, open(os.path.join(RES, "posthoc_mut11b.json"), "w"), indent=1)
    for cond, d in summ.items():
        for lab, r in d.items():
            print(cond, lab, "sigma_own", [round(x, 4) for x in r["sigma_own"]], "ncomp", r["n_compat_res"],
                  "ret", {k: (None if v is None else round(v, 3)) for k, v in r["retention"].items()},
                  "reacq", {k: (None if v is None else round(v, 4)) for k, v in r["reacq"].items()},
                  "noise", r["noise_copies_compat_share"])


if __name__ == "__main__":
    main()
