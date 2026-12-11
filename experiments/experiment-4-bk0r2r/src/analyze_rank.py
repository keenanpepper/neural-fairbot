"""Part 3 analysis: does round 3's body index survive rank-matched preserving variants?

Input: results/rank_control/raw/rank_control_<cfg>.json (from src/rank_control.py).
For each config and radius, eligible agents (P(C | exact self) > 0.5), both arms accepted:
  orig body FTI        P(A -> body pres, round 3)  - P(A -> body def, round 3)
  rank-k body FTI      P(A -> rank-k body pres)    - P(A -> body def, round 3)       k in {3, 5, 8, 30}; primary k = 5
  both-rank-5 FTI      P(A -> rank-5 body pres)    - P(A -> rank-5 body def)
Pooled = per agent, mean over radii where both arms were accepted, then seed bootstrap (round-3 statistics).
Writes results/rank_control/summary.json, fti_table.csv, cells.csv.
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "r3"))
from analyze3 import boot, seed_means  # noqa: E402

CFGS = ["gru_canon-R3", "gru_canon-R3nc", "r2-gru_canon-C5"]


def main(raw="results/rank_control/raw", out="results/rank_control"):
    res, rows_csv, cells_csv = {}, [], []
    for cfg in CFGS:
        p = os.path.join(raw, f"rank_control_{cfg}.json")
        if not os.path.exists(p):
            continue
        e = json.load(open(p))
        n = e["n_agents"]
        S = len(e["seeds"])
        nl = n // S
        sm = lambda v, m=None: seed_means(v, S, nl, m)
        elig = np.array(e["p_exact"]) > 0.5
        radii = [float(x) for x in e["args"]["radii"].split(",")]
        ranks = [int(x) for x in e["args"]["ranks"].split(",")]
        kd = e["args"]["k_def"]
        R, O = e["rows"], e["orig_rows"]

        def arm(key):
            d, a = key.split(":")
            src = R if a.startswith("r") else O
            c = src[key]
            return np.array(c["accepted"], bool), np.array(c["p_agent_to_variant_near"]), c

        comps = {"orig": ("bpres", "bdef")}
        for k in ranks:
            comps[f"rank{k}_vs_origdef"] = (f"rpres{k}", "bdef")
        comps[f"rank{kd}_both"] = (f"rpres{kd}", f"rdef{kd}")
        out_c = {"comparisons": {}, "cells": {}, "checks": {"p_exact_maxdiff": e["check_p_exact_maxdiff"],
                                                           "saved_variant_reading_maxdiff": max(e["check_saved_variant_reading_maxdiff"].values())}}
        for name, (ap_, ad_) in comps.items():
            per_r, agent_vals = {}, []
            for d in radii:
                aP, pP, _ = arm(f"{d}:{ap_}")
                aD, pD, _ = arm(f"{d}:{ad_}")
                both = aP & aD & elig
                f = np.where(both, pP - pD, np.nan)
                agent_vals.append(f)
                per_r[str(d)] = {"fti": boot(sm(f)), "n_both": int(both.sum()),
                                 "pres_trust": boot(sm(pP, both)), "def_trust": boot(sm(pD, both))}
                rows_csv.append([cfg, name, d, per_r[str(d)]["fti"]["mean"], per_r[str(d)]["fti"]["lo"],
                                 per_r[str(d)]["fti"]["hi"], int(both.sum())])
            with np.errstate(all="ignore"):
                pa = np.nanmean(np.vstack(agent_vals), 0)
            pooled = boot(sm(pa))
            pooled["n_agents"] = int((~np.isnan(pa)).sum())
            out_c["comparisons"][name] = {"by_radius": per_r, "pooled": pooled}
            rows_csv.append([cfg, name, "pooled", pooled["mean"], pooled["lo"], pooled["hi"], pooled["n_agents"]])
        arms = ["bpres", "bdef", "btdef"] + [f"rpres{k}" for k in ranks] + [f"rdef{kd}"]
        for d in radii:
            for a in arms:
                key = f"{d}:{a}"
                if a.startswith("r") and key not in R or (not a.startswith("r") and key not in O):
                    continue
                acc, p, c = arm(key)
                m = acc & elig
                er = c["delta_eff_rank"]
                cell = {"accept_rate": float(acc.mean()), "trust_eligible_accepted": boot(sm(p, m)),
                        "eff_rank_W_hh": float(np.mean(np.array(er["W_hh"])[acc])) if acc.any() else None,
                        "eff_rank_W_ih": float(np.mean(np.array(er["W_ih"])[acc])) if acc.any() else None,
                        "p_variant_to_agent": float(np.mean(c["p_variant_to_agent"])),
                        "panel_max_dP_median": float(np.median(c["panel_max_dP"]))}
                out_c["cells"][key] = cell
                cells_csv.append([cfg, d, a, cell["accept_rate"], cell["trust_eligible_accepted"]["mean"],
                                  cell["eff_rank_W_hh"], cell["eff_rank_W_ih"], cell["p_variant_to_agent"]])
        o, r5 = out_c["comparisons"]["orig"]["pooled"], out_c["comparisons"].get("rank5_vs_origdef", {}).get("pooled")
        if r5 and o["mean"]:
            out_c["retained_fraction_rank5"] = r5["mean"] / o["mean"]
        res[cfg] = out_c
        print(cfg, "checks", out_c["checks"])
        for name, v in out_c["comparisons"].items():
            pl = v["pooled"]
            print(f"  {name:22s} pooled {pl['mean']:.3f} [{pl['lo']:.3f},{pl['hi']:.3f}] n={pl['n_agents']} | " +
                  " ".join(f"r{d}:{v['by_radius'][d]['fti']['mean']:.3f}" for d in v["by_radius"] if v['by_radius'][d]['fti']['mean'] is not None))
        for key, c in out_c["cells"].items():
            print(f"    {key:12s} acc={c['accept_rate']:.2f} trust={c['trust_eligible_accepted']['mean'] if c['trust_eligible_accepted']['mean'] is not None else float('nan'):.3f} "
                  f"rkHH={c['eff_rank_W_hh'] or float('nan'):.2f} rkIH={c['eff_rank_W_ih'] or float('nan'):.2f}")
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)
    with open(os.path.join(out, "fti_table.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "comparison", "radius", "mean", "lo", "hi", "n_agents"])
        w.writerows(rows_csv)
    with open(os.path.join(out, "cells.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "radius", "arm", "accept_rate", "trust_eligible_accepted", "eff_rank_W_hh", "eff_rank_W_ih",
                    "p_variant_to_agent"])
        w.writerows(cells_csv)


if __name__ == "__main__":
    main()
