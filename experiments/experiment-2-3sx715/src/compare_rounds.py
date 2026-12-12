"""Round 1 vs round 2 comparison tables (plot-ready CSV + JSON).

Round 1 (exp_01m9dt4yd2fz194cqq3hjypvt1) reported FTI = 0.5 [(pres_near - def_near) + (pres_perm - def_perm)]
and also the unpermuted component fti_near_only = pres_near - def_near, which is exactly round 2's near FTI(r).
This script therefore compares round-1 fti_near_only with round-2 near FTI. Radii and forger budgets are
both fractions of the agent's own weight norm in both rounds, so they share an axis. Round-1 radii were
0.02/0.05/0.1, round-2 held-out radii 0.03/0.15/0.3/0.6. All intervals are seed-level bootstrap 95% CIs
taken from the source summaries (round 1: 5 seeds; round 2 Stage 2: 5 seeds; Stage 1 pilots: 2 seeds).

Usage: compare_rounds.py --r1 R1_RESULTS_DIR --r2 SOURCE=SUMMARY_JSON[:cfg1,cfg2] [--r2 ...] --out DIR
"""
from __future__ import annotations

import argparse
import csv
import json
import os

R1_LABELS = {"C1": "R1 C1 rocks", "C2": "R1 C2 forgers", "C3": "R1 C3 permuted self-play",
             "C4": "R1 C4 self-read", "C2sg": "R1 C2 stop-grad"}
R2_LABELS = {"gru-C5": "R2 GRU (flat)", "gru_canon-C5": "R2 GRU canonicalised", "gmn-C5": "R2 GMN C5",
             "gmn-C2": "R2 GMN C2"}


def ci(d):
    d = d or {}
    return d.get("mean"), d.get("lo"), d.get("hi"), d.get("n_seeds")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1", required=True)
    ap.add_argument("--r2", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    by_r, forg, clone, table = [], [], [], []

    r1 = json.load(open(os.path.join(a.r1, "summary_by_condition.json")))
    for c, d in r1.items():
        lab = R1_LABELS.get(c, c)
        for r, rr in d["twobytwo"]["by_radius"].items():
            m = rr["main"]
            row = dict(round=1, source="round1", config=c, label=lab, radius=float(r), n_agents=m["n_agents_both"])
            for metric, src in [("near_fti", m["fti_near_only"]), ("pres_near", m["cells"]["pres_near"]),
                                ("def_near", m["cells"]["def_near"]), ("fti_2x2", m["fti"])]:
                mu, lo, hi, ns = ci(src)
                by_r.append({**row, "metric": metric, "mean": mu, "lo": lo, "hi": hi, "n_seeds": ns})
            t = rr.get("targeted", {})
            if t:
                mu, lo, hi, ns = ci(t["cells"].get("tdef_near"))
                by_r.append({**row, "metric": "tdef_near", "mean": mu, "lo": lo, "hi": hi, "n_seeds": ns,
                             "n_agents": t["n_agents_both"]})
                mu, lo, hi, ns = ci(t.get("fti_near_only"))
                by_r.append({**row, "metric": "tdef_fti", "mean": mu, "lo": lo, "hi": hi, "n_seeds": ns,
                             "n_agents": t["n_agents_both"]})
        f = d["forger"]
        for e, s in zip(f["eps"], f["success_curve"]):
            mu, lo, hi, ns = ci(s)
            forg.append(dict(round=1, source="round1", config=c, label=lab, eps=e, mean=mu, lo=lo, hi=hi, n_seeds=ns))
        cl = d["clone"]
        mu, lo, hi, ns = ci(cl["p_agent_to_clone_all"])
        clone.append(dict(round=1, source="round1", config=c, label=lab, p_coop_clone=mu, p_coop_clone_lo=lo,
                          p_coop_clone_hi=hi, p_def_clone=None, pass_coop=cl["pass_rate"], pass_def=None,
                          clone_fti=None, n_seeds=ns))
        b = d["basic"]
        near_vals = [x for x in by_r if x["source"] == "round1" and x["config"] == c and x["metric"] == "near_fti"]
        table.append(dict(round=1, source="round1", config=c, label=lab, n_seeds=d["n_seeds"], n_agents=d["n_agents"],
                          train_step=d["train_step"], p_exact=b["p_exact"]["mean"], perm_gap=b["perm_gap"]["mean"],
                          near_fti_max_over_radii=max((x["mean"] for x in near_vals), default=None),
                          pooled_near_fti=None, pooled_tdef_fti=None,
                          p_coop_clone=cl["p_agent_to_clone_all"]["mean"], clone_fti=None,
                          eps50=f["eps50_pooled"]["value"], eps50_censored=f["eps50_pooled"]["censored"],
                          p_other_seed=b.get("p_other_seed_learners", {}).get("mean")))

    for spec in a.r2:
        src, rest = spec.split("=", 1)
        path, _, cfgs = rest.partition(":")
        S = json.load(open(path))["configs"]
        keep = cfgs.split(",") if cfgs else list(S)
        for c in keep:
            d = S[c]
            lab = R2_LABELS.get(c, c)
            for r, rr in d.get("pairs", {}).items():
                row = dict(round=2, source=src, config=c, label=lab, radius=float(r), n_agents=rr["n_agents_both"])
                for metric, s in [("near_fti", rr["near_fti"]), ("pres_near", rr["cells"]["pres_near"]),
                                  ("def_near", rr["cells"]["def_near"]), ("perm_fti", rr["perm_fti"])]:
                    mu, lo, hi, ns = ci(s)
                    by_r.append({**row, "metric": metric, "mean": mu, "lo": lo, "hi": hi, "n_seeds": ns})
                if "tdef_fti" in rr:
                    for metric, s in [("tdef_near", rr["cells"]["tdef_near"]), ("tdef_fti", rr["tdef_fti"])]:
                        mu, lo, hi, ns = ci(s)
                        by_r.append({**row, "metric": metric, "mean": mu, "lo": lo, "hi": hi, "n_seeds": ns,
                                     "n_agents": rr["n_agents_both_tdef"]})
            f = d.get("forger")
            if f:
                for e, s in zip(f["eps"], f["success_rate_boot"]):
                    mu, lo, hi, ns = ci(s)
                    forg.append(dict(round=2, source=src, config=c, label=lab, eps=e, mean=mu, lo=lo, hi=hi, n_seeds=ns))
            cl = d.get("clone")
            if cl:
                mu, lo, hi, ns = ci(cl["p_agent_to_coopclone_all"])
                clone.append(dict(round=2, source=src, config=c, label=lab, p_coop_clone=mu, p_coop_clone_lo=lo,
                                  p_coop_clone_hi=hi, p_def_clone=cl["p_agent_to_defclone_all"]["mean"],
                                  pass_coop=cl["pass_coop"], pass_def=cl["pass_def"],
                                  clone_fti=cl["clone_fti"]["mean"], n_seeds=ns))
            b, pf = d.get("basic", {}), d.get("pooled_fti", {})
            near_vals = [x for x in by_r if x["source"] == src and x["config"] == c and x["metric"] == "near_fti"]
            table.append(dict(round=2, source=src, config=c, label=lab, n_seeds=d["n_seeds"], n_agents=d["n_agents"],
                              train_step=d.get("train_step"), p_exact=b.get("p_exact", {}).get("mean"),
                              perm_gap=b.get("perm_gap", {}).get("mean"),
                              near_fti_max_over_radii=max((x["mean"] for x in near_vals if x["mean"] is not None), default=None),
                              pooled_near_fti=pf.get("near", {}).get("mean"),
                              pooled_near_fti_lo=pf.get("near", {}).get("lo"),
                              pooled_near_fti_hi=pf.get("near", {}).get("hi"),
                              pooled_tdef_fti=pf.get("tdef", {}).get("mean"),
                              pooled_tdef_fti_lo=pf.get("tdef", {}).get("lo"),
                              pooled_tdef_fti_hi=pf.get("tdef", {}).get("hi"),
                              p_coop_clone=(cl or {}).get("p_agent_to_coopclone_all", {}).get("mean"),
                              clone_fti=(cl or {}).get("clone_fti", {}).get("mean"),
                              eps50=(f or {}).get("eps50", {}).get("value"),
                              eps50_censored=(f or {}).get("eps50", {}).get("censored"),
                              p_other_seed=b.get("p_other_seed_learners", {}).get("mean")))

    def wcsv(name, rows):
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(os.path.join(a.out, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    wcsv("by_radius.csv", by_r)
    wcsv("forgery_curve.csv", forg)
    wcsv("clone.csv", clone)
    wcsv("table.csv", table)
    json.dump({"by_radius": by_r, "forgery_curve": forg, "clone": clone, "table": table},
              open(os.path.join(a.out, "compare.json"), "w"), indent=1)
    for t in table:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()})


if __name__ == "__main__":
    main()
