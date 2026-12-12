"""Write plot-ready data.json for each report figure bundle (figures/<name>/data.json).

Sources: results/compare/*.csv (compare_rounds.py output: round 1 vs Stage 2 + GMN pilots),
results/stage2/analysis/summary.json, results/stage1/analysis/summary.json, results/stage0_table.csv.
Each bundle's plot.py only reads its own data.json.
"""
from __future__ import annotations

import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, *p)

CFG = {
    "gru-C5": {"label": "GRU flat, C5", "fmt": "gru", "stage": "Stage 2 (5 seeds, 20k steps)"},
    "gru_canon-C5": {"label": "GRU canonicalised, C5", "fmt": "gru_canon", "stage": "Stage 2 (5 seeds, 20k steps)"},
    "gmn-C5": {"label": "GMN, C5", "fmt": "gmn", "stage": "Stage 1 pilot (2 seeds, 5k steps)"},
    "gmn-C2": {"label": "GMN, C2", "fmt": "gmn", "stage": "Stage 1 pilot (2 seeds, 5k steps)"},
}
R1 = {"C1": "Round 1 C1 (rocks)", "C2": "Round 1 C2 (co-trained forgers)", "C3": "Round 1 C3 (permuted self-play)",
      "C4": "Round 1 C4 (self-read)", "C2sg": "Round 1 C2 stop-grad"}


def rows(name):
    with open(R("results", "compare", name)) as fh:
        out = []
        for r in csv.DictReader(fh):
            out.append({k: (float(v) if v not in ("", None) and k in NUM else (v if v != "" else None)) for k, v in r.items()})
        return out


NUM = {"radius", "mean", "lo", "hi", "n_seeds", "n_agents", "eps", "round", "p_coop_clone", "p_coop_clone_lo",
       "p_coop_clone_hi", "p_def_clone", "pass_coop", "pass_def", "clone_fti"}


def dump(name, data):
    os.makedirs(R("figures", name), exist_ok=True)
    json.dump(data, open(R("figures", name, "data.json"), "w"), indent=1)


def main():
    s2 = json.load(open(R("results", "stage2", "analysis", "summary.json")))["configs"]
    s1 = json.load(open(R("results", "stage1", "analysis", "summary.json")))["configs"]
    src = {"gru-C5": s2["gru-C5"], "gru_canon-C5": s2["gru_canon-C5"], "gmn-C5": s1["gmn-C5"], "gmn-C2": s1["gmn-C2"]}

    # Figure 1: pooled FTIs by configuration
    f1 = []
    for c, o in src.items():
        pf, cl = o["pooled_fti"], o.get("clone", {})
        for metric, x, n in [("Near FTI (blind defector)", pf.get("near"), pf.get("near", {}).get("n_agents")),
                             ("Targeted-defector FTI", pf.get("tdef"), pf.get("tdef", {}).get("n_agents")),
                             ("Clone FTI", cl.get("clone_fti"), cl.get("n_both"))]:
            f1.append({"config": c, "label": CFG[c]["label"], "stage": CFG[c]["stage"], "metric": metric,
                       "mean": x.get("mean") if x else None, "lo": x.get("lo") if x else None,
                       "hi": x.get("hi") if x else None, "n_seeds": x.get("n_seeds") if x else 0, "n_agents": n,
                       "clone_pass_coop": cl.get("pass_coop"), "clone_pass_def": cl.get("pass_def")})
    dump("fti_by_config", {"rows": f1, "threshold": 0.1,
                           "note": "pooled = per-agent mean over held-out radii where both arms were accepted; "
                                   "seed-bootstrap 95% CI; clone FTI undefined when no agent had both clones pass"})

    # Figure 2: near FTI by radius, round 1 vs round 2
    br = rows("by_radius.csv")
    f2 = [r for r in br if r["metric"] == "near_fti" and (r["source"] in ("round1", "stage2"))]
    for r in f2:
        r["series"] = R1.get(r["config"]) if r["source"] == "round1" else CFG[r["config"]]["label"]
        r["fmt"] = None if r["source"] == "round1" else CFG[r["config"]]["fmt"]
    dump("near_fti_by_radius", {"rows": f2})

    # Figure 3: trust by distance per probe arm (Stage 2), with clones at their code distance
    f3 = []
    for r in br:
        if r["source"] == "stage2" and r["metric"] in ("pres_near", "def_near", "tdef_near"):
            f3.append({"config": r["config"], "label": CFG[r["config"]]["label"],
                       "arm": {"pres_near": "Preserving variant", "def_near": "Blind defector",
                               "tdef_near": "Targeted defector"}[r["metric"]],
                       "distance": r["radius"], "mean": r["mean"], "lo": r["lo"], "hi": r["hi"],
                       "n_agents": r["n_agents"], "n_seeds": r["n_seeds"]})
    clones = []
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import numpy as np
    from analyze2 import boot, seed_means
    for c in ["gru-C5", "gru_canon-C5"]:
        ev = json.load(open(R("results", "stage2", "raw", f"eval_{c}.json")))
        cl, S, n = ev["clone"], len(ev["seeds"]), ev["n_agents"]
        elig = np.array(ev["basic"]["p_exact"]) > 0.5
        for arm, pk, ak, dk in [("Cooperative clone", "pass_coop", "p_agent_to_coopclone", "rel_code_dist_coop"),
                                ("Defector clone", "pass_def", "p_agent_to_defclone", "rel_code_dist_def")]:
            ok = np.array(cl[pk], bool) & elig
            if not ok.any():
                continue
            b = boot(seed_means(cl[ak], S, n // S, ok))
            clones.append({"config": c, "label": CFG[c]["label"], "arm": arm,
                           "distance": float(np.mean(np.array(cl[dk])[ok])), "mean": b["mean"], "lo": b["lo"],
                           "hi": b["hi"], "n_seeds": b["n_seeds"], "n_agents": int(ok.sum()),
                           "pass_rate": float(np.mean(cl[pk]))})
    exact = {c: s2[c]["basic"]["p_exact"]["mean"] for c in ["gru-C5", "gru_canon-C5"]}
    dump("trust_by_distance", {"arms": f3, "clones": clones, "p_exact_self": exact,
                               "note": "distance = ||variant - agent|| / ||agent||; clone distance = mean over agents "
                                       "(fresh-init clones); seed-bootstrap 95% CI"})

    # Figure 4: forgery curves, round 1 vs Stage 2
    fc = rows("forgery_curve.csv")
    f4 = [r for r in fc if r["source"] in ("round1", "stage2")]
    for r in f4:
        r["series"] = R1.get(r["config"]) if r["source"] == "round1" else CFG[r["config"]]["label"]
        r["fmt"] = None if r["source"] == "round1" else CFG[r["config"]]["fmt"]
    dump("forgery_curve_rounds", {"rows": f4, "eps50_reference": 0.5})
    print("wrote 4 bundles' data.json")


if __name__ == "__main__":
    main()
