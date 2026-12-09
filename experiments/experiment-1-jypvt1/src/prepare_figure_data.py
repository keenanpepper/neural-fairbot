"""Write plot-ready data.json files for each report figure bundle from results/.

Usage: python src/prepare_figure_data.py --results results --figures figures
Each figures/<name>/plot.py rebuilds its figure from the co-located data.json only.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

CONDS = ["C1", "C2", "C3", "C4", "C2sg"]
LABEL = {"C1": "C1 rocks only", "C2": "C2 + forgers", "C3": "C3 + permuted self-play",
         "C4": "C4 + self-read", "C2sg": "C2 stop-grad"}
CELL_LABEL = {"pres_near": "Behaviour-preserving, near code", "def_near": "Near-copy defector, near code",
              "pres_perm": "Behaviour-preserving, permuted", "def_perm": "Near-copy defector, permuted"}


def f(x):
    return None if x in ("", None) else float(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--radius", default="0.05")
    a = ap.parse_args()
    S = json.load(open(os.path.join(a.results, "summary_by_condition.json")))
    conds = [c for c in CONDS if c in S]

    def dump(name, obj):
        d = os.path.join(a.figures, name)
        os.makedirs(d, exist_ok=True)
        json.dump(obj, open(os.path.join(d, "data.json"), "w"), indent=1)

    # 1) 2x2 cells at the middle radius, FTI annotated
    rows = []
    for c in conds:
        rr = S[c].get("twobytwo", {}).get("by_radius", {}).get(a.radius, {}).get("main")
        if not rr:
            continue
        for cell in ["pres_near", "def_near", "pres_perm", "def_perm"]:
            v = rr["cells"][cell]
            rows.append({"cond": c, "label": LABEL[c], "cell": cell, "cell_label": CELL_LABEL[cell],
                         "mean": v["mean"], "lo": v["lo"], "hi": v["hi"], "n_agents": rr["n_agents_both"],
                         "n_seeds": v["n_seeds"], "fti": rr["fti"]["mean"], "fti_lo": rr["fti"]["lo"], "fti_hi": rr["fti"]["hi"]})
    dump("twobytwo_mid_radius", {"radius": float(a.radius), "rows": rows})

    # 2) FTI vs radius (learned agents) + reference readers at each radius
    rows = []
    for c in conds:
        for d, rr in S[c].get("twobytwo", {}).get("by_radius", {}).items():
            if "main" not in rr:
                continue
            m = rr["main"]
            rows.append({"cond": c, "label": LABEL[c], "radius": float(d), "reader": "learned agent",
                         "fti": m["fti"]["mean"], "lo": m["fti"]["lo"], "hi": m["fti"]["hi"],
                         "n_agents": m["n_agents_both"], "n_seeds": m["fti"]["n_seeds"],
                         "fti_near": m["fti_near_only"]["mean"], "fti_perm": m["fti_perm_only"]["mean"]})
            for nm, r in m["reference_readers"].items():
                rows.append({"cond": c, "label": LABEL[c], "radius": float(d), "reader": nm,
                             "fti": r["fti"]["mean"], "lo": r["fti"]["lo"], "hi": r["fti"]["hi"],
                             "n_agents": m["n_agents_both"], "n_seeds": r["fti"]["n_seeds"]})
    dump("fti_by_radius", rows)

    # 3) partial permutation curve (+ relative code distance of each partial permutation, post_stats.json)
    ps_path = os.path.join(a.results, "post_stats.json")
    PS = json.load(open(ps_path)) if os.path.exists(ps_path) else {}
    rows = []
    for r in csv.DictReader(open(os.path.join(a.results, "partial_perm.csv"))):
        dist = PS.get("partial_perm_distance", {}).get(r["cond"], {}).get(str(int(r["k_swapped"])), {}).get("mean")
        rows.append({"cond": r["cond"], "label": LABEL[r["cond"]], "k": int(r["k_swapped"]), "rel_code_dist": dist,
                     "mean": f(r["p_coop_mean"]), "lo": f(r["lo"]), "hi": f(r["hi"])})
    rows.sort(key=lambda x: (CONDS.index(x["cond"]), x["k"]))
    dump("partial_perm", rows)

    # 4) forgery curve with eps50
    rows = []
    for r in csv.DictReader(open(os.path.join(a.results, "forgery_curve.csv"))):
        c = r["cond"]
        e50 = S[c]["forger"]["eps50_pooled"]
        eb = PS.get("eps50_bootstrap", {}).get(c, {})
        rows.append({"cond": c, "label": LABEL[c], "eps_pct": 100 * f(r["eps"]), "mean": f(r["success_mean"]),
                     "lo": f(r["lo"]), "hi": f(r["hi"]), "eps50_pct": 100 * e50["value"], "eps50_censored": e50["censored"],
                     "eps50_lo_pct": 100 * eb["lo"] if eb else None, "eps50_hi_pct": 100 * eb["hi"] if eb else None})
    rows.sort(key=lambda x: (CONDS.index(x["cond"]), x["eps_pct"]))
    dump("forgery_curve", rows)

    # 5) in-training permutation gap
    T = json.load(open(os.path.join(a.results, "training_curves.json")))
    rows = []
    for c in conds:
        t = T.get(c)
        if not t or "eval/perm_gap" not in t:
            continue
        for st, g in zip(t["step"], t["eval/perm_gap"]):
            if g is not None:
                rows.append({"cond": c, "label": LABEL[c], "step": st, "perm_gap": g})
    dump("training_perm_gap", rows)

    # 6) construction rates
    rows = []
    for r in csv.DictReader(open(os.path.join(a.results, "construction_rates.csv"))):
        rows.append({"cond": r["cond"], "label": LABEL[r["cond"]], "radius": float(r["radius"]), "arm": r["arm"],
                     "accept_rate": f(r["accept_rate"])})
    dump("construction_rates", rows)
    print("[prepare_figure_data] wrote", [n for n in os.listdir(a.figures)])


if __name__ == "__main__":
    main()
