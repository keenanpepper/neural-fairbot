#!/usr/bin/env python3
"""(round 11b, pod-side) Write plot-ready data.json for each figure bundle from results/{analysis11b,traj11b}.json,
then run each bundle's standalone plot.py.

Bundles: figures/trajectory (Round 11 history + restore/control branches), figures/ancestry (compatible residents by
restoration-ancestor class), figures/final_recovery (final 20-gen normalised recovery per seed, by arm).
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
SEEDS = (0, 1, 2)
CONDS = ("C1", "C1sd")
COLORS = json.load(open(os.path.join(FIG, "entity_colors.json")))


def col(key):
    for v in COLORS.values():
        if v["key"] == key:
            return v["color"]
    raise KeyError(key)


def main():
    A = json.load(open(os.path.join(RES, "analysis11b.json")))
    T = json.load(open(os.path.join(RES, "traj11b.json")))
    base = A["baseline"]

    # 1 trajectory: absolute generation; R11 history 0-250, then R and K 251-400
    rows = []
    for cond in CONDS:
        for s in SEEDS:
            for m in ("payoff", "certifies", "mutual"):
                for g, v in T["r11_pre"][f"{cond}-s{s}"][m]:
                    rows.append({"cond": cond, "seed": s, "series": "Round 11 history", "measure": m, "gen": g, "value": v})
                for arm, lab in (("R", "Restore (λ = 1)"), ("K", "Control (λ = 0)")):
                    n = f"{arm}-{cond}-s{s}"
                    if n in T["runs"]:
                        for t, v in T["runs"][n][m]:
                            rows.append({"cond": cond, "seed": s, "series": lab, "measure": m, "gen": 250 + t, "value": v})
    d1 = {"rows": rows, "baseline": {m: base[m]["pooled"] for m in ("payoff", "certifies", "mutual")},
          "colors": {"Round 11 history": col("hist"), "Restore (λ = 1)": col("R"), "Control (λ = 0)": col("K"),
                     "C2 baseline": col("C2")},
          "status": A["status"]}

    # 2 ancestry: compatible-resident share split by restoration-ancestor class, plus lineage share of compatible ancestors
    rows = []
    for n, d in T.get("anc", {}).items():
        arm, cond, s = n.split("-")[0], n.split("-")[1], int(n.split("-s")[-1])
        if arm not in ("R", "P"):
            continue
        g0 = 250
        for k in ("res_compat_canc", "res_compat_ianc", "res_compat_ent", "res_share_canc"):
            for g, v in d[k]:
                rows.append({"run": f"{arm}-{cond}", "seed": s, "key": k, "rel": g - g0, "value": v})
    d2 = {"rows": rows, "start": {n: A["start"][n] for n in A["start"] if n[0] in "RP"},
          "colors": {"res_compat_canc": col("canc"), "res_compat_ianc": col("ianc"), "res_compat_ent": col("ent"),
                     "res_share_canc": col("lineage")}}

    # 3 final normalised recovery per seed, by arm, for the three primary measures
    rows = []
    for name, rr in A["runs"].items():
        arm, cond, s = name.split("-")[0], name.split("-")[1], int(name.split("-s")[-1])
        if arm == "K":
            continue
        for m in ("payoff", "mutual", "certifies"):
            x = rr[m]
            if x.get("final_nr") is not None:
                rows.append({"cond": cond, "arm": arm, "seed": s, "measure": m, "final_nr": x["final_nr"],
                             "t_max": x.get("t_max")})
            if arm == "R" and x.get("control", {}).get("final_nr") is not None:
                rows.append({"cond": cond, "arm": "K", "seed": s, "measure": m, "final_nr": x["control"]["final_nr"],
                             "t_max": x["control"].get("t_max")})
    d3 = {"rows": rows, "colors": {"R": col("R"), "K": col("K"), "E": col("E"), "P": col("P")}}

    # 4 secondary arms on the absolute axis: R11 history, restore-early (150 + t), purged (250 + t)
    rows = []
    for cond in CONDS:
        for s in SEEDS:
            for m in ("payoff", "certifies", "mutual"):
                for g, v in T["r11_pre"][f"{cond}-s{s}"][m]:
                    rows.append({"cond": cond, "seed": s, "series": "Round 11 history", "measure": m, "gen": g, "value": v})
                for arm, g0, lab in (("E", 150, "Restore-early (λ = 1 from gen 150)"),
                                     ("P", 250, "Purged restore (λ = 1 from gen 250)")):
                    n = f"{arm}-{cond}-s{s}"
                    if n in T["runs"]:
                        for t, v in T["runs"][n][m]:
                            rows.append({"cond": cond, "seed": s, "series": lab, "measure": m, "gen": g0 + t, "value": v})
    d4 = {"rows": rows, "baseline": {m: base[m]["pooled"] for m in ("payoff", "certifies", "mutual")},
          "colors": {"Round 11 history": col("hist"), "Restore-early (λ = 1 from gen 150)": col("E"),
                     "Purged restore (λ = 1 from gen 250)": col("P")},
          "status": {k: v for k, v in A["status"].items() if k[0] in "EP"}}

    bundles = [("trajectory", d1), ("ancestry", d2), ("final_recovery", d3), ("early_purged", d4)]
    # 5 POST HOC willingness x legibility (only if results/posthoc11b.json exists)
    ph = os.path.join(RES, "posthoc11b.json")
    if os.path.exists(ph):
        P = json.load(open(ph))
        labels = {"R11 gen 40": "R11 g40 (pre-fade)", "R11 gen 100": "R11 g100", "R11 gen 150": "R11 g150",
                  "R11 gen 250": "R11 g250 (collapsed)", "control final": "Control final", "restore final": "Restore final",
                  "restore-early final": "Restore-early final", "purged final": "Purged final"}
        summ = {cond: {lab: {k: v for k, v in r.items() if k != "per_seed"} | {"per_seed": r["per_seed"]}
                       for lab, r in d.items()} for cond, d in P["summary"].items()}
        d5 = {"order": P["order"], "labels": labels, "summary": summ, "definitions": P["definitions"],
              "colors": {k: col(k) for k in ("WL", "WnL", "nWL", "nWnL")}}
        bundles.append(("willing_legible", d5))
    # 6 sigma + compatible share (absolute axis): R11 history (C1/C1sd/C2) and R/K (from 250), E (from 150)
    rows = []
    for cond in CONDS + ("C2",):
        for s in SEEDS:
            ser = "C2 history (maintained)" if cond == "C2" else "Round 11 history"
            for g, v in T["r11_pre"][f"{cond}-s{s}"].get("sigma", []):
                rows.append({"cond": cond, "seed": s, "series": ser, "measure": "sigma", "gen": g, "value": v})
    for cond in CONDS:
        for s in SEEDS:
            for arm, g0, lab in (("R", 250, "Restore (λ = 1)"), ("K", 250, "Control (λ = 0)"),
                                 ("E", 150, "Restore-early (λ = 1 from gen 150)")):
                n = f"{arm}-{cond}-s{s}"
                if n in T["runs"]:
                    for m in ("sigma", "compat_res"):
                        for t, v in T["runs"][n].get(m, []):
                            rows.append({"cond": cond, "seed": s, "series": lab, "measure": m, "gen": g0 + t,
                                         "value": v})
    d6 = {"rows": rows, "colors": {"C2 history (maintained)": col("C2"), "Round 11 history": col("hist"),
                                   "Restore (λ = 1)": col("R"), "Control (λ = 0)": col("K"),
                                   "Restore-early (λ = 1 from gen 150)": col("E")}}
    bundles.append(("sigma_compat", d6))
    # 7 POST HOC mutant retention by mutation scale (only if results/posthoc_mut11b.json exists)
    pm = os.path.join(RES, "posthoc_mut11b.json")
    if os.path.exists(pm):
        M = json.load(open(pm))
        mlabels = {"R11 gen 40": "R11 g40 (before fade)", "R11 gen 150": "R11 g150", "R11 gen 250": "R11 g250 (collapsed)",
                   "restore final": "Restore final (unrecovered seeds only)", "restore-early final": "Restore-early final"}
        mcol = {"R11 gen 40": col("mut_g40"), "R11 gen 150": col("mut_g150"), "R11 gen 250": col("mut_g250"),
                "restore final": col("R"), "restore-early final": col("E")}
        summ = {cond: {lab: {k: r[k] for k in ("n_seeds", "seeds", "sigma_own", "sigma_own_mean", "n_compat_res",
                                               "retention", "retention_per_seed", "reacq", "reacq_per_seed",
                                               "noise_copies_compat_share")}
                       for lab, r in d.items()} for cond, d in M["summary"].items()}
        d7 = {"order": M["order"], "labels": mlabels, "colors": mcol, "summary": summ, "definitions": M["definitions"]}
        bundles.append(("mutants", d7))
    for name, d in bundles:
        os.makedirs(os.path.join(FIG, name), exist_ok=True)
        json.dump(d, open(os.path.join(FIG, name, "data.json"), "w"))
        r = subprocess.run(["uv", "run", "python", os.path.join(FIG, name, "plot.py")], cwd=ROOT, capture_output=True,
                           text=True)
        print(name, r.returncode, (r.stdout + r.stderr)[-1500:])


if __name__ == "__main__":
    sys.exit(main())
