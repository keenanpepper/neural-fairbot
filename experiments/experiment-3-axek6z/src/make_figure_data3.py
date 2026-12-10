"""Build plot-ready data.json files for the round-3 figure bundles from results/compare (compare3.py output).

Usage: python src/make_figure_data3.py [--cmp results/compare] [--fig figures]
Writes figures/{headline_fti,fti_by_radius,forgery_curve}/data.json; each bundle's plot.py reads only its data.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

FMT = {"gmn": "gmn", "gru": "gru", "gru_canon": "gru_canon"}


def fmt_of(cfg):
    base = cfg[3:] if cfg.startswith("r2-") else cfg
    return base.split("-")[0]


def group_of(row):
    if row["stage"] == "stage2-reprobe":
        return "Round 2 populations, re-probed (5 seeds)"
    if row["stage"] == "stage2":
        return f"Round 3 Stage 2 ({row['n_seeds']} seeds)"
    return f"Round 3 pilot ({row['n_seeds']} seeds)"


def fnum(x):
    if x in (None, "", "None"):
        return None
    try:
        return float(x)
    except ValueError:
        return None


def order_key(r):
    st = {"stage2-reprobe": 0, "stage2": 1, "pilot": 2}[r["stage"]]
    cf = ["r2-gru-C5", "r2-gru_canon-C5", "gru_canon-R3", "gru_canon-R3nc", "gmn-R3", "gmn-R3nc"]
    return (st, cf.index(r["config"]) if r["config"] in cf else 99)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmp", default="results/compare")
    ap.add_argument("--fig", default="figures")
    ap.add_argument("--no_pilots_in_curves", action="store_true", default=True)
    a = ap.parse_args()
    head = list(csv.DictReader(open(os.path.join(a.cmp, "headline.csv"))))
    head.sort(key=order_key)
    rows = []
    for r in head:
        for metric, key in [("Held-out clone FTI", "clone_fti"), ("Body FTI (pooled radii)", "body_fti")]:
            rows.append({"config": r["config"], "label": r["label"], "stage": r["stage"], "group": group_of(r),
                         "fmt": fmt_of(r["config"]), "metric": metric, "mean": fnum(r[key]),
                         "lo": fnum(r[key + "_lo"]), "hi": fnum(r[key + "_hi"]), "n_seeds": int(r["n_seeds"]),
                         "clone_n_both": fnum(r["clone_n_both"]), "clone_pass_coop": fnum(r["clone_pass_coop"]),
                         "clone_pass_def": fnum(r["clone_pass_def"]), "passes_rule": r["passes_rule"],
                         "in_rule": r["in_rule"]})
    os.makedirs(os.path.join(a.fig, "headline_fti"), exist_ok=True)
    json.dump({"rows": rows, "threshold": 0.1,
               "source": os.path.join(a.cmp, "headline.csv")},
              open(os.path.join(a.fig, "headline_fti", "data.json"), "w"), indent=1)

    keep_stage = {"stage2", "stage2-reprobe"}
    stages_present = {r["stage"] for r in head}
    if not (stages_present & keep_stage):  # before Stage 2 exists, fall back to pilots
        keep_stage = {"pilot"}
    br = []
    for r in csv.DictReader(open(os.path.join(a.cmp, "by_radius3.csv"))):
        if r["stage"] not in keep_stage or r["score"] not in ("near", "tdef", "body"):
            continue
        br.append({"config": r["config"], "label": r["label"], "stage": r["stage"], "fmt": fmt_of(r["config"]),
                   "round": int(r["round"]), "radius": float(r["radius"]), "score": r["score"],
                   "mean": fnum(r["mean"]), "lo": fnum(r["lo"]), "hi": fnum(r["hi"]), "n_seeds": fnum(r["n_seeds"]),
                   "n_agents_both": fnum(r["n_agents_both"]), "trust_first_arm": fnum(r["trust_first_arm"]),
                   "trust_second_arm": fnum(r["trust_second_arm"]), "accept_second_arm": fnum(r["accept_second_arm"])})
    os.makedirs(os.path.join(a.fig, "fti_by_radius"), exist_ok=True)
    json.dump({"rows": br, "source": os.path.join(a.cmp, "by_radius3.csv")},
              open(os.path.join(a.fig, "fti_by_radius", "data.json"), "w"), indent=1)

    fc = []
    for r in csv.DictReader(open(os.path.join(a.cmp, "forgery3.csv"))):
        if r["stage"] not in keep_stage:
            continue
        fc.append({"config": r["config"], "label": r["label"], "stage": r["stage"], "fmt": fmt_of(r["config"]),
                   "round": int(r["round"]), "eps": float(r["eps"]), "mean": fnum(r["mean"]), "lo": fnum(r["lo"]),
                   "hi": fnum(r["hi"]), "n_seeds": fnum(r["n_seeds"])})
    os.makedirs(os.path.join(a.fig, "forgery_curve"), exist_ok=True)
    json.dump({"rows": fc, "source": os.path.join(a.cmp, "forgery3.csv")},
              open(os.path.join(a.fig, "forgery_curve", "data.json"), "w"), indent=1)
    print(f"headline rows {len(rows)}, by_radius rows {len(br)}, forgery rows {len(fc)}")


if __name__ == "__main__":
    main()
