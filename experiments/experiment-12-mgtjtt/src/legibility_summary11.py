"""Summarise results/legibility11/<run>.json (from src/legibility11.py) into results/legibility11_summary.json and the
plot-ready figures/legibility/data.json. Shares are over resident x predecessor pairs (64 residents x 32 predecessors)."""
import json, os
import numpy as np

CATS = ("certified", "no_trust", "margin_cx_T", "margin_cx_I", "margin_none", "fixedpoint")
CONDS = {"C1": [f"C1-s{s}" for s in range(3)], "C1sd": [f"C1sd-s{s}" for s in range(3)], "C2": [f"C2-s{s}" for s in range(3)]}
D = {r: json.load(open(f"results/legibility11/{r}.json")) for rs in CONDS.values() for r in rs}
out = {"source": "results/legibility11/<run>.json (src/legibility11.py, CPU session 55446)", "per_run": {}, "pooled": {}}
for cond, runs in CONDS.items():
    for r in runs:
        rows = {}
        for key, o in sorted(D[r].items()):
            g = o["gen"]
            rows[g] = dict(gen=g, n_pairs=o["n_pairs"], certified=o["certified"], cat=o["cat"],
                           cat_given_fail=o["cat_given_fail"], willing_all=o["willing_all"],
                           willing_all_given_notcert=o["willing_all_given_notcert"], coop_prob_T=o["coop_prob_T"],
                           cell_coop_T=o["cell_coop_T"], cat_defect_cells_T=o["cat_defect_cells_T"],
                           cat_coop_prob_T=o["cat_coop_prob_T"], cat_minLB_median=o["cat_minLB_median"],
                           uT_median=o["uT_median"], VT_median=o["VT_median"], dA_median=o["dA_median"],
                           dX_median=o["dX_median"], wT_median_fixedpoint=o["wT_median_fixedpoint"],
                           uT2_median_fixedpoint=o["uT2_median_fixedpoint"], unsound_pairs=o["unsound_pairs"],
                           margin_none_minLB_pos=o["margin_none_minLB_pos"])
        out["per_run"][r] = rows
    gens = sorted(set.intersection(*[set(out["per_run"][r].keys()) for r in runs]))
    pooled = {}
    for g in gens:
        rr = [out["per_run"][r][g] for r in runs]
        p = {"gen": g, "certified": float(np.mean([x["certified"] for x in rr]))}
        p["cat"] = {c: float(np.mean([x["cat"][c] for x in rr])) for c in CATS}
        p["cat_per_seed"] = {c: [x["cat"][c] for x in rr] for c in CATS}
        p["willing_all"] = float(np.mean([x["willing_all"] for x in rr]))
        p["willing_all_per_seed"] = [x["willing_all"] for x in rr]
        nc = [1 - x["certified"] for x in rr]
        p["cat_given_fail_pooled"] = {c: float(sum(x["cat"][c] for x in rr) / sum(nc)) if sum(nc) > 0 else float("nan")
                                      for c in CATS[1:]}
        p["defect_cells_cxT_per_seed"] = [x["cat_defect_cells_T"]["margin_cx_T"] for x in rr]
        p["coop_prob_T_cxT_per_seed"] = [x["cat_coop_prob_T"]["margin_cx_T"] for x in rr]
        p["coop_prob_T_per_seed"] = [x["coop_prob_T"] for x in rr]
        p["unsound_pairs_total"] = int(sum(x["unsound_pairs"] for x in rr))
        pooled[g] = p
    out["pooled"][cond] = pooled
# headline aggregates for C1 + C1sd: generations 90-120 window (gens 90,100,110,120) and 250
def agg(conds, gens):
    rr = [out["per_run"][r][g] for c in conds for r in CONDS[c] for g in gens]
    nc = sum(1 - x["certified"] for x in rr)
    return {"n_snapshots": len(rr), "certified": float(np.mean([x["certified"] for x in rr])),
            "cat": {c: float(np.mean([x["cat"][c] for x in rr])) for c in CATS},
            "cat_given_fail": {c: float(sum(x["cat"][c] for x in rr) / nc) for c in CATS[1:]},
            "cat_range": {c: [float(min(x["cat"][c] for x in rr)), float(max(x["cat"][c] for x in rr))] for c in CATS},
            "willing_all": float(np.mean([x["willing_all"] for x in rr])),
            "defect_cells_cxT_range": [float(np.nanmin([x["cat_defect_cells_T"]["margin_cx_T"] for x in rr])),
                                       float(np.nanmax([x["cat_defect_cells_T"]["margin_cx_T"] for x in rr]))],
            "unsound_pairs_total": int(sum(x["unsound_pairs"] for x in rr))}
out["headline"] = {f"{'+'.join(cs)}_{lab}": agg(cs, gs) for cs in (("C1",), ("C1sd",), ("C1", "C1sd"))
                   for lab, gs in (("g90_120", (90, 100, 110, 120)), ("g250", (250,)), ("g80", (80,)))}
json.dump(out, open("results/legibility11_summary.json", "w"), indent=1)
os.makedirs("figures/legibility", exist_ok=True)
fig = {"cats": list(CATS), "per_run": {r: {str(g): {"cat": v["cat"], "willing_all": v["willing_all"]}
                                            for g, v in out["per_run"][r].items()} for r in out["per_run"]},
       "pooled": {c: {str(g): {"cat": v["cat"], "willing_all": v["willing_all"], "certified": v["certified"]}
                      for g, v in out["pooled"][c].items()} for c in out["pooled"]}}
LEG_COLORS = {
    "Certified by predecessor": ("certified", "#2E6E4E"),
    "Positive margin certified, mutual fixed point not reached": ("fixedpoint", "#7495AB"),
    "No counterexample found (consistent with proof looseness)": ("margin_none", "#988453"),
    "Counterexample elsewhere in certified interval": ("margin_cx_I", "#D9B26F"),
    "Counterexample at the trusting input": ("margin_cx_T", "#B9605B"),
    "Fully trusting predecessor fails resident's check": ("no_trust", "#31362E"),
}
fig["categories"] = [{"key": k, "name": n, "color": c} for n, (k, c) in LEG_COLORS.items()]
json.dump(fig, open("figures/legibility/data.json", "w"), indent=1)
# keep the shared entity colour map in sync (run after src/figdata11.py, which rewrites it)
ecp = "figures/entity_colors.json"
ec = json.load(open(ecp))
for n, (k, c) in LEG_COLORS.items():
    ec[n] = {"color": c, "key": k, "kind": "legibility category"}
json.dump(ec, open(ecp, "w"), indent=1)
for k, v in out["headline"].items():
    print(k, "cert %.3f" % v["certified"], {c: round(x, 3) for c, x in v["cat"].items()}, "| given fail",
          {c: round(x, 3) for c, x in v["cat_given_fail"].items()}, "| willing_all %.3f" % v["willing_all"],
          "defcells", [round(x, 3) for x in v["defect_cells_cxT_range"]], "unsound", v["unsound_pairs_total"])
for c in ("C1", "C1sd", "C2"):
    for g, p in out["pooled"][c].items():
        print(c, g, "cert %.3f" % p["certified"], {k: round(x, 3) for k, x in p["cat"].items()}, "willing %.3f" % p["willing_all"],
              "defcells", [round(x, 3) if x == x else None for x in p["defect_cells_cxT_per_seed"]],
              "coopT_cx", [round(x, 4) if x == x else None for x in p["coop_prob_T_cxT_per_seed"]])
