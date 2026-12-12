#!/usr/bin/env python3
"""Write plot-ready data.json for each round-11 figure bundle from results/figdata11.json (made by analyze11.py).
Each figures/<bundle>/plot.py reads only its own data.json."""
import json
import os

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(EXP, "figures")
COLORS = {"C1": "#C4650D", "C2": "#4E728A", "C3": "#2E6E4E", "C1sd": "#84713A", "C4a": "#B9605B", "C4b": "#31362E"}
LABELS = {"C1": "C1 choice, predecessors fade", "C2": "C2 choice, predecessors kept",
          "C3": "C3 proofs fixed, predecessors fade", "C1sd": "C1sd shared DefectRock check (exploratory)",
          "C4a": "C4a gameable tests, sleepers from gen 150", "C4b": "C4b gameable tests, no sleepers"}
GROUP_COLORS = {"PC": "#2E6E4E", "PU": "#988453", "TC": "#7495AB", "TU": "#C4650D"}
GROUP_LABELS = {"PC": "Demands proofs, certified", "PU": "Demands proofs, uncertified",
                "TC": "Accepts tests, certified", "TU": "Accepts tests, uncertified"}


def dump(name, d):
    os.makedirs(os.path.join(FIG, name), exist_ok=True)
    json.dump(d, open(os.path.join(FIG, name, "data.json"), "w"))


def main():
    FD = json.load(open(os.path.join(EXP, "results", "figdata11.json")))
    T, CF = FD["traj"], FD["cf"]
    pick = lambda c, keys: {s: {k: T[c][s][k] for k in ["gen"] + keys} for s in T.get(c, {})}
    base = {"colors": COLORS, "labels": LABELS, "fade": [50, 100]}
    dump("proof_cert", {**base, "conds": ["C1", "C2", "C3", "C4a", "C4b", "C1sd"], "shock": 150,
                        "series": {c: pick(c, ["proof_res", "cert_res"]) for c in ("C1", "C2", "C3", "C4a", "C4b", "C1sd")}})
    dump("predecessors", {**base, "conds": ["C1", "C2", "C3", "C1sd"],
                          "series": {c: pick(c, ["pred_payoff", "pred_certifies_res"]) for c in ("C1", "C2", "C3", "C1sd")}})
    dump("c4_shock", {**base, "conds": ["C4a", "C4b"], "shock": 150,
                      "series": {c: pick(c, ["proof_res", "cert_res", "cert_mutual", "sleeper_res"]) for c in ("C4a", "C4b")}})
    dump("composition", {**base, "conds": ["C1", "C2", "C3", "C1sd", "C4a", "C4b"], "group_colors": GROUP_COLORS,
                         "group_labels": GROUP_LABELS,
                         "series": {c: pick(c, ["PC_res", "PU_res", "TC_res", "TU_res"]) for c in
                                    ("C1", "C2", "C3", "C1sd", "C4a", "C4b")}})
    dump("delta_time", {**base, "conds": ["C1", "C2", "C3", "C1sd", "C4a", "C4b"],
                        "series": {c: {s: {k: CF[c][s][k] for k in ("gen", "delta_all", "p_all")} for s in CF.get(c, {})}
                                   for c in ("C1", "C2", "C3", "C1sd", "C4a", "C4b")}})
    pts = {c: [[round(p[0], 5), round(p[1], 5), int(p[2]), int(p[3]), round(p[4], 4)] for p in FD["delta_points"].get(c, [])]
           for c in ("C1", "C2", "C3", "C1sd", "C4a", "C4b")}
    dump("delta_p", {**base, "conds": ["C1", "C2", "C3", "C1sd", "C4a", "C4b"], "points": pts,
                     "columns": ["proof_share_all", "delta_all", "gen", "seed", "lambda"], "binned": FD["delta_binned"]})
    mech = {}
    for c in ("C1", "C2", "C1sd"):
        mech[c] = {}
        for s, v in T.get(c, {}).items():
            n = sum(1 for g in v["gen"] if g <= 80)
            gap = [None if (a is None or b is None) else round(a - b, 5) for a, b in zip(v["fit_proof"][:n], v["fit_test"][:n])]
            mech[c][s] = {"gen": v["gen"][:n], "fit_gap": gap, "mixed_mutual": v["mixed_mutual"][:n],
                          "proof_res": v["proof_res"][:n]}
    dump("mechanism", {**base, "conds": ["C1", "C2", "C1sd"], "series": mech,
                       "note": "fit_gap = mean fitness of proof-gene agents - mean fitness of test-gene agents (all 128 agents); "
                               "mixed_mutual = mutual cooperation in proof x test pairings; gens 0-80"})
    dg = json.load(open(os.path.join(EXP, "results", "pilot", "diag_channels11.json")))
    rows = []
    for src, key in (("follows own gene", "channels_follow_gene"), ("proof check forced", "dr_forced_proof"),
                     ("test check forced", "dr_forced_test")):
        for pair, lab in (("PP", "P x P"), ("TT", "T x T"), ("PT", "P x T"), ("TP", "T x P")):
            rows.append({"pair": lab, "dr_source": src, "mutual_coop": dg[pair][key]["mutual"]})
    dump("mixed_pair_dr", {"rows": rows, "source": "results/pilot/diag_channels11.json",
                           "note": "certified x certified pairs, pilot seed 0, round 9 final W-cert population"})
    ec = {LABELS[c]: {"color": COLORS[c], "key": c, "kind": "condition"} for c in COLORS}
    ec.update({GROUP_LABELS[g]: {"color": GROUP_COLORS[g], "key": g, "kind": "gene x certificate"} for g in GROUP_COLORS})
    json.dump(ec, open(os.path.join(FIG, "entity_colors.json"), "w"), indent=1)
    print("wrote figure data")


if __name__ == "__main__":
    main()
