#!/usr/bin/env python3
"""Write results/preregistration.json (round 11): decision rules from the accepted plan + the researcher's amendments,
fixed before any main-run result was read (main job 55374 submitted 2026-12-12 ~10:24 UTC; this file written while it
was running, using only pilot outputs)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
P = {
    "written": "2026-12-12, while main job 55374 was running; no main-run output read",
    "window": [231, 250],
    "seeds": [0, 1, 2],
    "residents": "top half (64 of 128) by fitness in that generation",
    "certified": "whole-domain copy certificate under the CROWN/IBP instrument (R9 definition), independent of gene",
    "statistics": "primary: direction and rough magnitude consistent across all 3 seeds; secondary: seed bootstrap "
                  "(B = 10000, seeds resampled independently per condition) 95% intervals, coarse at n = 3",
    "rule1_original": {
        "abandoned": "C1 resident proof share < 0.5 AND (C1 - C3) certified share of residents <= -0.3 with CI "
                     "excluding 0",
        "kept": "C1 resident proof share >= 0.5 AND |C1 - C3| certified share <= 0.1",
        "else": "mixed"},
    "rule1_split": {
        "DEMAND": {"abandoned": "C1 resident proof share < 0.5 in every seed",
                   "kept": "C1 resident proof share >= 0.5 in every seed", "else": "mixed"},
        "SUPPLY": {"lost": "(C1 - C3) certified share of residents <= -0.3 in every seed and bootstrap CI < 0",
                   "kept": "|C1 - C3| <= 0.1 in every seed", "else": "mixed"},
        "named_outcome": "'minority demand disciplines the economy' = DEMAND abandoned while SUPPLY kept"},
    "rule1_supporting": ["selection differential (resident minus all-agent proof share) averaged over gens 0-49 and "
                         "100-250", "counterfactual gene-flip delta_i = U_i(proof) - U_i(test), every 10 gens, "
                         "all / residents / 2x2 cells, per seed; delta vs current proof share pooled over gens and "
                         "seeds (frequency dependence)"],
    "rule2": "C1 vs C2 (predecessors kept at weight 1): resident proof share, certified share, certified compatibility "
             "with predecessors (compat/founders_cert), window means, per seed",
    "rule3_C4": {
        "baseline": "resident proof share and certified share at gen 150 (shared pre-shock evaluation)",
        "return_original": "C4a resident proof share (window) - gen-150 value >= 0.2 AND certified share of residents "
                           "rises (window > gen 150)",
        "trap_original": "C4a sleeper share of residents > 0.5 (window) AND proof share rise < 0.2",
        "skepticism_recovery": "proof share rises >= 0.2 (regardless of cooperation)",
        "verifiable_cooperation_recovery": "proof share rises >= 0.2 AND certified share of residents rises by > 0.1 "
                                           "AND certified mutual cooperation among residents (res/cert_mutual) rises by "
                                           "> 0.1 (the 0.1 rise thresholds are fixed here, the plan only said 'rises')",
        "attribution": "sleeper effect = C4a - C4b (paired seeds, same gen-150 checkpoint and RNG apart from the "
                       "sleeper switch)",
        "also_report": "certified share of all agents at gen 150 (provable partners left at the shock)"},
    "rule4_hitchhiker": "predecessors' mean payoff vs successors (anchor/fit_mean), successors' certified compatibility "
                        "(compat/founders_cert) and behavioural mutual cooperation with predecessors "
                        "(anchor/mutual_coop_res), predecessors' certificate of residents (anchor/pred_certifies_res), "
                        "gens 31-50 and 231-250",
    "exploratory_added_after_pilot": {
        "C1sd": "C1 with a shared proof-based DefectRock check for every observer (only s_me follows the gene); added "
                "because the pilot showed certified x certified mixed proof/test pairs cooperate only ~0.45 through "
                "the DefectRock-check channel; not pre-registered"},
}
os.makedirs(os.path.join(os.path.dirname(HERE), "results"), exist_ok=True)
json.dump(P, open(os.path.join(os.path.dirname(HERE), "results", "preregistration.json"), "w"), indent=1)
print("wrote results/preregistration.json")
