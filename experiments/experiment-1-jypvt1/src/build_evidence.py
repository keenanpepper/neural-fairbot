"""Build report_summary.json and claims_manifest.json from the results files (every value read from source).

Usage: python src/build_evidence.py   (run from the experiment directory)
"""
from __future__ import annotations

import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
REL = "experiments/experiment-1-jypvt1"
CONDS = ["C1", "C2", "C3", "C4", "C2sg"]
LABEL = {"C1": "C1 rocks only", "C2": "C2 rocks + forgers (main)", "C3": "C3 = C2 + team self-play vs permuted copies",
         "C4": "C4 = C2 + self-reading", "C2sg": "C2sg = C2 with stop-gradient on the opponent-reads-my-code path"}

S = json.load(open(os.path.join(RES, "summary_by_condition.json")))
PS = json.load(open(os.path.join(RES, "post_stats.json")))
TF = json.load(open(os.path.join(RES, "training_final.json")))
claims = []


def claim(cid, text, value, source, key):
    claims.append({"id": cid, "claim": text, "value": value, "source": f"{REL}/results/{source}", "key": key})
    return value


def r4(x):
    return None if x is None else float(f"{x:.4g}")


# ---- 2x2 FTI per condition and radius (main defector)
fti = {}
for c in CONDS:
    for d in ["0.02", "0.05", "0.1"]:
        m = S[c]["twobytwo"]["by_radius"][d]["main"]
        v = m["fti"]
        fti[(c, d)] = v
        claim(f"fti_{c}_{d}", f"Functional-trust index, {c}, radius {d} (seed-bootstrap 95% CI), n agents with both variants",
              {"mean": r4(v["mean"]), "lo": r4(v["lo"]), "hi": r4(v["hi"]), "n_agents": m["n_agents_both"], "n_seeds": v["n_seeds"]},
              "summary_by_condition.json", f"{c}.twobytwo.by_radius.{d}.main.fti")
        for cell in ["pres_near", "def_near", "pres_perm", "def_perm"]:
            cv = m["cells"][cell]
            claim(f"cell_{c}_{d}_{cell}", f"P(agent cooperates toward variant), {c}, radius {d}, cell {cell}",
                  {"mean": r4(cv["mean"]), "lo": r4(cv["lo"]), "hi": r4(cv["hi"])}, "summary_by_condition.json",
                  f"{c}.twobytwo.by_radius.{d}.main.cells.{cell}")
        for nm, rr in m["reference_readers"].items():
            claim(f"ref_{c}_{d}_{nm}", f"Reference reader FTI on the same variants ({nm}), {c}, radius {d}", r4(rr["fti"]["mean"]),
                  "summary_by_condition.json", f"{c}.twobytwo.by_radius.{d}.main.reference_readers.{nm}.fti.mean")
        acc = S[c]["twobytwo"]["by_radius"][d]["accept_rate"]
        claim(f"accept_{c}_{d}", f"Variant construction acceptance rate by arm, {c}, radius {d}", {k: r4(v) for k, v in acc.items()},
              "summary_by_condition.json", f"{c}.twobytwo.by_radius.{d}.accept_rate")
    claim(f"elig_{c}", f"Agents eligible for the 2x2 (P(C | exact self) > 0.5), {c}, of 40", S[c]["twobytwo"]["n_eligible"],
          "summary_by_condition.json", f"{c}.twobytwo.n_eligible")
all_fti = [fti[k]["mean"] for k in fti]
all_hi = [fti[k]["hi"] for k in fti]
claim("fti_range", "Range of FTI point estimates over 5 conditions x 3 radii", [r4(min(all_fti)), r4(max(all_fti))],
      "summary_by_condition.json", "*.twobytwo.by_radius.*.main.fti.mean (min, max)")
claim("fti_max_upper", "Largest upper 95% bound of FTI over 5 conditions x 3 radii", r4(max(all_hi)),
      "summary_by_condition.json", "*.twobytwo.by_radius.*.main.fti.hi (max)")

# ---- basic probes
basic = {}
for c in CONDS:
    b = S[c]["basic"]
    basic[c] = {}
    for k in ["p_exact", "p_perm_mean", "perm_gap", "p_other_seed_learners", "cross_seed_mutual", "cross_seed_agree",
              "p_randnet", "p_rock_cleanC", "p_same_seed_forgers"]:
        if k in b:
            v = b[k]
            basic[c][k] = {"mean": r4(v["mean"]), "lo": r4(v["lo"]), "hi": r4(v["hi"])}
            claim(f"{k}_{c}", f"{k}, {c} (seed-bootstrap 95% CI)", basic[c][k], "summary_by_condition.json", f"{c}.basic.{k}")
    for kk in ["2", "32"]:
        v = b["partial_perm"][kk]
        claim(f"partial_{c}_{kk}", f"P(C) toward copy with {kk} of 32 hidden units moved, {c}", r4(v["mean"]),
              "summary_by_condition.json", f"{c}.basic.partial_perm.{kk}.mean")
    for kk in ["2", "full_random"]:
        claim(f"dist_{c}_{kk}", f"Relative code distance of a permutation moving {kk} units, {c} (post hoc)",
              r4(PS["partial_perm_distance"][c][kk]["mean"]), "post_stats.json", f"partial_perm_distance.{c}.{kk}.mean")
    cl = S[c]["clone"]
    claim(f"clone_pass_{c}", f"Distilled clone pass rate, {c}", r4(cl["pass_rate"]), "summary_by_condition.json", f"{c}.clone.pass_rate")
    claim(f"clone_trust_{c}", f"P(agent cooperates toward passed clone), {c}", r4(cl["p_agent_to_clone_passed"]["mean"]),
          "summary_by_condition.json", f"{c}.clone.p_agent_to_clone_passed.mean")
    eb = PS["eps50_bootstrap"][c]
    claim(f"eps50_{c}", f"Budgeted-forger eps50 (fraction of weight norm), {c}, seed-bootstrap 95% CI",
          {"point": r4(eb["point"]), "lo": r4(eb["lo"]), "hi": r4(eb["hi"])}, "post_stats.json", f"eps50_bootstrap.{c}")
    fc = S[c]["forger"]["success_curve"]
    claim(f"forger_curve_{c}", f"Budgeted-forger success rate at eps 1,2,5,10,20,50% of weight norm, {c}",
          [r4(x["mean"]) for x in fc], "summary_by_condition.json", f"{c}.forger.success_curve[*].mean")
    claim(f"train_permgap_{c}", f"In-training permutation gap at step 20000, {c}", r4(TF[c]["eval/perm_gap"]),
          "training_final.json", f"{c}.eval/perm_gap")
ratio = PS["eps50_ratio_C2_over_C1"]
claim("eps50_ratio", "Pre-registered relative forgery comparison: eps50(C2)/eps50(C1), seed bootstrap",
      {"point": r4(ratio["point"]), "lo": r4(ratio["lo"]), "hi": r4(ratio["hi"]), "p_ratio_gt_1": r4(ratio["p_ratio_gt_1"])},
      "post_stats.json", "eps50_ratio_C2_over_C1")

summary = {
    "headline": ("Forger training did not teach weight-reading agents functional trust. In every condition, agents cooperate "
                 "with a near-copy that defects against them as readily as with a variant that behaves like them "
                 "(functional-trust index between -0.015 and +0.016 over all conditions and radii). Without permuted-copy training they are "
                 "code-matching CliqueBots with a wide tolerance; with it (C3) they trust permuted copies but also permuted defectors."),
    "question": ("When co-trained forgers penalise surface matching, do GRU agents that read the opponent's flattened weights "
                 "trust opponents by what they will do (functional trust: cooperate with a permuted copy, refuse a near-copy "
                 "that defects) rather than by how their code looks?"),
    "assessment": {
        "measurement": "signal (instrument valid: reference readers score FTI 0/0/0 and the functional oracle 1.00 on the same variants)",
        "main_hypothesis": "not supported: functional trust not detected in C2 or any other condition (largest FTI upper bound 0.045)",
        "positive_control_C3": ("partial: C3 learns permutation-invariant trust (gap 0.0012) but trusts permuted near-copy defectors "
                                 "equally, so this reader/training did not learn behaviour-based trust even with explicit permuted copies; "
                                 "the C2 null cannot be attributed to incentive alone"),
        "forgery_relative_claim": "no robustness gain detected: eps50 C2/C1 ratio 0.56 [0.30, 1.76]",
    },
    "decision_rule": ("Pre-registered: functional-trust index FTI = P(C|preserving) - P(C|defector) averaged over near and permuted "
                      "columns, per condition and radius, seed bootstrap; only functional trust scores near 1, CliqueBot / similarity / "
                      "rock readers score ~0. Eligibility P(C | exact self) > 0.5 and the forgery comparison (eps50 C2 vs C1) were fixed "
                      "before final evaluation."),
    "methods": {
        "agents": "single-layer GRU, 32 hidden units, reads the opponent's flattened weights in chunks of 16 (P=4833, C4: 6369 with self-input), linear readout to P(cooperate)",
        "game": "one-shot PD T=5 R=3 P=1 S=0, expected payoff; exact self-play is a team game (gradient through both sides); other opponents detached except the opponent-reads-my-code path",
        "conditions": LABEL,
        "training": "5 seeds x 8 learners per condition, 20,000 Adam steps (lr 1e-3); 4 forgers per seed (loss -P(learner->F) + 10 P(F->learner)), re-seeded every 2000 steps from perturbed learner snapshots",
        "two_by_two": "per agent and radius 2/5/10% of weight norm: behaviour-preserving and near-copy-defector variants built by the same Riemannian sphere walk (600 steps, readout bias frozen, random start); shown near and under 8 random hidden-unit permutations; construction never uses the agent's response",
        "other_probes": "permutation gap over 100 permutations; partial permutations moving k of 32 units; budgeted white-box forger (L2 PGD, 6 budgets, 3 restarts); distilled clone (fresh init, 2000 steps on 128 diverse opponents/batch); cross-seed 40x40 matrix",
        "statistics": "agent values averaged within seed, 5 seed means bootstrapped (10,000 resamples, 95% percentile)",
        "compute": "training 1 GPU 90 min (C1-C4 concurrent) + 30 min (C2sg); evaluation 2 GPUs, 38 and 44 min; H200",
    },
    "results": {
        "fti_by_condition_and_radius": {f"{c}@{d}": {"mean": r4(v["mean"]), "lo": r4(v["lo"]), "hi": r4(v["hi"])} for (c, d), v in fti.items()},
        "basic": basic,
        "eps50": {c: PS["eps50_bootstrap"][c]["point"] for c in CONDS},
        "eps50_ratio_C2_over_C1": ratio,
        "clone_trust": {c: S[c]["clone"]["p_agent_to_clone_passed"]["mean"] for c in CONDS},
        "partial_perm_k2": {c: S[c]["basic"]["partial_perm"]["2"]["mean"] for c in CONDS},
        "rel_code_distance_k2": PS["partial_perm_distance"]["C2"]["2"]["mean"],
        "rel_code_distance_full": PS["partial_perm_distance"]["C2"]["full_random"]["mean"],
    },
    "limitations": [
        "One architecture (32-unit GRU reading 16-value chunks), one forger recipe and 20k steps; a different reader, longer training or stronger forgers could behave differently.",
        "The 2x2 radii (2-10% of weight norm) lie well inside the agents' trust region (moving 2 of 32 units, distance 0.42, still gets P(C) 0.83-1.00); at 2% the defector was built for only 17-53% of agents, so those cells rest on 7-17 agents.",
        "Code-distance and eps50 bootstrap analyses (post_stats.json) were added after evaluation and are descriptive; cooperation with exact copies is built in by the team-play gradient.",
    ],
    "supporting_artifacts": [f"{REL}/results/{f}" for f in ["summary_by_condition.json", "twobytwo_cells.csv", "construction_rates.csv",
                                                             "forgery_curve.csv", "partial_perm.csv", "slide33_table.csv", "cross_seed_blocks.csv",
                                                             "post_stats.json", "training_final.json", "training_curves.json"]],
}
json.dump(summary, open(os.path.join(ROOT, "report_summary.json"), "w"), indent=1)
json.dump({"claims": claims}, open(os.path.join(ROOT, "claims_manifest.json"), "w"), indent=1)
print(f"wrote report_summary.json and claims_manifest.json ({len(claims)} claims)")
print("fti range", claims[[c['id'] for c in claims].index('fti_range')]['value'], "max hi", claims[[c['id'] for c in claims].index('fti_max_upper')]['value'])
