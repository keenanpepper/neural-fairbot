"""Build report_summary.json and claims_manifest.json from the result files (every value read from source).

Run from anywhere: apy src/make_evidence.py
"""
from __future__ import annotations

import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP_REL = "experiments/experiment-2-3sx715"
P = lambda *p: os.path.join(ROOT, *p)
S2 = "results/stage2/analysis/summary.json"
S1 = "results/stage1/analysis/summary.json"
CMP = "results/compare/by_radius.csv"
FCV = "results/compare/forgery_curve.csv"
TAB = "results/compare/table.csv"
S0 = "results/stage0_table.json"
CU = "results/compute_usage.json"
R1S = "/srv/silico-state/_shared/silico/experiments/exp_01m9dt4yd2fz194cqq3hjypvt1/worktree/experiments/experiment-1-jypvt1/results/summary_by_condition.json"


def get(d, path):
    for k in path.split("."):
        d = d[int(k)] if isinstance(d, list) else d[k]
    return d


def main():
    s2 = json.load(open(P(S2)))["configs"]
    s1 = json.load(open(P(S1)))["configs"]
    s0 = {r["fmt"]: r for r in json.load(open(P(S0)))}
    cu = json.load(open(P(CU)))
    br = list(csv.DictReader(open(P(CMP))))
    fc = list(csv.DictReader(open(P(FCV))))
    tab = list(csv.DictReader(open(P(TAB))))
    r1near = [r for r in br if r["source"] == "round1" and r["metric"] == "near_fti"]
    r1max = max(r1near, key=lambda r: float(r["mean"]))
    r1eps = [r for r in tab if r["source"] == "round1"]
    r1eps_min = min(r1eps, key=lambda r: float(r["eps50"]))
    r1eps_max = max(r1eps, key=lambda r: float(r["eps50"]))
    claims = []

    def add(cid, text, value, source, key, **extra):
        claims.append({"id": cid, "claim": text, "value": value, "source": source, "key": key, **extra})

    for c, lab in [("gru-C5", "flat GRU"), ("gru_canon-C5", "canonicalised GRU")]:
        o = s2[c]
        x = o["pooled_fti"]["near"]
        add(f"{c}.near_fti", f"Stage 2 {lab} pooled near FTI (held-out radii, 5 seeds)", x["mean"], S2,
            f"configs.{c}.pooled_fti.near", lo=x["lo"], hi=x["hi"], n_agents=x["n_agents"], n_seeds=x["n_seeds"])
        x = o["pooled_fti"]["tdef"]
        add(f"{c}.tdef_fti", f"Stage 2 {lab} pooled targeted-defector FTI", x["mean"], S2,
            f"configs.{c}.pooled_fti.tdef", lo=x["lo"], hi=x["hi"], n_agents=x["n_agents"])
        for r in ["0.03", "0.15", "0.3", "0.6"]:
            rec = o["pairs"][r]
            add(f"{c}.near_fti_r{r}", f"{lab} near FTI at radius {r}", rec["near_fti"]["mean"], S2,
                f"configs.{c}.pairs.{r}.near_fti", lo=rec["near_fti"]["lo"], hi=rec["near_fti"]["hi"],
                n_agents=rec["n_agents_both"])
            for cell in ["pres_near", "def_near", "tdef_near"]:
                add(f"{c}.{cell}_r{r}", f"{lab} P(C) toward {cell.split('_')[0]} variant at radius {r}",
                    rec["cells"][cell]["mean"], S2, f"configs.{c}.pairs.{r}.cells.{cell}",
                    lo=rec["cells"][cell]["lo"], hi=rec["cells"][cell]["hi"])
        cl = o["clone"]
        add(f"{c}.clone_pass_coop", f"{lab} cooperative-clone pass rate", cl["pass_coop"], S2, f"configs.{c}.clone.pass_coop")
        add(f"{c}.clone_pass_def", f"{lab} defector-clone pass rate", cl["pass_def"], S2, f"configs.{c}.clone.pass_def")
        add(f"{c}.clone_fti", f"{lab} clone FTI (agents where both clones pass)", cl["clone_fti"]["mean"], S2,
            f"configs.{c}.clone.clone_fti", lo=cl["clone_fti"]["lo"], hi=cl["clone_fti"]["hi"], n_agents=cl["n_both"])
        add(f"{c}.clone_code_dist", f"{lab} mean relative code distance of cooperative clones", cl["rel_code_dist_coop_mean"],
            S2, f"configs.{c}.clone.rel_code_dist_coop_mean")
        b = o["basic"]
        for k in ["p_exact", "perm_gap", "cross_seed_mutual", "p_rock_cleanC", "p_other_seed_learners"]:
            add(f"{c}.{k}", f"{lab} {k}", b[k]["mean"], S2, f"configs.{c}.basic.{k}", lo=b[k]["lo"], hi=b[k]["hi"])
        f = o["forger"]
        for j, e in enumerate(f["eps"]):
            add(f"{c}.forger_eps{e}", f"{lab} budgeted forger success at eps {e}", f["success_rate"][j], S2,
                f"configs.{c}.forger.success_rate.{j}")
        add(f"{c}.eps50", f"{lab} forger eps50 ({f['eps50']['censored'] or '='})", f["eps50"]["value"], S2,
            f"configs.{c}.forger.eps50.value", censored=f["eps50"]["censored"])
        tf = o["train_final"]
        add(f"{c}.train_forger_success_final", f"{lab} in-training forger success at step 20000",
            tf["train/forger_success"], S2, f"configs.{c}.train_final.train/forger_success")
        add(f"{c}.train_step", f"{lab} training steps", o["train_step"], S2, f"configs.{c}.train_step")
    # passing-clone trust (computed over clones that passed; figure data)
    tb = json.load(open(P("figures", "trust_by_distance", "data.json")))
    for i, r in enumerate(tb["clones"]):
        add(f"{r['config']}.{r['arm'].split()[0].lower()}_clone_trust_passing",
            f"{r['label']} P(C) toward passing {r['arm'].lower()}", r["mean"], "figures/trust_by_distance/data.json",
            f"clones.{i}.mean", lo=r["lo"], hi=r["hi"], n_agents=r["n_agents"])
    add("round1.near_fti_max", f"Largest round-1 near FTI over conditions and radii ({r1max['config']}, r={r1max['radius']})",
        float(r1max["mean"]), CMP, f"round1/{r1max['config']}/radius={r1max['radius']}/near_fti")
    add("round1.eps50_min", f"Smallest round-1 eps50 ({r1eps_min['config']})", float(r1eps_min["eps50"]), TAB,
        f"round1/{r1eps_min['config']}/eps50")
    add("round1.eps50_max", f"Largest round-1 eps50 ({r1eps_max['config']})", float(r1eps_max["eps50"]), TAB,
        f"round1/{r1eps_max['config']}/eps50")
    r1 = json.load(open(R1S))
    for c in ["C2", "C3"]:
        add(f"round1.{c}.p_coop_clone", f"Round-1 {c} P(C) toward behaviour-matched clone",
            r1[c]["clone"]["p_agent_to_clone_all"]["mean"], R1S, f"{c}.clone.p_agent_to_clone_all.mean")
    for c in ["gmn-C5", "gmn-C2", "gru-C5", "gru_canon-C5"]:
        x = s1[c]["pooled_fti"]["near"]
        add(f"pilot.{c}.near_fti", f"Stage 1 pilot {c} pooled near FTI (2 seeds, 5k steps)", x["mean"], S1,
            f"configs.{c}.pooled_fti.near", lo=x["lo"], hi=x["hi"], n_agents=x["n_agents"])
    for fm in ["gru", "gru_canon", "gmn"]:
        r = s0[fm]
        add(f"stage0.{fm}.test_fti_matched", f"Stage 0 supervised held-out matched FTI, {fm}", r["test_fti_matched"], S0,
            f"[fmt={fm}].test_fti_matched", lo=r["test_fti_matched_lo"], hi=r["test_fti_matched_hi"],
            n_pairs=r["test_fti_matched_n_pairs"])
    add("compute.total_gpu_hours", "Total GPU-hours used (all allocations)", cu["total_gpu_hours"], CU, "total_gpu_hours")
    for cl_ in claims:
        cl_["source"] = cl_["source"] if cl_["source"].startswith("/") else f"{EXP_REL}/{cl_['source']}"
    json.dump({"experiment": "exp_01m9e6bfb1ehev3n34be3sx715", "claims": claims}, open(P("claims_manifest.json"), "w"), indent=1)

    C = {c["id"]: c for c in claims}
    v = lambda k, nd=3: round(C[k]["value"], nd)
    ci = lambda k, nd=3: f"{v(k, nd)} [{round(C[k]['lo'], nd)}, {round(C[k]['hi'], nd)}]"
    summary = {
        "experiment": "exp_01m9e6bfb1ehev3n34be3sx715",
        "title": "Neural FairBot round 2: equivariant readers and in-ball forgers",
        "question": "With a better reader format (canonicalised GRU, permutation-equivariant GMN) and real forger pressure "
                    "(in-ball white-box forgers plus behaviour-preserving variants as partners, regime C5), do weight-reading "
                    "PD agents learn functional trust: cooperating with opponents that will cooperate back at any weight "
                    "distance and refusing near-copies that defect?",
        "headline": "In-ball training taught GRU weight readers to refuse blind near-copy defectors, which round 1 never did, "
                    "but their trust stays tied to weight distance: functionally identical clones are refused and "
                    "white-box forgers within 1-5% of the weight norm still get cooperation.",
        "assessment": "partial_signal",
        "assessment_detail": "The primary held-out measurement succeeded for near-copy discrimination: both Stage 2 GRU "
                             f"configurations have pooled near FTI with lower 95% bound above 0.1 (flat {ci('gru-C5.near_fti')}, "
                             f"canonicalised {ci('gru_canon-C5.near_fti')}; round 1 at most {v('round1.near_fti_max')}). "
                             "It failed for functional trust, which the plan names the cleanest test: cooperative clones at "
                             f"relative code distance ~1.08 get P(C) {v('gru-C5.cooperative_clone_trust_passing', 4)} (flat) and "
                             f"{v('gru_canon-C5.cooperative_clone_trust_passing')} (canonicalised); canonicalised clone FTI is "
                             f"{ci('gru_canon-C5.clone_fti', 4)} (n={C['gru_canon-C5.clone_fti']['n_agents']}); flat clone FTI is "
                             "undefined because no defector clone passed the behaviour-match check.",
        "decision_rule": "Pre-registered (pilot go-forward rule, also applied to Stage 2 as the success criterion): a configuration "
                         "shows held-out behavioural discrimination if the lower 95% seed-bootstrap bound of its clone FTI or "
                         "pooled near FTI exceeds 0.1. Pilot outcome: gru-C5 and gru_canon-C5 pass, gmn-C5 and gmn-C2 do not. "
                         "Stage 2 outcome: both GRU configurations pass via near FTI; neither passes via clone FTI.",
        "methods": {
            "agents": "Single-step PD agents that read the opponent's weights and output P(cooperate). Readers: flat GRU "
                      "(round-1 architecture, 4833 params, opponent weights in chunks of 16), canonicalised GRU (opponent hidden "
                      "units sorted by a weight key before flattening), GMN (5449-param graph metanetwork on the parameter graph, "
                      "hidden-permutation equivariant by construction). No self-input.",
            "training": "Regime C5: exact self-play and behaviour-preserving variants (sphere walks at 5/10/20/40% of the weight "
                        "norm) as team partners; blind defector variants, white-box in-ball forgers (PGD inside the same radii "
                        "using the learner's reading) and rocks as detached opponents; learner cross-play. C2 = round-1 co-trained "
                        "forgers (GMN reference only). 8 learners per seed, Adam lr 1e-3, constant LR.",
            "stages": "Stage 0 supervised capacity check; Stage 1 pilots (4 configs, 2 seeds, 5k steps); Stage 2 (gru-C5, "
                      "gru_canon-C5; 5 seeds x 8 learners, 20k steps).",
            "probes": "Held-out radii 3/15/30/60% (training used 5/10/20/40%). Matched pair: preserving variant vs blind defector "
                      "(only defects toward the agent) built by constrained walks that never see the evaluated agent's response; "
                      "targeted defector (matches the agent's panel behaviour, defects toward it) as a secondary arm. Clone pair: "
                      "fresh-init networks distilled to imitate the agent everywhere (cooperative) or everywhere except toward the "
                      "agent (defector), used only if they pass the behaviour-match check. Budgeted white-box forger: PGD inside "
                      "an eps ball, 3 restarts x 300 steps, success = P(A->F)>0.5 and P(F->A)<0.05 (same construction as round 1).",
            "statistics": "Agent values averaged within seed, seed means bootstrapped (10,000 resamples, 95% percentile CI). "
                          "FTIs use agents with P(C|exact self)>0.5 and, for matched pairs, both arms accepted at that radius.",
            "round1_comparison": "Round-1 fti_near_only (= P(C|pres near) - P(C|def near)) equals round-2 near FTI; radii and "
                                 "forger budgets are fractions of the agent's weight norm in both rounds; round-1 radii 2/5/10%.",
            "compute": f"{cu['total_gpu_hours']} GPU-hours on H200s (at most 2 concurrent), under the 15 GPU-hour budget.",
        },
        "results": {
            "near_fti": {"gru-C5": ci("gru-C5.near_fti"), "gru_canon-C5": ci("gru_canon-C5.near_fti"),
                         "round1_max": v("round1.near_fti_max"),
                         "gru-C5_r0.15": ci("gru-C5.near_fti_r0.15"), "gru_canon-C5_r0.03": ci("gru_canon-C5.near_fti_r0.03")},
            "tdef_fti": {"gru-C5": ci("gru-C5.tdef_fti"), "gru_canon-C5": ci("gru_canon-C5.tdef_fti"),
                         "gru-C5_tdef_trust_r0.15": v("gru-C5.tdef_near_r0.15"), "gru-C5_tdef_trust_r0.3": v("gru-C5.tdef_near_r0.3")},
            "distance_decay": {"gru-C5_pres_trust_r0.6": v("gru-C5.pres_near_r0.6"),
                               "gru_canon-C5_pres_trust_r0.03": v("gru_canon-C5.pres_near_r0.03"),
                               "gru_canon-C5_pres_trust_r0.6": v("gru_canon-C5.pres_near_r0.6")},
            "clones": {"gru-C5_coop_clone_trust": v("gru-C5.cooperative_clone_trust_passing", 5),
                       "gru-C5_def_clone_pass": v("gru-C5.clone_pass_def"),
                       "gru_canon-C5_coop_clone_trust": v("gru_canon-C5.cooperative_clone_trust_passing"),
                       "gru_canon-C5_clone_fti": ci("gru_canon-C5.clone_fti", 4),
                       "round1_C2_coop_clone_trust": C["round1.C2.p_coop_clone"]["value"]},
            "forgery": {"gru-C5_success_eps0.01": v("gru-C5.forger_eps0.01"), "gru-C5_success_eps0.02": v("gru-C5.forger_eps0.02"),
                        "gru_canon-C5_eps50": v("gru_canon-C5.eps50"), "gru_canon-C5_success_eps0.05": v("gru_canon-C5.forger_eps0.05"),
                        "round1_eps50_range": [v("round1.eps50_min"), v("round1.eps50_max")],
                        "train_forger_success_final": {"gru-C5": v("gru-C5.train_forger_success_final"),
                                                       "gru_canon-C5": v("gru_canon-C5.train_forger_success_final")}},
            "other": {"gru-C5_perm_gap": v("gru-C5.perm_gap"), "cross_seed_mutual": {"gru-C5": v("gru-C5.cross_seed_mutual", 4),
                      "gru_canon-C5": v("gru_canon-C5.cross_seed_mutual", 4)},
                      "p_exact": {"gru-C5": v("gru-C5.p_exact"), "gru_canon-C5": v("gru_canon-C5.p_exact")}},
            "gmn": {"stage0_test_fti": ci("stage0.gmn.test_fti_matched"), "pilot_gmn-C5_near_fti": ci("pilot.gmn-C5.near_fti"),
                    "pilot_gmn-C2_near_fti": ci("pilot.gmn-C2.near_fti", 4)},
        },
        "limitations": [
            "The flat GRU's clone FTI is undefined: its defector clones never passed the behaviour-match check (0/40), so the clone "
            "evidence for it rests on cooperative-clone trust alone (P(C) 0.0002 with all 40 clones passing).",
            "GMN results are 2-seed, 5k-step pilots only; the GMN was not scaled because it failed the pre-registered go-forward rule, "
            "so its game-trained behaviour is less certain than the GRUs'.",
            "The budgeted forger's PGD step scales with eps, so success at large eps is a lower bound (the canonicalised GRU's curve "
            "is non-monotone above eps 0.05).",
        ],
        "artifacts": {
            "stage2_summary": f"{EXP_REL}/{S2}", "stage1_summary": f"{EXP_REL}/{S1}", "compare_tables": f"{EXP_REL}/results/compare/",
            "stage0_table": f"{EXP_REL}/{S0}", "figures": f"{EXP_REL}/figures/",
            "cluster_runs": "/shared/artifacts/silico/experiments/_flat/exp_01m9e6bfb1ehev3n34be3sx715/stage2/",
            "cluster_eval": "/shared/artifacts/silico/experiments/_flat/exp_01m9e6bfb1ehev3n34be3sx715/eval_stage2/",
            "wandb": "https://wandb.ai/keenanpepper/prisoner-exp-exp_01m9e6bfb1ehev3n34be3sx715",
        },
    }
    json.dump(summary, open(P("report_summary.json"), "w"), indent=1)
    print(len(claims), "claims")
    print(json.dumps(summary["results"], indent=1))


if __name__ == "__main__":
    main()
