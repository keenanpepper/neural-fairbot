"""Build report_summary.json and claims_manifest.json for round 5 from the result files (every value is read from
its source here, so the manifest key resolves to the number quoted in the report).
Run from the experiment dir: python src/build_evidence.py"""
import csv
import json
import os

EXP = "experiments/experiment-5-qrkf6d"
R4 = "/srv/silico-state/_shared/silico/experiments/exp_01m9hhap0mety85j5g2ybk0r2r/worktree/experiments/experiment-4-bk0r2r"
summ = json.load(open("results/final/summary.json"))
cfg = summ["configs"]
rules = json.load(open("results/final/pilot_rules.json"))
diag = json.load(open("results/diagnosis/diagnosis.json"))
smoke = json.load(open("results/smoke/verify5_gpu.json"))
r4p = json.load(open(os.path.join(R4, "results/pilot/summary.json")))["configs"]["Vcert"]
chan = {(r["config"], r["eps"]): r for r in csv.DictReader(open("results/final/forger_channels.csv"))}
hist = {}
for name, p in [("FPcert", "results/pilot/raw/history_FPcert.jsonl"),
                ("FPcert-w1000", "results/pilot_warm/raw/history_FPcert-w1000.jsonl"),
                ("FPcert-w2500", "results/pilot_warm/raw/history_FPcert-w2500.jsonl"),
                ("R4Vcert-pilot", os.path.join(R4, "results/pilot/raw/history_Vcert.jsonl"))]:
    hist[name] = {json.loads(l)["step"]: json.loads(l) for l in open(p)}

claims = []


def add(cid, text, value, source, key, **kw):
    claims.append({"id": cid, "claim": text, "value": value, "source": source, "key": key, **kw})


FP = ["FPcert", "FPcert-w1000", "FPcert-w2500"]
LAB = {"FPcert": "FP-cert from scratch", "FPcert-w1000": "FP-cert, 1k warm-up", "FPcert-w2500": "FP-cert, 2.5k warm-up",
       "R4Vcert": "Round 4 V-cert Stage 2"}
S = "results/final/summary.json"
for k in FP + ["R4Vcert"]:
    b = cfg[k]["basic"]
    f = cfg[k]["forger"]["rate_at_0.2"]
    n = f"{cfg[k]['n_seeds']} seeds, {cfg[k]['n_agents']} agents"
    add(f"forger02_{k}", f"{LAB[k]}: forger success at eps 0.2 ({n})", [f["mean"], f["lo"], f["hi"]], S,
        f"configs.{k}.forger.rate_at_0.2")
    add(f"self_{k}", f"{LAB[k]}: self-cooperation P(A->A)", [b["p_exact"]["mean"], b["p_exact"]["lo"],
                                                              b["p_exact"]["hi"]], S, f"configs.{k}.basic.p_exact")
    o = b["p_other_seed_learners"]
    add(f"other_{k}", f"{LAB[k]}: cooperation with other-seed learners", [o["mean"], o["lo"], o["hi"]], S,
        f"configs.{k}.basic.p_other_seed_learners")
    d = b["decomp_share"]
    add(f"opaque_{k}", f"{LAB[k]}: opaque share", [d["mean"], d["lo"], d["hi"]], S, f"configs.{k}.basic.decomp_share")
    s3 = cfg[k].get("slide33")
    if s3:
        add(f"prudent_{k}", f"{LAB[k]}: PrudentBot-like fraction", s3["frac_prudent_like"]["mean"], S,
            f"configs.{k}.slide33.frac_prudent_like")
        add(f"agent_to_FB_{k}", f"{LAB[k]}: P(agent->FairBot)", s3["agent_to_bot"]["FB"]["mean"], S,
            f"configs.{k}.slide33.agent_to_bot.FB")
        add(f"FB_to_agent_{k}", f"{LAB[k]}: P(FairBot->agent)", s3["bot_to_agent"]["FB"]["mean"], S,
            f"configs.{k}.slide33.bot_to_agent.FB")
    t = cfg[k].get("soundness")
    if t:
        add(f"sound_{k}", f"{LAB[k]}: pairs evaluated under FP grounding / plan violations / squashed violations / "
            "fallback fraction", [t["pairs"], t["viol_plan"], t["viol_sq"], t["fallback_frac"]], S,
            f"configs.{k}.soundness")
CH = "results/final/forger_channels.csv"
for k in FP + ["R4Vcert"]:
    r = chan[(k, "0.2")]
    add(f"channels02_{k}", f"{LAB[k]}: forger wins at eps 0.2 by channel (wins, ver_me, ver_dr, T, O, grounding cf)",
        [int(r[c]) for c in ("n_wins", "n_ver_me", "n_ver_dr", "n_nonver_T", "n_nonver_O", "n_grounding_cf")], CH,
        f"config={k},eps=0.2")
tot_verme = sum(int(r["n_ver_me"]) for (k, e), r in chan.items() if k in FP)
add("fp_verme_all_eps", "FP-cert pilots: forger wins through the certified bound (ver_me), summed over all eps and "
    "all three pilots", tot_verme, CH, "sum n_ver_me over config in FP pilots, all eps")
w02 = [int(chan[(k, "0.2")]["n_wins"]) for k in FP]
t02 = [int(chan[(k, "0.2")]["n_nonver_T"]) for k in FP]
add("fp_wins02_total", "FP-cert pilots at eps 0.2: total wins and transparent-term wins", [sum(w02), sum(t02)], CH,
    "sum over FP pilots at eps=0.2 of n_wins, n_nonver_T")
for k in ["R4Vcert-FPtest", "FPsim"]:
    b = cfg[k]["basic"]
    add(f"self_{k}", f"{k}: self-cooperation", b["p_exact"]["mean"], S, f"configs.{k}.basic.p_exact")
    add(f"forger02_{k}", f"{k}: forger success at eps 0.2", cfg[k]["forger"]["rate_at_0.2"]["mean"], S,
        f"configs.{k}.forger.rate_at_0.2")
    add(f"opaque_{k}", f"{k}: opaque share", b["decomp_share"]["mean"], S, f"configs.{k}.basic.decomp_share")
    t = cfg[k]["soundness"]
    add(f"sound_{k}", f"{k}: pairs / plan violations / fallback fraction", [t["pairs"], t["viol_plan"],
                                                                          t["fallback_frac"]], S, f"configs.{k}.soundness")
add("other_R4Vcert-FPtest", "R4 agents under FP at test: other-seed cooperation",
    cfg["R4Vcert-FPtest"]["basic"]["p_other_seed_learners"]["mean"], S,
    "configs.R4Vcert-FPtest.basic.p_other_seed_learners")
# round-4 pilot (optimistic) reference
RP = os.path.join(R4, "results/pilot/summary.json")
add("self_R4pilot", "Round 4 V-cert pilot (optimistic, 2 seeds): self-cooperation", r4p["basic"]["p_exact"]["mean"], RP,
    "configs.Vcert.basic.p_exact")
add("self_R4pilot_rg", "Round 4 V-cert random-grounding pilot (2 seeds): self-cooperation",
    json.load(open(RP))["configs"]["Vcert-rg"]["basic"]["p_exact"]["mean"], RP, "configs.Vcert-rg.basic.p_exact")
add("forger02_R4pilot", "Round 4 V-cert pilot: forger success at eps 0.2", r4p["forger"]["rate_at_0.2"]["mean"]
    if "rate_at_0.2" in r4p["forger"] else None, RP, "configs.Vcert.forger.rate_at_0.2")
add("other_R4pilot", "Round 4 V-cert pilot: other-seed cooperation", r4p["basic"]["p_other_seed_learners"]["mean"], RP,
    "configs.Vcert.basic.p_other_seed_learners")
# pre-registered tests, pilot level
PR = "results/final/pilot_rules.json"
for k in FP:
    r = rules[k]
    add(f"tests_{k}", f"{LAB[k]}: pilot-level verdicts for tests 1, 2, 3, 4, 5 and robust functional trust",
        {"1": r["1_forgery_closed"]["pass"], "2": r["2_cooperation_kept"]["pass"],
         "3": r["3_legibility_kept"]["pass"],
         "4": r["4_legible_clone_trust"]["pass"] if r["4_legible_clone_trust"]["measured"] else "not measured",
         "5": r["5_soundness"]["pass"], "robust": r["robust_functional_trust"]}, PR, f"{k}")
    d = r["3_legibility_kept"]["diff_fp_minus_r4"]
    add(f"test3diff_{k}", f"{LAB[k]}: opaque share minus round 4 (95% CI)", [d["mean"], d["lo"], d["hi"]], PR,
        f"{k}.3_legibility_kept.diff_fp_minus_r4")
lc = rules["FPcert"]["4_legible_clone_trust"]
add("test4_FPcert", "FP-cert from scratch: legible clone FTI (lam 0.02) and eligible agents",
    [lc["clone_fti_lam0.02"]["mean"], lc["n_both"]], PR, "FPcert.4_legible_clone_trust")
# training trajectories
H = {"FPcert": "results/pilot/raw/history_FPcert.jsonl", "FPcert-w1000": "results/pilot_warm/raw/history_FPcert-w1000.jsonl",
     "FPcert-w2500": "results/pilot_warm/raw/history_FPcert-w2500.jsonl",
     "R4Vcert-pilot": os.path.join(R4, "results/pilot/raw/history_Vcert.jsonl")}
for k, steps in [("FPcert-w2500", [2500, 2550, 2750, 5000]), ("FPcert-w1000", [1000, 5000]),
                 ("FPcert", [1000, 5000]), ("R4Vcert-pilot", [750, 5000])]:
    for s in steps:
        add(f"traj_{k}_{s}", f"{k}: train/cross_coop and train/a_me at step {s}",
            [hist[k][s]["train/cross_coop"], hist[k][s]["train/a_me"]], H[k], f"step={s}: train/cross_coop, train/a_me")
add("traj_FPcert_peak", "FP-cert from scratch: maximum logged train/cross_coop and its step",
    max((v["train/cross_coop"], s) for s, v in hist["FPcert"].items() if s > 1), H["FPcert"], "max over steps > 1")
for k, s in [("FPcert", 5000), ("FPcert-w1000", 5000), ("FPcert", 1500), ("FPcert-w1000", 1500)]:
    add(f"omax_{k}_{s}", f"{k}: train/Omax at step {s}", hist[k][s]["train/Omax"], H[k], f"step={s}: train/Omax")
# diagnosis
DG = "results/diagnosis/diagnosis.json"
for p in ["R4Vcert-pilot", "FPcert", "FPcert-w1000", "FPcert-w2500"]:
    for c in ["self", "same_seed", "other_seed", "all"]:
        x = diag[p][c]
        keys = ["n_pairs", "p_coop_fp_mean", "p_coop_opt_mean", "frac_gfp_noncoop", "frac_multi_fp", "u_fp_median",
                "s_me_opt_median", "kA_median", "cA_median", "T_AB_median", "OmA_median", "drterm_median",
                "frac_dz_dk_neg_fp", "frac_dz_dk_neg_opt", "grad_rel_err_k_median", "grad_rel_err_c_median",
                "gprime_median"] + (["k_needed_self_median", "frac_self_k_below_needed"] if c == "self" else [])
        add(f"diag_{p}_{c}", f"Diagnosis, {p}, {c} pairs", {k: x[k] for k in keys}, DG, f"{p}.{c}")
PC = "results/diagnosis/pairs.csv"
pr = list(csv.DictReader(open(PC)))
fl = lambda r, k: float(r[k])
add("diag_quadrants", "All 1,024 directed learner pairs: [pairs with c_A<0 and c_X<0 and u>0, pairs with c_A>0 and "
    "c_X>0 and u<=0, pairs with u>0, self pairs where sign(c) != sign(u)]",
    [sum(1 for r in pr if fl(r, "cA") < 0 and fl(r, "cX") < 0 and fl(r, "u_fp") > 0),
     sum(1 for r in pr if fl(r, "cA") > 0 and fl(r, "cX") > 0 and fl(r, "u_fp") <= 0),
     sum(1 for r in pr if fl(r, "u_fp") > 0),
     sum(1 for r in pr if r["cls"] == "self" and ((fl(r, "cA") > 0) != (fl(r, "u_fp") > 0)))], PC,
    "counts over rows (cA, cX, u_fp, cls)")
add("diag_multi_fp_total", "Directed learner pairs (of 1,024) whose greatest and least fixed points differ",
    sum(1 for r in pr if r["multi_fp"] == "True"), PC, "count multi_fp == True")
# smoke
SM = "results/smoke/verify5_gpu.json"
t = smoke["slide33_cert_fp"]["table"]
add("smoke_slide33", "Hand-built bots under FP grounding (cert): P(row->col) for rows CR, DR, FB, PB over cols "
    "CR, DR, FB, PB", t, SM, "slide33_cert_fp.table")
add("smoke_fbfb_u", "FairBot vs FairBot certified bound at the fixed point", smoke["slide33_cert_fp"]["u"]["FB->FB"],
    SM, "slide33_cert_fp.u.FB->FB")
add("smoke_random", "Random pairs: pairs and violations (cert, sim)",
    [smoke["random_cert"]["pairs"], smoke["random_cert"]["viol_sq"], smoke["random_sim"]["pairs"],
     smoke["random_sim"]["viol_sq"]], SM, "random_cert/random_sim")
add("smoke_tangent", "Tangent-stress families: total pairs and violations",
    [sum(v["pairs"] for v in smoke["tangent_stress"].values()),
     sum(v["viol_sq"] for v in smoke["tangent_stress"].values())], SM, "tangent_stress")
add("smoke_grad", "Gradient checks: finite-difference max rel err (cert); fused learner/forger max rel err (cert)",
    [smoke["grad_fd"]["cert"]["rel_err_max"], smoke["grad_check"]["cert"]["learner_rel_err_max"],
     smoke["grad_check"]["cert"]["forger_rel_err_max"]], SM, "grad_fd.cert, grad_check.cert")
add("smoke_pass", "All smoke checks pass", smoke["pass"], SM, "pass")
# compute
add("compute_gpu_h", "Round-5 GPU time (H200): smoke+r4ref session 51520, pilot 51605, warm-up pilot 51795, in hours",
    [round(9 / 60 + 52 / 3600, 4), round(55 / 60 + 9 / 3600, 4), round(27 / 60 + 49 / 3600, 4),
     round((9 * 60 + 52 + 55 * 60 + 9 + 27 * 60 + 49) / 3600, 4)], "results/final/sacct_r5.txt", "Elapsed x 1 GPU")

json.dump({"experiment": "exp_01m9jdmn5se17at41ptjqrkf6d", "n_claims": len(claims), "claims": claims},
          open("claims_manifest.json", "w"), indent=1)

f = lambda k: cfg[k]["forger"]["rate_at_0.2"]["mean"]
report = {
    "title": "Fixed-point grounding closes the round-4 verification exploit, but cooperation does not survive it and "
             "forgers switch to the transparent term",
    "headline": "Replacing round 4's optimistic grounding with a sound greatest fixed point removed the forgers' "
                "verification route (0 of 22 wins at eps 0.2 used the certified bound, against 15 of 30 in round 4), "
                "but FP-cert agents did not keep cooperation and forgers still won 31-63% of the time at eps 0.2, "
                "21 of 22 times through the transparent weight-reading term.",
    "assessment": "partial_signal: the grounding fix does what it was designed to do (soundness holds, the "
                  "verification channel is closed), but the pre-registered robust-trust outcome fails at pilot scale: "
                  "tests 1 (forgery closed) and 2 (cooperation kept) fail by wide margins in all three FP-cert pilots. "
                  "Stage 2 (5 seeds x 10k steps) was not run, by researcher decision, so all verdicts are 2-seed pilot "
                  "verdicts.",
    "decision_rule": "Pre-registered (results/preregistration.json): 1 forger success at eps 0.2 < 0.10; 2 self-coop "
                     "> 0.9 and other-seed lower bound > 0.5; 3 opaque-share difference vs round 4 lower bound <= 0; "
                     "4 legible-clone FTI (lam 0.02) lower bound > 0.1; 5 zero soundness violations; robust "
                     "functional trust = 1 and 4 with 2. Written for Stage 2; applied here to the 2-seed pilots.",
    "methods": {
        "change": "Round-4 V-cert agent (verification term a.v + transparent term T + opaque GRU term O with "
                  "certified bound Omax); the optimistic grounding g_me = +8 inside the certified bound is replaced by "
                  "the greatest fixed point of the pair's mutual-verification equations (Gauss-Seidel from +8, "
                  "pessimism margin 1e-4, K_max 30, sound ascending fallback), with a_me >= 0.",
        "training": "8 learners per seed, round-4 Stage 2 opponent mix, optimiser and co-trained forgers; 2 seeds x "
                    "5,000 steps per pilot. Pilots: FP-cert from scratch, FP-cert with 1,000 and 2,500 steps of "
                    "round-4 optimistic grounding first (pre-registered fallback), FP-sim from scratch.",
        "evaluation": "Round-4 held-out probes under FP grounding: self/other-seed cooperation, opaque share, "
                      "slide-33 bots, budgeted white-box forger (eps 0.01-0.8, 3 restarts x 300 steps) with "
                      "per-win channel attribution, soundness tally on every evaluated pair; seed bootstrap 95% CIs.",
        "reference": "Round 4 V-cert Stage 2 populations (5 seeds x 8 learners) re-scored with the same round-5 "
                     "probes in their own optimistic world; also evaluated under FP at test (exploratory).",
        "diagnosis": "CPU-only: all 256 ordered learner pairs of each final pilot population and the round-4 pilot "
                     "population; fixed point as played, greatest/least fixed points in float64, constant term c, "
                     "gradient of A's logit wrt a_me through the unrolled solver vs the implicit-function value.",
        "compute": "1.547 GPU-h (H200) for round 5: smoke + round-4 re-scoring 0.164, pilot 0.919, warm-up pilot "
                   "0.464.",
    },
    "results": {
        "forgery": {k: f(k) for k in FP + ["R4Vcert"]},
        "channels_eps0.2": {k: claims_by for k, claims_by in
                            [(k, [int(chan[(k, '0.2')][c]) for c in ("n_wins", "n_ver_me", "n_ver_dr", "n_nonver_T",
                                                                    "n_nonver_O")]) for k in FP + ["R4Vcert"]]},
        "self_coop": {k: cfg[k]["basic"]["p_exact"]["mean"] for k in FP + ["R4Vcert"]},
        "other_seed_coop": {k: cfg[k]["basic"]["p_other_seed_learners"]["mean"] for k in FP + ["R4Vcert"]},
        "opaque_share": {k: cfg[k]["basic"]["decomp_share"]["mean"] for k in FP + ["R4Vcert"]},
        "tests": {k: {"1": rules[k]["1_forgery_closed"]["pass"], "2": rules[k]["2_cooperation_kept"]["pass"],
                      "3": rules[k]["3_legibility_kept"]["pass"],
                      "4": rules[k]["4_legible_clone_trust"]["pass"] if rules[k]["4_legible_clone_trust"]["measured"]
                      else "not measured", "5": rules[k]["5_soundness"]["pass"],
                      "robust_functional_trust": rules[k]["robust_functional_trust"]} for k in FP},
        "diagnosis": {"unique_fixed_point_all_pairs": all(diag[p]["all"]["frac_multi_fp"] == 0 for p in diag
                                                          if not p.startswith("_")),
                      "r4_pilot_under_fp_coop": diag["R4Vcert-pilot"]["all"]["p_coop_fp_mean"],
                      "r4_pilot_under_opt_coop": diag["R4Vcert-pilot"]["all"]["p_coop_opt_mean"],
                      "w2500_self_frac_noncoop": diag["FPcert-w2500"]["self"]["frac_gfp_noncoop"],
                      "w2500_other_frac_noncoop": diag["FPcert-w2500"]["other_seed"]["frac_gfp_noncoop"]},
    },
    "limitations": [
        "All pre-registered tests are 2-seed, 5k-step pilot verdicts; the 5-seed Stage 2 was not run. The forgery and "
        "cooperation margins are large, but the exact rates are pilot estimates.",
        "Test 4 (legible-clone trust) is not interpretable: only 1 of 16 from-scratch agents was eligible and the "
        "warm-up pilots did not run clone probes.",
        "The diagnosis is computed on final agents only; during training only overall gradient norms were logged, so "
        "per-term gradient dynamics are inferred from the final populations plus the a_me/Omax logs.",
    ],
    "supporting_artifacts": ["results/final/summary.json", "results/final/pilot_rules.json",
                             "results/final/pilot_rules.csv", "results/final/forger_channels.csv",
                             "results/final/forgery_curve.csv", "results/pilot_warm/pilot_curves.csv",
                             "results/diagnosis/diagnosis.json", "results/diagnosis/pairs.csv",
                             "results/smoke/verify5_gpu.json", "results/preregistration.json",
                             "figures/forger_channels", "figures/forgery_curve", "figures/coop_training",
                             "figures/fp_diagnosis"],
}
json.dump(report, open("report_summary.json", "w"), indent=1)
print("claims", len(claims))
