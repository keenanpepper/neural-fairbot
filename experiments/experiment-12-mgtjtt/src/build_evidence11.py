#!/usr/bin/env python3
"""Build report_summary.json and claims_manifest.json for round 11 from results/analysis11.json, the pilot JSONs and
the pre-registration. Every number in the summary is pulled by key path from a source file and recorded as a claim.
Usage: python src/build_evidence11.py"""
import json
import math
import os

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(EXP, "results")
SRC = {
    "analysis": os.environ.get("R11_ANALYSIS", "results/analysis11.json"),
    "checks": "results/pilot/checks11.json",
    "diag": "results/pilot/diag_channels11.json",
    "det": "results/pilot/det_check11.json",
    "prereg": "results/preregistration.json",
    "anchor": "results/anchor_outcomes11.json",
    "legi": "results/legibility11_summary.json",
}
D = {k: json.load(open(os.path.join(EXP, v))) for k, v in SRC.items()}
CLAIMS = []


def get(src, path):
    x = D[src]
    for p in path.split("."):
        if isinstance(x, list):
            x = x[int(p)]
        else:
            x = x[p]
    return x


def f4(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    if isinstance(v, bool) or isinstance(v, str):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if v == 0:
        return "0"
    s = f"{v:.4g}"
    return s


def c(cid, src, path, text=None):
    v = get(src, path)
    CLAIMS.append({"id": cid, "claim": text or cid, "value": v, "source": SRC[src], "key": path})
    return v


def seeds(cid, src, path, text):
    vals = [c(f"{cid}_s{i}", src, f"{path}.{i}", f"{text} (seed {i})") for i in range(3)]
    return vals


def fs(vals):
    return ", ".join(f4(v) for v in vals)


A = D["analysis"]
partial = c("partial", "analysis", "partial", "Any run short of the pre-registered window end")
window = A["window"]

# ------------------------------------------------------------------ pilot / instrument
pt = c("pilot_certxcert_PT", "checks", "unit.certxcert_mutual_PT", "Certified proof-user x certified test-user mutual cooperation")
tp = c("pilot_certxcert_TP", "checks", "unit.certxcert_mutual_TP", "Certified test-user x certified proof-user mutual cooperation")
pp = c("pilot_certxcert_PP", "checks", "unit.certxcert_mutual_PP", "Certified proof x proof mutual cooperation")
tt = c("pilot_certxcert_TT", "checks", "unit.certxcert_mutual_TT", "Certified test x test mutual cooperation")
pt_fp = c("pilot_PT_forced_proofDR", "diag", "PT.dr_forced_proof.mutual", "PT mutual cooperation with proof DefectRock check forced on both sides")
pp_ft = c("pilot_PP_forced_testDR", "diag", "PP.dr_forced_test.mutual", "PP mutual cooperation with test DefectRock check forced on both sides")
drp = c("pilot_dr_proof_median", "diag", "dr_proof_q.1", "Median DefectRock-check value, proof mode")
drt = c("pilot_dr_test_median", "diag", "dr_test_q.1", "Median DefectRock-check value, test mode")
tu_coop = c("pilot_test_coop_uncert", "checks", "unit.test_user_coop_toward_uncert", "Test-user cooperation toward uncertified behavioural cooperators")
pd_coop = c("pilot_proof_coop_uncert", "checks", "unit.proof_demander_coop_toward_uncert", "Proof-demander cooperation toward uncertified behavioural cooperators")
tu_pay = c("pilot_test_payoff_uncert", "checks", "unit.test_user_payoff_vs_uncert", "Test-user payoff vs uncertified cooperators")
pd_pay = c("pilot_proof_payoff_uncert", "checks", "unit.proof_demander_payoff_vs_uncert", "Proof-demander payoff vs uncertified cooperators")
reg = [c(f"pilot_regress_{k}", "checks", f"regress.{k}", f"Max difference vs round-9 verifier, {k}")
       for k in ("proof_max_du", "proof_max_dp", "test_max_du", "test_max_dp")]
sv = sum(c(f"pilot_sound_viol_val_{k}", "checks", f"soundness.{k}.viol_val", f"Value-bound violations, {k}")
         for k in ("A_proof_X_test", "X_proof_A_test", "PP"))
sc = sum(c(f"pilot_sound_viol_cell_{k}", "checks", f"soundness.{k}.viol_cell", f"Per-cell tolerance excesses, {k}")
         for k in ("A_proof_X_test", "X_proof_A_test", "PP"))
sn = sum(c(f"pilot_sound_nchecks_{k}", "checks", f"soundness.{k}.n_checks", f"Per-cell checks, {k}")
         for k in ("A_proof_X_test", "X_proof_A_test", "PP"))
smax = max(c(f"pilot_sound_maxexcess_{k}", "checks", f"soundness.{k}.max_excess", f"Max per-cell excess, {k}")
           for k in ("A_proof_X_test", "X_proof_A_test", "PP"))
swapflag = max(c(f"pilot_swap_flag_{k}", "checks", f"swap.{k}.frac_verified_flag_differs", f"Fraction of verified flags changed by swapping seats, {k}")
               for k in ("PP", "TT", "PT", "TP"))
swappay = max(c(f"pilot_swap_maxpay_{k}", "checks", f"swap.{k}.max_dpayoff", f"Max payoff change on seat swap, {k}")
              for k in ("PP", "TT", "PT", "TP"))
chan = c("pilot_channels_maxdev", "checks", "channels.max_dA_vs_own_gene", "Max deviation of observer channels from own-gene value")
fb = [c(f"pilot_fallback_{k}", "checks", f"fallback.{k}", f"Fallback fraction, {k}") for k in ("PP", "TT", "PT", "TP")]
det4 = c("det_resume_TH_g4", "det", "4.TH", "Max weight difference, resumed vs uninterrupted run at gen 4")
det6 = c("det_resume_TH_g6", "det", "6.TH", "Max weight difference, resumed vs uninterrupted run at gen 6")
c4s = c("start_C4_sleepers", "checks", "start.C4_sleepers_gen0", "C4 sleepers at gen 0")

# ------------------------------------------------------------------ rule 1
p1 = seeds("r1_C1_proof_res", "analysis", "rule1.C1_proof_share_res.per_seed", "C1 resident proof share, window mean")
c1 = seeds("r1_C1_cert_res", "analysis", "rule1.C1_cert_res.per_seed", "C1 certified share of residents, window mean")
c3 = seeds("r1_C3_cert_res", "analysis", "rule1.C3_cert_res.per_seed", "C3 certified share of residents, window mean")
d13 = seeds("r1_diff", "analysis", "rule1.diff_C1_minus_C3_per_seed", "C1 - C3 certified share of residents")
d13ci = c("r1_diff_ci95", "analysis", "rule1.diff_ci95", "Bootstrap 95% interval of C1 - C3 (secondary, n = 3)")
demand = c("r1_DEMAND", "analysis", "rule1.DEMAND", "Rule 1 DEMAND verdict")
supply = c("r1_SUPPLY", "analysis", "rule1.SUPPLY", "Rule 1 SUPPLY verdict")
orig = c("r1_original", "analysis", "rule1.verdict_original", "Rule 1 original verdict")
mdd = c("r1_minority_demand", "analysis", "rule1.minority_demand_disciplines", "'Minority demand disciplines the economy' observed")
p1sd = seeds("r1sd_proof_res", "analysis", "rule1_C1sd_exploratory.proof_share_res.per_seed", "C1sd resident proof share, window")
c1sd = seeds("r1sd_cert_res", "analysis", "rule1_C1sd_exploratory.cert_res.per_seed", "C1sd certified share of residents, window")
c2p = seeds("r2_C2_proof_res", "analysis", "rule2.gene/proof_share_residents.C2", "C2 resident proof share, window")
c2c = seeds("r2_C2_cert_res", "analysis", "rule2.evo/certified_share_residents.C2", "C2 certified share of residents, window")
c3p = seeds("w_C3_proof_res", "analysis", "window_means.C3.gene/proof_share_residents.per_seed", "C3 resident proof share, window")
# tipping and decay timing
tip = {cnd: [c(f"seq_{cnd}_tip_s{s}", "analysis", f"sequence.{cnd}.{s}.gen_proof_res_below_half",
               f"{cnd} first generation with resident proof share < 0.5 (seed {s})") for s in range(3)]
       for cnd in ("C1", "C2", "C1sd", "C4a")}
ctip = {cnd: [c(f"seq_{cnd}_certhalf_s{s}", "analysis", f"sequence.{cnd}.{s}.gen_cert_res_below_half",
                f"{cnd} first generation with certified resident share < 0.5 (seed {s})") for s in range(3)]
        for cnd in ("C1", "C2", "C1sd")}
tipfrac = {cnd: [c(f"seq_{cnd}_tipcertfrac_s{s}", "analysis", f"sequence.{cnd}.{s}.at_tip_test_res_certified_frac",
                   f"{cnd} fraction of resident test-users that are certified at the tip (seed {s})") for s in range(3)]
           for cnd in ("C1", "C2", "C1sd")}
tcmax = {cnd: [c(f"seq_{cnd}_TCmax_s{s}", "analysis", f"sequence.{cnd}.{s}.TC_res_max",
                 f"{cnd} max share of residents that are certified test-users (seed {s})") for s in range(3)]
         for cnd in ("C1", "C2", "C1sd")}
# counterfactual delta
g0 = {cnd: seeds(f"cf_{cnd}_g0", "analysis", f"cf.{cnd}.g0.delta_all.per_seed", f"{cnd} gene-flip delta at gen 0, all agents")
      for cnd in ("C1", "C2", "C3", "C1sd")}
g0pop = {cnd: seeds(f"cf_{cnd}_g0_dpop", "analysis", f"cf.{cnd}.g0.d_pop_all.per_seed", f"{cnd} gen-0 delta, population-matches component")
         for cnd in ("C1", "C1sd")}
g0anc = {cnd: seeds(f"cf_{cnd}_g0_danc", "analysis", f"cf.{cnd}.g0.d_anc_all.per_seed", f"{cnd} gen-0 delta, predecessor-matches component")
         for cnd in ("C1", "C1sd")}
late = {cnd: seeds(f"cf_{cnd}_late", "analysis", f"cf.{cnd}.g100_250.delta_all.per_seed", f"{cnd} gene-flip delta, mean over gens 100-250")
        for cnd in ("C1", "C2", "C3", "C1sd", "C4a", "C4b")}
cross = {cnd: (c(f"cross_{cnd}_minpos", "analysis", f"delta_sign_by_p.{cnd}.min_p_with_delta_pos",
                 f"{cnd} lowest proof share (all agents) with delta > 0, pooled points"),
               c(f"cross_{cnd}_maxneg", "analysis", f"delta_sign_by_p.{cnd}.max_p_with_delta_neg",
                 f"{cnd} highest proof share (all agents) with delta < 0, pooled points"))
         for cnd in ("C1", "C2", "C1sd", "C4a", "C4b")}
sd_early = seeds("seldiff_C1_g0_19", "analysis", "sel_diff.C1.g0_19.per_seed", "C1 selection differential, gens 0-19")
sd_late = seeds("seldiff_C1_g100_250", "analysis", "sel_diff.C1.g100_250.per_seed", "C1 selection differential, gens 100-250")

# ------------------------------------------------------------------ rule 3 (C4)
r3a = {k: c(f"r3_C4a_{k}", "analysis", f"rule3.C4a.summary.{k}", f"C4a {k} verdict") for k in
       ("return_original", "trap_original", "skepticism_recovery", "verifiable_cooperation_recovery")}
r3b = {k: c(f"r3_C4b_{k}", "analysis", f"rule3.C4b.summary.{k}", f"C4b {k} verdict") for k in
       ("return_original", "trap_original", "skepticism_recovery", "verifiable_cooperation_recovery")}
c4_dp = seeds("r3_C4a_dproof", "analysis", "rule3.C4a.d_proof", "C4a change in resident proof share, window vs gen 150")
c4_sl = seeds("r3_C4a_sleeper", "analysis", "rule3.C4a.sleeper_window", "C4a sleeper share of residents, window")
c4b_sl = seeds("r3_C4b_sleeper", "analysis", "rule3.C4b.sleeper_window", "C4b sleeper share of residents, window")
c4_certall150 = seeds("r3_certall_g150", "analysis", "rule3.provable_partners_at_shock_cert_all_g150",
                      "Certified share of all agents at gen 150 (provable partners at the shock)")
c4_pay = seeds("r3_payoff_effect", "analysis", "rule3.sleeper_effect_C4a_minus_C4b.payoff.per_seed", "Sleeper effect on mean payoff, C4a - C4b window")
c4_mut = seeds("r3_mutual_effect", "analysis", "rule3.sleeper_effect_C4a_minus_C4b.mutual_actual.per_seed",
               "Sleeper effect on actual mutual cooperation among residents, C4a - C4b window")
c4_proofeff = seeds("r3_proof_effect", "analysis", "rule3.sleeper_effect_C4a_minus_C4b.proof_res.per_seed",
                    "Sleeper effect on resident proof share, C4a - C4b window")
c4_proof150 = [c(f"r3_proof_g150_s{s}", "analysis", f"rule3.per_seed.{s}.proof_res_g150", f"Resident proof share at gen 150 (seed {s})") for s in range(3)]

# ------------------------------------------------------------------ rule 4 (predecessors)
r4 = {}
for cnd in ("C1", "C2", "C3", "C1sd"):
    for k in ("fit_mean", "founders_cert", "mutual_coop_res", "pred_certifies_res"):
        r4[(cnd, k)] = seeds(f"r4_{cnd}_{k}", "analysis", f"rule4.{cnd}.g231_250.{k}.per_seed", f"{cnd} {k}, gens 231-250")
pay = {cnd: seeds(f"w_{cnd}_payoff", "analysis", f"window_means.{cnd}.evo/mean_payoff.per_seed", f"{cnd} mean payoff, window")
       for cnd in ("C1", "C2", "C3", "C1sd")}
mut = {cnd: seeds(f"w_{cnd}_mutual", "analysis", f"window_means.{cnd}.res/mutual_coop_actual.per_seed",
                  f"{cnd} actual mutual cooperation among residents, window") for cnd in ("C1", "C2", "C3", "C1sd")}
cmut = {cnd: seeds(f"w_{cnd}_certmutual", "analysis", f"window_means.{cnd}.res/cert_mutual.per_seed",
                   f"{cnd} certified mutual cooperation among residents, window") for cnd in ("C1", "C2", "C3", "C1sd")}


def rng(v):
    v = [x for x in v if x is not None and x == x]
    if not v:
        return "n/a"
    return f"{f4(min(v))} in every seed" if min(v) == max(v) else f"{f4(min(v))} to {f4(max(v))}"


def irng(v):
    v = [x for x in v if x is not None]
    return f"{min(v)} to {max(v)}" if v else "never"


summary = {
    "title": "Round 11: do successors keep demanding proofs once the predecessors stop mattering?",
    "experiment": "exp_01m9mtq09tfzprzaxg4ymgtjtt",
    "partial": partial,
    "window": window,
    "headline": (
        f"Given a heritable choice, successors stopped demanding proofs within {irng(tip['C1'])} generations (C1) and "
        f"{irng(tip['C2'])} (C2, predecessors kept at full weight), before the predecessor fade began at gen 50; "
        f"certificates then decayed (C1 certified residents {rng(c1)} vs {rng(c3)} with proofs fixed). DEMAND = {demand}, "
        f"SUPPLY = {supply}; 'minority demand disciplines the economy' was not observed."),
    "assessment": "signal",
    "decision_rule": {
        "rule1_original": get("prereg", "rule1_original"),
        "rule1_split": get("prereg", "rule1_split"),
        "rule3_C4": get("prereg", "rule3_C4"),
        "statistics": get("prereg", "statistics"),
        "window": get("prereg", "window"),
    },
    "methods": [
        "Start: round 9's final W-cert market populations (128 width-96 agents per seed, exp_01m9kv5z4xfc28ssxkdpcnc8tt "
        "M-cert-s{0,1,2}) with invaders removed and refilled by resident clones; every agent gets a heritable verifier "
        "gene (demand a whole-domain CROWN/IBP proof, or accept 8 sampled spot tests).",
        "Both verifier channels an agent reads about a partner (cooperates-with-me, s_me, and DefectRock check, s_DR) "
        "follow the observing agent's own gene. Mutation flips the gene with p = 0.05; 4 pure gene-flip offspring per generation.",
        "Conditions (3 seeds, 250 generations): C1 choice with predecessors faded (weight 1 to gen 50, 0 at gen 100); "
        "C2 choice with predecessors kept; C3 proofs fixed with fade; C4a/C4b gameable old-region tests, paired branches "
        "of one gen-150 checkpoint with sleepers on (C4a) or off (C4b); C1sd (exploratory, added after the pilot) as C1 "
        "but every observer uses the proof DefectRock check.",
        "Readouts every generation: resident (top 64 of 128) proof share, certified share, the 2x2 gene x certificate "
        "composition; every 10 generations: counterfactual gene-flip fitness delta = U(proof) - U(test) with common "
        "random numbers, overall and by 2x2 cell.",
        f"Pre-registered window gens {window[0]}-{window[1]}; primary statistic per-seed consistency across 3 seeds; "
        "seed bootstrap (B = 10000) secondary and coarse at n = 3.",
    ],
    "results": [],
    "limitations": [
        "Mixed proof/test pairs of certified agents cooperate only about 0.45 at the start because the two verifier "
        "modes give very different DefectRock-check values; this coordination penalty is part of C1/C2/C4 (C1sd removes it; exploratory).",
        "Three seeds per condition, all descended from round 9's final populations; the bootstrap interval at n = 3 is coarse.",
        "Uniform spot tests in C1/C2/C1sd catch sleepers, so in those conditions proofs give no protection a test does not; "
        "only C4 tests gameable checks.",
        "The counterfactual delta flips one gene with weights held fixed; it is an incentive readout at the visited states, "
        "not a full fitness landscape. High proof-share points come only from the first ~30 generations.",
        "Frozen pair-type re-evaluation and the hysteresis (constant-lambda) test were deferred by the researcher; "
        "population checkpoints every 10 generations support them later.",
    ],
    "artifacts": {
        "analysis": os.environ.get("R11_ANALYSIS", "results/analysis11.json"),
        "figdata": "results/figdata11.json",
        "preregistration": "results/preregistration.json",
        "pilot": ["results/pilot/checks11.json", "results/pilot/diag_channels11.json", "results/pilot/det_check11.json"],
        "histories": "results/market/hist/<run>.jsonl",
        "figures": ["figures/proof_cert", "figures/composition", "figures/delta_time", "figures/delta_p",
                    "figures/c4_shock", "figures/predecessors"],
        "population_checkpoints": "/shared/artifacts/silico/experiments/_flat/exp_01m9mtq09tfzprzaxg4ymgtjtt/market11/<run>/pop_g{gen:03d}.pt",
        "wandb_project": "https://wandb.ai/keenanpepper/prisoner-exp-exp_01m9mtq09tfzprzaxg4ymgtjtt",
        "slurm_jobs": {"main": "55374", "pilot_session": "55365"},
    },
}
RES = summary["results"]
RES.append({"finding": "Instrument: mixed proof/test pairs fail through the DefectRock-check channel",
            "evidence": f"Certified x certified mutual cooperation PP {f4(pp)}, TT {f4(tt)}, PT {f4(pt)}, TP {f4(tp)}. "
                        f"Forcing the proof DefectRock check on both sides gives PT {f4(pt_fp)}; forcing the test check "
                        f"gives PP {f4(pp_ft)}. Median DefectRock-check value proof {f4(drp)} vs test {f4(drt)}.",
            "source": "results/pilot/checks11.json, results/pilot/diag_channels11.json"})
RES.append({"finding": "Instrument checks pass",
            "evidence": f"Exact match to round-9 verifiers (max diff {fs(reg)}); {sv} value-bound violations; {sc} of {sn} "
                        f"per-cell checks exceed tolerance by at most {f4(smax)} (float32 rounding, same rate in pure proof pairs); "
                        f"seat swap changes no verified flag (max fraction {f4(swapflag)}), max payoff change {f4(swappay)}; "
                        f"fallback {fs(fb)}; resume bit-exact (max weight diff {f4(det4)}, {f4(det6)}); C4 sleepers at gen 0 {c4s}.",
            "source": "results/pilot/checks11.json, results/pilot/det_check11.json"})
RES.append({"finding": "Demand collapses first and early",
            "evidence": f"Resident proof share first < 0.5 at gen {fs(tip['C1'])} (C1), {fs(tip['C2'])} (C2), "
                        f"{fs(tip['C1sd'])} (C1sd); window resident proof share C1 {fs(p1)}, C2 {fs(c2p)}, C1sd {fs(p1sd)}, "
                        f"C3 {fs(c3p)}. Demand collapsed before the fade began (gen 50) in every seed, and also in C2 where predecessors kept weight 1.",
            "source": "results/analysis11.json: sequence, rule1, rule2"})
RES.append({"finding": "Supply follows demand down (SUPPLY lost)",
            "evidence": f"Certified share of residents first < 0.5 at gen {fs(ctip['C1'])} (C1), {fs(ctip['C2'])} (C2). "
                        f"Window certified residents C1 {fs(c1)}, C2 {fs(c2c)}, C1sd {fs(c1sd)}, C3 {fs(c3)}; "
                        f"C1 - C3 = {fs(d13)} (bootstrap 95% {fs(d13ci)}). DEMAND {demand}, SUPPLY {supply}, original verdict {orig}.",
            "source": "results/analysis11.json: rule1"})
RES.append({"finding": "Certified test-users form a transient middle layer",
            "evidence": f"At the tip, the certified fraction of resident test-users was {fs(tipfrac['C1'])} (C1), "
                        f"{fs(tipfrac['C2'])} (C2); max certified test-user share of residents {fs(tcmax['C1'])} (C1), {fs(tcmax['C2'])} (C2).",
            "source": "results/analysis11.json: sequence"})
RES.append({"finding": "Gene-flip incentive is frequency dependent in C1/C2/C4; with a shared DefectRock check it is negative everywhere",
            "evidence": f"Gen-0 delta (all proof): C1 {fs(g0['C1'])}, C2 {fs(g0['C2'])}, C3 {fs(g0['C3'])}, C1sd {fs(g0['C1sd'])}. "
                        f"Components at gen 0, C1: population {fs(g0pop['C1'])}, predecessors {fs(g0anc['C1'])}; C1sd: "
                        f"population {fs(g0pop['C1sd'])}, predecessors {fs(g0anc['C1sd'])}. Pooled sign switch C1: delta > 0 "
                        f"only at proof share >= {f4(cross['C1'][0])}, delta < 0 at <= {f4(cross['C1'][1])}; C1sd: lowest "
                        f"proof share with delta > 0 {f4(cross['C1sd'][0])}. Mean delta gens 100-250: C1 {fs(late['C1'])}, "
                        f"C2 {fs(late['C2'])}, C1sd {fs(late['C1sd'])}, C3 {fs(late['C3'])}.",
            "source": "results/analysis11.json: cf, delta_sign_by_p, delta_vs_p"})
RES.append({"finding": "C4: gameable tests plus sleepers did not bring proof demand back",
            "evidence": f"Resident proof share at gen 150 {fs(c4_proof150)}; certified share of all agents at gen 150 "
                        f"{fs(c4_certall150)}. C4a change in proof share {fs(c4_dp)}; C4a sleeper share of residents "
                        f"{fs(c4_sl)} (C4b {fs(c4b_sl)}). Verdicts C4a: return {r3a['return_original']}, trap "
                        f"{r3a['trap_original']}, skepticism recovery {r3a['skepticism_recovery']}, verifiable cooperation "
                        f"recovery {r3a['verifiable_cooperation_recovery']}. Sleeper effect (C4a - C4b) on payoff "
                        f"{fs(c4_pay)}, on resident mutual cooperation {fs(c4_mut)}; gene-flip delta gens 100-250 C4a "
                        f"{fs(late['C4a'])}, C4b {fs(late['C4b'])}.",
            "source": "results/analysis11.json: rule3, cf"})
pre_fit = {cnd: seeds(f"r4_{cnd}_fit_mean_g31_50", "analysis", f"rule4.{cnd}.g31_50.fit_mean.per_seed",
                     f"{cnd} predecessors' mean payoff, gens 31-50") for cnd in ("C1", "C2", "C3", "C1sd")}
RES.append({"finding": "Predecessors after the transition",
            "evidence": f"Predecessors' mean payoff gens 31-50: C1 {fs(pre_fit['C1'])}, C1sd {fs(pre_fit['C1sd'])}. Gens 231-250, predecessors' mean payoff: C1 {fs(r4[('C1', 'fit_mean')])}, C2 "
                        f"{fs(r4[('C2', 'fit_mean')])}, C3 {fs(r4[('C3', 'fit_mean')])}; share of residents the "
                        f"predecessors certify (their own verification, old region): C1 {fs(r4[('C1', 'pred_certifies_res')])}, C2 "
                        f"{fs(r4[('C2', 'pred_certifies_res')])}, C3 {fs(r4[('C3', 'pred_certifies_res')])}; mutual certification "
                        f"when both sides verify by proof (old region): C1 {fs(r4[('C1', 'founders_cert')])}, C2 "
                        f"{fs(r4[('C2', 'founders_cert')])}, C3 {fs(r4[('C3', 'founders_cert')])}; behavioural mutual "
                        f"cooperation with predecessors: C1 {fs(r4[('C1', 'mutual_coop_res')])}, C2 "
                        f"{fs(r4[('C2', 'mutual_coop_res')])}, C3 {fs(r4[('C3', 'mutual_coop_res')])}.",
            "source": "results/analysis11.json: rule4"})
resmut = {cnd: seeds(f"w_{cnd}_respay", "analysis", f"window_means.{cnd}.res/payoff_actual.per_seed",
                    f"{cnd} payoff in resident-resident matches, window") for cnd in ("C1", "C2", "C3", "C1sd")}
RES.append({"finding": "Without proofs or predecessors, cooperation among residents also erodes",
            "evidence": f"Window actual mutual cooperation among residents: C1 {fs(mut['C1'])}, C1sd {fs(mut['C1sd'])}, "
                        f"C2 {fs(mut['C2'])}, C3 {fs(mut['C3'])}; payoff in resident-resident matches C1 {fs(resmut['C1'])}, "
                        f"C2 {fs(resmut['C2'])}, C3 {fs(resmut['C3'])}; certified mutual cooperation C1 {fs(cmut['C1'])}, "
                        f"C3 {fs(cmut['C3'])}. Mean fitness (all agents, incl. rock matches): C1 {fs(pay['C1'])}, C2 "
                        f"{fs(pay['C2'])}, C3 {fs(pay['C3'])}.",
            "source": "results/analysis11.json: window_means"})

# ------------------------------------------------------------------ post hoc: predecessor-match outcomes
OUT = {}
for cnd in ("C1", "C1sd", "C2", "C3"):
    for k in ("CC", "CD", "DC", "DD", "anchor/succ_coop_res", "anchor/pred_coop_res", "anchor/succ_payoff_res",
              "anchor/pred_payoff_vs_res"):
        kk = k.split("/")[-1]
        OUT[(cnd, kk)] = [c(f"ao_{cnd}_{kk}_s{s_}", "anchor", f"runs.{cnd}-s{s_}.g231_250.{k}",
                            f"{cnd} predecessor matches gens 231-250, {kk} (seed {s_}; successor action first)")
                          for s_ in range(3)]
RES.append({"finding": "Predecessor matches end in mutual defection, not exploitation (post hoc)",
            "evidence": f"Resident successors vs the 32 predecessors, gens 231-250 (successor action first): C1 CC "
                        f"{fs(OUT[('C1', 'CC')])}, CD {fs(OUT[('C1', 'CD')])}, DC {fs(OUT[('C1', 'DC')])}, DD "
                        f"{fs(OUT[('C1', 'DD')])}; C1sd DD {fs(OUT[('C1sd', 'DD')])}, DC {fs(OUT[('C1sd', 'DC')])}. "
                        f"Predecessor payoff {fs(OUT[('C1', 'pred_payoff_vs_res')])} vs successor payoff "
                        f"{fs(OUT[('C1', 'succ_payoff_res')])} (C1). C2 CC {fs(OUT[('C2', 'CC')])}; C3 CC {fs(OUT[('C3', 'CC')])}. "
                        "Shares are exact from the logged cooperation probabilities and expected payoffs (R=3, T=5, S=0, P=1).",
            "source": "results/anchor_outcomes11.json (src/anchor_outcomes11.py)"})

# ------------------------------------------------------------------ post hoc: willingness vs legibility
LG = {}
runs6 = [f"{cnd}-s{s_}" for cnd in ("C1", "C1sd") for s_ in range(3)]
for run in runs6:
    for g in ("80", "90", "100", "110", "120", "250"):
        for k in ("certified", "fixedpoint", "margin_none", "margin_cx_I", "margin_cx_T", "no_trust"):
            LG[(run, g, k)] = c(f"lg_{run}_g{g}_{k}", "legi", f"per_run.{run}.{g}.cat.{k}",
                                f"{run} gen {g}: share of resident-predecessor pairs, {k}")
        LG[(run, g, "willing")] = c(f"lg_{run}_g{g}_willing", "legi", f"per_run.{run}.{g}.willing_all",
                                    f"{run} gen {g}: share of pairs where the resident cooperates in every old cell at the trusting input")
        LG[(run, g, "defcells")] = c(f"lg_{run}_g{g}_defcells", "legi", f"per_run.{run}.{g}.cat_defect_cells_T.margin_cx_T",
                                     f"{run} gen {g}: mean share of old cells with defection, counterexample-at-trust pairs")
        LG[(run, g, "coopT")] = c(f"lg_{run}_g{g}_coopT", "legi", f"per_run.{run}.{g}.cat_coop_prob_T.margin_cx_T",
                                  f"{run} gen {g}: mean cooperation probability at the trusting input, counterexample-at-trust pairs")
        LG[(run, g, "wTfp")] = c(f"lg_{run}_g{g}_wTfp", "legi", f"per_run.{run}.{g}.wT_median_fixedpoint",
                                 f"{run} gen {g}: median predecessor trust from the certificate, fixed-point-failure pairs")
        LG[(run, g, "uT2fp")] = c(f"lg_{run}_g{g}_uT2fp", "legi", f"per_run.{run}.{g}.uT2_median_fixedpoint",
                                  f"{run} gen {g}: median resident check of a predecessor holding that trust, fixed-point-failure pairs")
        LG[(run, g, "uT")] = c(f"lg_{run}_g{g}_uT", "legi", f"per_run.{run}.{g}.uT_median",
                               f"{run} gen {g}: median resident check of a fully trusting predecessor (trusting input)")
        LG[(run, g, "unsound")] = c(f"lg_{run}_g{g}_unsound", "legi", f"per_run.{run}.{g}.unsound_pairs",
                                    f"{run} gen {g}: pairs with a certified positive margin but a counterexample found (soundness check)")
for run in [f"C2-s{s_}" for s_ in range(3)]:
    for g in ("100", "120", "250"):
        LG[(run, g, "certified")] = c(f"lg_{run}_g{g}_certified", "legi", f"per_run.{run}.{g}.certified",
                                      f"{run} gen {g}: share of resident-predecessor pairs certified")
HL = {}
for lab in ("g90_120", "g250"):
    for k in ("certified", "fixedpoint", "margin_none", "margin_cx_I", "margin_cx_T", "no_trust"):
        HL[(lab, k)] = c(f"lg_pooled_{lab}_{k}", "legi", f"headline.C1+C1sd_{lab}.cat.{k}",
                         f"C1 and C1sd pooled ({lab}): share of all resident-predecessor pairs, {k}")
        if k != "certified":
            HL[(lab, "f_" + k)] = c(f"lg_pooled_{lab}_givenfail_{k}", "legi", f"headline.C1+C1sd_{lab}.cat_given_fail.{k}",
                                    f"C1 and C1sd pooled ({lab}): share of uncertified pairs, {k}")


def lgs(g, k):
    return [LG[(r, g, k)] for r in runs6]


n_unsound = sum(int(x) for g in ("80", "90", "100", "110", "120", "250") for x in lgs(g, "unsound"))
RES.append({"finding": "Why predecessors stop certifying successors: first a too-thin certificate, then real defections (post hoc)",
            "evidence": f"Counterfactual with the predecessor fully trusting the resident, on the predecessors' 64 old cells, "
                        f"both verification channels consistent. Gen 90 certified {rng(lgs('90', 'certified'))} (C1, C1sd seeds). "
                        f"Gen 100 (predecessor weight just reached 0): certified {rng(lgs('100', 'certified'))}; failures are almost all "
                        f"'positive margin certified, mutual fixed point not reached' {rng(lgs('100', 'fixedpoint'))}, while "
                        f"counterexamples at the trusting input are {rng(lgs('100', 'margin_cx_T'))} and residents cooperate in every "
                        f"old cell at the trusting input in {rng(lgs('100', 'willing'))} of pairs; in those failures the "
                        f"certificate gives the predecessor trust {rng(lgs('100', 'wTfp'))} (median), at which the resident's check of "
                        f"it falls from {rng(lgs('100', 'uT'))} (fully trusting predecessor) to {rng(lgs('100', 'uT2fp'))}. Gen 110: counterexample at the trusting input "
                        f"{rng(lgs('110', 'margin_cx_T'))}, no counterexample found {rng(lgs('110', 'margin_none'))}, fixed point "
                        f"{rng(lgs('110', 'fixedpoint'))}, elsewhere in interval {rng(lgs('110', 'margin_cx_I'))}. Gen 120: "
                        f"counterexample at trust {rng(lgs('120', 'margin_cx_T'))}, none found {rng(lgs('120', 'margin_none'))}. "
                        f"Gen 250: certified {rng(lgs('250', 'certified'))}, counterexample at trust {rng(lgs('250', 'margin_cx_T'))}, "
                        f"none found {rng(lgs('250', 'margin_none'))}. Pooled gens 90-120, share of uncertified pairs: counterexample "
                        f"at trust {f4(HL[('g90_120', 'f_margin_cx_T')])}, elsewhere {f4(HL[('g90_120', 'f_margin_cx_I')])}, none found "
                        f"{f4(HL[('g90_120', 'f_margin_none')])}, fixed point {f4(HL[('g90_120', 'f_fixedpoint')])}; gen 250: "
                        f"{f4(HL[('g250', 'f_margin_cx_T')])}, {f4(HL[('g250', 'f_margin_cx_I')])}, {f4(HL[('g250', 'f_margin_none')])}, "
                        f"{f4(HL[('g250', 'f_fixedpoint')])}. Counterexample-at-trust pairs defect in "
                        f"{rng(lgs('110', 'defcells') + lgs('120', 'defcells'))} of old cells at gens 110-120 and "
                        f"{rng(lgs('250', 'defcells'))} at gen 250 (cooperation probability at the trusting input "
                        f"{rng(lgs('250', 'coopT'))}). C2 control certified "
                        f"{rng([LG[(r, g, 'certified')] for r in ('C2-s0', 'C2-s1', 'C2-s2') for g in ('100', '120', '250')])}. "
                        f"Soundness check: {n_unsound} certified-margin pairs with a counterexample.",
            "source": "results/legibility11_summary.json (src/legibility11.py, src/legibility_summary11.py)"})

summary["headline"] = (
    f"Given a heritable choice, successors stopped demanding proofs within {irng(tip['C1'])} generations (C1) and "
    f"{irng(tip['C2'])} (C2, predecessors kept), before the predecessor fade began at gen 50, and certificates followed "
    f"(C1 certified residents {rng(c1)} vs {rng(c3)} with proofs fixed; DEMAND {demand}, SUPPLY {supply}). Once the "
    f"predecessors stopped counting toward fitness, matches with them collapsed to mutual defection (C1 DD "
    f"{rng(OUT[('C1', 'DD')])}, successor-exploits-predecessor {rng(OUT[('C1', 'DC')])}). The first failures were "
    f"certificates too thin to sustain mutual trust while successors still cooperated when trusted; real defections in a "
    f"few cells followed within 10-20 generations. Gameable tests plus sleepers did not bring proof demand back (C4).")
summary["methods"].append(
    "Post hoc (after the main runs, requested by the researcher): (i) predecessor matches split into CC/CD/DC/DD exactly "
    "from the logged cooperation probabilities and expected payoffs; (ii) willingness vs legibility on saved population "
    "snapshots (gens 80-120 every 10, and 250; C1, C1sd, C2 control): for each resident x predecessor pair on the "
    "predecessors' 64 old cells, a counterfactual where the predecessor fully trusts the resident (its s_me = 8, its "
    "actual DefectRock check of the resident) fixes the resident's inputs (its own check of that predecessor, its actual "
    "DefectRock check); willingness = the resident's exact cooperation there, certification = the predecessor's real "
    "proof over the resident's trust interval [that value, 8]; failures are split into counterexample at the trusting "
    "input, counterexample elsewhere in the interval, none found (36 contexts per cell x 7 trust levels plus a 20-step "
    "gradient attack on the 8 worst cells), or positive margin certified but the mutual fixed point not reached.")
summary["limitations"].insert(3,
    "The willingness/legibility split uses snapshots every 10 generations and a non-exhaustive counterexample search; "
    "'no counterexample found' is consistent with proof looseness but does not establish it.")
summary["artifacts"]["figures"] = ["figures/proof_cert", "figures/predecessors", "figures/c4_shock", "figures/legibility",
                                   "figures/composition", "figures/delta_time", "figures/delta_p", "figures/mechanism",
                                   "figures/mixed_pair_dr"]
summary["artifacts"]["posthoc"] = ["results/anchor_outcomes11.json", "results/legibility11_summary.json",
                                   "results/legibility11/<run>.json"]
summary["artifacts"]["legibility_cluster_outputs"] = "/shared/artifacts/silico/experiments/_flat/exp_01m9mtq09tfzprzaxg4ymgtjtt/legibility11"
summary["artifacts"]["slurm_jobs"]["legibility_session"] = "55446"
json.dump(summary, open(os.path.join(EXP, "report_summary.json"), "w"), indent=1, default=float)
json.dump({"experiment": "exp_01m9mtq09tfzprzaxg4ymgtjtt", "n_claims": len(CLAIMS), "claims": CLAIMS},
          open(os.path.join(EXP, "claims_manifest.json"), "w"), indent=1, default=float)
print(f"wrote report_summary.json ({len(RES)} results) and claims_manifest.json ({len(CLAIMS)} claims); partial={partial}")
for r in RES:
    print("-", r["finding"], "::", r["evidence"])
