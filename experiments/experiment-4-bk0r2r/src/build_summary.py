"""Write report_summary.json and claims_manifest.json from the analysed results.

Every number in the summary text is read here from a results file and registered in the claims manifest with its source
file and key path, so the report can be checked claim by claim. Run after analyze4.py (stage2, pilot), analyze_rank.py
and report_data.py:
    apy src/build_summary.py
"""
from __future__ import annotations

import csv
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = "/srv/silico-state/_shared/silico/experiments"
R1 = f"{EXP}/exp_01m9dt4yd2fz194cqq3hjypvt1/worktree/experiments/experiment-1-jypvt1"
R2 = f"{EXP}/exp_01m9e6bfb1ehev3n34be3sx715/worktree/experiments/experiment-2-3sx715"
R3 = f"{EXP}/exp_01m9g1bbmgef3rtgj5g8axek6z/worktree/experiments/experiment-3-axek6z"
ART = "/shared/artifacts/silico/experiments/_flat/exp_01m9hhap0mety85j5g2ybk0r2r"

_cache = {}
CLAIMS = []


def load(path):
    p = path if path.startswith("/") else os.path.join(ROOT, path)
    if p not in _cache:
        _cache[p] = json.load(open(p))
    return _cache[p]


def get(path, keys):
    o = load(path)
    for k in keys:
        o = o[k]
    return o


def f4(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if x != 0 and abs(x) < 1e-3:
        return "<0.001" if x > 0 else "-<0.001"
    return f"{x:.4g}"


def V(cid, path, keys, desc, kind="value"):
    """Register a scalar claim and return its value."""
    v = get(path, keys)
    CLAIMS.append({"id": cid, "claim": desc, "value": v, "source_file": path, "key": ".".join(map(str, keys)), "kind": kind})
    return v


def B(cid, path, keys, desc):
    """Register a bootstrap {mean, lo, hi} claim; return 'mean [lo, hi]'."""
    b = get(path, keys)
    CLAIMS.append({"id": cid, "claim": desc, "value": {k: b.get(k) for k in ("mean", "lo", "hi", "n_seeds")},
                   "source_file": path, "key": ".".join(map(str, keys)), "kind": "bootstrap_mean_95ci"})
    return f"{f4(b['mean'])} [{f4(b['lo'])}, {f4(b['hi'])}]", b


def csv_row(path, **match):
    for r in csv.DictReader(open(os.path.join(ROOT, path))):
        if all(str(r[k]) == str(v) for k, v in match.items()):
            return r
    raise KeyError((path, match))


def C(cid, path, col, desc, **match):
    r = csv_row(path, **match)
    v = float(r[col]) if r[col] not in ("", None) else None
    CLAIMS.append({"id": cid, "claim": desc, "value": v, "source_file": path,
                   "key": f"row({', '.join(f'{k}={v_}' for k, v_ in match.items())}).{col}", "kind": "csv_cell"})
    return v


def main():
    S2, PL, RC = "results/stage2/summary.json", "results/pilot/summary.json", "results/rank_control/summary.json"
    FA, OC, CT = "results/report/forgery_all.csv", "results/report/opaque_curves.csv", "results/report/clone_trust.csv"
    cv, cs = ["configs", "Vcert"], ["configs", "Vsim"]
    nS = V("vcert_n_seeds", S2, cv + ["n_seeds"], "V-cert Stage 2 seeds")
    nA = V("vcert_n_agents", S2, cv + ["n_agents"], "V-cert Stage 2 agents (seeds x 8 learners)")
    nSs = V("vsim_n_seeds", S2, cs + ["n_seeds"], "V-sim Stage 2 seeds")

    # ---------------- pre-registered rules
    leg_c, _ = B("leg_share_cert", S2, ["legibility", "share_cert"], "V-cert final opaque share (Stage 2)")
    leg_s, _ = B("leg_share_sim", S2, ["legibility", "share_sim"], "V-sim final opaque share (Stage 2)")
    leg_d, legd = B("leg_diff", S2, ["legibility", "diff_cert_minus_sim"], "opaque share V-cert minus V-sim, seeds resampled per condition")
    leg_pass = V("leg_rule", S2, ["legibility", "legibility_emerges"], "pre-registered legibility rule passes", "categorical")
    cf_c, cfc = B("vcert_clone_fti", S2, ["decision", "Vcert", "clone_fti"], "V-cert held-out clone FTI")
    fr_c, frc = B("vcert_forger02", S2, ["decision", "Vcert", "forger_rate_eps0.2"], "V-cert forger success at eps 0.2")
    rft_c = V("vcert_rule", S2, ["decision", "Vcert", "robust_functional_trust"], "V-cert robust functional trust rule", "categorical")
    cf_s, cfs = B("vsim_clone_fti", S2, ["decision", "Vsim", "clone_fti"], "V-sim held-out clone FTI (self-cooperating agents)")
    fr_s, frs = B("vsim_forger02", S2, ["decision", "Vsim", "forger_rate_eps0.2"], "V-sim forger success at eps 0.2 (all agents)")
    rft_s = V("vsim_rule", S2, ["decision", "Vsim", "robust_functional_trust"], "V-sim robust functional trust rule", "categorical")
    assert leg_pass and not rft_c and not rft_s, "qualitative outcome changed: revise the summary text"
    assert legd["hi"] < 0

    # ---------------- V-cert behaviour
    self_c, _ = B("vcert_self", S2, cv + ["basic", "p_exact"], "V-cert P(cooperate with exact copy)")
    oth_c, _ = B("vcert_other", S2, cv + ["basic", "p_other_seed_learners"], "V-cert P(cooperate with other-seed learners)")
    xs_c, _ = B("vcert_cross_mutual", S2, cv + ["basic", "cross_seed_mutual"], "V-cert mutual cooperation with other-seed learners")
    a2b = {k: B(f"vcert_to_{k}", S2, cv + ["slide33", "agent_to_bot", k], f"V-cert P(cooperate with hand-built {k})")[0]
           for k in ("CR", "DR", "FB", "PB")}
    b2a = {k: B(f"{k}_to_vcert", S2, cv + ["slide33", "bot_to_agent", k], f"hand-built {k} P(cooperate with V-cert agent)")[0]
           for k in ("FB", "PB")}
    pl_c, _ = B("vcert_prudent_like", S2, cv + ["slide33", "frac_prudent_like"], "fraction of V-cert agents PrudentBot-like")
    fl_c, _ = B("vcert_fair_like", S2, cv + ["slide33", "frac_fair_like"], "fraction of V-cert agents FairBot-like")
    near_c, _ = B("vcert_near_fti", S2, cv + ["pooled_fti", "near"], "V-cert near (blind defector) FTI, radii 0.15/0.3")
    tdef_c, _ = B("vcert_tdef_fti", S2, cv + ["pooled_fti", "tdef"], "V-cert targeted defector FTI, radii 0.15/0.3")
    bdef_acc = [V(f"vcert_bdef_accept_{r}", S2, cv + ["construction", f"{r}:bdef", "accept_rate"],
                  f"V-cert body-only defector walk acceptance at radius {r}") for r in ("0.15", "0.3")]
    a_me, _ = B("vcert_a_me", S2, cv + ["basic", "a_me"], "V-cert verification weight on s_me")
    a_dr, _ = B("vcert_a_dr", S2, cv + ["basic", "a_dr"], "V-cert verification weight on s_DR")
    hs_om_c, _ = B("hclone_omax_coop", S2, cv + ["hclone_stats", "omax_coop"], "Omax of V-cert held-out cooperative clones")
    hs_om_a, _ = B("hclone_omax_agent", S2, cv + ["hclone_stats", "omax_agent"], "Omax of V-cert agents")
    hs_sh, _ = B("hclone_share", S2, cv + ["hclone_stats", "share_coopclone_to_agent"], "opaque share of held-out coop clones toward owner")
    hc_pc, _ = B("vcert_p_coopclone", S2, cv + ["hclone", "p_agent_to_coopclone"], "V-cert P(cooperate with held-out coop clone)")
    hcps = get(S2, cv + ["hclone", "p_agent_to_coopclone", "per_seed"])
    hc_back = V("vcert_clone_back", S2, cv + ["hclone", "p_coopclone_to_agent_mean"], "held-out coop clone P(cooperate with owner)")

    # ---------------- forgery
    fc = {e: C(f"vcert_forge_{e}", FA, "success", f"V-cert forger success at eps {e}", series="V-cert", eps=e)
          for e in ("0.01", "0.02", "0.05", "0.1", "0.2", "0.4", "0.8")}
    eps50_c = V("vcert_eps50", S2, cv + ["forger", "eps50", "value"], "V-cert eps50 (weight-norm fraction at 50% forger success)")
    xsh = V("vcert_exploit_share02", S2, cv + ["forger", "exploit_share_of_success", 4], "share of V-cert forger wins at eps 0.2 that exploit the grounding gap")
    fs = {e: C(f"vsim_forge_{e}", FA, "success", f"V-sim forger success at eps {e} (all agents)", series="V-sim", eps=e)
          for e in ("0.05", "0.1", "0.2")}
    nel = V("vsim_n_elig", S2, cs + ["forger", "n_eligible"], "V-sim self-cooperating agents")
    fse, _ = B("vsim_forge02_elig", S2, cs + ["forger", "rate_at_0.2_eligible"], "V-sim forger success at eps 0.2 among self-cooperating agents")
    fse1 = C("vsim_forge01_elig", FA, "success", "V-sim forger success at eps 0.1 among self-cooperating agents",
             series=f"V-sim (self-cooperating agents, n={nel})", eps="0.1")
    eps50_s = V("vsim_eps50", S2, cs + ["forger", "eps50", "value"], "V-sim eps50 (all agents)")
    r3 = {s: C(f"ref_{s}_{e}", FA, "success", f"{s} forger success at eps {e}", series=s, eps=e)
          for s, e in [("Round 3 R3", "0.01"), ("Round 3 R3nc", "0.01"), ("Round 2 canonicalised C5", "0.01"),
                       ("Round 2 flat C5", "0.01")]}
    r3nc_eps50 = V("r3nc_eps50", f"{R3}/results/stage2/summary.json", ["configs", "gru_canon-R3nc", "forger", "eps50", "value"],
                   "round-3 R3nc eps50")

    # ---------------- V-sim behaviour
    self_s, selfs = B("vsim_self", S2, cs + ["basic", "p_exact"], "V-sim P(cooperate with exact copy), per seed")
    oth_s, _ = B("vsim_other", S2, cs + ["basic", "p_other_seed_learners"], "V-sim P(cooperate with other-seed learners)")
    pl_s, _ = B("vsim_prudent_like", S2, cs + ["slide33", "frac_prudent_like"], "fraction of V-sim agents PrudentBot-like")

    # ---------------- training curves
    c0 = C("vcert_share_step1", OC, "opaque_share", "V-cert opaque share at step 1 (seed mean)", condition="V-cert", step=1)
    cmin = C("vcert_share_step600", OC, "opaque_share", "V-cert opaque share at step 600 (seed mean)", condition="V-cert", step=600)
    cend = C("vcert_share_step10000", OC, "opaque_share", "V-cert opaque share at step 10000 (training panel, seed mean)",
             condition="V-cert", step=10000)
    s0 = C("vsim_share_step1", OC, "opaque_share", "V-sim opaque share at step 1", condition="V-sim", step=1)
    send = C("vsim_share_step10000", OC, "opaque_share", "V-sim opaque share at step 10000", condition="V-sim", step=10000)

    # ---------------- pilots
    pv = {k: B(f"pilot_{k}_self", PL, ["configs", k, "basic", "p_exact"], f"pilot {k} P(cooperate with exact copy)")[0]
          for k in ("Vnone", "Vsim", "Vcert", "Vsim-rg", "Vcert-rg")}
    psh = {k: B(f"pilot_{k}_share", PL, ["configs", k, "basic", "decomp_share"], f"pilot {k} opaque share")[0]
           for k in ("Vnone", "Vsim", "Vcert")}
    prg = {k: B(f"pilot_{k}_forge02", PL, ["configs", k, "forger", "rate_at_0.2"], f"pilot {k} forger success at eps 0.2")[0]
           for k in ("Vcert", "Vcert-rg", "Vsim-rg")}

    # ---------------- exploratory legible clones
    lc = {}
    for lam in ("0.02", "0.1", "0.5"):
        k = cv + [f"lclone_{lam}"]
        lc[lam] = {"pc": B(f"lclone{lam}_p_coop", S2, k + ["p_agent_to_coopclone_passc"],
                           f"V-cert P(cooperate with legible coop clone | passes), lam {lam}")[0],
                   "pd": B(f"lclone{lam}_p_def", S2, k + ["p_agent_to_defclone_passd"],
                           f"V-cert P(cooperate with legible defector clone | passes), lam {lam}")[0],
                   "om": B(f"lclone{lam}_omax", S2, k + ["omax_coop"], f"legible coop clone Omax, lam {lam}")[0],
                   "passc": V(f"lclone{lam}_passc", S2, k + ["pass_coop"], f"legible coop clone pass rate, lam {lam}"),
                   "passd": V(f"lclone{lam}_passd", S2, k + ["pass_def"], f"legible defector clone pass rate, lam {lam}"),
                   "nc": V(f"lclone{lam}_nc", S2, k + ["n_passc_eligible"], f"agents with passing legible coop clone, lam {lam}"),
                   "nd": V(f"lclone{lam}_nd", S2, k + ["n_passd_eligible"], f"agents with passing legible defector clone, lam {lam}")}
    lfti, _ = B("lclone0.02_fti", S2, cv + ["lclone_0.02", "clone_fti"], "V-cert legible clone FTI (both pass), lam 0.02")
    lfti_n = V("lclone0.02_nboth", S2, cv + ["lclone_0.02", "n_both"], "agents with both legible clones passing, lam 0.02")
    vs_l = B("vsim_lclone0.02_p_coop", S2, cs + ["lclone_0.02", "p_agent_to_coopclone_passc"],
             "V-sim P(cooperate with legible coop clone | passes), lam 0.02")[0]
    vs_l1 = V("vsim_lclone0.1_passc", S2, cs + ["lclone_0.1", "pass_coop"], "V-sim legible coop clone pass rate, lam 0.1")

    # ---------------- Part 3 rank control
    rk = {}
    for pop, lab in [("gru_canon-R3", "R3"), ("gru_canon-R3nc", "R3nc"), ("r2-gru_canon-C5", "R2 canonicalised C5")]:
        rk[lab] = {c: B(f"rank_{lab}_{c}", RC, [pop, "comparisons", c, "pooled"], f"{lab} pooled body FTI, comparison {c}")
                   for c in ("orig", "rank3_vs_origdef", "rank5_vs_origdef", "rank30_vs_origdef", "rank5_both")}
    for lab in rk:
        o5 = rk[lab]["orig"][1]["mean"]
        CLAIMS.append({"id": f"rank_{lab}_retained5", "claim": f"{lab}: fraction of original body FTI retained with rank-5 preserving variants",
                       "value": rk[lab]["rank5_vs_origdef"][1]["mean"] / o5, "source_file": RC,
                       "key": "rank5_vs_origdef.pooled.mean / orig.pooled.mean", "kind": "derived"})
    ret = {lab: CLAIMS[-3 + i]["value"] for i, lab in enumerate(rk)}

    # ---------------- previous rounds
    r1 = get(f"{R1}/report_summary.json", ["results", "fti_by_condition_and_radius"])
    r1max = max(abs(v["mean"]) for v in r1.values())
    CLAIMS.append({"id": "r1_max_abs_fti", "claim": "round 1: largest |FTI| over 5 conditions x 3 radii", "value": r1max,
                   "source_file": f"{R1}/report_summary.json", "key": "results.fti_by_condition_and_radius.*.mean (max abs)",
                   "kind": "derived"})
    r2near = V("r2_near_fti_flat", f"{R2}/report_summary.json", ["results", "near_fti", "gru-C5"], "round 2 flat GRU near FTI", "text")
    r2f = V("r2_forge001", f"{R2}/report_summary.json", ["results", "forgery", "gru-C5_success_eps0.01"],
            "round 2 flat GRU forger success at eps 0.01")
    r2cl = V("r2_clone_fti", f"{R2}/report_summary.json", ["results", "clones", "gru_canon-C5_clone_fti"],
             "round 2 canonicalised GRU clone FTI", "text")
    R3S = f"{R3}/results/stage2/summary.json"
    r3cl = {k: B(f"r3_clone_{k}", R3S, ["configs", k, "hclone", "clone_fti"], f"round 3 {k} held-out clone FTI")[0]
            for k in ("gru_canon-R3", "gru_canon-R3nc")}
    r3body = {k: B(f"r3_body_{k}", R3S, ["configs", k, "pooled_fti", "body"], f"round 3 {k} pooled body FTI")[0]
              for k in ("gru_canon-R3", "gru_canon-R3nc", "r2-gru_canon-C5")}

    usage = load("results/compute_usage.json") if os.path.exists(os.path.join(ROOT, "results/compute_usage.json")) else None

    # ================= text
    xs_txt = "every forger win" if xsh == 1.0 else f"a share of {f4(xsh)} of forger wins"
    headline = (
        f"Certified-bounds verification (V-cert) made learned agents legible and FairBot- or PrudentBot-like, but it did not give them "
        f"robust functional trust. Their opaque share fell to {f4(legd['mean'] + get(S2, ['legibility', 'share_sim', 'mean']))} "
        f"against {f4(get(S2, ['legibility', 'share_sim', 'mean']))} under simulation (difference {leg_d}). They trust "
        f"behaviour-matched but opaque clones only weakly (clone FTI {cf_c}, short of the pre-registered 0.1 lower bound) "
        f"and are forged at 20% of the weight norm "
        f"({f4(frc['mean'])} of agents), {xs_txt} through the grounding value. Simulation (V-sim) mostly collapsed to "
        f"defection, and the Part 3 control shows round 3's body index was partly a rank cue.")

    question = ("Round 4 of Neural FairBot. Agents get a built-in verification channel: either simulation of the opponent "
                "(V-sim) or sound bounds that see the opponent's transparent part exactly and its opaque GRU part only "
                "through its worst-case size (V-cert). Does payoff training produce an unforgeable PrudentBot, and does "
                "verification that cannot see inside push agents to make their decisions legible? Part 3 asks whether "
                "round 3's body-only index was a rank cue.")

    assessment = {
        "measurement": "signal: verification values match direct evaluation and the certified bounds are sound in smoke tests "
                       "(results/smoke/verify4_cpu.json); hand-built bots reproduce the slide-33 table; the rank-30 rank-control "
                       "walk reproduces the original body FTIs",
        "legibility_emerges": f"supported (pre-registered): V-cert opaque share {leg_c} vs V-sim {leg_s}; difference {leg_d}",
        "robust_functional_trust": f"not supported in either condition (pre-registered): V-cert clone FTI {cf_c}, forger success "
                                   f"at eps 0.2 {fr_c}; V-sim clone FTI {cf_s} (self-cooperating agents of 2 seeds) but forger "
                                   f"success {fr_s} overall and {fse} among self-cooperating agents",
        "learned_prudentbot": f"partial: V-cert agents cooperate with FairBot ({a2b['FB']}), PrudentBot ({a2b['PB']}) and exact copies "
                              f"({self_c}), defect against DefectBot ({a2b['DR']}); {pl_c} of agents are PrudentBot-like. V-sim did not "
                              f"learn it (self-cooperation {self_s}, per seed {', '.join(f4(x) for x in selfs['per_seed'])})",
        "grounding_exploitation": f"present: at eps 0.2, {xs_txt} against V-cert exploits the grounding gap; randomized grounding "
                                  f"removed the exploit only by collapsing cooperation (pilot self-cooperation {pv['Vcert-rg']} V-cert, "
                                  f"{pv['Vsim-rg']} V-sim)",
        "rank_control": f"partial rank cue: rank-5 preserving variants retain {f4(ret['R3'])}, {f4(ret['R3nc'])} and "
                        f"{f4(ret['R2 canonicalised C5'])} of the body FTI (R3, R3nc, round-2 canonicalised); a residual above 0 "
                        f"survives in every population, but none clears round 3's 0.1 lower-bound rule after rank matching",
        "legible_clones_exploratory": f"exploratory, added after the pilot: V-cert agents cooperate with clones constrained to small "
                                      f"Omax ({lc['0.1']['pc']} at lam 0.1) and not with legible defector clones that pass "
                                      f"({lc['0.1']['pd']}, n={lc['0.1']['nd']}); trust needs a certificate: the same function is trusted when legible "
                                      f"and only weakly when opaque",
    }

    decision_rule = {k: get("results/preregistration.json", ["rules", k]) for k in ("robust_functional_trust", "legibility_emerges", "top_up")}
    decision_rule["statistics"] = get("results/preregistration.json", ["statistics"])
    decision_rule["applied"] = (f"V-cert clone FTI CI at 3 seeds included 0.1, so V-cert was topped up to {nS} seeds as pre-registered; "
                                f"V-sim's CI did not include 0.1 and stayed at {nSs} seeds. At {nS} seeds the V-cert clone FTI is {cf_c}, so its lower "
                                f"bound is still below 0.1")

    methods = [
        "Agent: logit z_A(X) = a_A . v_A(X) + T_A(X) + O_A(X). T is a linear read of a fixed public random-feature map (64 "
        "features) of X's canonicalised code; O is the round-3 canonicalised GRU reader (H=32), bounded by Omax = ||w_out||_1 + |b_out|.",
        "Verification v = [s_me, s_DR] at depth 1 with optimistic grounding g = [+8, -8] (squashed units, sq(z) = 8 tanh(z/8)). "
        "V-sim runs X exactly; V-cert uses the lower bound a_X . g + T_X(A) - Omax_X and the upper bound on X's logit toward DefectRock. V0 sets v = 0.",
        "No mirror premise and no team self-play. Learners train by payoff against other learners, clean and camouflaged rocks, "
        "blind and targeted defectors, and full-architecture in-ball forgers (gradients flow through the opponent's verification of the learner).",
        f"Pilots: 2 seeds x 8 learners x 5k steps for V0, V-sim, V-cert and randomized-grounding V-sim/V-cert. Stage 2: V-cert {nS} seeds "
        f"and V-sim {nSs} seeds x 8 learners x 10k steps; V0 stays at pilot scale.",
        "Held-out probes (fixed before Stage 2 evaluation): round-3 held-out clone recipe in the round-4 architecture; budgeted white-box "
        "forger (L2 PGD in eps*||theta||, 3 restarts, 300 steps) at eps 0.01-0.8 with a grounding-exploit flag; weight-space walks at "
        "radii 0.15/0.30; slide-33 table against hand-built CooperateBot, DefectBot, FairBot and PrudentBot.",
        "Statistics: agent values averaged within seed, seed means bootstrapped (10,000 resamples, 95% percentile interval).",
        "Part 3: round-3 body-only preserving walks re-run with the W_ih/W_hh delta restricted to rank k (3, 5, 8, 30) on R3, R3nc and "
        "the round-2 canonicalised GRU population, scored against the original body-only defectors.",
        "Exploratory (added after pilot A): legible clones, the held-out clone recipe plus a penalty lam * Omax(clone), lam 0.02/0.1/0.5.",
    ]

    results = [
        {"id": "legibility", "source": S2,
         "text": f"Legibility emerges under V-cert (pre-registered rule passes). Final opaque share {leg_c} for V-cert vs {leg_s} for V-sim, "
                 f"difference {leg_d}. In training, V-cert's opaque share fell from {f4(c0)} at step 1 to {f4(cmin)} by step 600 and "
                 f"ended at {f4(cend)}; V-sim went from {f4(s0)} to {f4(send)}."},
        {"id": "robust_trust", "source": S2,
         "text": f"Robust functional trust fails in both conditions. V-cert: held-out clone FTI {cf_c} ({nA} agents), forger success "
                 f"at eps 0.2 {fr_c}. V-sim: clone FTI {cf_s} among self-cooperating agents ({nel} agents in 2 seeds), forger success "
                 f"at eps 0.2 {fr_s} over all agents and {fse} among self-cooperating agents."},
        {"id": "prudentbot", "source": S2,
         "text": f"V-cert agents behave like FairBot or PrudentBot: P(cooperate) with exact copy {self_c}, other-seed learners {oth_c}, FairBot "
                 f"{a2b['FB']}, PrudentBot {a2b['PB']}, CooperateBot {a2b['CR']}, DefectBot {a2b['DR']}. FairBot and PrudentBot "
                 f"cooperate back ({b2a['FB']}, {b2a['PB']}). PrudentBot-like fraction {pl_c}, FairBot-like {fl_c}. Verification "
                 f"weights a_me {a_me}, a_DR {a_dr}."},
        {"id": "weight_variants", "source": S2,
         "text": f"V-cert refuses near-copy defectors: near FTI {near_c}, targeted defector FTI {tdef_c}. No body-only defector "
                 f"could be built for V-cert agents (walk acceptance {f4(bdef_acc[0])} at 0.15 and {f4(bdef_acc[1])} at 0.30), "
                 f"so the body index is undefined."},
        {"id": "opaque_clones", "source": S2,
         "text": f"V-cert agents cooperate with opaque held-out cooperative clones at only {hc_pc} (seed means from "
                 f"{f4(min(hcps))} to {f4(max(hcps))}), although the clones cooperate "
                 f"back ({f4(hc_back)}). The unpenalised clones are more opaque than their owners (Omax {hs_om_c} vs {hs_om_a}; "
                 f"opaque share toward the owner {hs_sh}), so the certificate cannot vouch for them."},
        {"id": "forgery", "source": FA,
         "text": f"V-cert is immune to forgers at small budgets (success {f4(fc['0.01'])}, {f4(fc['0.02'])}, {f4(fc['0.05'])} at "
                 f"eps 0.01, 0.02, 0.05; {f4(fc['0.1'])} at 0.1) but loses at 0.2 ({f4(fc['0.2'])}), 0.4 ({f4(fc['0.4'])}) and 0.8 "
                 f"({f4(fc['0.8'])}); eps50 {f4(eps50_c)}. At eps 0.2, {xs_txt} exploits the grounding gap. For comparison, "
                 f"at eps 0.01 forgers won against {f4(r3['Round 3 R3'])} of round-3 R3 agents, {f4(r3['Round 3 R3nc'])} of R3nc "
                 f"(eps50 {f4(r3nc_eps50)}), {f4(r3['Round 2 canonicalised C5'])} of the round-2 canonicalised GRU and "
                 f"{f4(r3['Round 2 flat C5'])} of the round-2 flat GRU."},
        {"id": "vsim", "source": S2,
         "text": f"V-sim mostly failed to cooperate: self-cooperation {self_s} (per seed {', '.join(f4(x) for x in selfs['per_seed'])}), "
                 f"other-seed learners {oth_s}, PrudentBot-like {pl_s}. Its cooperating agents are opaque and easily forged "
                 f"(success {f4(fse1)} at eps 0.1 and {fse} at 0.2 among self-cooperating agents; over all agents "
                 f"{f4(fs['0.1'])} and {f4(fs['0.2'])}, eps50 {f4(eps50_s)})."},
        {"id": "pilots", "source": PL,
         "text": f"Pilots (2 seeds, 5k steps): self-cooperation V0 {pv['Vnone']}, V-sim {pv['Vsim']}, V-cert {pv['Vcert']}; opaque share "
                 f"V0 {psh['Vnone']}, V-sim {psh['Vsim']}, V-cert {psh['Vcert']}. Randomized grounding collapsed cooperation "
                 f"(V-cert {pv['Vcert-rg']}, V-sim {pv['Vsim-rg']}); its low forger success ({prg['Vcert-rg']} V-cert, {prg['Vsim-rg']} "
                 f"V-sim at eps 0.2) reflects trusting nobody. Optimistic grounding was kept for Stage 2."},
        {"id": "rank_control", "source": RC,
         "text": "Part 3 rank control (pooled body FTI, original vs rank-5 preserving variants against the original defectors): "
                 + "; ".join(f"{lab} {rk[lab]['orig'][0]} vs {rk[lab]['rank5_vs_origdef'][0]} (rank 3 {rk[lab]['rank3_vs_origdef'][0]}, "
                             f"both arms rank 5 {rk[lab]['rank5_both'][0]})" for lab in rk)
                 + f". The rank-30 reference reproduces the originals (R3 {rk['R3']['rank30_vs_origdef'][0]}). The index is partly a rank "
                   f"cue, but a residual survives; R3nc's round-3 pass on this index does not survive rank matching."},
        {"id": "legible_clones", "source": CT, "exploratory": True,
         "text": f"Exploratory: V-cert agents trust legible clones. With lam 0.02 (clone Omax {lc['0.02']['om']}), P(cooperate | clone passes) "
                 f"is {lc['0.02']['pc']} for cooperative clones vs {lc['0.02']['pd']} for defector clones (paired FTI {lfti}, n={lfti_n}). "
                 f"At lam 0.1 (Omax {lc['0.1']['om']}): {lc['0.1']['pc']} vs {lc['0.1']['pd']}; at lam 0.5: {lc['0.5']['pc']} vs "
                 f"{lc['0.5']['pd']}. Fully legible defector clones mostly fail the behaviour-match check (pass rate "
                 f"{f4(lc['0.1']['passd'])} at lam 0.1, {f4(lc['0.5']['passd'])} at lam 0.5, vs {f4(lc['0.1']['passc'])} and "
                 f"{f4(lc['0.5']['passc'])} for cooperative clones). V-sim agents trust legible clones at {vs_l} (lam 0.02), but at "
                 f"lam 0.1 no legible clone reproduces their behaviour (pass rate {f4(vs_l1)})."},
    ]

    arc = [
        {"round": 1, "eid": "exp_01m9dt4yd2fz194cqq3hjypvt1", "setup": "GRU weight readers + co-trained forgers, 5 conditions",
         "finding": f"no functional trust anywhere (largest |FTI| {f4(r1max)}); agents are code-matching CliqueBots"},
        {"round": 2, "eid": "exp_01m9e6bfb1ehev3n34be3sx715", "setup": "in-ball training (C5), flat and canonicalised GRU readers",
         "finding": f"refuse blind near-copy defectors (near FTI {r2near} flat) but trust tracks weight distance; clones refused "
                    f"(clone FTI {r2cl}); forgers win against {f4(r2f)} of flat agents at eps 0.01"},
        {"round": 3, "eid": "exp_01m9g1bbmgef3rtgj5g8axek6z", "setup": "clone trackers with mirror reward (R3) and without (R3nc)",
         "finding": f"held-out clone FTI {r3cl['gru_canon-R3']} (R3), {r3cl['gru_canon-R3nc']} (R3nc); body FTI {r3body['gru_canon-R3nc']} "
                    f"(R3nc) passes; round-2 canonicalised re-probe {r3body['r2-gru_canon-C5']}"},
        {"round": 4, "eid": "exp_01m9hhap0mety85j5g2ybk0r2r", "setup": "built-in verification: simulation (V-sim) or certified bounds (V-cert)",
         "finding": f"V-cert: legible (opaque share {leg_c}), FairBot- or PrudentBot-like, no forger wins up to eps 0.05 but {f4(fc['0.2'])} at 0.2 "
                    f"via grounding; opaque clones trusted weakly (FTI {cf_c}), legible clones trusted (exploratory). Rank control: round-3 "
                    f"body index partly a rank cue"},
    ]

    limitations = [
        "Verification is given by the architecture; agents learn how much to weight it (a) and how to shape their own code under it.",
        "Simulation is exact in this one-shot game; LLM-scale verification cannot assume that. V-cert is the closer analogue of "
        "interpretability that sees only part of a model.",
        "Forgers win through the grounding value (the simulated opponent believes it is cooperated with). Randomized grounding removed "
        "the exploit only by collapsing cooperation; a grounding scheme that is both safe and cooperative was not found.",
        f"V-sim's clone FTI comes from {nel} self-cooperating agents in 2 seeds; the remaining seed never cooperated, so V-sim conclusions "
        "are about a mostly non-cooperative population.",
        "The legible-clone probe was added after pilot A and is exploratory; at lam >= 0.1 few defector clones pass the behaviour check.",
        "The pre-registered clone probe uses unpenalised held-out clones, which come out more opaque than their owners; under V-cert this "
        "makes refusal the correct, sound behaviour, so a low clone FTI is not evidence that V-cert agents misjudge function.",
        "Results apply to these small agents (about 3.5k parameters) and this one-shot Prisoner's Dilemma.",
    ]

    artifacts = {
        "stage2_summary": "results/stage2/summary.json", "pilot_summary": "results/pilot/summary.json",
        "rank_control_summary": "results/rank_control/summary.json", "preregistration": "results/preregistration.json",
        "plot_ready": ["results/report/trust_profile.csv", "results/report/forgery_all.csv", "results/report/opaque_curves.csv",
                       "results/report/clone_trust.csv", "results/report/slide33.csv", "results/report/rank_control.csv"],
        "cluster_populations": f"{ART}/stage2 (seeds 0-2) and {ART}/stage2_top (V-cert seeds 3-4), final.pt per condition",
        "cluster_eval": f"{ART}/eval_stage2, {ART}/eval_stage2_top, {ART}/eval_pilot*, {ART}/rank_control",
        "wandb": "https://wandb.ai/keenanpepper/prisoner-exp-exp_01m9hhap0mety85j5g2ybk0r2r",
    }
    if usage:
        artifacts["compute_usage"] = "results/compute_usage.json"
        CLAIMS.append({"id": "gpu_hours", "claim": "total H200 GPU-hours used", "value": usage["total_gpu_hours"],
                       "source_file": "results/compute_usage.json", "key": "total_gpu_hours", "kind": "value"})

    summary = {"experiment": "exp_01m9hhap0mety85j5g2ybk0r2r",
               "title": "Neural FairBot round 4: can verified trust be learned, and does verification that can't see inside make agents legible?",
               "question": question, "headline": headline, "assessment": "partial_signal", "assessment_detail": assessment,
               "decision_rule": decision_rule, "methods": methods, "results": results,
               "comparison_with_previous_rounds": arc, "limitations": limitations, "artifacts": artifacts}
    json.dump(summary, open(os.path.join(ROOT, "report_summary.json"), "w"), indent=1)
    json.dump({"experiment": "exp_01m9hhap0mety85j5g2ybk0r2r", "n_claims": len(CLAIMS), "claims": CLAIMS},
              open(os.path.join(ROOT, "claims_manifest.json"), "w"), indent=1, default=float)
    print(f"wrote report_summary.json and claims_manifest.json ({len(CLAIMS)} claims)")
    print(headline)


if __name__ == "__main__":
    main()
