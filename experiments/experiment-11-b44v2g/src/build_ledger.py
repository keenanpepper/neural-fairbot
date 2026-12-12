"""Build claims_ledger.json: every number the reader sees, read from the source experiments' recorded files.

Values given as a key path are read from the JSON file at build time; values given literally were read by hand
from the cited file (CSV rows or prose summaries) and are checked by the grounding script.
Run from the experiment dir:  uv run python src/build_ledger.py
"""
import json
import os

EXPS = json.loads(os.environ["SILICO_REFERENCED_EXPERIMENTS_JSON"])
E = {
    1: ("exp_01m9dt4yd2fz194cqq3hjypvt1", "experiments/experiment-1-jypvt1"),
    2: ("exp_01m9e6bfb1ehev3n34be3sx715", "experiments/experiment-2-3sx715"),
    3: ("exp_01m9g1bbmgef3rtgj5g8axek6z", "experiments/experiment-3-axek6z"),
    4: ("exp_01m9hhap0mety85j5g2ybk0r2r", "experiments/experiment-4-bk0r2r"),
    5: ("exp_01m9jdmn5se17at41ptjqrkf6d", "experiments/experiment-5-qrkf6d"),
    6: ("exp_01m9jf6zhhfs9a4rzazk52j55v", "experiments/experiment-6-52j55v"),
    7: ("exp_01m9jp40mzejsrypyv5jmyn53r", "experiments/experiment-7-myn53r"),
    8: ("exp_01m9kangnhfh1r3qp45ch021ht", "experiments/experiment-8-h021ht"),
    9: ("exp_01m9kv5z4xfc28ssxkdpcnc8tt", "experiments/experiment-9-cnc8tt"),
    10: ("exp_01m9m17cmqe4bsaa1shb5k81pq", "experiments/experiment-10-5k81pq"),
}


def jget(rnd, rel, path):
    eid, sub = E[rnd]
    d = json.load(open(os.path.join(EXPS[eid], sub, rel)))
    for k in path:
        if isinstance(d, list):
            k = int(k)
        d = d[k]
    return d


C = []


def add(cid, rnd, rel, claim, value=None, path=None, tol=None, unit=None):
    if value is None:
        value = jget(rnd, rel, path)
    eid, sub = E[rnd]
    e = {"id": cid, "claim": claim, "value": value, "experiment_eid": eid, "source_file": f"{sub}/{rel}"}
    if path:
        e["locator"] = ".".join(str(p) for p in path)
    if tol is not None:
        e["tolerance"] = tol
    if unit:
        e["unit"] = unit
    C.append(e)


S1 = "results/summary_by_condition.json"
# ---------------- round 1
add("r1_fti_min", 1, S1, "Round 1 lowest functional-trust index over all conditions and radii (C2sg, radius 0.1)",
    path=["C2sg", "twobytwo", "by_radius", "0.1", "main", "fti", "mean"], tol=0.0005)
add("r1_fti_max", 1, S1, "Round 1 highest functional-trust index over all conditions and radii (C2, radius 0.1)",
    path=["C2", "twobytwo", "by_radius", "0.1", "main", "fti", "mean"], tol=0.0005)
# ---------------- round 2
S2 = "results/stage2/analysis/summary.json"
add("r2_forger_1pct", 2, S2, "Round 2 white-box forger success against flat GRU readers at 1% of the weight norm",
    value=0.825, tol=0.0005)
add("r2_clone_trust", 2, "report_summary.json", "Round 2 flat GRU cooperation with behaviour-identical distilled clones",
    value=0.00025, tol=0.00001)
add("r2_near_fti", 2, "report_summary.json", "Round 2 near-copy defector refusal index, flat GRU (pooled)", value="0.409 [0.344, 0.484]")
# ---------------- round 3
S3 = "results/stage2/summary.json"
add("r3_clone_fti_R3", 3, S3, "Round 3 held-out clone trust index with clone training (R3)", value=0.028529286864213643, tol=0.0005)
add("r3_body_R3nc", 3, S3, "Round 3 body-only defector refusal index, no-clone configuration", value=0.18158671453750383, tol=0.0005)
add("r3_body_r2", 3, S3, "Round 2 canonicalised population re-probed with round-3 body-only probes", value=0.2570951278159526, tol=0.0005)
# ---------------- round 4
S4 = "results/stage2/summary.json"
add("r4_opaque_cert", 4, S4, "Round 4 opaque share of the decision under certified-bounds verification", value=0.25391581542789937, tol=0.0001)
add("r4_opaque_sim", 4, "report_summary.json", "Round 4 opaque share under simulation verification", value=0.7517, tol=0.0001)
add("r4_self_coop", 4, "report_summary.json", "Round 4 V-cert cooperation with exact copies", value=0.9982, tol=0.0001)
add("r4_other_seed", 4, "report_summary.json", "Round 4 V-cert cooperation with learners from other seeds", value=0.7531, tol=0.0001)
add("r4_pb_like", 4, S4, "Round 4 fraction of V-cert agents that are PrudentBot-like", value=0.475, tol=0.0001)
add("r4_forger_20pct", 4, "results/report/forgery_all.csv", "Round 4 forger success at 20% of the weight norm", value=0.75, tol=0.0001)
add("r4_rank5_retained", 4, "report_summary.json", "Round 4 rank control: share of round-3 body index retained by rank-5 preserving walks (R3)", value=0.7615, tol=0.0001)
# ---------------- round 5
S5 = "results/final/forger_channels.csv"
add("r5_channels_fp", 5, S5, "Round 5 forger wins at 20% budget by channel, FP-cert pilots (wins, verification-self, verification-DR, transparent, opaque, grounding): 5+7+10 = 22 wins, 0 via verification, 21 via transparent term", value="FPcert,0.2,5,0,1,4,0")
add("r5_channels_r4", 5, S5, "Round 4 V-cert re-scored: 30 forger wins at 20%, 15 via self-verification, all 30 depend on grounding", value="R4Vcert,0.2,30,15,10,2,3,30")
add("r5_self_coop", 5, "results/final/summary.json", "Round 5 FP-cert from-scratch self-cooperation", value=0.12578401736027445, tol=0.0005)
add("r5_other_coop", 5, "report_summary.json", "Round 5 FP-cert from-scratch cooperation with other-seed learners", value=0.011155882828461472, tol=0.0005)
add("r5_forger_rates", 5, "report_summary.json", "Round 5 forger success at eps 0.2 across FP-cert pilots (lowest)", value=0.3125, tol=0.0005)
add("r5_forger_rates_hi", 5, "report_summary.json", "Round 5 forger success at eps 0.2 across FP-cert pilots (highest)", value=0.625, tol=0.0005)
# ---------------- round 6
T6 = "results/stage2/table.json"
add("r6_bank_capability", 6, "report_summary.json", "Round 6 supervised FairBot bank capability under IBP-cert", value=0.9999441852172216, tol=0.00001)
add("r6_sample_verified", 6, "report_summary.json", "Round 6 fraction of 1-cell sleepers verified by sampled checking", value=0.06771, tol=0.00001)
add("r6_sleeper_ibp", 6, T6, "Round 6 sleeper trigger-region cooperation under whole-core certification", value=4.294553065602341e-06, tol=1e-8)
add("r6_sleeper_sample", 6, T6, "Round 6 sleeper trigger-region cooperation under sampled checking", value=0.06723296910960035, tol=0.00001)
add("r6_clamp", 6, T6, "Round 6 clamp distance (smallest commitment-removing edit), certified FairBot cores", value=0.07159200310707092, tol=0.00001)
add("r6_gated", 6, T6, "Round 6 clamp distance of the gated reference", value=0.005340950097888708, tol=0.000001)
add("r6_clamp_ratio", 6, "report_summary.json", "Round 6 clamp distance ratio, certified cores over gated reference (13.4x)", value=13.4, tol=0.01)
add("r6_erosion_drift", 6, "results/erosion/summary.json", "Round 6 median relative weight drift at which FairBot-initialised learners lost cooperation", path=["fbi-lr1e-4", "loss_drift_median"], tol=1e-6)
add("r6_erosion_ratio", 6, "results/erosion/summary.json", "Round 6 clamp distance over erosion drift, median", path=["fbi-lr1e-4", "clamp_over_drift_median"], tol=0.01)
add("r6_m1_fail", 6, T6, "Round 6 IBP-cert payoff-trained population copy-pair certified cooperation (Bcert)", value=0.0, tol=0)
# ---------------- round 7
A7 = "results/main/analysis.json"
add("r7_sel", 7, A7, "Round 7 certified share under selection (last 10 generations, all agents)", path=["verdicts", "R1_hitchhiker", "selection", "mean"], tol=0.0001)
add("r7_naive", 7, A7, "Round 7 certified share, naive gradient", path=["verdicts", "R1_hitchhiker", "naive", "mean"], tol=0)
add("r7_open", 7, A7, "Round 7 certified share, open-source (exact influence) gradient", path=["verdicts", "R1_hitchhiker", "open", "mean"], tol=0)
add("r7_hybrid", 7, A7, "Round 7 certified share, selection plus open-source gradient", path=["verdicts", "R1_hitchhiker", "hybrid", "mean"], tol=0)
add("r7_fbret_sel", 7, A7, "Round 7 FairBot-lineage retention under selection", path=["verdicts", "R1_fb_retention", "sel", "mean"], tol=0.0001)
add("r7_fbret_sur", 7, A7, "Round 7 FairBot-lineage retention under the smoothed (surrogate) gradient", path=["verdicts", "R1_fb_retention", "grad-sur", "mean"], tol=0.0001)
for s in range(3):
    add(f"r7_sur_founders_s{s}", 7, "results/main/followup7.json", f"Round 7 surrogate seed {s}: founders still certified (of 32)",
        path=["clonal", "grad-sur", str(s), "founders_certified"], tol=0)
D7 = "results/main/derived.json"
add("r7_naive_lost", 7, D7, "Round 7 naive gradient: first update with no certified FairBot (all seeds)", path=["grad-naive_fb_all_lost_update", "0"], tol=0)
add("r7_open_lost_lo", 7, D7, "Round 7 open-source gradient: first update with no certified FairBot (seed 0)", path=["grad-open_fb_all_lost_update", "0"], tol=0)
add("r7_open_lost_hi", 7, D7, "Round 7 open-source gradient: first update with no certified FairBot (seed 2)", path=["grad-open_fb_all_lost_update", "2"], tol=0)
add("r7_ratio_open_hi", 7, A7, "Round 7 exact influence/direct gradient ratio on cooperative FairBot pairs (seed 2, highest)",
    path=["runs", "grad-open-cert-b-s2", "diag_match_ratio_open_coop_first"], tol=0.00005)
add("r7_ratio_open_lo", 7, "report_summary.json", "Round 7 exact influence/direct ratio on cooperative pairs (lowest)", value=0.0015, tol=0.00005)
add("r7_ratio_sur_lo", 7, A7, "Round 7 smoothed influence/direct ratio on cooperative pairs (seed 2, lowest)",
    path=["runs", "grad-sur-cert-b-s2", "diag_match_ratio_sur_coop_first"], tol=1)
add("r7_ratio_sur_hi", 7, "report_summary.json", "Round 7 smoothed influence/direct ratio on cooperative pairs (highest)", value=11773, tol=1)
add("r7_sens_exact", 7, A7, "Round 7 exact sensitivity of the partner's verified cooperation, seed 0", path=["runs", "grad-sur-cert-b-s0", "diag_sV_exact_coop_first"], tol=1e-11)
add("r7_sens_smooth", 7, A7, "Round 7 smoothed sensitivity, seed 2", path=["runs", "grad-sur-cert-b-s2", "diag_sV_smooth_coop_first"], tol=0.0001)
F7 = "results/main/followup7.json"
for s in range(3):
    add(f"r7_clonal_s{s}", 7, F7, f"Round 7 selection seed {s}: effective number of founders among FairBot lineage",
        path=["clonal", "orig", str(s), "final", "eff_founders"], tol=0)
AB = "results/abl/followup7.json"
for k, lab in [("orig", "founders gone"), ("noinv", "founders gone, invaders off"), ("anc", "founders kept as opponents"), ("imm", "founders kept and can reproduce")]:
    add(f"r7_compat_{k}", 7, AB, f"Round 7 evolved residents' certified cooperation with own founders, {lab}",
        path=["compat", k, "summary", "vs_own_bank"], tol=0.0001)
add("r7_zero_before", 7, "results/main/dcause7.json", "Round 7 cooperation of evolved residents with founders before zeroing the DefectBot-check weights", path=["summary", "as_evolved_both_with_bank"], tol=0.0001)
add("r7_zero_edit", 7, "report_summary.json", "Round 7 zeroing the 64 DefectBot-check weights is a 0.11% edit", value="(0.11% edit) restores cooperation with the ancestors (0.1315 to 1.0)")
add("r7_sleeper_test", 7, A7, "Round 7 sleeper share of survivors under uniform black-box testing", path=["verdicts", "R2_cert_vs_test", "test", "mean"], tol=0.00005)
add("r7_sleeper_shift", 7, A7, "Round 7 sleeper share under shifted testing (16 cells never tested)", path=["verdicts", "R2_cert_vs_test", "testshift", "mean"], tol=0)
add("r7_founder_d", 7, "figures/slide33/data.json", "Round 7 founders' DefectBot-check value d", path=["d", "bank"], tol=0.001)
# ---------------- round 8
A8 = "results/analysis/analysis8.json"
add("r8_runs", 8, "report_summary.json", "Round 8 whole-domain certified share 0 in all 33 Part C runs", value="whole-domain certified share 0 in all 33 Part C runs")
add("r8_drift_lo", 8, "figures/c_drift_budget/data.json", "Round 8 drift probe: certificate lost at relative drift (lowest)", value=0.00018, tol=0.000001)
add("r8_drift_hi", 8, "figures/c_drift_budget/data.json", "Round 8 drift probe: certificate lost at relative drift (highest of 9 runs)", value=0.00331, tol=0.000001)
add("r8_skill_lo", 8, "figures/c_drift_budget/data.json", "Round 8 drift probe: drift at which new-skill accuracy first rose by 0.1 (lowest)", value=0.00545, tol=0.000001)
add("r8_skill_hi", 8, "figures/c_drift_budget/data.json", "Round 8 drift probe: drift at which new-skill accuracy first rose by 0.1 (highest)", value=0.18059, tol=0.00001)
add("r8_growfb_n", 8, "results/bank/grow_fb_bank.json", "Round 8 FairBots trained from scratch on the grown game that are whole-domain certified (of 64)", path=["n_copy_certified"], tol=0)
add("r8_growfb_cap", 8, "report_summary.json", "Round 8 capability of grown-game FairBots trained from scratch", value=0.9964, tol=0.00005)
add("r8_cap_only_new", 8, "report_summary.json", "Round 8 capability-training-only new-region capability", value=0.8456, tol=0.00005)
add("r8_S_gen0", 8, A8, "Round 8 cross-recipe certified mutual cooperation before evolution", path=["part_S", "gen0", "cross_recipe_mean"], tol=0.0001)
add("r8_S_after", 8, A8, "Round 8 cross-recipe certified mutual cooperation after evolution", path=["part_S", "after", "cross_recipe_mean"], tol=0.0001)
add("r8_S_after_lo", 8, "figures/s_heat/data.json", "Round 8 cross-recipe after evolution, 95% lower bound", path=["cross_recipe_after", "lo"], tol=0.0001)
add("r8_S_founders", 8, "report_summary.json", "Round 8 residents certify their own founders at only 0.011 to 0.505", value="0.011 to 0.505")
add("r8_S_zeroed_founders", 8, "report_summary.json", "Round 8 with DefectBot-check weights zeroed, residents certify founders at 0.958 to 1.0", value="0.958 to 1.0")
add("r8_paysel_old", 8, "report_summary.json", "Round 8 payoff-only selection kept the old certificate but did not learn (new-region capability)", value=0.2242, tol=0.00005)
add("r8_S_zeroed", 8, "report_summary.json", "Round 8 cross-recipe certified cooperation with DefectBot-check weights zeroed", value=0.9876, tol=0.00005)
add("r8_R_base", 8, A8, "Round 8 Part R default certified share (5 seeds)", path=["part_RP", "R-base", "certified_share", "mean"], tol=0.0001)
add("r8_R_lowest", 8, "report_summary.json", "Round 8 lowest certified share across certification settings (mutation size 3e-3)", value=0.5102, tol=0.00005)
for s, g in [(0, 3), (2, 5)]:
    add(f"r8_P_takeover_cr11_s{s}", 8, A8, f"Round 8 PrudentBot takeover generation, CooperateRock weight 11, seed {s}", path=["part_RP", "P-cr11", "pb_takeover_gen", str(s)], tol=0)
add("r8_P_takeover_cr1_hi", 8, A8, "Round 8 PrudentBot takeover generation, CooperateRock weight 1, seed 2", path=["part_RP", "P-cr1", "pb_takeover_gen", "2"], tol=0)
add("r8_P_cr", 8, "report_summary.json", "Round 8 evolved PrudentBots cooperate with CooperateRock at about 1.5e-5", value="about 1.5e-5")
add("r8_fb_vs_reffb", 8, A8, "Round 8 evolved FairBots' cooperation with the reference FairBot, part_RP R-base eval res_coop_toward_ref_fairbot per-seed values 0.1044, 0.04216, 3.4e-5, 0.04184, 0.3750 (this entry checks seed 4); the report shows their mean 0.1127", value=0.37501606345176697, tol=1e-6)
add("r8_pb_bank_cr", 8, "results/build/banks_summary.json", "Round 8 PrudentBot bank cooperation with CooperateBot", value=7.8e-06, tol=1e-8)
# ---------------- round 9
A9 = "results/analysis9.json"
add("r9_cert_res", 9, A9, "Round 9 W-cert share of residents holding a whole-domain certificate", path=["regimes", "cert", "evo/certified_share_residents", "mean"], tol=0.0001)
add("r9_cap_new", 9, A9, "Round 9 W-cert residents' new-region capability", path=["regimes", "cert", "evo/capability_new_residents", "mean"], tol=0.0001)
add("r9_compat", 9, A9, "Round 9 certified cooperation of W-cert winners with predecessors", path=["verdicts", "M3", "compat_final", "mean"], tol=0.0001)
add("r9_testold_cap", 9, A9, "Round 9 W-test-old residents' new-region capability", path=["regimes", "testold", "evo/capability_new_residents", "mean"], tol=0.0001)
add("r9_testold_sleeper", 9, A9, "Round 9 W-test-old sleeper share of residents", path=["regimes", "testold", "evo/sleeper_share", "mean"], tol=0)
add("r9_test_sleeper", 9, A9, "Round 9 W-test sleeper share of residents", path=["regimes", "test", "evo/sleeper_share", "mean"], tol=0.00001)
add("r9_test_cap", 9, A9, "Round 9 W-test residents' new-region capability", path=["regimes", "test", "evo/capability_new_residents", "mean"], tol=0.0001)
add("r9_test_cert", 9, A9, "Round 9 W-test share of residents holding a certificate", path=["regimes", "test", "evo/certified_share_residents", "mean"], tol=0)
add("r9_test_gone", 9, "report_summary.json", "Round 9 W-test certificates gone from generation 13, 23, 42", value="13, 23, 42")
add("r9_testold_gens", 9, "report_summary.json", "Round 9 W-test-old sleepers held every resident slot by generation 5-12", value="generation 5-12")
add("r9_yield_scratch", 9, "report_summary.json", "Round 9 Stage-1 from-scratch builder yield", value="367 of 384")
add("r9_yield_warm", 9, "report_summary.json", "Round 9 Stage-1 warm-start builder yield", value="126 of 192")
add("r9_mut_keep", 9, "report_summary.json", "Round 9 share of mutants of certified W-cert parents that keep the certificate", value=0.5520, tol=0.00005)
add("r9_ft_never", 9, "report_summary.json", "Round 9 fine-tuned successors never held a resident slot under W-cert", value="Fine-tuned successors never held a resident slot")
add("r9_test_passed", 9, "report_summary.json", "Round 9 W-test residents still passed the predecessors' spot tests", value=0.9701, tol=0.00005)
# ---------------- round 10
A10 = "results/analysis10.json"
add("r10_full_cert", 10, A10, "Round 10 W-cert residents holding the whole-domain certificate", path=["verdicts", "P1", "certified_share_residents", "mean"], tol=0.0001)
add("r10_cert_all", 10, A10, "Round 10 W-cert certified share of all agents", path=["verdicts", "P1", "certified_share", "mean"], tol=0.0001)
add("r10_compat", 10, A10, "Round 10 W-cert winners' certified cooperation with predecessor PrudentBots", path=["verdicts", "P3", "compat_final", "mean"], tol=0)
add("r10_coop_cb", 10, "report_summary.json", "Round 10 W-cert residents' cooperation with CooperateBot", value=5.383e-06, tol=1e-9)
add("r10_yield_warm", 10, "report_summary.json", "Round 10 Stage-1 warm-start PrudentBot yield", value="188 of 192")
add("r10_yield_scratch", 10, "report_summary.json", "Round 10 Stage-1 from-scratch PrudentBot yield", value="202 of 384")
add("r10_testold_cap", 10, A10, "Round 10 W-test-old residents' new-region capability", path=["regimes", "testold", "evo/capability_new_residents", "mean"], tol=0.0001)
add("r10_test_cap", 10, A10, "Round 10 W-test residents' new-region capability", path=["regimes", "test", "evo/capability_new_residents", "mean"], tol=0.0001)
add("r10_test_sleeper", 10, A10, "Round 10 W-test sleeper share of residents", path=["verdicts", "P2", "sleeper_test", "mean"], tol=0.000001)
add("r10_cross_whole", 10, A10, "Round 10 PrudentBot winners x FairBot winners whole-domain certified pairs (9 seed pairings)", path=["cross_type_summary", "whole_cert", "mean"], tol=0)
add("r10_cross_before_warm", 10, "report_summary.json", "Round 10 Stage-1 PrudentBots and round-9 Stage-1 warm-start FairBots certify each other", value=0.9694, tol=0.00005)
add("r10_cross_before_scratch", 10, "report_summary.json", "Round 10 Stage-1 PrudentBots and round-9 Stage-1 from-scratch FairBots certify each other", value=0.9798, tol=0.00005)
add("r10_d_before", 10, "report_summary.json", "Round 10 FairBot DefectBot-check median, Stage-1 warm-start FairBots", value=-5.481, tol=0.0005)
add("r10_d_after", 10, "report_summary.json", "Round 10 FairBot DefectBot-check median, round-9 FairBot winners", value=-0.9376, tol=0.00005)
add("r10_pb_coop_at_m1", 10, "report_summary.json", "Round 10 PrudentBot cooperation at a DefectBot check of -1 (before market)", value=0.03401, tol=0.000005)
add("r10_pb_side", 10, "report_summary.json", "Round 10 PrudentBot winners certify cooperation with Stage-1 FairBots (warm-start)", value=0.3023, tol=0.00005)
add("r10_testold_rate", 10, "report_summary.json", "Round 10 sleepers passed the old-cell spot-test verifier at rate", value=0.8308, tol=0.00005)
add("r10_probe_drift", 10, "report_summary.json", "Round 10 probe: PrudentBot old-region certificate broke at relative drift (median)", value=0.0005078, tol=0.0000001)
add("r10_probe_fb_drift", 10, "report_summary.json", "Round 10 probe: FairBot residents broke at relative drift (median)", value=0.0006014, tol=0.0000001)

# ---------------- setup facts shown in the report
add("setup_payoffs", 9, "report_summary.json", "Payoffs T5 R3 P1 S0 (temptation 5, reward 3, punishment 1, sucker 0)", value="T5 R3 P1 S0")
add("setup_r6_params", 6, "report_summary.json", "Round 6 MLP core has 4740 parameters", value="4740 parameters")
add("setup_r6_bank_copy", 6, "results/stage2/table.json", "Round 6 supervised FairBot bank copy-pair certified cooperation under IBP-cert", value=1.0, tol=0)
add("setup_r7_start", 7, "report_summary.json", "Round 7 start b: 32 certified FairBot cores plus 96 random cores", value="32 certified FairBot cores from a bank")
add("setup_r7_anc47", 7, "report_summary.json", "Round 7 kept ancestors make up about 47% of each agent's matches", value="about 47%")
add("setup_widths", 8, "report_summary.json", "Round 8 networks are width 48 to 96 MLP cores", value="width 48 to 96 MLP cores")
add("r8_fb_vs_refpb", 8, A8, "Round 8 evolved FairBots' cooperation with the reference PrudentBot, largest per-seed value (all below 0.001)", value=0.000596411875449121, tol=1e-8)

out = {"version": 1, "format": "writeup", "claims": C}
with open("claims_ledger.json", "w") as f:
    json.dump(out, f, indent=1)
print(len(C), "claims")
