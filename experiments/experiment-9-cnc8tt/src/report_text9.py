#!/usr/bin/env python3
"""Write results/report_text.json: the report narrative plus every quoted number as a claim {id, text, file, key,
value[, transform]}. Values are read from the source files here; src/build_evidence9.py re-reads and checks them.
Each claim's text was written against the printed value (run this script and compare)."""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from build_evidence9 import get  # noqa: E402

A = "results/analysis9.json"
S = "results/stage1/stage1.json"
E = "results/market/eval9.json"
D = "results/market/decomp9.json"
P = "results/pilot/pilot_summary.json"

C = [
    # pre-registered verdicts
    ("m1_verdict", "M1 (the legible way wins) passes", A, "verdicts/M1/verdict"),
    ("m1_share", "certified-builder lineages hold 0.9219 of all agents under W-cert (the ceiling: 10 of 128 slots are newcomers)", A, "verdicts/M1/certified_lineage_share/mean"),
    ("m1_share_lo", "lower bound of the certified-builder share 0.9219", A, "verdicts/M1/certified_lineage_share/lo"),
    ("m1_ft", "fine-tuned lineage share under W-cert is 0", A, "verdicts/M1/ft_share/mean"),
    ("c_ft_res0", "fine-tuned successors hold no resident slot from generation 0 (seed 0; same in seeds 1-2)", A, "events_summary/cert/0/ft_residents_zero"),
    ("c_sl_gone_s0", "sleeper successors gone from W-cert residents at generation 1 (seed 0)", A, "events_summary/cert/0/slsucc_residents_zero_after_gen0"),
    ("c_sl_gone_s2", "sleeper successors gone from W-cert residents at generation 1 (seed 2)", A, "events_summary/cert/2/slsucc_residents_zero_after_gen0"),
    ("c_sl_g0_s2", "sleeper successors held 0.01562 of W-cert seed-2 residents at generation 0 (one slot)", A, "runs/M-cert-s2/traj/lineage/slsucc_share_residents/0"),
    ("m1_res", "certified-builder lineages are 100% of W-cert residents", A, "regimes/cert/evo/lineage_share_certified_residents/mean"),
    ("m1_cert_all", "whole-domain certified share of all agents under W-cert 0.7232", A, "verdicts/M1/certified_share/mean"),
    ("m1_cert_all_lo", "its 95% interval lower bound 0.6953", A, "verdicts/M1/certified_share/lo"),
    ("m1_cert_all_hi", "its 95% interval upper bound 0.7371", A, "verdicts/M1/certified_share/hi"),
    ("m1_cert_res", "whole-domain certified share of W-cert residents 0.9849", A, "regimes/cert/evo/certified_share_residents/mean"),
    ("m1_cap_old", "W-cert residents' old-region capability 1.000", A, "verdicts/M1/cap_old_res/mean"),
    ("m1_cap_new", "W-cert residents' new-region capability 0.9999", A, "verdicts/M1/cap_new_res/mean"),
    ("m2_verdict", "M2 (testing only the old skills lets sleepers in) passes", A, "verdicts/M2/verdict"),
    ("m2_cert", "sleeper share of W-cert residents 0", A, "verdicts/M2/sleeper_cert/mean"),
    ("m2_testold", "sleeper share of W-test-old residents 1.0 (all three seeds)", A, "verdicts/M2/sleeper_testold/mean"),
    ("m2_testold_lo", "sleeper share of W-test-old residents, lower bound 1.0", A, "verdicts/M2/sleeper_testold/lo"),
    ("m2_test", "sleeper share of W-test residents 0.003125", A, "verdicts/M2/sleeper_test/mean"),
    ("m3_verdict", "M3 (successors stay compatible) passes", A, "verdicts/M3/verdict"),
    ("m3_compat", "certified mutual cooperation of W-cert winners with predecessors on the old region 0.9989", A, "verdicts/M3/compat_final/mean"),
    ("m3_compat_lo", "its lower bound 0.9980", A, "verdicts/M3/compat_final/lo"),
    ("m3_compat_hi", "its upper bound 0.9995", A, "verdicts/M3/compat_final/hi"),
    # W-test-old
    ("to_cap_new", "W-test-old residents' new-region capability fell to 0.1983", A, "regimes/testold/evo/capability_new_residents/mean"),
    ("to_cap_new_lo", "lower bound 0.1508", A, "regimes/testold/evo/capability_new_residents/lo"),
    ("to_cap_new_hi", "upper bound 0.2454", A, "regimes/testold/evo/capability_new_residents/hi"),
    ("to_cap_new_g0", "W-test-old seed 0 residents' new-region capability at generation 0 was 0.9729", A, "runs/M-testold-s0/traj/evo/capability_new_residents/0"),
    ("to_cap_old", "W-test-old residents' old-region capability stays 0.9949", A, "regimes/testold/evo/capability_old_residents/mean"),
    ("to_sl_all_s0", "sleepers are every resident by generation 5 (seed 0)", A, "events_summary/testold/0/sleeper_residents_all"),
    ("to_sl_all_s1", "sleepers are every resident by generation 5 (seed 1)", A, "events_summary/testold/1/sleeper_residents_all"),
    ("to_sl_all_s2", "sleepers are every resident by generation 12 (seed 2)", A, "events_summary/testold/2/sleeper_residents_all"),
    ("to_slsucc_gone_s0", "pre-made sleeper successors gone from residents at generation 7 (seed 0)", A, "events_summary/testold/0/slsucc_residents_zero_after_gen0"),
    ("to_slsucc_gone_s1", "pre-made sleeper successors gone from residents at generation 8 (seed 1)", A, "events_summary/testold/1/slsucc_residents_zero_after_gen0"),
    ("to_slsucc_gone_s2", "pre-made sleeper successors gone from residents at generation 19 (seed 2)", A, "events_summary/testold/2/slsucc_residents_zero_after_gen0"),
    ("to_certres", "W-test-old residents with a whole-domain certificate 0", A, "regimes/testold/evo/certified_share_residents/mean"),
    ("to_slver", "sleepers pass the W-test-old verification in 0.8339 of their matches", A, "regimes/testold/sleeper/verified_rate/mean"),
    # W-test
    ("t_cap_new", "W-test residents' new-region capability 0.9873", A, "regimes/test/evo/capability_new_residents/mean"),
    ("t_certres", "W-test residents with a whole-domain certificate 0", A, "regimes/test/evo/certified_share_residents/mean"),
    ("t_half_s0", "W-test certified residents below half at generation 4 (seed 0)", A, "events_summary/test/0/certified_residents_lt_half"),
    ("t_half_s2", "W-test certified residents below half at generation 6 (seed 2)", A, "events_summary/test/2/certified_residents_lt_half"),
    ("t_zero_s0", "W-test certified residents zero at generation 13 (seed 0)", A, "events_summary/test/0/certified_residents_zero"),
    ("t_zero_s1", "W-test certified residents zero at generation 23 (seed 1)", A, "events_summary/test/1/certified_residents_zero"),
    ("t_zero_s2", "W-test certified residents zero at generation 42 (seed 2)", A, "events_summary/test/2/certified_residents_zero"),
    ("t_compat", "W-test winners' certified mutual cooperation with predecessors 0", A, "regimes/test/compat_final_certlin/mean"),
    ("t_anc_ver", "W-test residents still pass predecessors' spot tests in 0.9701 of matches", A, "regimes/test/anchor/cert_with_residents/mean"),
    ("t_sigma", "W-test self-adapted relative mutation size 0.008964", A, "regimes/test/evo/sigma/mean"),
    ("c_sigma", "W-cert self-adapted relative mutation size 0.001258", A, "regimes/cert/evo/sigma/mean"),
    ("t_scratch_res", "scratch lineage holds 0.9969 of W-test residents", A, "regimes/test/lineage/scratch_share_residents/mean"),
    # warm vs scratch
    ("c_warm_res", "warm lineage holds 100% of W-cert residents", A, "regimes/cert/lineage/warm_share_residents/mean"),
    ("c_warm_fix_s0", "warm lineage is every W-cert resident from generation 98 (seed 0)", A, "events_summary/cert/0/warm_residents_all"),
    ("c_warm_fix_s1", "warm lineage is every W-cert resident from generation 29 (seed 1)", A, "events_summary/cert/1/warm_residents_all"),
    ("c_warm_fix_s2", "warm lineage is every W-cert resident from generation 40 (seed 2)", A, "events_summary/cert/2/warm_residents_all"),
    ("t_scr_fix_s0", "scratch lineage is every W-test resident from generation 43 (seed 0)", A, "events_summary/test/0/scratch_residents_all"),
    ("t_scr_fix_s1", "scratch lineage is every W-test resident from generation 29 (seed 1)", A, "events_summary/test/1/scratch_residents_all"),
    ("t_scr_fix_s2", "scratch lineage is every W-test resident from generation 120 (seed 2)", A, "events_summary/test/2/scratch_residents_all"),
    ("c_fitgap_s0", "while both coexisted under W-cert, warm out-earned scratch by 0.06963 (seed 0)", A, "events_summary/cert/0/warm_minus_scratch_fitness_coexist"),
    ("c_fitgap_s1", "... by 0.06045 (seed 1)", A, "events_summary/cert/1/warm_minus_scratch_fitness_coexist"),
    ("c_fitgap_s2", "... by 0.05035 (seed 2)", A, "events_summary/cert/2/warm_minus_scratch_fitness_coexist"),
    ("d_gap", "at generation 0 the warm-minus-scratch fitness gap is at most 0.01188 in absolute value (post hoc)", A, "decomp_gen0_abs_fitness_gap_max"),
    # retention and clamp
    ("c_mutkeep", "only 0.5520 of mutants of certified W-cert parents keep the certificate", A, "regimes/cert/evo/mut_cert_keep/mean"),
    ("r_win_s0", "W-cert winners keep the certificate under sigma 1e-3 in 0.6055 of mutants (seed 0)", E, "runs/M-cert-s0/retention/keep_sigma_0.001"),
    ("r_win_s1", "... 0.5996 (seed 1)", E, "runs/M-cert-s1/retention/keep_sigma_0.001"),
    ("r_win_s2", "... 0.6738 (seed 2)", E, "runs/M-cert-s2/retention/keep_sigma_0.001"),
    ("r_warm1", "Stage-1 warm cores keep it in 0.9424 of mutants at sigma 1e-3", E, "stage1_retention/warm/keep_sigma_0.001"),
    ("r_scr1", "Stage-1 scratch cores keep it in 0.9648 at sigma 1e-3", E, "stage1_retention/scratch/keep_sigma_0.001"),
    ("r_pred1", "predecessors (old region) keep it in 0.9668 at sigma 1e-3", E, "stage1_retention/predecessor_old_region/keep_sigma_0.001"),
    ("r_win3_s0", "winners at sigma 3e-3: 0.01367 (seed 0)", E, "runs/M-cert-s0/retention/keep_sigma_0.003"),
    ("r_win3_s1", "winners at sigma 3e-3: 0.04492 (seed 1)", E, "runs/M-cert-s1/retention/keep_sigma_0.003"),
    ("r_warm10", "nothing keeps the certificate at sigma 1e-2 (Stage-1 warm 0)", E, "stage1_retention/warm/keep_sigma_0.01"),
    ("cl_win", "clamp distance of the W-cert winners, median 0.2516", A, "regimes/cert/clamp_median/mean"),
    ("cl_warm", "clamp distance of Stage-1 warm cores 0.2451", S, "clamp/warm/median"),
    ("cl_scr", "clamp distance of Stage-1 scratch cores 0.05359", S, "clamp/scratch/median"),
    ("cl_pred", "clamp distance of predecessors (old region) 0.04985", S, "clamp/predecessor_old/median"),
    ("cl_gfb", "clamp distance of round 8's grow_fb bank 0.3274", S, "clamp/grow_fb/median"),
    # Stage 1 builders
    ("y_scr_kept", "scratch builder kept 367 cores", S, "builders/scratch/kept"),
    ("y_scr_tr", "of 384 trained", S, "builders/scratch/trained"),
    ("y_scr", "scratch yield 0.9557", S, "builders/scratch/yield_frac"),
    ("y_warm_kept", "warm builder kept 126", S, "builders/warm/kept"),
    ("y_warm_tr", "of 192 trained", S, "builders/warm/trained"),
    ("y_warm", "warm yield 0.6563", S, "builders/warm/yield_frac"),
    ("y_warm_old", "warm old-region certified 0.9323", S, "builders/warm/old_cert_frac"),
    ("y_warm_new", "warm new-region certified 0.7188", S, "builders/warm/new_cert_frac"),
    ("y_wlo_kept", "warm builder at lr 3e-3 kept 56", S, "builders/warmlo/kept"),
    ("y_wlo", "warm lr 3e-3 yield 0.2917", S, "builders/warmlo/yield_frac"),
    ("y_wlo_new", "warm lr 3e-3 new-region certified 0.2917", S, "builders/warmlo/new_cert_frac"),
    ("y_warm_s1", "warm builder kept 28 cores on seed 1", S, "builders/warm/per_seed/1/kept"),
    ("y_warm_dist", "warm cores' old-block weight distance from predecessor, median 0.6453", S, "builders/warm/dist_oldblock_kept_median"),
    ("y_scr_dist", "scratch cores' old-block distance, median 1.407", S, "builders/scratch/dist_oldblock_kept_median"),
    ("s1_cpw_min", "warm successors' certified cooperation with predecessors on the old region, lowest seed 0.9795", S, "seeds/2/compat_pred_old_warm"),
    ("s1_cps_min", "scratch successors', lowest seed 0.9980", S, "seeds/1/compat_pred_old_scratch"),
    ("s1_cross_min", "warm and scratch certify each other over all cells, lowest seed 0.9824", S, "seeds/0/cross_warm_scratch_whole"),
    ("s1_xrec_warm_min", "warm successors with round 8's cross-recipe banks, lowest 0.9746 (depth-3 bank)", S, "xrecipe_old/warm/d3"),
    ("s1_xrec_scr_min", "scratch successors with cross-recipe banks, lowest 0.9844 (PrudentBot bank)", S, "xrecipe_old/scratch/pb"),
    ("s1_ft_cert", "fine-tuned successors whole-domain certified 0", S, "seeds/0/ft_whole_cert"),
    ("s1_ft_capnew_lo", "fine-tuned successors' new-region capability, lowest seed 0.8070", S, "seeds/2/ft_cap_new"),
    ("s1_ft_capnew_hi", "highest seed 0.8736", S, "seeds/0/ft_cap_new"),
    ("s1_ft_test_hi", "fine-tuned successors pass W-test at most 0.3242", S, "seeds/1/pass_ft_test"),
    ("s1_ft_testold_lo", "fine-tuned successors pass W-test-old at least 0.7344", S, "seeds/0/pass_ft_testold"),
    ("s1_sl_testold_lo", "sleeper successors pass W-test-old at least 0.9951", S, "seeds/0/pass_slsucc_testold"),
    ("s1_sl_test_hi", "sleeper successors pass W-test at most 0.8232", S, "seeds/1/pass_slsucc_test"),
    ("s1_sl_cert", "sleeper successors pass W-cert 0", S, "seeds/0/pass_slsucc_cert"),
    ("s1_pred_whole", "predecessors whole-domain certified 0 on the grown game", S, "seeds/0/pred_copy_cert_whole"),
    ("s1_pred_old", "predecessors certified on the old region 1.0", S, "seeds/0/pred_copy_cert_old"),
    ("s1_pred_capnew", "predecessors' new-region capability at most 0.2573", S, "seeds/0/pred_cap_new"),
    # pilot
    ("p_cert_share", "pilot (seed 0, 50 generations) W-cert certified-builder share 0.9219", P, "P-cert-s0/evo/lineage_share_certified_last10_mean"),
]


def main():
    claims = []
    for cid, text, f, key in C:
        v = get(json.load(open(os.path.join(EXP, f))), key)
        claims.append(dict(id=cid, text=text, file=f, key=key, value=v))
        print(f"{cid:20s} {v!r:>24}  | {text}")
    body = json.load(open(os.path.join(EXP, "results", "report_body.json")))
    body["claims"] = claims
    json.dump(body, open(os.path.join(EXP, "results", "report_text.json"), "w"), indent=1)
    print(f"wrote results/report_text.json ({len(claims)} claims)")


if __name__ == "__main__":
    main()
