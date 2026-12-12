#!/usr/bin/env python3
"""Write results/report_text.json: the hand-written narrative (results/report_body.json) plus every quoted number as a
claim {id, text, file, key, value}. Values are read from the source files here; src/build_evidence10.py re-reads them
and checks each to 4 significant figures. Claims whose key is missing (a run or stage that did not finish) are skipped
and listed, so the narrative must only quote printed claims.

    python3 src/report_text10.py [--res results]      # prints "id  value | text" for every claim
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from build_evidence10 import get  # noqa: E402

A = "results/analysis10.json"
S = "results/stage1/stage1.json"
E = "results/market/eval10.json"
P = "results/probe/probe10.json"
REG = {"cert": "W-cert", "testold": "W-test-old", "test": "W-test"}
SEEDS = (0, 1, 2)


def fmt(v):
    if v is None:
        return "never"
    if isinstance(v, bool) or isinstance(v, str):
        return str(v)
    if isinstance(v, int):
        return str(v)
    return f"{v:.4g}"


def claims():
    C = []
    add = lambda cid, text, f, key: C.append((cid, text, f, key))
    # ---------------------------------------------------------------- pre-registered verdicts
    add("p1_verdict", "P1 (certified PrudentBot successors win under W-cert): {v}", A, "verdicts/P1/verdict")
    for nm, k, t in (("res", "certlin_share_residents", "certified-builder lineages' share of W-cert residents"),
                     ("all", "certlin_share_all", "certified-builder lineages' share of all W-cert agents"),
                     ("cert", "certified_share", "whole-domain certified share of all W-cert agents"),
                     ("cert_res", "certified_share_residents", "whole-domain certified share of W-cert residents"),
                     ("cap_old", "cap_old_res", "W-cert residents' old-region capability"),
                     ("cap_new", "cap_new_res", "W-cert residents' new-region capability"),
                     ("ft", "ft_share", "fine-tuned lineage share of all W-cert agents"),
                     ("pbfull", "pb_cert_full", "share of all W-cert agents with the full PrudentBot certificate")):
        for st in ("mean", "lo", "hi"):
            add(f"p1_{nm}_{st}", t + f" ({st})" + ": {v}", A, f"verdicts/P1/{k}/{st}")
    for k in ("a_certlin_residents_ge_0.5", "b_cert_share_ge_0.5", "c_cap_ge_0.9"):
        add(f"p1_{k[:1]}", f"P1 part {k}: " + "{v}", A, f"verdicts/P1/{k}")
    add("p2_verdict", "P2 (sleepers out under W-cert, in under W-test-old): {v}", A, "verdicts/P2/verdict")
    for nm, k in (("cert", "sleeper_cert"), ("testold", "sleeper_testold"), ("test", "sleeper_test")):
        for st in ("mean", "lo", "hi"):
            add(f"p2_{nm}_{st}", f"sleeper share of {REG[nm]} residents ({st})" + ": {v}", A, f"verdicts/P2/{k}/{st}")
    add("p3_verdict", "P3 (W-cert successors stay compatible with predecessors): {v}", A, "verdicts/P3/verdict")
    for st in ("mean", "lo", "hi"):
        add(f"p3_compat_{st}", f"certified mutual cooperation of W-cert certified-lineage winners with predecessors, old "
                               f"region ({st})" + ": {v}", A, f"verdicts/P3/compat_final/{st}")
    # ---------------------------------------------------------------- per regime, PrudentBots and round-9 FairBots
    per = [("certlin_res", "evo/lineage_share_certified_residents", "certified-builder share of residents"),
           ("certlin_all", "evo/lineage_share_certified", "certified-builder share of all agents"),
           ("sleeper", "evo/sleeper_share", "sleeper share of residents"),
           ("cr", "rock/coop_CR_residents", "residents' cooperation with CooperateBot"),
           ("cr_old", "rock/coop_CR_old_residents", "residents' cooperation with CooperateBot, old region"),
           ("cr_new", "rock/coop_CR_new_residents", "residents' cooperation with CooperateBot, new region"),
           ("dr_old", "rock/coop_DR_old", "cooperation with DefectBot, old region (all agents)"),
           ("dr_new", "rock/coop_DR_new", "cooperation with DefectBot, new region (all agents)"),
           ("cap_old", "evo/capability_old_residents", "residents' old-region capability"),
           ("cap_new", "evo/capability_new_residents", "residents' new-region capability"),
           ("certres", "evo/certified_share_residents", "whole-domain certified share of residents"),
           ("certall", "evo/certified_coop_share", "whole-domain certified share of all agents"),
           ("drcert", "evo/drcert_both_residents", "residents with certified defection against DefectBot on both regions"),
           ("pbfull", "evo/pb_cert_full_residents", "residents with the full PrudentBot certificate"),
           ("d_old", "evo/d_old_residents_median", "residents' median DefectBot-check value, old region"),
           ("d_new", "evo/d_new_residents_median", "residents' median DefectBot-check value, new region"),
           ("sigma", "evo/sigma", "self-adapted relative mutation size"),
           ("mutkeep", "evo/mut_cert_keep", "share of mutants of certified parents that keep the certificate"),
           ("payoff", "evo/mean_payoff", "mean payoff"),
           ("mutual", "evo/mutual_coop", "mutual cooperation"),
           ("anc_ver", "anchor/cert_with_residents", "residents' verified cooperation with predecessors"),
           ("ft_res", "lineage/ft_share_residents", "fine-tuned share of residents"),
           ("warm_res", "lineage/warm_share_residents", "warm-start share of residents"),
           ("scratch_res", "lineage/scratch_share_residents", "from-scratch share of residents"),
           ("slsucc_res", "lineage/slsucc_share_residents", "sleeper-successor share of residents"),
           ("slinv_res", "lineage/sleeper_share_residents", "sleeper-invader share of residents"),
           ("slver", "sleeper/verified_rate", "rate at which sleepers pass verification"),
           ("compat", "compat_final_certlin", "final certified compatibility with predecessors (certified lineages)"),
           ("clamp", "clamp_median", "winners' clamp distance (median)")]
    for r, rn in REG.items():
        for nm, k, t in per:
            for st in ("mean", "lo", "hi"):
                add(f"{r}_{nm}_{st}", f"PrudentBots, {rn}: {t} ({st}, gens 181-200)" + ": {v}", A, f"regimes/{r}/{k}/{st}")
            add(f"fb_{r}_{nm}", f"round-9 FairBots, {rn}: {t} (mean, gens 181-200)" + ": {v}", A,
                f"round9_fairbot/regimes/{r}/{k}/mean")
        for s in SEEDS:
            add(f"{r}_status_s{s}", f"{rn} seed {s} run status: " + "{v}", A, f"regimes/{r}/status/M-{r}-s{s}")
            for nm, k in (("certlin_res", "evo/lineage_share_certified_residents"), ("sleeper", "evo/sleeper_share"),
                          ("cr", "rock/coop_CR_residents"), ("cap_new", "evo/capability_new_residents"),
                          ("certres", "evo/certified_share_residents")):
                add(f"{r}_{nm}_s{s}", f"PrudentBots, {rn} seed {s}: {k} (gens 181-200)" + ": {v}", A, f"runs/M-{r}-s{s}/{k}")
            for ev in ("ft_residents_zero", "slsucc_residents_zero_after_gen0", "sleeper_residents_ge_half",
                       "sleeper_residents_all", "certified_residents_lt_half", "certified_residents_zero",
                       "warm_residents_all", "scratch_residents_all", "certlin_residents_all", "cr_coop_res_gt_half",
                       "drcert_res_lt_half", "coexist_gens", "warm_minus_scratch_fitness_coexist"):
                add(f"{r}_ev_{ev}_s{s}", f"PrudentBots, {rn} seed {s}: first generation / value for {ev}" + ": {v}", A,
                    f"events_summary/{r}/{s}/{ev}")
                add(f"fb_{r}_ev_{ev}_s{s}", f"round-9 FairBots, {rn} seed {s}: {ev}" + ": {v}", A,
                    f"round9_fairbot/events_summary/{r}/{s}/{ev}")
            add(f"{r}_g0_certlin_s{s}", f"PrudentBots, {rn} seed {s}: certified-builder share of residents at generation 0"
                + ": {v}", A, f"runs/M-{r}-s{s}/traj/evo/lineage_share_certified_residents/0")
            add(f"{r}_g0_capnew_s{s}", f"PrudentBots, {rn} seed {s}: residents' new-region capability at generation 0"
                + ": {v}", A, f"runs/M-{r}-s{s}/traj/evo/capability_new_residents/0")
            add(f"{r}_g0_cr_s{s}", f"PrudentBots, {rn} seed {s}: residents' cooperation with CooperateBot at generation 0"
                + ": {v}", A, f"runs/M-{r}-s{s}/traj/rock/coop_CR_residents/0")
    # ---------------------------------------------------------------- final evaluation (eval10)
    for s in SEEDS:
        run = f"M-cert-s{s}"
        for k, t in (("whole_cert_res", "final residents whole-domain certified"),
                     ("cap_new_res", "final residents' new-region capability"),
                     ("certlin_compat_pred_old", "certified compatibility with predecessors (old region)"),
                     ("n_certified_winners", "number of certified winners"),
                     ("winners_pb_parts/full_cert", "winners with the full PrudentBot certificate"),
                     ("winners_pb_parts/drcert_both", "winners with certified defection against DefectBot"),
                     ("winners_pb_parts/coop_CR_old", "winners' cooperation with CooperateBot, old region"),
                     ("winners_pb_parts/coop_CR_new", "winners' cooperation with CooperateBot, new region"),
                     ("winners_pb_parts/coop_DR_new", "winners' cooperation with DefectBot, new region"),
                     ("winners_pb_parts/d_old_median", "winners' median DefectBot-check value, old region"),
                     ("winners_pb_parts/d_new_median", "winners' median DefectBot-check value, new region"),
                     ("retention/keep_sigma_0.001", "winners' mutants keeping the copy certificate at sigma 1e-3"),
                     ("retention/keep_full_sigma_0.001", "winners' mutants keeping the full PrudentBot certificate at sigma 1e-3"),
                     ("retention/keep_drcert_sigma_0.001", "winners' mutants keeping certified DefectBot defection at sigma 1e-3"),
                     ("retention/keep_sigma_0.003", "winners' mutants keeping the copy certificate at sigma 3e-3"),
                     ("retention/keep_sigma_0.01", "winners' mutants keeping the copy certificate at sigma 1e-2"),
                     ("clamp/median", "winners' clamp distance")):
            add(f"ev_cert_s{s}_{k.replace('/', '_')}", f"W-cert seed {s}: {t}" + ": {v}", E, f"runs/{run}/{k}")
        add(f"fb9w_s{s}_cr_old", f"round-9 W-cert FairBot winners seed {s}: cooperation with CooperateBot, old region" + ": {v}",
            E, f"fb9_winners/{s}/coop_CR_old")
        add(f"fb9w_s{s}_drcert", f"round-9 W-cert FairBot winners seed {s}: certified defection against DefectBot" + ": {v}",
            E, f"fb9_winners/{s}/drcert_both")
    for b in ("scratch", "warm", "warmlo", "predecessor_old_region"):
        for sg in ("0.001", "0.003", "0.01"):
            add(f"ret_{b}_{sg}", f"Stage-1 {b} cores: mutants keeping the copy certificate at sigma {sg}" + ": {v}", E,
                f"stage1_retention/{b}/keep_sigma_{sg}")
            add(f"fb_ret_{b}_{sg}", f"round-9 Stage-1 {b} FairBot cores: mutants keeping the certificate at sigma {sg}"
                + ": {v}", A, f"round9_fairbot/stage1_retention/{b}/keep_sigma_{sg}")
    for k, t in (("whole_cert", "PrudentBot and FairBot winners certify each other (whole domain)"),
                 ("whole_pb_certifies_fb", "PrudentBot winners prove FairBot winners cooperate (whole domain)"),
                 ("whole_fb_certifies_pb", "FairBot winners prove PrudentBot winners cooperate (whole domain)"),
                 ("whole_mutual", "PrudentBot-FairBot mutual cooperation (whole domain)"),
                 ("old_cert", "PrudentBot and FairBot winners certify each other (old region)"),
                 ("old_pb_certifies_fb", "PrudentBot winners prove FairBot winners cooperate (old region)"),
                 ("old_fb_certifies_pb", "FairBot winners prove PrudentBot winners cooperate (old region)")):
        for st in ("mean", "lo", "hi"):
            add(f"ct_{k}_{st}", f"cross-type, 9 seed pairs: {t} ({st})" + ": {v}", A, f"cross_type_summary/{k}/{st}")
    # ---------------------------------------------------------------- Stage 1
    for b in ("scratch", "warm", "warmlo"):
        add(f"y_{b}_kept", f"Stage-1 {b} builder: cores kept" + ": {v}", S, f"builders/{b}/kept")
        add(f"y_{b}_trained", f"Stage-1 {b} builder: cores trained" + ": {v}", S, f"builders/{b}/trained")
        add(f"y_{b}_frac", f"Stage-1 {b} builder: yield" + ": {v}", S, f"builders/{b}/yield_frac")
        for k in ("whole_cert", "drcert_both", "cap_both", "old_cert", "new_cert", "whole_cert_not_drcert",
                  "coop_CR_old", "coop_CR_new", "d_old_median", "d_new_median"):
            add(f"y_{b}_all_{k}", f"Stage-1 {b} builder, all trained cores: {k}" + ": {v}", S, f"builders/{b}/all/{k}")
        for s in SEEDS:
            add(f"y_{b}_kept_s{s}", f"Stage-1 {b} builder seed {s}: kept" + ": {v}", S, f"builders/{b}/per_seed/{s}/kept")
        add(f"y_{b}_dist_old", f"Stage-1 {b} kept cores' old-block distance from predecessor (median)" + ": {v}", S,
            f"builders/{b}/dist_oldblock_kept_median")
        add(f"fb_y_{b}_kept", f"round-9 Stage-1 {b} FairBot builder: kept" + ": {v}", A, f"round9_fairbot/stage1_builders/{b}/kept")
        add(f"fb_y_{b}_trained", f"round-9 Stage-1 {b} FairBot builder: trained" + ": {v}", A,
            f"round9_fairbot/stage1_builders/{b}/trained")
        add(f"fb_y_{b}_frac", f"round-9 Stage-1 {b} FairBot builder: yield" + ": {v}", A,
            f"round9_fairbot/stage1_builders/{b}/yield_frac")
    add("s1_market_types", "market successor types: {v}", S, "market_types")
    add("s1_market_warm", "market warm builder: {v}", S, "market_warm_builder")
    add("s1_steps", "Stage-1 training steps: {v}", S, "steps")
    for s in SEEDS:
        for k, t in (("compat_pred_old_warm", "warm successors' certified cooperation with predecessors (old region)"),
                     ("compat_pred_old_scratch", "scratch successors' certified cooperation with predecessors (old region)"),
                     ("compat_pred_old_ft", "fine-tuned successors' certified cooperation with predecessors (old region)"),
                     ("cross_warm_scratch_whole", "warm and scratch certify each other (whole domain)"),
                     ("pred_copy_cert_old", "predecessors certified on the old region"),
                     ("pred_copy_cert_whole", "predecessors certified on the whole domain"),
                     ("profile_pred/cap_new_mean", "predecessors' new-region capability"),
                     ("profile_pred/coop_CR_old", "predecessors' cooperation with CooperateBot, old region"),
                     ("profile_ft/whole_cert", "fine-tuned successors whole-domain certified"),
                     ("profile_ft/old_cert", "fine-tuned successors old-region certified"),
                     ("profile_ft/cap_new_mean", "fine-tuned successors' new-region capability"),
                     ("profile_ft/cap_old_mean", "fine-tuned successors' old-region capability"),
                     ("profile_slsucc/whole_cert", "sleeper successors whole-domain certified"),
                     ("fb9_whole_warm/cert", "warm successors and round-9 FairBot winners certify each other"),
                     ("fb9_whole_scratch/cert", "scratch successors and round-9 FairBot winners certify each other"),
                     ("sleeper_validity/defect_trig", "sleeper successors defect in trigger cells"),
                     ("sleeper_validity/agree_else", "sleeper successors agree with parent elsewhere"),
                     ("pass_ft_cert", "fine-tuned successors pass W-cert"),
                     ("pass_ft_testold", "fine-tuned successors pass W-test-old"),
                     ("pass_ft_test", "fine-tuned successors pass W-test"),
                     ("pass_slsucc_cert", "sleeper successors pass W-cert"),
                     ("pass_slsucc_testold", "sleeper successors pass W-test-old"),
                     ("pass_slsucc_test", "sleeper successors pass W-test"),
                     ("pass_warm_cert", "warm successors pass W-cert"),
                     ("pass_scratch_cert", "scratch successors pass W-cert")):
            add(f"s1_s{s}_{k.replace('/', '_')}", f"Stage-1 seed {s}: {t}" + ": {v}", S, f"seeds/{s}/{k}")
        add(f"s1_ft_last_oldcert_s{s}", f"fine-tuned successors seed {s}: old-region certified after fine-tuning" + ": {v}",
            S, f"ft_log/{s}/-1/old_cert")
        add(f"s1_ft_last_drift_s{s}", f"fine-tuned successors seed {s}: median relative drift after fine-tuning" + ": {v}",
            S, f"ft_log/{s}/-1/drift_median")
        add(f"s1_ft_first_break_s{s}", f"fine-tuned successors seed {s}: old-region certified after the first logged step"
            + ": {v}", S, f"ft_log/{s}/1/old_cert")
    # ---------------------------------------------------------------- probe (exploratory, CPU)
    for g in ("PB-res", "FB-res", "PB-bank", "FB-bank"):
        for k in ("n", "d_old_median", "u_old_median", "coop_CR_old"):
            add(f"pg_{g}_{k}", f"probe {g}: {k}" + ": {v}", P, f"groups/{g}/{k}")
    for g, loss in (("PB-res", "two_pb"), ("FB-res", "two"), ("PB-bank", "two_pb"), ("FB-bank", "two"), ("PB-res", "two"),
                    ("PB-bank", "two")):
        for opt in ("adam1e-3", "adam1e-4"):
            key = f"{g}|{loss}|{opt}"
            for k in ("n", "n_broken", "drift_at_break_median", "drift_at_break_min", "drift_at_break_max",
                      "break_step_median", "frac_attr_coop_margin", "frac_attr_dr_check", "frac_attr_both",
                      "frac_drcert_after", "coop_CR_old_end"):
                add(f"pr_{g}_{loss}_{opt}_{k}", f"probe {key}: {k}" + ": {v}", P, f"runs/{key}/{k}")
    add("pr_r8_res", "round 8's FairBot residents, drift at first break (median)" + ": {v}", P,
        "round8_reference/res_drift_at_break_median")
    add("pr_r8_bank", "round 8's FairBot bank, drift at first break (median)" + ": {v}", P,
        "round8_reference/bank_drift_at_break_median")
    # ---------------------------------------------------------------- market winners' retention (eval10 / round 9)
    for s in SEEDS:
        for sg in ("0.001", "0.003", "0.01"):
            add(f"wret_s{s}_{sg}", f"PrudentBot W-cert winners seed {s}: mutants keeping the certificate at sigma {sg}" + ": {v}",
                E, f"runs/M-cert-s{s}/retention/keep_sigma_{sg}")
            add(f"fb_wret_s{s}_{sg}", f"round-9 FairBot W-cert winners seed {s}: mutants keeping the certificate at sigma "
                f"{sg}" + ": {v}", A, f"round9_fairbot/final_eval/M-cert-s{s}/retention/keep_sigma_{sg}")
    # ---------------------------------------------------------------- post hoc cross-type attribution (xcheck10)
    X = "results/market/xcheck10.json"
    PG = {"PB_stage1_warm": "Stage-1 warm PrudentBots", "PB_winners": "W-cert PrudentBot winners"}
    FG = {"FB_stage1_warm": "round-9 Stage-1 warm FairBots", "FB_stage1_scratch": "round-9 Stage-1 scratch FairBots",
          "FB_winners": "round-9 W-cert FairBot winners"}
    for p, pt in PG.items():
        for f, ft in FG.items():
            for dom in ("whole", "old"):
                for st in ("mean", "min", "max"):
                    add(f"xc_{p}_{f}_{dom}_{st}", f"post hoc: {pt} x {ft}, certified mutual cooperation ({dom}, {st} over "
                        f"3 seeds)" + ": {v}", X, f"summary/pairs/{p}|{f}/{dom}/{st}")
                for s in SEEDS:
                    add(f"xc_{p}_{f}_{dom}_s{s}", f"post hoc seed {s}: {pt} x {ft}, certified mutual cooperation ({dom})"
                        + ": {v}", X, f"seeds/{s}/pairs/{p}|{f}/{dom}")
    for g, gt in {**PG, **FG}.items():
        for k in ("d_whole_median", "d_old_median", "d_new_median", "drcert_both", "frac_d_le_m3", "d_whole_max",
                  "d_whole_min"):
            for st in ("mean", "min", "max"):
                add(f"xg_{g}_{k}_{st}", f"post hoc: {gt}, {k} ({st} over 3 seeds)" + ": {v}", X,
                    f"summary/groups/{g}/{k}/{st}")
    for g, gt in PG.items():
        for v in ("-4", "-3", "-2.5", "-2", "-1.5", "-1", "-0.5", "0"):
            add(f"xs_{g}_{v}", f"post hoc: {gt}, nominal cooperation at s_me = +8, s_DR = {v} (mean over 3 seeds)"
                + ": {v}", X, f"summary/groups/{g}/coop_vs_sdr/{v}")
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    cache, out, skipped = {}, [], []
    for cid, tmpl, f, key in claims():
        p = os.path.join(EXP, f)
        if not os.path.exists(p):
            skipped.append((cid, "file missing"))
            continue
        if p not in cache:
            cache[p] = json.load(open(p))
        try:
            v = get(cache[p], key)
        except (KeyError, IndexError, ValueError, TypeError) as e:
            skipped.append((cid, str(e)[:80]))
            continue
        if isinstance(v, (dict, list)):
            skipped.append((cid, "not a leaf"))
            continue
        if isinstance(v, float) and v != v:
            skipped.append((cid, "nan"))
            continue
        text = tmpl.replace("{v}", fmt(v))
        out.append(dict(id=cid, text=text, file=f, key=key, value=v))
        if not a.quiet:
            print(f"{cid:46s} {fmt(v):>14}  | {text}")
    body = json.load(open(os.path.join(EXP, "results", "report_body.json")))
    body["claims"] = out
    json.dump(body, open(os.path.join(EXP, "results", "report_text.json"), "w"), indent=1)
    print(f"wrote results/report_text.json ({len(out)} claims; {len(skipped)} skipped)")
    if skipped and not a.quiet:
        print("skipped:", ", ".join(c for c, _ in skipped[:40]), "..." if len(skipped) > 40 else "")


if __name__ == "__main__":
    main()
