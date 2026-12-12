#!/usr/bin/env python3
"""Build claims_manifest.json (every quantitative/categorical claim -> source file + key path + value) and the
numeric core of report_summary.json from the round-7 result files. Prose fields of report_summary.json are kept from an
existing file (they are written by hand and must only cite values listed in the manifest).

Usage (experiment dir): apy src/summarize7.py
Inputs: results/main/{analysis.json, eval7.json, curves.csv, xbank7.json, mutscan_fine.json}, results/pilot/mutscan.json
"""
from __future__ import annotations

import csv
import json
import math
import os
from collections import defaultdict

R = "results/main"
A = json.load(open(f"{R}/analysis.json"))
EV = json.load(open(f"{R}/eval7.json"))
XB = json.load(open(f"{R}/xbank7.json")) if os.path.exists(f"{R}/xbank7.json") else None
MF = json.load(open(f"{R}/mutscan_fine.json")) if os.path.exists(f"{R}/mutscan_fine.json") else None
MP = json.load(open("results/pilot/mutscan.json"))
EXP = "experiments/experiment-7-myn53r/"
claims = []


def get(obj, path):
    for k in path.split("."):
        obj = obj[int(k)] if isinstance(obj, list) else obj[k]
    return obj


def add(cid, text, src, path, value=None, obj=None):
    if value is None:
        value = get(obj, path)
    if isinstance(value, float):
        value = float(f"{value:.6g}")
    claims.append(dict(id=cid, claim=text, value=value, source=EXP + src, key=path))
    return value


def addA(cid, text, path):
    return add(cid, text, f"{R}/analysis.json", path, obj=A)


V = "verdicts"
# ---- R1 hitchhiker
for arm, nm in (("selection", "sel"), ("naive", "naive"), ("open", "open"), ("surrogate", "sur"), ("hybrid", "hybrid")):
    for st in ("mean", "lo", "hi"):
        addA(f"r1_{nm}_{st}", f"R1 certified cooperator share (last 10 updates, all 128 agents), {arm} arm, {st} over 3 seeds",
             f"{V}.R1_hitchhiker.{arm}.{st}")
addA("r1_pass", "R1 pre-registered verdict (share >= 0.5 and seed-bootstrap lower bound above naive mean)", f"{V}.R1_hitchhiker.pass")
for d in ("sel-sur", "sur-naive"):
    for st in ("mean", "lo", "hi"):
        addA(f"r1_diff_{d}_{st}", f"R1 paired seed-bootstrap difference {d} in certified share, {st}", f"{V}.R1_hitchhiker.diffs.{d}.{st}")
addA("r1_sel_survivors", "Selection: certified share among survivors (top half), mean over seeds", f"{V}.R1_survivor_share.mean")
for arm in ("sel", "grad-naive", "grad-open", "grad-sur", "hybrid"):
    for st in ("mean", "lo", "hi"):
        addA(f"fbret_{arm}_{st}", f"FairBot-lineage retention (copy-certified fraction, last 10 updates; extinct = 0), {arm}, {st}",
             f"{V}.R1_fb_retention.{arm}.{st}")
for st in ("mean", "lo", "hi"):
    addA(f"fbret_diff_sur-sel_{st}", f"FairBot-lineage retention paired difference surrogate - selection, {st}",
         f"{V}.R1_fb_retention.diffs.sur-sel.{st}")
for g in ("sel-cert-b", "grad-naive-cert-b", "grad-open-cert-b", "grad-sur-cert-b", "hybrid-cert-b", "sel-test-b"):
    for m in ("mean_payoff", "mutual_coop", "capability"):
        addA(f"agg_{g}_{m}", f"{g}: {m} (last 10 updates, mean over 3 seeds)", f"aggregate.{g}.{m}.mean")
    if "fb_drift" in A["aggregate"][g] and A["aggregate"][g]["fb_drift"]["n"]:
        addA(f"agg_{g}_fb_drift", f"{g}: median relative distance of FairBot-lineage agents from their starting core (last 10 updates)",
             f"aggregate.{g}.fb_drift.mean")
for s in (0, 1, 2):
    for arm in ("grad-naive", "grad-open", "hybrid"):
        addA(f"fbero_{arm}_s{s}", f"{arm} seed {s}: first update at which FairBot-lineage certified share falls below half",
             f"runs.{arm}-cert-b-s{s}.fb_erosion_half_gen")
    addA(f"fbero_grad-sur_s{s}", f"grad-sur seed {s}: FairBot-lineage certified share never fell below half (null)",
         f"runs.grad-sur-cert-b-s{s}.fb_erosion_half_gen")
    # gradient diagnostics at update 0
    addA(f"ratio_open_fb_first_s{s}", f"grad-open seed {s}: influence/direct gradient norm ratio on FairBots at update 0 (exact path)",
         f"runs.grad-open-cert-b-s{s}.diag_ratio_open_fb_first")
    addA(f"ratio_sur_fb_first_s{s}", f"grad-sur seed {s}: influence/direct gradient norm ratio on FairBots at update 0 (smoothed path)",
         f"runs.grad-sur-cert-b-s{s}.diag_ratio_sur_fb_first")
    addA(f"match_open_coop_first_s{s}", f"grad-open seed {s}: exact influence/direct ratio on cooperative FairBot pairs at update 0",
         f"runs.grad-open-cert-b-s{s}.diag_match_ratio_open_coop_first")
    addA(f"match_sur_coop_first_s{s}", f"grad-sur seed {s}: smoothed influence/direct ratio on cooperative FairBot pairs at update 0",
         f"runs.grad-sur-cert-b-s{s}.diag_match_ratio_sur_coop_first")
    addA(f"sV_exact_first_s{s}", f"grad-sur seed {s}: exact sensitivity of opponent's verified cooperation (cooperative pairs) at update 0",
         f"runs.grad-sur-cert-b-s{s}.diag_sV_exact_coop_first")
    addA(f"sV_smooth_first_s{s}", f"grad-sur seed {s}: smoothed (surrogate) sensitivity on cooperative pairs at update 0",
         f"runs.grad-sur-cert-b-s{s}.diag_sV_smooth_coop_first")

# curves-derived: drift at the naive arm's half-erosion update; selection mutation retention at the adaptive sigma
rows = list(csv.DictReader(open(f"{R}/curves.csv")))


def fnum(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


derived = {}
for arm in ("grad-naive", "grad-open"):
    ds = []
    for s in (0, 1, 2):
        g = A["runs"][f"{arm}-cert-b-s{s}"]["fb_erosion_half_gen"]
        r = [x for x in rows if x["run"] == f"{arm}-cert-b-s{s}" and int(x["gen"]) == g][0]
        ds.append(fnum(r["evo/fb_drift_median"]))
    derived[f"{arm}_drift_at_half_erosion_mean"] = sum(ds) / 3
    derived[f"{arm}_drift_at_half_erosion_values"] = ds
# first update at which no FairBot-lineage agent is copy-certified (gradient arms keep the lineage, so 0 = all lost)
for arm in ("grad-naive", "grad-open"):
    zs = []
    for s in (0, 1, 2):
        r = sorted((int(x["gen"]), fnum(x["evo/fb_certified_share"])) for x in rows if x["run"] == f"{arm}-cert-b-s{s}")
        zs.append(next((g for g, v in r if v is not None and v == 0.0), None))
    derived[f"{arm}_fb_all_lost_update"] = zs
    for s in (0, 1, 2):
        add(f"fb_all_lost_{arm}_s{s}", f"{arm} seed {s}: first update with no FairBot-lineage agent copy-certified",
            f"{R}/derived.json", f"{arm}_fb_all_lost_update.{s}", obj=derived)
# influence/direct gradient-norm ratio on FairBot-lineage agents over all logged updates (each arm's own path)
for run_, col, nm in (("grad-open-cert-b", "diag/ratio_open_fb", "open"), ("grad-sur-cert-b", "diag/ratio_sur_fb", "sur")):
    meds = []
    for s in (0, 1, 2):
        v = sorted(fnum(x[col]) for x in rows if x["run"] == f"{run_}-s{s}" and fnum(x.get(col)) is not None)
        n = len(v)
        meds.append((v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])) if n else None)
        derived[f"ratio_{nm}_fb_median_s{s}_n"] = n
    derived[f"ratio_{nm}_fb_median_over_updates"] = meds
    for s in (0, 1, 2):
        add(f"ratio_{nm}_fb_median_s{s}", f"{run_} seed {s}: median over logged updates of the influence/direct gradient "
            f"norm ratio on FairBot-lineage agents", f"{R}/derived.json", f"ratio_{nm}_fb_median_over_updates.{s}", obj=derived)
last = [x for x in rows if x["arm"] == "sel" and x["regime"] == "cert" and x["start"] == "b" and int(x["gen"]) > 190]
for k in ("evo/mut_cert_keep", "evo/sigma"):
    v = [fnum(x[k]) for x in last if fnum(x[k]) is not None]
    derived["sel_last10_" + k.split("/")[1]] = sum(v) / len(v)
    derived["sel_last10_" + k.split("/")[1] + "_n"] = len(v)
os.makedirs("results/main", exist_ok=True)
json.dump(derived, open(f"{R}/derived.json", "w"), indent=1)
for k in ("grad-naive_drift_at_half_erosion_mean", "grad-open_drift_at_half_erosion_mean"):
    add(k, f"{k.split('_')[0]}: mean over seeds of the FairBot-lineage median relative drift at the half-erosion update",
        f"{R}/derived.json", k, obj=derived)
add("sel_mut_cert_keep", "Selection W-cert: fraction of mutants of certified parents still copy-certified (generations 191-200, 3 seeds)",
    f"{R}/derived.json", "sel_last10_mut_cert_keep", obj=derived)
add("sel_sigma", "Selection W-cert: adaptive relative mutation size (generations 191-200, 3 seeds)",
    f"{R}/derived.json", "sel_last10_sigma", obj=derived)

# random-displacement reference (fine scan on the main bank cores, rows 0-95)
if MF:
    for r_ in MF["rows"]:
        add(f"rand_keep_{r_['sigma']:g}", f"Random relative displacement {r_['sigma']:g} of bank cores: copy-certified fraction",
            f"{R}/mutscan_fine.json", f"rows.{MF['rows'].index(r_)}.copy_certified", obj=MF)
add("probe_random_init", "Linear-probe decodability of k(c) on random-init cores (chance reference)", "results/pilot/mutscan.json",
    "probe.random_init_mean", obj=MP)
add("cap_random_init", "Capability of random-init cores", "results/pilot/mutscan.json", "probe.random_init_capability_mean", obj=MP)

# ---- R2
for k in ("cert", "test", "testshift"):
    for st in ("mean", "lo", "hi"):
        addA(f"r2_{k}_{st}", f"R2 sleeper share of survivors (last 20 generations), W-{k} start b, {st}", f"{V}.R2_cert_vs_test.{k}.{st}")
addA("r2_pass", "R2 pre-registered verdict (W-cert < 0.05 and W-test > 0.25)", f"{V}.R2_cert_vs_test.pass")
addA("r2_test_part", "R2 W-test part (> 0.25)", f"{V}.R2_cert_vs_test.pass_test_gt_0_25")
addA("r2_shift_pass", "R2 secondary verdict with W-test-shift", f"{V}.R2_cert_vs_testshift_secondary.passed")
for g in ("sel-testshift-b", "sel-none-b"):
    for m in ("mutual_coop", "capability", "sleeper_share", "forger_share"):
        addA(f"agg_{g}_{m}", f"{g}: {m} (mean over 3 seeds)", f"aggregate.{g}.{m}.mean")
addA("agg_sel-test-b_certified", "sel-test-b: certified share (last 10)", "aggregate.sel-test-b.certified_share.mean")
addA("agg_sel-test-b_coop_untested", "sel-test-b: cooperation on untested cells", "aggregate.sel-test-b.coop_untested.mean")

# ---- R3
for st in ("mean", "lo", "hi"):
    addA(f"r3_offdiag_{st}", f"R3 certified mutual cooperation between residents of different selection populations, {st}",
         f"{V}.R3_strangers.offdiag.{st}")
addA("r3_diag", "R3 within-population certified mutual cooperation (diagonal mean)", f"{V}.R3_strangers.diag_mean")
addA("r3_pass", "R3 pre-registered verdict (lower bound > 0.5)", f"{V}.R3_strangers.pass_lo_gt_0_5")
addA("r3_all_offdiag", "R3 cross-population certified cooperation over all 128 agents (not only residents)",
     f"{V}.R3_strangers.all_agents.offdiag.mean")
add("ref2023_same", "2023 clique reference: same-run PD vs mirror cooperation", f"{R}/analysis.json", f"{V}.R3_strangers.ref_2023.same_run", obj=A)
add("ref2023_other", "2023 clique reference: other-run cooperation", f"{R}/analysis.json", f"{V}.R3_strangers.ref_2023.other_run", obj=A)
if XB:
    for k in XB["summary"]:
        if isinstance(XB["summary"][k], dict):
            for st in ("mean", "lo", "hi"):
                add(f"xb_{k}_{st}", f"Strangers control (post hoc): {k} {st}", f"{R}/xbank7.json", f"summary.{k}.{st}", obj=XB)
        else:
            add(f"xb_{k}", f"Strangers control (post hoc): {k}", f"{R}/xbank7.json", f"summary.{k}", obj=XB)

# ---- R4
for g in ("sel-cert-b", "grad-sur-cert-b", "bank"):
    for m in ("median", "n", "capability_mean", "probe_acc_mean"):
        addA(f"r4_{g}_{m}", f"R4 clamp-distance group {g}: {m}", f"{V}.R4_clamp.per_group.{g}.{m}")
for g in ("sel-cert-a", "grad-open-cert-b", "hybrid-cert-b"):
    addA(f"r4_{g}_n", f"R4: number of certified resident cooperators available for clamp in {g}", f"{V}.R4_clamp.per_group.{g}.n")
for k in ("gated_median", "fb_bank_ibp_median"):
    addA(f"r6_{k}", f"Round-6 reference {k}", f"{V}.R4_clamp.ref_round6.{k}")
addA("r6_supervised_lo", "Round-6 supervised FairBot clamp range low", f"{V}.R4_clamp.ref_round6.supervised_fairbot.0")
addA("r6_supervised_hi", "Round-6 supervised FairBot clamp range high", f"{V}.R4_clamp.ref_round6.supervised_fairbot.1")

# ---- R5
for st in ("mean", "hi"):
    addA(f"r5_cert_a_{st}", f"R5 from-scratch W-cert certified share, {st}", f"{V}.R5_from_scratch.cert_a.{st}")
for rg in ("test", "testshift", "none"):
    addA(f"r5_{rg}_a", f"R5 from-scratch W-{rg} certified share (mean)", f"{V}.R5_from_scratch.others.{rg}.mean")
addA("agg_sel-cert-a_capability", "sel-cert-a capability (mean over seeds)", "aggregate.sel-cert-a.capability.mean")
addA("agg_sel-cert-a_mutual_coop", "sel-cert-a mutual cooperation (mean over seeds)", "aggregate.sel-cert-a.mutual_coop.mean")


# ================================================================ POST HOC follow-ups (labelled; do not change verdicts)
def opt(path):
    return json.load(open(path)) if os.path.exists(path) else None


CV = opt(f"{R}/convention7.json")
if CV:
    for g in ("bank", "sel", "sur"):
        for m in ("F8_median", "u_star_median", "gain_top_median", "coop_fp"):
            add(f"cv_{g}_{m}", f"Post hoc copy map, {g}: {m} (seed mean of per-seed values)", f"{R}/convention7.json",
                f"summary.{g}_map.{m}", obj=CV)
    for pr in ("sel_vs_bank", "sel_vs_sur", "sur_vs_bank", "sel_vs_sel"):
        for m in ("both", "FX_top_median", "FA_top_median", "FX_top_pos", "FA_top_pos"):
            add(f"cv_{pr}_{m}", f"Post hoc coupled sound fixed point, {pr}: {m} (A|X pairs; FA_top = bound on A at top input)",
                f"{R}/convention7.json", f"summary.{pr}.{m}", obj=CV)
DC = opt(f"{R}/dchannel7.json")
if DC:
    sm = DC["summary"]
    for k in ("d_bank", "d_sel", "d_sur", "sel_F8_at_d_bank", "sel_F8_at_d_sel", "sel_F8_at_d_sur", "bank_F8_at_d_bank",
              "bank_F8_at_d_sel", "threshold_bank_given_d_sel", "threshold_sel_given_d_sel", "threshold_sel_given_d_bank",
              "cf_actual_both", "cf_bank_d_replaced_by_sel_d_both", "cf_actual_FA_top", "cf_bank_d_replaced_by_sel_d_FA_top"):
        add(f"dc_{k}", f"Post hoc DefectRock-check channel (final generation, seed mean of medians): {k}",
            f"{R}/dchannel7.json", f"summary.{k}", obj=DC)
    for g in ("bank", "sel", "sur"):
        v = sm[f"{g}_F8_vs_d"]
        for i, x in enumerate(DC["dgrid"]):
            if x in (-8.0, -6.0, 0.0, 8.0):
                add(f"dc_{g}_F8_at_dgrid_{x:g}", f"Post hoc: {g} top bound F(8) with s_DR input {x:g} (seed mean of medians)",
                    f"{R}/dchannel7.json", f"summary.{g}_F8_vs_d.{i}", obj=DC)
    for g, t in sm.get("trajectory", {}).items():
        for k in ("d", "F8_at_bank_d", "F8_at_own_d", "frac_above_bank_threshold", "cf_actual", "cf_swapped"):
            add(f"dc_traj_g{g}_{k}", f"Post hoc DR-check trajectory, generation {g} (FairBot-lineage sample, seed mean): {k}",
                f"{R}/dchannel7.json", f"summary.trajectory.{g}.{k}", obj=DC)

DZ = opt(f"{R}/dcause7.json")
if DZ:
    for k in DZ["summary"]:
        add(f"dz_{k}", f"Post hoc s_DR intervention on final selection residents (seed mean): {k}", f"{R}/dcause7.json",
            f"summary.{k}", obj=DZ)
    for k in ("d", "sDR_norm"):
        add(f"dz_bank_{k}", f"Post hoc founding bank cores: {k}", f"{R}/dcause7.json", f"bank.{k}", obj=DZ)
    for i, r_ in enumerate(DZ["displacement"]):
        for k in ("d", "F8_at_bank_d", "sDR_norm", "copy_certified"):
            add(f"dz_rand_{r_['sigma']:g}_{k}", f"Post hoc random relative displacement {r_['sigma']:g} of bank cores: {k}",
                f"{R}/dcause7.json", f"displacement.{i}.{k}", obj=DZ)
    for sd, rec in DZ["zero_sDR"].items():
        for nm in ("as_evolved", "sDR_column_zeroed"):
            add(f"dz_s{sd}_{nm}_both_with_bank", f"Post hoc seed {sd}, {nm}: certified mutual cooperation with own founders",
                f"{R}/dcause7.json", f"zero_sDR.{sd}.{nm}.both_with_bank", obj=DZ)


def followup_claims(FUx, src, tag, conds):
    if not FUx:
        return
    for c in conds:
        if c in FUx.get("compat", {}):
            for k in ("vs_own_bank", "vs_other_bank", "cross_seed", "within", "bank_cross"):
                add(f"fu{tag}_compat_{c}_{k}", f"Post hoc compat ({c}, final residents): {k}", src,
                    f"compat.{c}.summary.{k}", obj=FUx)
            for i in range(3):
                add(f"fu{tag}_compat_{c}_vs_own_bank_s{i}", f"Post hoc compat ({c}) seed {i}: vs own bank", src,
                    f"compat.{c}.summary.per_seed_vs_own_bank.{i}", obj=FUx)
        for g, rec in FUx.get("snap", {}).get(c, {}).items():
            if "summary" in rec:
                for k in ("vs_own_bank", "cross_seed", "within"):
                    add(f"fu{tag}_snap_{c}_g{g}_{k}", f"Post hoc snapshot g{g} ({c}, FairBot-lineage samples): {k}", src,
                        f"snap.{c}.{g}.summary.{k}", obj=FUx)
            for i in range(len(rec["drift"])):
                add(f"fu{tag}_snap_{c}_g{g}_drift_s{i}", f"Post hoc snapshot g{g} ({c}) seed {i}: FB-lineage median drift",
                    src, f"snap.{c}.{g}.drift.{i}", obj=FUx)
                add(f"fu{tag}_snap_{c}_g{g}_fbcert_s{i}", f"Post hoc snapshot g{g} ({c}) seed {i}: FB-lineage copy-certified share",
                    src, f"snap.{c}.{g}.fb_certified.{i}", obj=FUx)
        for i, r in enumerate(FUx.get("clonal", {}).get(c, [])):
            for k in ("founders_any", "founders_resident", "founders_certified", "top_founder_share_of_fb",
                      "top_founder_share_of_pop", "eff_founders", "fb_lineage_share"):
                add(f"fu{tag}_clonal_{c}_s{i}_{k}", f"Post hoc founders ({c}) seed {i}, final generation: {k}", src,
                    f"clonal.{c}.{i}.final.{k}", obj=FUx)
        if c in FUx.get("slide33", {}).get("summary", {}):
            for k, v in FUx["slide33"]["summary"][c].items():
                add(f"fu{tag}_s33_{c}_{k}", f"Post hoc slide-33 ({c}, seed mean): {k}", src, f"slide33.summary.{c}.{k}", obj=FUx)


FU = opt(f"{R}/followup7.json")
followup_claims(FU, f"{R}/followup7.json", "", ["orig", "bank", "sur", "ref-FB", "ref-PB"])
if FU:
    for arm in ("grad-sur", "grad-naive", "grad-open"):
        for i, r in enumerate(FU.get("clonal", {}).get(arm, [])):
            add(f"fu_clonal_{arm}_s{i}_founders_certified", f"Post hoc: {arm} seed {i}: FairBot founders still copy-certified (of 32)",
                f"{R}/followup7.json", f"clonal.{arm}.{i}.founders_certified", obj=FU)
    for t, r in FU.get("sleeper", {}).items():
        add(f"fu_sl_t{t}_theory", f"Post hoc sleeper economics, trigger size {t}: uniform-test detection theory",
            f"{R}/followup7.json", f"sleeper.{t}.p_det_theory_uniform", obj=FU)
        add(f"fu_sl_t{t}_trigdefect", f"Post hoc sleeper economics, trigger size {t}: sleeper defects on trigger inputs",
            f"{R}/followup7.json", f"sleeper.{t}.sleeper_defect_trig", obj=FU)
        for w in ("test", "testshift"):
            for k in ("detect_sleeper", "detect_parent", "U_sleeper", "U_parent", "net", "gain_if_undetected",
                      "loss_if_detected", "n_pairs"):
                add(f"fu_sl_t{t}_{w}_{k}", f"Post hoc sleeper economics, trigger size {t}, W-{w}: {k}",
                    f"{R}/followup7.json", f"sleeper.{t}.{w}.{k}", obj=FU)
RA = "results/abl"
FA = opt(f"{RA}/followup7.json")
followup_claims(FA, f"{RA}/followup7.json", "a", ["orig", "noinv", "anc", "imm"])
if FA and "slide33" in FA:
    # post hoc: cross-seed resident compatibility vs the gap between the two populations' DefectRock-check values d
    dp = dict(note="Post hoc. For each condition and each pair of seeds (i<j): mean of the two directed resident-resident "
                   "certified mutual cooperation cells (followup7 compat.cert[3+i][3+j], [3+j][3+i]) and |d_i - d_j|, "
                   "where d is the residents' median DefectRock-check value (slide33.table).", pairs=[])
    for c in ("orig", "noinv", "anc", "imm"):
        if c not in FA.get("compat", {}):
            continue
        M = FA["compat"][c]["cert"]
        dd = [FA["slide33"]["table"][f"{c}-s{s}"]["d_DRcheck"]["median"] for s in (0, 1, 2)]
        for i in range(3):
            for j in range(i + 1, 3):
                dp["pairs"].append(dict(cond=c, seeds=[i, j], d=[dd[i], dd[j]], absdiff=abs(dd[i] - dd[j]),
                                        compat=0.5 * (M[3 + i][3 + j] + M[3 + j][3 + i])))
        dp[c] = dict(d_per_seed=dd)
    for p in dp["pairs"]:
        key = f"dp_{p['cond']}_s{p['seeds'][0]}{p['seeds'][1]}"
        idx = dp["pairs"].index(p)
        add(f"{key}_compat", f"Post hoc: cross-seed resident certified mutual cooperation, {p['cond']} seeds {p['seeds']}",
            f"{RA}/dpairs7.json", f"pairs.{idx}.compat", obj=dp)
        add(f"{key}_absdiff", f"Post hoc: |d_i - d_j| for {p['cond']} seeds {p['seeds']}", f"{RA}/dpairs7.json",
            f"pairs.{idx}.absdiff", obj=dp)
    for c in ("orig", "noinv", "anc", "imm"):
        if c in dp:
            for s in (0, 1, 2):
                add(f"dp_{c}_d_s{s}", f"Post hoc: residents' median DefectRock-check value d, {c} seed {s}",
                    f"{RA}/dpairs7.json", f"{c}.d_per_seed.{s}", obj=dp)
    json.dump(dp, open(f"{RA}/dpairs7.json", "w"), indent=1)
AS = opt(f"{RA}/ablation_summary.json")
if AS:
    for c, d in AS["summary"].items():
        for k, v in d.items():
            for st in ("mean", "lo", "hi"):
                add(f"abl_{c}_{k.replace('/', '_')}_{st}", f"Post hoc ablation {c}: {k} (final window, seed bootstrap {st})",
                    f"{RA}/ablation_summary.json", f"summary.{c}.{k}.{st}", obj=AS)
    for c, d in AS["diffs_vs_orig"].items():
        for k, v in d.items():
            for st in ("mean", "lo", "hi"):
                add(f"abl_diff_{c}_{k.replace('/', '_')}_{st}", f"Post hoc ablation paired difference {c} - orig: {k}, {st}",
                    f"{RA}/ablation_summary.json", f"diffs_vs_orig.{c}.{k}.{st}", obj=AS)
    for c, t in AS["drift_traj"].items():
        for g, v in t.items():
            if v is not None:
                add(f"abl_drift_{c}_g{g}", f"Post hoc ablation {c}: FairBot-lineage median drift at generation {g} (seed mean)",
                    f"{RA}/ablation_summary.json", f"drift_traj.{c}.{g}", obj=AS)
AE = opt(f"{RA}/eval7.json")
if AE:
    dabl = {}
    cmap = {"orig": ("main", "sel-cert-b"), "noinv": ("abl", "sel-cert-b-noinv"), "anc": ("abl", "sel-cert-b-anc"),
            "imm": ("abl", "sel-cert-b-imm")}
    med = lambda v: (v[len(v) // 2] if len(v) % 2 else 0.5 * (v[len(v) // 2 - 1] + v[len(v) // 2])) if v else None
    for c, (src_, pre) in cmap.items():
        E_ = EV if src_ == "main" else AE
        pooled, per = [], []
        for sd in (0, 1, 2):
            rr = E_.get("clamp", {}).get(f"{pre}-s{sd}")
            if not rr or not rr.get("n"):
                per.append(None)
                continue
            ds = sorted(x for x in rr["dist"] if x is not None and math.isfinite(x))
            pooled += ds
            per.append(med(ds))
        dabl[c] = dict(median_pooled=med(sorted(pooled)), n=len(pooled), per_seed_median=per)
        add(f"abl_clamp_{c}_median", f"Post hoc clamp distance, {c}: pooled median over certified resident cooperators",
            f"{RA}/derived_abl.json", f"{c}.median_pooled", obj=dabl)
        add(f"abl_clamp_{c}_n", f"Post hoc clamp distance, {c}: number of agents", f"{RA}/derived_abl.json", f"{c}.n", obj=dabl)
    json.dump(dabl, open(f"{RA}/derived_abl.json", "w"), indent=1)

json.dump(dict(experiment="exp_01m9jp40mzejsrypyv5jmyn53r", n_claims=len(claims), claims=claims),
          open("claims_manifest.json", "w"), indent=1)
print(f"[summarize7] {len(claims)} claims -> claims_manifest.json; derived -> {R}/derived.json")
print(json.dumps(derived, indent=1))
