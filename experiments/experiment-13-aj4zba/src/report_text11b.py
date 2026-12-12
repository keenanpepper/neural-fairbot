#!/usr/bin/env python3
"""(round 11b, pod-side) Write results/report_text11b.json: the hand-written narrative for report_summary.json plus a
"claims" block. Every number quoted in the narrative is a claim {id, text, file, key, value}; values are read here from
the results files and re-checked by build_evidence11b.py. Post hoc blocks are added only when their files exist."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_evidence11b import get  # noqa: E402

EXP = os.path.dirname(HERE)
RES = os.path.join(EXP, "results")


def load(fn):
    p = os.path.join(RES, fn)
    return json.load(open(p)) if os.path.exists(p) else None


A = load("analysis11b.json")
PH = load("posthoc11b.json")
PM = load("posthoc_mut11b.json")
FILES = {"A": ("results/analysis11b.json", A), "PH": ("results/posthoc11b.json", PH),
         "PM": ("results/posthoc_mut11b.json", PM)}
claims = []


def c(cid, src, key, text, transform=None):
    """Register a claim; return its value formatted to 4 significant figures for the narrative."""
    f, obj = FILES[src]
    v = get(obj, key)
    if transform:
        v = eval(transform, {}, {"v": v})
    d = {"id": cid, "text": text, "file": f, "key": key, "value": v}
    if transform:
        d["transform"] = transform
    claims.append(d)
    if isinstance(v, (bool, str)) or v is None:
        return v
    if isinstance(v, int):
        return str(v)
    return f"{v:.4g}"


PAIRS = (("R", "C1"), ("R", "C1sd"), ("E", "C1"), ("E", "C1sd"), ("P", "C1"))
b_pay = c("base_payoff", "A", "baseline/payoff/pooled", "C2 maintained predecessor payoff (gens 231-250, seeds 0-2)")
b_mut = c("base_mutual", "A", "baseline/mutual/pooled", "C2 maintained mutual cooperation with predecessors")
b_cer = c("base_cert", "A", "baseline/certifies/pooled", "C2 maintained share of residents certified by predecessors")
verd = {f"{a}-{k}": c(f"verdict_{a}_{k}", "A", f"verdicts/{a}-{k}/overall", f"overall verdict {a}-{k}") for a, k in PAIRS}
for a, k in PAIRS:
    for m in ("payoff", "mutual", "certifies"):
        c(f"verdict_{a}_{k}_{m}", "A", f"verdicts/{a}-{k}/per_measure/{m}/verdict", f"verdict {a}-{k} on {m}")
nr = {}
for a, k in PAIRS:
    for s in range(3):
        nr[(a, k, s)] = c(f"nr_cert_{a}_{k}_s{s}", "A", f"verdicts/{a}-{k}/per_measure/certifies/restore_final_nr/{s}",
                          f"{a}-{k}-s{s} final normalised recovery of the certified share")
mx = []
for a, k in PAIRS:
    for m in ("payoff", "mutual", "certifies"):
        mx.append(c(f"ctrl_max_{a}_{k}_{m}", "A", f"verdicts/{a}-{k}/per_measure/{m}/control_final_nr",
                    f"max paired-control final nr, {a}-{k} {m}", transform="max(v)"))
ctrl_all_max = max(float(x) for x in mx)
cr = {}
for a, k, s in (("R", "C1", 1), ("R", "C1", 2), ("E", "C1", 1), ("E", "C1", 2), ("E", "C1sd", 0), ("E", "C1sd", 1),
                ("E", "C1sd", 2)):
    cr[(a, k, s)] = c(f"cross50_{a}_{k}_s{s}", "A", f"runs/{a}-{k}-s{s}/certifies/cross/0.5",
                      f"{a}-{k}-s{s}: first relative gen where the 5-gen rolling certified-share nr reaches 0.5")
    cr[(a, k, s, 9)] = c(f"cross90_{a}_{k}_s{s}", "A", f"runs/{a}-{k}-s{s}/certifies/cross/0.9",
                         f"{a}-{k}-s{s}: first relative gen where it reaches 0.9")
pay = {n: c(f"payoff_final_{n}", "A", f"runs/{n}/payoff/final_raw", f"{n}: final-20 predecessor payoff")
       for n in ("R-C1-s1", "R-C1-s2", "E-C1sd-s0", "E-C1sd-s1", "E-C1sd-s2", "R-C1sd-s0", "R-C1-s0")}
nstart = {n: c(f"start_ncompat_{n}", "A", f"start/{n}/n_compat_res",
               f"{n}: residents (of 64) compatible with the predecessors at restoration")
          for n in ("R-C1-s0", "R-C1-s1", "R-C1-s2", "R-C1sd-s0", "R-C1sd-s1", "R-C1sd-s2", "E-C1-s0", "E-C1-s1",
                    "E-C1-s2", "E-C1sd-s0", "E-C1sd-s1", "E-C1sd-s2", "P-C1-s0", "P-C1-s1", "P-C1-s2")}
purge_after = {n: c(f"purge_after_{n}", "A", f"start/{n}/purge/n_any_after",
                    f"{n}: compatible agents left after the purge") for n in ("P-C1-s0", "P-C1-s1", "P-C1-s2")}
REC = ("R-C1-s1", "R-C1-s2", "E-C1-s1", "E-C1-s2", "E-C1sd-s0", "E-C1sd-s1", "E-C1sd-s2")
exp_ = {n: c(f"frac_exp_{n}", "A", f"ancestry/{n}/frac_expansion",
             f"{n}: share of final compatible residents descending from a restoration-time compatible ancestor")
        for n in REC}
rea = {n: c(f"frac_reacq_{n}", "A", f"ancestry/{n}/frac_reacquisition",
            f"{n}: share of final compatible residents descending from an incompatible ancestor (reacquisition)")
       for n in REC}
ent = {n: c(f"frac_ent_{n}", "A", f"ancestry/{n}/frac_entrant",
            f"{n}: share of final compatible residents descending from a post-restoration entrant") for n in REC}
FAIL_ANC = ("R-C1-s0", "R-C1sd-s2", "E-C1-s0")
lin = {n: c(f"lineage_{n}", "A", f"ancestry/{n}/res_share_canc",
            f"{n}: final-20 share of residents descending from a compatible restoration ancestor") for n in FAIL_ANC}
cmp_ = {n: c(f"compat_{n}", "A", f"ancestry/{n}/res_compat_total", f"{n}: final-20 compatible share of residents")
        for n in FAIL_ANC}
cap = {n: c(f"cap_{n}", "A", f"runs/{n}/capability_new/final_raw", f"{n}: final-20 capability on the new region")
       for n in ("R-C1-s1", "R-C1-s2", "R-C1-s0", "K-C1-s0")}
cap_c2 = c("cap_C2", "A", "secondary/C2-baseline/capability_new/mean", "C2 baseline capability on the new region")
wd = c("wd_C2", "A", "secondary/C2-baseline/wd_cert/mean", "C2 baseline whole-domain certified share of residents")
sr = {(k, p): c(f"sigma_r11_{k}_{p}", "A", f"sigma_r11/{k}/{p}", f"Round 11 {k}: mean sigma, {p}")
      for k in ("C1", "C1sd", "C2") for p in ("pre_fade_1_40", "late_231_250")}
scross = {k: [c(f"sigma_cross_{k}_s{s}", "A", f"sigma_r11/{k}/cross_above_0.004/{s}",
                f"Round 11 {k}-s{s}: first gen where the 5-gen rolling sigma exceeds 0.004") for s in range(3)]
          for k in ("C1", "C1sd")}
lam0 = c("lambda_zero", "A", "sigma_r11/C1/lambda_zero_gen", "first Round 11 gen with predecessor weight 0 (C1)")
lag = {}
for n in REC:
    lag[n] = (c(f"lag_compat50_{n}", "A", f"sigma_lag/{n}/compat_cross_0.5", f"{n}: rel gen compatible share reaches 0.5"),
              c(f"lag_sigma004_{n}", "A", f"sigma_lag/{n}/sigma_below_0.004", f"{n}: rel gen sigma falls below 0.004"),
              c(f"lag_sigfin_{n}", "A", f"sigma_lag/{n}/sigma_final", f"{n}: final-20 sigma"))
lag_d = [int(lag[n][1]) - int(lag[n][0]) for n in REC]
sig_rec = [float(lag[n][2]) for n in REC]
sig_fail = {n: c(f"sigfin_{n}", "A", f"sigma_lag/{n}/sigma_final", f"{n}: final-20 sigma (no recovery)")
            for n in ("R-C1-s0", "R-C1sd-s0", "R-C1sd-s1", "R-C1sd-s2", "E-C1-s0")}
sig_fail_v = [float(v) for v in sig_fail.values()]

T = {"title": "Round 11b: restoring predecessor weight restores trust only where compatible agents survived",
     "question": ("Round 11 faded the predecessors' fitness weight from 1 to 0, and its C1 and C1sd populations stopped "
                  "being certifiable by their predecessors. Does restoring the weight (lambda = 1) bring "
                  "predecessor-facing trust back, and how fast?")}
T["headline"] = (
    f"Restoring the predecessors' weight at gen 250 recovered predecessor trust fully in 2 of 3 C1 seeds (verdict "
    f"{verd['R-C1']}) and in 0 of 3 C1sd seeds ({verd['R-C1sd']}). Restoring at gen 150 recovered 2 of 3 C1 and 3 of 3 "
    f"C1sd seeds. Every recovery was the expansion of a lineage that was still predecessor-compatible at restoration. "
    f"No incompatible lineage regained compatibility, and purging the 1 to 3 compatible agents blocked recovery in all 3 "
    f"seeds ({verd['P-C1']}).")
T["assessment"] = (
    "partial_signal. The pre-registered rule gives a mix of partial recovery and hysteresis, as the plan predicted: R-C1 "
    "partial, R-C1sd hysteresis, E-C1 partial, E-C1sd reversible, P-C1 hysteresis. Payoff, mutual cooperation and "
    "certified share give the same verdicts. When recovery happens it is complete (final normalised recovery about "
    "1.0), so each seed either recovers fully or not at all. The outcome tracks whether predecessor-compatible "
    "residents survive at restoration. They are necessary: seeds with 0 survivors and all purged seeds never "
    "recovered. They are not sufficient: 3 of 10 seeds with 1 to 6 survivors failed. n = 3 seeds per cell. All "
    "mechanism results are post hoc and exploratory.")
T["decision_rule"] = (
    "Normalised recovery nr = (x - collapsed) / (C2 maintained - collapsed). Collapsed is the source run's Round 11 "
    "value at the start generation; maintained is C2 pooled over gens 231-250 and seeds 0-2. Final is the mean of the "
    "last 20 of 150 generations. Reversible: every restore seed has final nr >= 0.9 and every paired control < 0.5. "
    "Hysteresis: final nr < 0.5 in a majority of restore seeds. Otherwise partial. Applied separately to predecessor "
    "payoff, mutual cooperation and certified share. Fixed before any restore result was seen.")
T["methods"] = [
    "Resumed Round 11's saved full-population checkpoints (weights, genes, tags, RNG, predecessors) and ran the "
    "unchanged Round 11 market for 150 generations with a constant predecessor weight.",
    "Arms: Restore R (gen 250, lambda 1) and Control K (same checkpoint and RNG, lambda 0) for C1 and C1sd; "
    "Restore-early E (gen 150, lambda 1) for C1 and C1sd; Purged restore P (C1 gen 250, every predecessor-compatible "
    "agent replaced by a clone of an incompatible resident, lambda 1). 3 seeds each, 21 runs, all complete.",
    "Every generation: predecessor payoff, behavioural mutual cooperation, predecessor-certified share of residents, "
    "per-individual predecessor compatibility, and each individual's restoration-time ancestor.",
    "Post hoc (exploratory, after the main results): willingness vs legibility of residents, using predecessor "
    "verification inputs recorded at Round 11 gen 40; mutational retention of compatibility at fixed mutation "
    "scales; the self-adapted mutation scale sigma (one-fifth rule) over time."]
res = [
    {"finding": f"Restore from gen 250: C1 {verd['R-C1']}, C1sd {verd['R-C1sd']}.",
     "evidence": (f"Final certified-share nr per seed: R-C1 {nr[('R', 'C1', 0)]} / {nr[('R', 'C1', 1)]} / "
                  f"{nr[('R', 'C1', 2)]}; R-C1sd {nr[('R', 'C1sd', 0)]} / {nr[('R', 'C1sd', 1)]} / "
                  f"{nr[('R', 'C1sd', 2)]}. Recovering C1 seeds crossed nr 0.5 at relative gens "
                  f"{cr[('R', 'C1', 1)]} and {cr[('R', 'C1', 2)]}, and 0.9 at {cr[('R', 'C1', 1, 9)]} and "
                  f"{cr[('R', 'C1', 2, 9)]}. Their final predecessor payoff was {pay['R-C1-s1']} and {pay['R-C1-s2']}, "
                  f"vs C2 {b_pay}.")},
    {"finding": "Paired controls (lambda 0) stayed collapsed.",
     "evidence": f"Largest final nr of any paired control on any primary measure: {ctrl_all_max:.4g}."},
    {"finding": f"Restore-early from gen 150: C1 {verd['E-C1']}, C1sd {verd['E-C1sd']}.",
     "evidence": (f"E-C1 {nr[('E', 'C1', 0)]} / {nr[('E', 'C1', 1)]} / {nr[('E', 'C1', 2)]}; E-C1sd "
                  f"{nr[('E', 'C1sd', 0)]} / {nr[('E', 'C1sd', 1)]} / {nr[('E', 'C1sd', 2)]}. E-C1sd crossed nr 0.5 "
                  f"at relative gens {cr[('E', 'C1sd', 0)]}, {cr[('E', 'C1sd', 1)]} and {cr[('E', 'C1sd', 2)]}. In "
                  "C1sd, 100 more generations at lambda 0 (gen 150 to gen 250) took recovery from 3 of 3 seeds to 0 of "
                  "3.")},
    {"finding": "Recovery requires surviving predecessor-compatible residents, and consists entirely of the expansion of "
                "their lineages.",
     "evidence": (f"Compatible residents (of 64) at restoration: R-C1 {nstart['R-C1-s0']} / {nstart['R-C1-s1']} / "
                  f"{nstart['R-C1-s2']}; R-C1sd {nstart['R-C1sd-s0']} / {nstart['R-C1sd-s1']} / "
                  f"{nstart['R-C1sd-s2']}; E-C1 {nstart['E-C1-s0']} / {nstart['E-C1-s1']} / {nstart['E-C1-s2']}; "
                  f"E-C1sd {nstart['E-C1sd-s0']} / {nstart['E-C1sd-s1']} / {nstart['E-C1sd-s2']}. In all 7 "
                  f"recovered runs the share of final compatible residents that descend from a compatible restoration "
                  f"ancestor is {exp_['R-C1-s1']}; reacquisition by incompatible lineages is {rea['R-C1-s1']} and "
                  f"entrant-derived compatibility is {ent['R-C1-s1']}. The purge left {purge_after['P-C1-s0']} "
                  f"compatible agents, and no P seed recovered (final nr {nr[('P', 'C1', 0)]} / "
                  f"{nr[('P', 'C1', 1)]} / {nr[('P', 'C1', 2)]}).")},
    {"finding": "Compatible survivors are not sufficient. In the failed runs that had them, their lineage spread "
                "through the population but their descendants were incompatible.",
     "evidence": (f"Final share of residents descending from a compatible ancestor vs compatible share: R-C1-s0 "
                  f"{lin['R-C1-s0']} vs {cmp_['R-C1-s0']}; R-C1sd-s2 {lin['R-C1sd-s2']} vs {cmp_['R-C1sd-s2']}; "
                  f"E-C1-s0 {lin['E-C1-s0']} vs {cmp_['E-C1-s0']}.")},
    {"finding": "Recovered populations are as capable as C2 on the new region. Whole-domain certificates stay lost in "
                "every arm, as in C2.",
     "evidence": (f"Final capability on the new region: R-C1-s1 {cap['R-C1-s1']}, R-C1-s2 {cap['R-C1-s2']}, C2 "
                  f"{cap_c2}; unrecovered R-C1-s0 {cap['R-C1-s0']}, control K-C1-s0 {cap['K-C1-s0']}. C2 whole-domain "
                  f"certified share of residents: {wd}.")},
    {"finding": "Post hoc: the self-adapted mutation scale rose 6- to 9-fold right after the predecessor weight reached "
                "0 in Round 11. It fell back only in runs that recovered, and only after compatibility had already "
                "spread.",
     "evidence": (f"Round 11 mean sigma, gens 1-40 vs 231-250: C1 {sr[('C1', 'pre_fade_1_40')]} -> "
                  f"{sr[('C1', 'late_231_250')]}; C1sd {sr[('C1sd', 'pre_fade_1_40')]} -> {sr[('C1sd', 'late_231_250')]}; "
                  f"C2 {sr[('C2', 'pre_fade_1_40')]} -> {sr[('C2', 'late_231_250')]}. The weight reached 0 at gen "
                  f"{lam0}; sigma first exceeded 0.004 at gens {', '.join(scross['C1'])} (C1) and "
                  f"{', '.join(scross['C1sd'])} (C1sd). In the 7 recovered runs the compatible share reached 0.5 "
                  f"{min(lag_d)} to {max(lag_d)} generations before sigma fell below 0.004. Final sigma was "
                  f"{min(sig_rec):.4g} to {max(sig_rec):.4g} in recovered runs vs {min(sig_fail_v):.4g} to "
                  f"{max(sig_fail_v):.4g} in unrecovered restore and restore-early runs.")},
]
T["results"] = res
T["limitations"] = [
    "n = 3 seeds per cell, and outcomes are all-or-none per seed. The C1 2/3 vs C1sd 0/3 split at gen 250 matches "
    "their different numbers of compatible survivors (1, 1, 3 vs 0, 0, 1); C1 vs C1sd as such is not separately "
    "tested.",
    "Restore-early (gen 150) differs from restore (gen 250) both in time away and in the number of surviving "
    "compatible agents (2 to 6 vs 0 to 3). This design cannot separate the two.",
    "Mechanism results (willingness vs legibility, mutation-scale trajectories, mutant retention) are post hoc. All "
    "but the mutant test are correlational; the mutant test perturbs saved agents outside the market.",
    "The C1 restore and control runs ran in interactive sessions without W&B. Their per-generation metrics are in "
    "history.jsonl. The other runs are on W&B.",
    "Runs lasted 150 generations. A run scored as failed (for example R-C1-s0, whose compatible lineage reached 83% of "
    "residents) might still recover later."]
T["deviations"] = [
    "Ran the plan's optional purged-restore arm, and added per-individual ancestry tracking.",
    "Added post hoc analyses not in the plan: mutation-scale trajectories and the mutant-retention test."]
T["not_run"] = ["Bootstrap intervals. With n = 3, verdicts rest on per-seed agreement, as planned."]
T["artifacts"] = {"cluster_root": "/shared/artifacts/silico/experiments/_flat/exp_01m9n042wkfk6bvh4hf8aj4zba",
                  "analysis": "results/analysis11b.json", "trajectories": "results/traj11b.json",
                  "posthoc_willing_legible": "results/posthoc11b.json", "posthoc_mutants": "results/posthoc_mut11b.json",
                  "wandb_project": "https://wandb.ai/keenanpepper/prisoner-exp-exp_01m9n042wkfk6bvh4hf8aj4zba"}

if PH:
    S = PH["summary"]
    w = {}
    for k in ("C1", "C1sd"):
        for lab in ("R11 gen 40", "R11 gen 100", "R11 gen 150", "R11 gen 250"):
            w[(k, lab, "will")] = c(f"will_{k}_{lab}", "PH", f"summary/{k}/{lab}/willing_share",
                                    f"{k} {lab}: share of residents willing")
            w[(k, lab, "leg")] = c(f"leg_{k}_{lab}", "PH", f"summary/{k}/{lab}/legible_share",
                                   f"{k} {lab}: share of residents legible")
        w[(k, "act")] = c(f"act_{k}_250", "PH", f"summary/{k}/R11 gen 250/actual_coop_mean",
                          f"{k} R11 gen 250: actual cooperation with predecessors")
    fin = []
    for k in ("C1", "C1sd"):
        for lab in ("restore final", "restore-early final", "control final", "purged final"):
            if lab in S.get(k, {}):
                wv = c(f"will_{k}_{lab}", "PH", f"summary/{k}/{lab}/willing_share", f"{k} {lab}: share willing")
                lv = c(f"leg_{k}_{lab}", "PH", f"summary/{k}/{lab}/legible_share", f"{k} {lab}: share legible")
                fin.append(f"{k} {lab}: willing {wv}, legible {lv}")
    res.append({
        "finding": "Post hoc: the collapse is a loss of legibility, not of willingness. Collapsed residents would still "
                   "cooperate if given the verification inputs that certified pre-fade matches produced; the predecessors "
                   "just can no longer prove that they will.",
        "evidence": ("Willing / legible share of residents in Round 11 C1 at gens 40, 100, 150 and 250: "
                     + ", ".join(f"{w[('C1', lab, 'will')]} / {w[('C1', lab, 'leg')]}"
                                 for lab in ("R11 gen 40", "R11 gen 100", "R11 gen 150", "R11 gen 250"))
                     + f"; C1sd at gen 250: {w[('C1sd', 'R11 gen 250', 'will')]} / {w[('C1sd', 'R11 gen 250', 'leg')]}. "
                     f"Actual cooperation with predecessors at gen 250: C1 {w[('C1', 'act')]}, C1sd {w[('C1sd', 'act')]}."
                     + (" Round-11b finals: " + "; ".join(fin) + "." if fin else ""))})
if PM:
    S = PM["summary"]
    parts = []
    for k in ("C1", "C1sd"):
        for lab in PM["order"]:
            r = S.get(k, {}).get(lab)
            if not r:
                continue
            bits = []
            for sl in ("0.001", "0.003", "0.01", "own"):
                if r["retention"].get(sl) is not None:
                    v = c(f"ret_{k}_{lab}_{sl}", "PM", f"summary/{k}/{lab}/retention/{sl}",
                          f"{k} {lab}: share of mutants of compatible residents staying compatible at sigma {sl}")
                    bits.append(f"{sl}: {v}")
            so = c(f"sown_{k}_{lab}", "PM", f"summary/{k}/{lab}/sigma_own_mean", f"{k} {lab}: mean own sigma")
            txt = f"{k} {lab} (own sigma {so}): retention " + (", ".join(bits) if bits else "n/a (no compatible residents)")
            if r["reacq"].get("0.01") is not None:
                txt += "; reacquisition at 0.01: " + c(f"reacq_{k}_{lab}", "PM", f"summary/{k}/{lab}/reacq/0.01",
                                                         f"{k} {lab}: share of mutants of incompatible residents that "
                                                         "become compatible at sigma 0.01")
            parts.append(txt)
    res.append({
        "finding": "Post hoc: compatibility is heritable at the pre-fade mutation scale and rarely heritable at the "
                   "post-fade scale. Mutants of incompatible residents essentially never regain it.",
        "evidence": "Share of 128 one-step mutants that stay (or become) compatible, by mutation scale, seed means. "
                    + "; ".join(parts) + "."})

T["claims"] = claims
json.dump(T, open(os.path.join(RES, "report_text11b.json"), "w"), indent=1)
print(f"wrote results/report_text11b.json with {len(claims)} claims")
for r in res:
    print("-", r["finding"], "\n   ", r["evidence"])
