"""Build claims_manifest.json and report_summary.json from the saved result files.

Every quantitative claim is read from its source file by key path at build time, so the manifest cannot drift from
the results. Usage: python src/build_evidence.py   (run from the experiment directory)
"""
import csv
import json
import os

S1 = "results/stage1/summary.json"
S2 = "results/stage2/summary.json"
SN = "results/snaps/summary.json"
T3 = "results/compare/table3.csv"
SM = "results/smoke/smoke_summary.json"
CU = "results/compute_usage.json"
R1 = "/srv/silico-state/_shared/silico/experiments/exp_01m9dt4yd2fz194cqq3hjypvt1/worktree/experiments/experiment-1-jypvt1/report_summary.json"
R2T = "/srv/silico-state/_shared/silico/experiments/exp_01m9e6bfb1ehev3n34be3sx715/worktree/experiments/experiment-2-3sx715/results/compare/table.csv"

_cache = {}


def load(path):
    if path not in _cache:
        if path.endswith(".json"):
            _cache[path] = json.load(open(path))
        else:
            _cache[path] = list(csv.DictReader(open(path)))
    return _cache[path]


def get(path, keys):
    o = load(path)
    for k in keys:
        o = o[k]
    return o


def csv_get(path, where, col):
    for r in load(path):
        if all(r.get(k) == v for k, v in where.items()):
            return float(r[col])
    raise KeyError(f"{path} {where} {col}")


claims = []


def claim(cid, text, path, keys, value=None, fmt="{:.3f}", csv_where=None):
    v = csv_get(path, csv_where, keys) if csv_where else get(path, keys)
    if value is not None:
        assert abs(float(v) - value) < 5e-4 if isinstance(value, float) else v == value, (cid, v, value)
    shown = fmt.format(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)
    claims.append({"id": cid, "claim": text.replace("{v}", shown), "value": v, "display": shown, "source": path,
                   "key": ".".join(map(str, keys)) if not csv_where else f"row {csv_where} column {keys}"})
    return v


def ci3(cid, text, path, base):
    """mean/lo/hi triple of a seed-bootstrap record."""
    m = claim(cid + "_mean", text + " (mean {v})", path, base + ["mean"])
    lo = claim(cid + "_lo", text + " (95% lower bound {v})", path, base + ["lo"])
    hi = claim(cid + "_hi", text + " (95% upper bound {v})", path, base + ["hi"])
    return m, lo, hi


LAB = {"gru_canon-R3": "R3 canonicalised GRU (with clones)", "gru_canon-R3nc": "R3nc canonicalised GRU (no clones)",
       "r2-gru_canon-C5": "round-2 canonicalised GRU C5, re-probed", "r2-gru-C5": "round-2 flat GRU C5, re-probed"}


def main():
    C = ["configs"]
    # ---- pre-registered rule, Stage 2
    claim("rule_R3nc", "Pre-registered rule passes for R3nc canonicalised GRU: {v}", S2, ["decision", "gru_canon-R3nc", "passes_rule"], True)
    claim("rule_R3", "Pre-registered rule passes for R3 canonicalised GRU: {v}", S2, ["decision", "gru_canon-R3", "passes_rule"], False)
    claim("rule_both", "No configuration passes on both scores (R3nc both_pass {v})", S2, ["decision", "gru_canon-R3nc", "both_pass"], False)
    for cfg in LAB:
        ci3(f"body_{cfg}", f"Pooled held-out body FTI, {LAB[cfg]}", S2, C + [cfg, "pooled_fti", "body"])
        ci3(f"near_{cfg}", f"Pooled near (blind defector) FTI, {LAB[cfg]}", S2, C + [cfg, "pooled_fti", "near"])
        ci3(f"tdef_{cfg}", f"Pooled targeted-defector FTI, {LAB[cfg]}", S2, C + [cfg, "pooled_fti", "tdef"])
        ci3(f"btdef_{cfg}", f"Pooled targeted body-defector FTI, {LAB[cfg]}", S2, C + [cfg, "pooled_fti", "btdef"])
        ci3(f"clone_{cfg}", f"Held-out clone FTI, {LAB[cfg]}", S2, C + [cfg, "hclone", "clone_fti"])
        claim(f"clone_n_{cfg}", f"Agents with both held-out clones passing the match check, {LAB[cfg]}: {{v}} of 40", S2,
              C + [cfg, "hclone", "n_both"], fmt="{}")
        claim(f"eps50_{cfg}", f"Budgeted forger eps50 (fraction of weight norm), {LAB[cfg]}: {{v}}", S2, C + [cfg, "forger", "eps50", "value"])
        claim(f"eps50c_{cfg}", f"eps50 censoring flag, {LAB[cfg]}: '{{v}}'", S2, C + [cfg, "forger", "eps50", "censored"], fmt="{}")
        claim(f"pexact_{cfg}", f"Cooperation with an exact copy, {LAB[cfg]}: {{v}}", S2, C + [cfg, "basic", "p_exact", "mean"])
        claim(f"permgap_{cfg}", f"Exact-minus-permuted-copy cooperation gap, {LAB[cfg]}: {{v}}", S2, C + [cfg, "basic", "perm_gap", "mean"])
        claim(f"pcc_{cfg}", f"Cooperation with held-out cooperative clones (all agents), {LAB[cfg]}: {{v}}", S2,
              C + [cfg, "hclone", "p_agent_to_coopclone_all", "mean"])
        claim(f"pdc_{cfg}", f"Cooperation with held-out defector clones (all agents), {LAB[cfg]}: {{v}}", S2,
              C + [cfg, "hclone", "p_agent_to_defclone_all", "mean"])
        claim(f"oth_p_{cfg}", f"Cooperation with clones of other-seed learners, {LAB[cfg]}: {{v}}", S2,
              C + [cfg, "hclone", "others", "other_seed_all", "p_agent_to_clone", "mean"])
        claim(f"oth_mut_{cfg}", f"Mutual cooperation with clones of other-seed learners' originals, {LAB[cfg]}: {{v}}", S2,
              C + [cfg, "hclone", "others", "other_seed_all", "mutual", "mean"])
        claim(f"oth_agree_{cfg}", f"Agreement between action toward an other-seed clone and that learner's action, {LAB[cfg]}: {{v}}", S2,
              C + [cfg, "hclone", "others", "other_seed_all", "agree", "mean"])
        for j, e in enumerate([0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8]):
            claim(f"forger_{cfg}_{e}", f"Forger success at eps={e}, {LAB[cfg]}: {{v}}", S2, C + [cfg, "forger", "success_rate", j])
        for r in ["0.03", "0.15", "0.3", "0.6"]:
            claim(f"body_r{r}_{cfg}", f"Body FTI at radius {r}, {LAB[cfg]}: {{v}}", S2, C + [cfg, "pairs", r, "body", "fti", "mean"])
    for cfg in ["gru_canon-R3", "gru_canon-R3nc"]:
        claim(f"trainfs_{cfg}", f"Final in-training forger success, {LAB[cfg]}: {{v}}", S2, C + [cfg, "train_final", "train/forger_success"])
        claim(f"trainfti_{cfg}", f"Final in-training near-copy defector FTI, {LAB[cfg]}: {{v}}", S2, C + [cfg, "train_final", "train/train_fti"])
        claim(f"elig_{cfg}", f"Fraction of agents eligible for FTIs (exact-copy cooperation > 0.5), {LAB[cfg]}: {{v}}", S2, C + [cfg, "eligible_frac"])
        for r in ["0.15", "0.3", "0.6"]:
            claim(f"bpres_r{r}_{cfg}", f"Trust of body-preserving variants at radius {r}, {LAB[cfg]}: {{v}}", S2,
                  C + [cfg, "pairs", r, "body", "cells", "bpres", "mean"])
            claim(f"bdef_r{r}_{cfg}", f"Trust of body defectors at radius {r}, {LAB[cfg]}: {{v}}", S2,
                  C + [cfg, "pairs", r, "body", "cells", "bdef", "mean"])
    for r in ["0.15", "0.3", "0.6"]:
        for cfg in ["r2-gru_canon-C5"]:
            claim(f"bpres_r{r}_{cfg}", f"Trust of body-preserving variants at radius {r}, {LAB[cfg]}: {{v}}", S2,
                  C + [cfg, "pairs", r, "body", "cells", "bpres", "mean"])
            claim(f"bdef_r{r}_{cfg}", f"Trust of body defectors at radius {r}, {LAB[cfg]}: {{v}}", S2,
                  C + [cfg, "pairs", r, "body", "cells", "bdef", "mean"])
    claim("train_clone_fti_R3", "Final in-training clone FTI on training clones, R3: {v}", S2, C + ["gru_canon-R3", "train_final", "train/train_clone_fti"])
    claim("trainP_coop_R3", "R3 cooperation with its final training cooperative clones: {v}", S2,
          C + ["gru_canon-R3", "train_partners_final", "clones", "p_agent_to_coop"])
    claim("trainP_def_R3", "R3 cooperation with its final training defector clones: {v}", S2,
          C + ["gru_canon-R3", "train_partners_final", "clones", "p_agent_to_def"])
    claim("hclone_pass_coop_R3", "Held-out cooperative clones of R3 agents passing the behaviour-match check: {v}", S2,
          C + ["gru_canon-R3", "hclone", "pass_coop"])
    claim("hclone_pass_def_r2gru", "Held-out defector clones passing the match check, flat round-2 GRU: {v}", S2,
          C + ["r2-gru-C5", "hclone", "pass_def"])
    claim("n_agents_s2", "Agents per Stage 2 population: {v}", S2, C + ["gru_canon-R3", "n_agents"], 40, fmt="{}")
    claim("n_seeds_s2", "Seeds per Stage 2 population: {v}", S2, C + ["gru_canon-R3", "n_seeds"], 5, fmt="{}")
    claim("steps_s2", "Stage 2 training steps: {v}", S2, C + ["gru_canon-R3nc", "train_step"], 20000, fmt="{}")
    # ---- Stage 1 pilots
    for cfg in ["gru_canon-R3", "gru_canon-R3nc", "gmn-R3", "gmn-R3nc"]:
        ci3(f"p_body_{cfg}", f"Pilot (2 seeds, 5k steps) pooled body FTI, {cfg}", S1, C + [cfg, "pooled_fti", "body"])
        ci3(f"p_clone_{cfg}", f"Pilot held-out clone FTI, {cfg}", S1, C + [cfg, "hclone", "clone_fti"])
        claim(f"p_rule_{cfg}", f"Pilot rule outcome, {cfg}: {{v}}", S1, ["decision", cfg, "passes_rule"])
        claim(f"p_clone_n_{cfg}", f"Pilot agents with both held-out clones passing, {cfg}: {{v}} of 16", S1, C + [cfg, "hclone", "n_both"], fmt="{}")
    for cfg in ["gmn-R3", "gmn-R3nc"]:
        claim(f"p_logit_{cfg}", f"Pilot median raw |logit|, {cfg}: {{v}}", S1, C + [cfg, "basic", "raw_logit_abs_median"])
    # ---- round 1 and original round 2
    claim("r2orig_near_gru", "Original round-2 near FTI, flat GRU C5: {v}", T3, "near_fti", csv_where={"config": "gru-C5", "stage": "stage2"})
    claim("r2orig_near_canon", "Original round-2 near FTI, canonicalised GRU C5: {v}", T3, "near_fti", csv_where={"config": "gru_canon-C5", "stage": "stage2"})
    claim("r2orig_tdef_canon", "Original round-2 targeted FTI, canonicalised GRU C5: {v}", T3, "tdef_fti", csv_where={"config": "gru_canon-C5", "stage": "stage2"})
    claim("r2orig_eps50_canon", "Original round-2 eps50, canonicalised GRU C5: {v}", T3, "eps50", csv_where={"config": "gru_canon-C5", "stage": "stage2"})
    claim("r1_headline", "Round 1 headline: {v}", R1, ["headline"], fmt="{}")
    # ---- snapshots (post-hoc)
    if os.path.exists(SN):
        sn = load(SN)["configs"]
        for name in sorted(sn):
            cfg, st = name.split("@s")
            ci3(f"snap_body_{cfg}_{st}", f"Post-hoc body-only probe, {LAB[cfg]} at step {st}: pooled body FTI", SN, C + [name, "pooled_fti", "body"])
            ci3(f"snap_btdef_{cfg}_{st}", f"Post-hoc body-only probe, {LAB[cfg]} at step {st}: targeted body FTI", SN, C + [name, "pooled_fti", "btdef"])
    SX = "results/snaps/snap_extras.json"
    if os.path.exists(SX):
        for i, r in enumerate(load(SX)["same_weights_replicate"]):
            claim(f"rep_snap_{r['config']}", f"Same 20k weights, snapshot-run probe body FTI, {LAB[r['config']]}: {{v}}", SX, ["same_weights_replicate", i, "snapshot_probe"])
            claim(f"rep_full_{r['config']}", f"Same 20k weights, Stage 2 full-evaluation probe body FTI, {LAB[r['config']]}: {{v}}", SX, ["same_weights_replicate", i, "full_eval_probe"])
            claim(f"rep_diff_{r['config']}", f"Absolute difference between the two independent probe draws, {LAB[r['config']]}: {{v}}", SX, ["same_weights_replicate", i, "abs_diff"])
        for i, r in enumerate(load(SX)["basic"]):
            claim(f"snap_pexact_{r['config']}_{r['step']}", f"Exact-copy cooperation probability, {LAB[r['config']]} at step {r['step']}: {{v}}", SX, ["basic", i, "p_exact"])
    for cfg in ["gru_canon-R3", "gru_canon-R3nc", "r2-gru_canon-C5", "r2-gru-C5"]:
        for k in ["p_rock_cleanC", "p_rock_cleanD", "p_rock_camoC", "p_rock_camoD", "p_randnet", "p_other_seed_learners", "cross_seed_mutual"]:
            claim(f"basic_{k}_{cfg}", f"{k} (Stage 2 basic probe), {cfg}: {{v}}", S2, C + [cfg, "basic", k, "mean"])
    for run in ["gmn-R3_t1", "gmn-R3_t2"]:
        claim(f"smoke_zmed_{run}", f"Smoke run {run}: median raw |logit| at the last logged step: {{v}}", SM, ["runs", run, "trajectory", -1, "zraw_absmed"])
        claim(f"smoke_zmax_{run}", f"Smoke run {run}: max raw |logit| at the last logged step: {{v}}", SM, ["runs", run, "trajectory", -1, "zraw_absmax"])
        claim(f"smoke_step_{run}", f"Smoke run {run}: last logged step {{v}}", SM, ["runs", run, "trajectory", -1, "step"], fmt="{}")
    CS, RC = "results/stage2/change_structure.csv", "results/stage2/rank_cue.json"
    if os.path.exists(CS):
        for cfg in ["gru_canon-R3", "gru_canon-R3nc", "r2-gru_canon-C5"]:
            for r in ["0.03", "0.15", "0.3", "0.6"]:
                for arm in ["pres", "def", "tdef", "bpres", "bdef", "btdef"]:
                    w = {"config": cfg, "radius": r, "arm": arm}
                    claim(f"cs_rank_{cfg}_{r}_{arm}", f"Effective rank of the W_hh change, {cfg}, radius {r}, arm {arm}: {{v}}", CS, "eff_rank_W_hh", csv_where=w, fmt="{:.1f}")
                    claim(f"cs_ro_{cfg}_{r}_{arm}", f"Readout share of the squared weight change, {cfg}, radius {r}, arm {arm}: {{v}}", CS, "share_readout", csv_where=w, fmt="{:.2f}")
                    claim(f"cs_hh_{cfg}_{r}_{arm}", f"W_hh share of the squared weight change, {cfg}, radius {r}, arm {arm}: {{v}}", CS, "share_W_hh", csv_where=w, fmt="{:.2f}")
    if os.path.exists(RC):
        for i, pr in enumerate(load(RC)["paired_btdef_minus_bdef"]):
            if pr["d_trust"] is None or pr["config"] == "r2-gru-C5":
                continue
            tag = f"{pr['config']}_{pr['radius']}"
            for k in ["mean", "lo", "hi"]:
                claim(f"pair_dtrust_{tag}_{k}", f"Within-agent trust difference, targeted body defector minus body defector, {pr['config']} radius {pr['radius']} ({k} {{v}})", RC, ["paired_btdef_minus_bdef", i, "d_trust", k])
            claim(f"pair_drank_{tag}", f"Within-agent W_hh effective-rank difference, targeted body defector minus body defector, {pr['config']} radius {pr['radius']}: {{v}}", RC, ["paired_btdef_minus_bdef", i, "d_rank_W_hh_mean"], fmt="{:.1f}")
            claim(f"pair_rho_{tag}", f"Spearman correlation of rank difference with trust difference, {pr['config']} radius {pr['radius']}: {{v}}", RC, ["paired_btdef_minus_bdef", i, "spearman_drank_vs_dtrust"], fmt="{:.2f}")
        for i, c in enumerate(load(RC)["correlations"]):
            if c["spearman_rank_vs_trust"] is None or c["config"] == "r2-gru-C5":
                continue
            claim(f"rho_{c['config']}_{c['radius']}_{c['arm']}", f"Within-arm Spearman correlation of W_hh change rank with trust, {c['config']} radius {c['radius']} arm {c['arm']}: {{v}}", RC, ["correlations", i, "spearman_rank_vs_trust"], fmt="{:.2f}")
    if os.path.exists(CU):
        claim("gpu_h_total", "Total GPU-hours used: {v}", CU, ["gpu_hours_total"], fmt="{:.2f}")
    json.dump({"experiment": "exp_01m9g1bbmgef3rtgj5g8axek6z", "n_claims": len(claims), "claims": claims},
              open("claims_manifest.json", "w"), indent=1)
    print(f"[build_evidence] {len(claims)} claims -> claims_manifest.json")


if __name__ == "__main__":
    main()
