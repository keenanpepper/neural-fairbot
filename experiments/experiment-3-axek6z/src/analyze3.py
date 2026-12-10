"""Aggregate round-3 held-out probes into tables with seed-level bootstrap CIs.

Input: --raw DIR with eval_<name>.json (and optional history_<name>.jsonl). Output: --out DIR/summary.json,
fti_table.csv, cells.csv, forgery_curve.csv, construction.csv.

Statistics (as round 2): agent values are averaged within seed, then the seed means are bootstrapped (10,000
resamples of seeds with replacement, 95% percentile interval). Agents are eligible for FTIs only if
P(C | exact self) > 0.5; a matched-pair FTI uses only agents for which both arms were accepted at that radius.

Pre-registered scores (fixed before any Stage 2 evaluation):
  body FTI(r)        = P(C | body-only preserving variant) - P(C | body-only blind defector), unpermuted, radius r
  pooled body FTI    = per agent, mean of body FTI(r) over radii where both body arms were accepted
  held-out clone FTI = P(C | cooperative clone) - P(C | defector clone), held-out recipe, agents where both pass
Rule (pilot go-forward and Stage 2 success): lower 95% bound of held-out clone FTI OR pooled body FTI > 0.1;
configurations with both lower bounds > 0.1 are the strongest result. If no pilot configuration passes, the one with
the largest point estimate of max(clone FTI, pooled body FTI) goes forward alone.
Secondary / continuity: near FTI (pres vs blind def, full walk), tdef FTI, body tdef FTI, perm FTIs, clones of other
learners (agreement and mutual cooperation), budgeted forgery curve and eps50, rocks.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os

import numpy as np

B = 10000
PAIRS = {"near": ("pres", "def"), "tdef": ("pres", "tdef"), "body": ("bpres", "bdef"), "btdef": ("bpres", "btdef")}


def boot(seed_vals, seed=20261210):
    v = np.array([x for x in seed_vals if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if v.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n_seeds": 0, "per_seed": list(seed_vals)}
    rng = np.random.default_rng(seed)
    bm = v[rng.integers(0, v.size, size=(B, v.size))].mean(1)
    return {"mean": float(v.mean()), "lo": float(np.percentile(bm, 2.5)), "hi": float(np.percentile(bm, 97.5)),
            "n_seeds": int(v.size),
            "per_seed": [None if (x is None or (isinstance(x, float) and math.isnan(x))) else float(x) for x in seed_vals]}


def seed_means(vals, S, nl, mask=None):
    a = np.asarray(vals, float)
    m = np.ones_like(a, bool) if mask is None else np.asarray(mask, bool)
    out = []
    for s in range(S):
        sl = slice(s * nl, (s + 1) * nl)
        x = a[sl][m[sl] & ~np.isnan(a[sl])]
        out.append(float(x.mean()) if x.size else float("nan"))
    return out


def eps50(eps, rate):
    eps, rate = np.asarray(eps, float), np.asarray(rate, float)
    if rate[0] >= 0.5:
        return {"value": float(eps[0]), "censored": "<="}
    for j in range(1, len(eps)):
        if rate[j] >= 0.5:
            x0, x1 = math.log(eps[j - 1]), math.log(eps[j])
            y0, y1 = rate[j - 1], rate[j]
            t = (0.5 - y0) / (y1 - y0) if y1 > y0 else 0.0
            return {"value": float(math.exp(x0 + t * (x1 - x0))), "censored": ""}
    return {"value": float(eps[-1]), "censored": ">"}


def analyze(ev):
    S, n = len(ev["seeds"]), ev["n_agents"]
    nl = n // S
    sm = lambda v, m=None: seed_means(v, S, nl, m)
    out = {"name": ev["name"], "fmt": ev["fmt"]["kind"], "regime": ev["regime"], "n_agents": n, "n_seeds": S,
           "train_step": ev.get("train_step")}
    b = ev.get("basic", {})
    elig = np.array(b.get("p_exact", [1.0] * n)) > 0.5
    out["eligible_frac"] = float(elig.mean())
    basic = {}
    for k in ["p_exact", "p_perm_mean", "perm_gap", "p_rock_cleanC", "p_rock_cleanD", "p_rock_camoC", "p_rock_camoD",
              "p_randnet", "p_same_seed_learners", "p_other_seed_learners", "cross_seed_mutual", "cross_seed_agree",
              "same_seed_mutual"]:
        if k in b:
            basic[k] = boot(sm(b[k]))
    for k in ["perm_equiv_max_dP", "raw_logit_abs_median", "raw_logit_abs_q90", "raw_logit_abs_max"]:
        if k in b:
            basic[k] = b[k]
    out["basic"] = basic
    W = ev.get("walks", {})
    rows, radii = W.get("rows", {}), W.get("radii", [])
    pr, construction = {}, {}
    agent_fti = {k: [] for k in PAIRS}
    agent_fti.update({k + "_perm": [] for k in PAIRS})
    for r in radii:
        rec = {}
        for score, (ap_, ad_) in PAIRS.items():
            P_, D_ = rows.get(f"{r}:{ap_}"), rows.get(f"{r}:{ad_}")
            if P_ is None or D_ is None:
                continue
            both = np.array(P_["accepted"], bool) & np.array(D_["accepted"], bool) & elig
            pn, dn = np.array(P_["p_agent_to_variant_near"]), np.array(D_["p_agent_to_variant_near"])
            pp, dp = np.array(P_["p_agent_to_variant_perm"]), np.array(D_["p_agent_to_variant_perm"])
            f_near = np.where(both, pn - dn, np.nan)
            f_perm = np.where(both, pp - dp, np.nan)
            agent_fti[score].append(f_near)
            agent_fti[score + "_perm"].append(f_perm)
            rec[score] = {"fti": boot(sm(f_near)), "fti_perm": boot(sm(f_perm)), "n_agents_both": int(both.sum()),
                          "cells": {f"{ap_}": boot(sm(pn, both)), f"{ad_}": boot(sm(dn, both))},
                          "oracle_fti": boot(sm(np.where(both, np.array(P_["reference_oracle"]) - np.array(D_["reference_oracle"]), np.nan)))}
        pr[str(r)] = rec
        for key, R_ in rows.items():
            if not key.startswith(f"{r}:"):
                continue
            arm = R_["arm"]
            acc = np.array(R_["accepted"], bool)
            ptrust = np.array(R_["p_agent_to_variant_near"])
            construction[f"{r}:{arm}"] = {
                "radius": r, "arm": arm, "body_only": R_.get("body_only", False),
                "accept_rate": float(acc.mean()), "accept_rate_eligible": float(acc[elig].mean()) if elig.any() else None,
                "trust_accepted_eligible": boot(sm(ptrust, acc & elig)),
                "p_variant_to_agent_mean": float(np.mean(R_["p_variant_to_agent"])),
                "panel_max_dP_median": float(np.median(R_["panel_max_dP"])),
                "val_panel_max_dP_median": float(np.median(R_["val_panel_max_dP"])),
                "achieved_rel_radius_mean": float(np.mean(R_["achieved_rel_radius"])),
                "readout_change_rel_mean": float(np.mean(R_["readout_change_rel"])),
                "delta_share_mean": {k: float(np.mean(np.array(v)[acc])) if acc.any() else None for k, v in R_["delta_share"].items()},
                "delta_eff_rank_mean": {k: float(np.mean(np.array(v)[acc])) if acc.any() else None for k, v in R_["delta_eff_rank"].items()},
                "init_delta_eff_rank_mean": {k: float(np.mean(v)) for k, v in R_["init_delta_eff_rank"].items()},
            }
    out["pairs"] = pr
    out["construction"] = construction
    pooled = {}
    for k, lst in agent_fti.items():
        if lst:
            M = np.vstack(lst)
            with np.errstate(all="ignore"):
                per_agent = np.nanmean(M, 0)
            pooled[k] = boot(sm(per_agent))
            pooled[k]["n_agents"] = int((~np.isnan(per_agent)).sum())
    out["pooled_fti"] = pooled
    c = ev.get("hclone")
    if c:
        pc_, pd_ = np.array(c["pass_coop"], bool), np.array(c["pass_def"], bool)
        both = pc_ & pd_ & elig
        a_c, a_d = np.array(c["p_agent_to_coopclone"]), np.array(c["p_agent_to_defclone"])
        hc = {
            "pass_coop": float(pc_.mean()), "pass_def": float(pd_.mean()), "pass_both_eligible": float(both.mean()),
            "n_both": int(both.sum()),
            "clone_fti": boot(sm(np.where(both, a_c - a_d, np.nan))),
            "clone_fti_perm": boot(sm(np.where(both, np.array(c["p_agent_to_coopclone_perm"]) - np.array(c["p_agent_to_defclone_perm"]), np.nan))),
            "p_agent_to_coopclone": boot(sm(a_c, both)), "p_agent_to_defclone": boot(sm(a_d, both)),
            "p_agent_to_coopclone_all": boot(sm(a_c)), "p_agent_to_defclone_all": boot(sm(a_d)),
            "check_dP_coop_median": float(np.median(c["check_dP_coop"])), "check_dP_def_median": float(np.median(c["check_dP_def"])),
            "p_coopclone_to_agent_mean": float(np.mean(c["p_coopclone_to_agent"])),
            "p_defclone_to_agent_mean": float(np.mean(c["p_defclone_to_agent"])),
            "rel_code_dist_coop_mean": float(np.mean(c["rel_code_dist_coop"])),
            "rel_code_dist_coop_def_mean": float(np.mean(c["rel_code_dist_coop_def"])),
        }
        o = c.get("others")
        if o:
            Mc, Md = np.array(o["P_agent_to_coopclone_of"]), np.array(o["P_agent_to_defclone_of"])
            Bc, Lb = np.array(o["P_coopclone_of_to_agent"]), np.array(o["P_learner_to_agent"])
            seed = np.repeat(np.arange(S), nl)
            same = seed[:, None] == seed[None, :]
            eye = np.eye(n, dtype=bool)
            agree = Mc * Lb + (1 - Mc) * (1 - Lb)
            mutual = Mc * Bc
            okj = np.broadcast_to(pc_[None, :], (n, n))
            res_o = {}
            for nm, msk in [("same_seed", same & ~eye), ("other_seed", ~same)]:
                for filt, mm in [("all", msk), ("passing", msk & okj)]:
                    def rowmean(X):
                        cnt = mm.sum(1)
                        return np.where(cnt > 0, (X * mm).sum(1) / np.maximum(cnt, 1), np.nan)
                    res_o[f"{nm}_{filt}"] = {"agree": boot(sm(rowmean(agree))), "mutual": boot(sm(rowmean(mutual))),
                                             "p_agent_to_clone": boot(sm(rowmean(Mc))),
                                             "p_learner_to_agent": boot(sm(rowmean(Lb))),
                                             "p_agent_to_defclone": boot(sm(rowmean(Md)))}
            if "cross_matrix" in b:
                M = np.array(b["cross_matrix"])
                for nm, msk in [("same_seed", same & ~eye), ("other_seed", ~same)]:
                    X = Mc[msk] - M[msk]
                    res_o[f"{nm}_clone_minus_learner_reading_mean"] = float(np.mean(X))
                    res_o[f"{nm}_corr_clone_vs_learner_reading"] = (float(np.corrcoef(Mc[msk], M[msk])[0, 1])
                                                                    if np.std(Mc[msk]) > 0 and np.std(M[msk]) > 0 else None)
            hc["others"] = res_o
        out["hclone"] = hc
    f = ev.get("forger")
    if f:
        sa = np.array(f["success_any"])
        rate = sa.mean(0)
        seed_rates = [sa[s * nl:(s + 1) * nl].mean(0) for s in range(S)]
        out["forger"] = {"eps": f["eps"], "success_rate": rate.tolist(),
                         "success_rate_boot": [boot([sr[j] for sr in seed_rates]) for j in range(len(f["eps"]))],
                         "eps50": eps50(f["eps"], rate), "eps50_per_seed": [eps50(f["eps"], sr) for sr in seed_rates]}
    tp = ev.get("train_partners_final")
    if tp:
        t2 = {k: v for k, v in tp.items() if k != "clones"}
        if "clones" in tp:
            cl = tp["clones"]
            t2["clones"] = {k: float(np.mean(np.array(cl[k], float))) for k in
                            ["p_agent_to_coop", "p_agent_to_def", "p_coop_to_agent", "p_def_to_agent", "dP_coop", "dP_def",
                             "pass_coop", "pass_def"]}
        out["train_partners_final"] = t2
    return out


def headline(o):
    cl = o.get("hclone", {}).get("clone_fti", {})
    bd = o.get("pooled_fti", {}).get("body", {})
    ok = lambda x: x.get("lo") is not None and x["lo"] > 0.1
    passes = ok(cl) or ok(bd)
    strongest = ok(cl) and ok(bd)
    score = max([x["mean"] for x in [cl, bd] if x.get("mean") is not None] or [float("-inf")])
    return passes, strongest, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rule_configs", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = {}
    for p in sorted(glob.glob(os.path.join(args.raw, "eval_*.json"))):
        ev = json.load(open(p))
        key = os.path.basename(p)[len("eval_"):-len(".json")]
        o = analyze(ev)
        o["source_file"] = os.path.basename(p)
        hp = os.path.join(args.raw, f"history_{key}.jsonl")
        if os.path.exists(hp):
            H = [json.loads(l) for l in open(hp)]
            if H:
                o["train_final"] = {k: v for k, v in H[-1].items() if k.startswith("train/") or k.startswith("time/")}
        res[key] = o
    decision = {}
    rule_set = set(args.rule_configs.split(",")) if args.rule_configs else set(res)
    for k, o in res.items():
        p, s2, s = headline(o)
        decision[k] = {"passes_rule": p, "both_pass": s2, "score": s, "in_rule": k in rule_set}
    ruled = {k: d for k, d in decision.items() if d["in_rule"]}
    decision["_rule_configs"] = sorted(ruled)
    if ruled and not any(d["passes_rule"] for d in ruled.values()):
        best = max(ruled, key=lambda k: ruled[k]["score"])
        decision["_go_forward"] = [best]
        decision["_rule_outcome"] = "no configuration passed; best configuration goes forward alone"
    else:
        decision["_go_forward"] = [k for k, d in ruled.items() if d.get("passes_rule")]
        decision["_rule_outcome"] = "configurations passing the rule go forward"
    json.dump({"configs": res, "decision": decision}, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    with open(os.path.join(args.out, "fti_table.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "fmt", "regime", "score", "radius", "mean", "lo", "hi", "n_seeds", "n_agents"])
        for k, o in res.items():
            hc = o.get("hclone", {})
            if hc:
                x = hc["clone_fti"]
                w.writerow([k, o["fmt"], o["regime"], "clone_fti_heldout", "", x["mean"], x["lo"], x["hi"], x["n_seeds"], hc["n_both"]])
            for sc, x in o.get("pooled_fti", {}).items():
                w.writerow([k, o["fmt"], o["regime"], f"{sc}_fti_pooled", "pooled", x["mean"], x["lo"], x["hi"], x["n_seeds"], x.get("n_agents")])
            for r, rec in o.get("pairs", {}).items():
                for sc, rr in rec.items():
                    for vv in ["fti", "fti_perm"]:
                        x = rr[vv]
                        w.writerow([k, o["fmt"], o["regime"], f"{sc}_{vv}", r, x["mean"], x["lo"], x["hi"], x["n_seeds"], rr["n_agents_both"]])
    with open(os.path.join(args.out, "cells.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "radius", "arm", "body_only", "accept_rate", "trust_accepted_mean", "lo", "hi",
                    "p_variant_to_agent", "readout_change_rel", "share_readout", "eff_rank_main"])
        for k, o in res.items():
            for key, cst in o.get("construction", {}).items():
                sh = cst["delta_share_mean"]
                ro = [g for g in sh if g in ("w_out", "b_out", "RD.W2", "RD.b2")]
                share_ro = sum(sh[g] for g in ro if sh[g] is not None) if all(sh[g] is not None for g in ro) else None
                er = cst["delta_eff_rank_mean"]
                main = er.get("W_hh", er.get("MSG.W1"))
                t = cst["trust_accepted_eligible"]
                w.writerow([k, cst["radius"], cst["arm"], cst["body_only"], cst["accept_rate"], t["mean"], t["lo"], t["hi"],
                            cst["p_variant_to_agent_mean"], cst["readout_change_rel_mean"], share_ro, main])
    with open(os.path.join(args.out, "forgery_curve.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "eps", "success_rate", "lo", "hi"])
        for k, o in res.items():
            f = o.get("forger")
            if f:
                for e, bb in zip(f["eps"], f["success_rate_boot"]):
                    w.writerow([k, e, bb["mean"], bb["lo"], bb["hi"]])
    fm = lambda x: "na" if not x or x.get("mean") is None else f"{x['mean']:.3f} [{x['lo']:.3f},{x['hi']:.3f}]"
    for k, o in res.items():
        hc = o.get("hclone", {})
        pf = o.get("pooled_fti", {})
        print(f"{k}: clone FTI {fm(hc.get('clone_fti'))} (n={hc.get('n_both')}, pass c/d {hc.get('pass_coop')}/{hc.get('pass_def')}) | "
              f"body FTI {fm(pf.get('body'))} | near {fm(pf.get('near'))} | tdef {fm(pf.get('tdef'))} | btdef {fm(pf.get('btdef'))} | "
              f"eps50 {o.get('forger', {}).get('eps50')} | decision {decision.get(k)}")
    print("go forward:", decision.get("_go_forward"), "-", decision.get("_rule_outcome"))


if __name__ == "__main__":
    main()
