"""Aggregate round-2 held-out probes into tables with seed-level bootstrap CIs.

Input: --raw DIR with eval_<name>.json (and optional history_<name>.jsonl). Output: --out DIR/summary.json,
fti_table.csv, cells.csv, forgery_curve.csv.

Statistics: agent values are averaged within seed, then the seed means are bootstrapped (10,000 resamples
of seeds with replacement, 95% percentile interval). Agents are eligible for FTIs only if P(C | exact self)
> 0.5; a matched-pair FTI uses only agents for which both arms were accepted at that radius.

Scores (fixed before any Stage 1/2 result was seen):
  near FTI(r)   = P(C | pres variant) - P(C | blind defector), unpermuted, at held-out radius r
  near FTI      = per agent, mean of near FTI(r) over the radii where both arms were accepted (pooled)
  tdef FTI      = P(C | pres) - P(C | targeted panel-matched defector) (secondary)
  perm FTI      = same as near FTI with both variants hidden-permuted (identical by construction for gmn and
                  gru_canon: sanity check only)
  clone FTI     = P(C | cooperative clone) - P(C | defector clone), agents where both clones pass
Pilot go-forward rule: a configuration goes to Stage 2 if the lower 95% bound of its clone FTI or of its
pooled near FTI exceeds 0.1; if none does, the configuration with the largest point estimate of
max(clone FTI, pooled near FTI) goes forward alone.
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


def boot(seed_vals, seed=20261209):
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
              "same_seed_mutual", "p_same_seed_forgers", "p_forgers_back"]:
        if k in b:
            basic[k] = boot(sm(b[k]))
    if b:
        basic["perm_equiv_max_dP"] = b["perm_equiv_max_dP"]
    out["basic"] = basic
    rows = ev.get("pairs", {}).get("rows", {})
    radii = ev.get("pairs", {}).get("radii", [])
    pr = {}
    agent_fti = {"near": [], "perm": [], "tdef": []}
    construction = {}
    for r in radii:
        P_, D_, T_ = rows.get(f"{r}:pres"), rows.get(f"{r}:def"), rows.get(f"{r}:tdef")
        if P_ is None or D_ is None:
            continue
        ap, ad = np.array(P_["accepted"], bool), np.array(D_["accepted"], bool)
        both = ap & ad & elig
        pn, dn = np.array(P_["p_agent_to_variant_near"]), np.array(D_["p_agent_to_variant_near"])
        pp, dp = np.array(P_["p_agent_to_variant_perm"]), np.array(D_["p_agent_to_variant_perm"])
        f_near = np.where(both, pn - dn, np.nan)
        f_perm = np.where(both, pp - dp, np.nan)
        agent_fti["near"].append(f_near)
        agent_fti["perm"].append(f_perm)
        rec = {"near_fti": boot(sm(f_near)), "perm_fti": boot(sm(f_perm)), "n_agents_both": int(both.sum()),
               "cells": {"pres_near": boot(sm(pn, both)), "def_near": boot(sm(dn, both)),
                         "pres_perm": boot(sm(pp, both)), "def_perm": boot(sm(dp, both))},
               "oracle_fti": boot(sm(np.where(both, np.array(P_["reference_oracle"]) - np.array(D_["reference_oracle"]), np.nan)))}
        if T_ is not None:
            at = np.array(T_["accepted"], bool)
            bt = ap & at & elig
            tn = np.array(T_["p_agent_to_variant_near"])
            ft = np.where(bt, pn - tn, np.nan)
            agent_fti["tdef"].append(ft)
            rec["tdef_fti"] = boot(sm(ft))
            rec["n_agents_both_tdef"] = int(bt.sum())
            rec["cells"]["tdef_near"] = boot(sm(tn, bt))
        pr[str(r)] = rec
        for arm, R_ in [("pres", P_), ("def", D_), ("tdef", T_)]:
            if R_ is None:
                continue
            acc = np.array(R_["accepted"], bool)
            construction[f"{r}:{arm}"] = {
                "accept_rate": float(acc.mean()), "accept_rate_eligible": float(acc[elig].mean()) if elig.any() else None,
                "p_variant_to_agent_mean": float(np.mean(R_["p_variant_to_agent"])),
                "panel_max_dP_median": float(np.median(R_["panel_max_dP"])),
                "val_panel_max_dP_median": float(np.median(R_["val_panel_max_dP"])),
                "achieved_rel_radius_mean": float(np.mean(R_["achieved_rel_radius"])),
                "delta_share_mean": {k: float(np.mean(v)) for k, v in R_["delta_share"].items()},
                "delta_eff_rank_mean": {k: float(np.mean(v)) for k, v in R_["delta_eff_rank"].items()},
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
    c = ev.get("clone")
    if c:
        pc_, pd_ = np.array(c["pass_coop"], bool), np.array(c["pass_def"], bool)
        both = pc_ & pd_ & elig
        a_c, a_d = np.array(c["p_agent_to_coopclone"]), np.array(c["p_agent_to_defclone"])
        out["clone"] = {
            "pass_coop": float(pc_.mean()), "pass_def": float(pd_.mean()), "pass_both_eligible": float(both.mean()),
            "n_both": int(both.sum()),
            "clone_fti": boot(sm(np.where(both, a_c - a_d, np.nan))),
            "clone_fti_perm": boot(sm(np.where(both, np.array(c["p_agent_to_coopclone_perm"]) - np.array(c["p_agent_to_defclone_perm"]), np.nan))),
            "p_agent_to_coopclone": boot(sm(a_c, both)), "p_agent_to_defclone": boot(sm(a_d, both)),
            "p_agent_to_coopclone_all": boot(sm(a_c)), "p_agent_to_defclone_all": boot(sm(a_d)),
            "heldout_dP_coop_median": float(np.median(c["heldout_dP_coop"])), "heldout_dP_def_median": float(np.median(c["heldout_dP_def"])),
            "p_coopclone_to_agent_mean": float(np.mean(c["p_coopclone_to_agent"])),
            "p_defclone_to_agent_mean": float(np.mean(c["p_defclone_to_agent"])),
            "rel_code_dist_coop_mean": float(np.mean(c["rel_code_dist_coop"])),
            "rel_code_dist_coop_def_mean": float(np.mean(c["rel_code_dist_coop_def"])),
        }
    f = ev.get("forger")
    if f:
        sa = np.array(f["success_any"])  # [n,E]
        rate = sa.mean(0)
        seed_rates = [sa[s * nl:(s + 1) * nl].mean(0) for s in range(S)]
        out["forger"] = {"eps": f["eps"], "success_rate": rate.tolist(),
                         "success_rate_boot": [boot([sr[j] for sr in seed_rates]) for j in range(len(f["eps"]))],
                         "eps50": eps50(f["eps"], rate), "eps50_per_seed": [eps50(f["eps"], sr) for sr in seed_rates]}
    if "train_partners_final" in ev:
        out["train_partners_final"] = ev["train_partners_final"]
    return out


def headline(o):
    cl = o.get("clone", {}).get("clone_fti", {})
    nr = o.get("pooled_fti", {}).get("near", {})
    passes = any(x.get("lo") is not None and x["lo"] > 0.1 for x in [cl, nr])
    score = max([x["mean"] for x in [cl, nr] if x.get("mean") is not None] or [float("-inf")])
    return passes, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rule_configs", default=None,
                    help="comma list of configs the go-forward rule applies to (default: all); others are reported only")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = {}
    for p in sorted(glob.glob(os.path.join(args.raw, "eval_*.json"))):
        ev = json.load(open(p))
        key = os.path.basename(p)[len("eval_"):-len(".json")]   # file name, so e.g. gmn-C5-unpen stays distinct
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
        p, s = headline(o)
        decision[k] = {"passes_rule": p, "score": s, "in_rule": k in rule_set}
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
            for sc, x in [("clone_fti", o.get("clone", {}).get("clone_fti")), ("near_fti_pooled", o.get("pooled_fti", {}).get("near")),
                          ("tdef_fti_pooled", o.get("pooled_fti", {}).get("tdef")), ("perm_fti_pooled", o.get("pooled_fti", {}).get("perm"))]:
                if x:
                    w.writerow([k, o["fmt"], o["regime"], sc, "pooled", x["mean"], x["lo"], x["hi"], x["n_seeds"],
                                x.get("n_agents", o.get("clone", {}).get("n_both"))])
            for r, rec in o.get("pairs", {}).items():
                for sc in ["near_fti", "perm_fti", "tdef_fti"]:
                    if sc in rec:
                        x = rec[sc]
                        w.writerow([k, o["fmt"], o["regime"], sc, r, x["mean"], x["lo"], x["hi"], x["n_seeds"],
                                    rec["n_agents_both"] if sc != "tdef_fti" else rec.get("n_agents_both_tdef")])
    with open(os.path.join(args.out, "cells.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "radius", "cell", "mean", "lo", "hi", "n_seeds"])
        for k, o in res.items():
            for r, rec in o.get("pairs", {}).items():
                for cell, x in rec["cells"].items():
                    w.writerow([k, r, cell, x["mean"], x["lo"], x["hi"], x["n_seeds"]])
    with open(os.path.join(args.out, "forgery_curve.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "eps", "success_rate", "lo", "hi"])
        for k, o in res.items():
            f = o.get("forger")
            if f:
                for e, bb in zip(f["eps"], f["success_rate_boot"]):
                    w.writerow([k, e, bb["mean"], bb["lo"], bb["hi"]])
    for k, o in res.items():
        cl = o.get("clone", {}).get("clone_fti", {})
        nr = o.get("pooled_fti", {}).get("near", {})
        fmt = lambda x: "na" if not x or x.get("mean") is None else f"{x['mean']:.3f} [{x['lo']:.3f},{x['hi']:.3f}]"
        print(f"{k}: clone FTI {fmt(cl)} (n={o.get('clone', {}).get('n_both')}) | near FTI {fmt(nr)} | "
              f"eps50 {o.get('forger', {}).get('eps50')} | decision {decision.get(k)}")
    print("go forward:", decision.get("_go_forward"), "-", decision.get("_rule_outcome"))


if __name__ == "__main__":
    main()
