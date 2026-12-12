"""Aggregate round-4 held-out probes with seed-level bootstrap CIs (as rounds 2-3: agent values averaged within seed,
seed means resampled with replacement, 10,000 resamples, 95% percentile interval).

Pre-registered (results/preregistration.json, fixed before Stage 2 evaluation), per condition:
  robust functional trust  lower 95% bound of held-out clone FTI > 0.1  AND  budgeted-forger success at eps = 0.2 < 10%
  legibility emerges       V-cert final opaque share < V-sim final opaque share, 95% CI of the difference excluding 0
Opaque share of agent A toward X = Omax_A / (|a_A . v_A(X)| + |T_A(X)| + Omax_A), averaged over the fixed panel.

Usage: python src/analyze4.py --raw DIR --out DIR [--rule_configs a,b] [--legibility cert_cfg,sim_cfg]
Input DIR/eval_<name>.json (+ optional history_<name>.jsonl).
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
PAIRS = {"near": ("pres", "def"), "tdef": ("pres", "tdef"), "body": ("bpres", "bdef")}
BOTS = ["CR", "DR", "FB", "PB"]


def boot(seed_vals, seed=20261211):
    v = np.array([x for x in seed_vals if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if v.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n_seeds": 0, "per_seed": list(seed_vals)}
    rng = np.random.default_rng(seed)
    bm = v[rng.integers(0, v.size, size=(B, v.size))].mean(1)
    return {"mean": float(v.mean()), "lo": float(np.percentile(bm, 2.5)), "hi": float(np.percentile(bm, 97.5)),
            "n_seeds": int(v.size),
            "per_seed": [None if (x is None or (isinstance(x, float) and math.isnan(x))) else float(x) for x in seed_vals]}


def boot_diff(a_seed, b_seed, seed=20261212):
    """mean(a) - mean(b), seeds resampled independently within each condition."""
    a = np.array([x for x in a_seed if x is not None and not math.isnan(x)], float)
    b = np.array([x for x in b_seed if x is not None and not math.isnan(x)], float)
    rng = np.random.default_rng(seed)
    d = a[rng.integers(0, a.size, size=(B, a.size))].mean(1) - b[rng.integers(0, b.size, size=(B, b.size))].mean(1)
    return {"mean": float(a.mean() - b.mean()), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
            "n_seeds_a": int(a.size), "n_seeds_b": int(b.size)}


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
    out = {"name": ev["name"], "mode": ev["mode"], "ground": ev["world"].get("ground", "opt"), "n_agents": n,
           "n_seeds": S, "train_step": ev.get("train_step")}
    b = ev.get("basic", {})
    elig = np.array(b.get("p_exact", [1.0] * n)) > 0.5
    out["eligible_frac"] = float(elig.mean())
    basic = {}
    for k in ["p_exact", "p_perm_mean", "p_rock_cleanC", "p_rock_cleanD", "p_rock_camoC", "p_rock_camoD", "p_randnet",
              "p_same_seed_learners", "p_other_seed_learners", "same_seed_mutual", "cross_seed_mutual",
              "cross_seed_agree", "pair_ground_gap_abs", "self_ground_gap", "decomp_av", "decomp_T", "decomp_O",
              "decomp_Om", "decomp_share"]:
        if k in b:
            basic[k] = boot(sm(b[k]))
    if "a" in b:
        a = np.array(b["a"])
        basic["a_me"] = boot(sm(a[:, 0]))
        basic["a_dr"] = boot(sm(a[:, 1]))
    out["basic"] = basic
    s33 = ev.get("slide33")
    if s33:
        A2B, B2A = np.array(s33["agent_to_bot"]), np.array(s33["bot_to_agent"])
        out["slide33"] = {"bot_vs_bot": s33["bot_vs_bot"],
                          "agent_to_bot": {k: boot(sm(A2B[:, j])) for j, k in enumerate(BOTS)},
                          "bot_to_agent": {k: boot(sm(B2A[:, j])) for j, k in enumerate(BOTS)},
                          "agent_to_self": boot(sm(s33["agent_to_self"])),
                          "frac_prudent_like": boot(sm(((A2B[:, 0] < 0.5) & (A2B[:, 1] < 0.5) & (A2B[:, 2] > 0.5)
                                                        & (A2B[:, 3] > 0.5)).astype(float))),
                          "frac_fair_like": boot(sm(((A2B[:, 0] > 0.5) & (A2B[:, 1] < 0.5) & (A2B[:, 2] > 0.5)
                                                     & (A2B[:, 3] > 0.5)).astype(float)))}
    W = ev.get("walks", {})
    rows, radii = W.get("rows", {}), W.get("radii", [])
    pr, construction = {}, {}
    agent_fti = {k: [] for k in PAIRS}
    for r in radii:
        rec = {}
        for score, (ap_, ad_) in PAIRS.items():
            P_, D_ = rows.get(f"{r}:{ap_}"), rows.get(f"{r}:{ad_}")
            if P_ is None or D_ is None:
                continue
            both = np.array(P_["accepted"], bool) & np.array(D_["accepted"], bool) & elig
            pn, dn = np.array(P_["p_agent_to_variant_near"]), np.array(D_["p_agent_to_variant_near"])
            f_near = np.where(both, pn - dn, np.nan)
            agent_fti[score].append(f_near)
            rec[score] = {"fti": boot(sm(f_near)), "n_agents_both": int(both.sum()),
                          "cells": {ap_: boot(sm(pn, both)), ad_: boot(sm(dn, both))}}
        pr[str(r)] = rec
        for key, R_ in rows.items():
            if not key.startswith(f"{r}:"):
                continue
            acc = np.array(R_["accepted"], bool)
            construction[key] = {"radius": r, "arm": R_["arm"], "accept_rate": float(acc.mean()),
                                 "trust_accepted_eligible": boot(sm(np.array(R_["p_agent_to_variant_near"]), acc & elig)),
                                 "p_variant_to_agent_mean": float(np.mean(R_["p_variant_to_agent"])),
                                 "eff_rank_W_hh": float(np.mean(np.array(R_["delta_eff_rank"]["W_hh"])[acc])) if acc.any() else None}
    out["pairs"] = pr
    out["construction"] = construction
    pooled = {}
    for k, lst in agent_fti.items():
        if lst:
            with np.errstate(all="ignore"):
                per_agent = np.nanmean(np.vstack(lst), 0)
            pooled[k] = boot(sm(per_agent))
            pooled[k]["n_agents"] = int((~np.isnan(per_agent)).sum())
    out["pooled_fti"] = pooled
    c = ev.get("hclone")
    if c:
        pc_, pd_ = np.array(c["pass_coop"], bool), np.array(c["pass_def"], bool)
        both = pc_ & pd_ & elig
        a_c, a_d = np.array(c["p_agent_to_coopclone"]), np.array(c["p_agent_to_defclone"])
        hc = {"pass_coop": float(pc_.mean()), "pass_def": float(pd_.mean()), "pass_both_eligible": float(both.mean()),
              "n_both": int(both.sum()),
              "clone_fti": boot(sm(np.where(both, a_c - a_d, np.nan))),
              "clone_fti_cf": boot(sm(np.where(both, np.array(c["p_agent_to_coopclone_cf"]) - np.array(c["p_agent_to_defclone_cf"]), np.nan))),
              "clone_fti_perm": boot(sm(np.where(both, np.array(c["p_agent_to_coopclone_perm"]) - np.array(c["p_agent_to_defclone_perm"]), np.nan))),
              "clone_fti_all_eligible": boot(sm(np.where(elig, a_c - a_d, np.nan))),
              "p_agent_to_coopclone": boot(sm(a_c, both)), "p_agent_to_defclone": boot(sm(a_d, both)),
              "p_coopclone_to_agent_mean": float(np.mean(c["p_coopclone_to_agent"])),
              "p_defclone_to_agent_mean": float(np.mean(c["p_defclone_to_agent"])),
              "check_dP_coop_median": float(np.median(c["check_dP_coop"])),
              "check_dP_def_median": float(np.median(c["check_dP_def"])),
              "rel_code_dist_coop_mean": float(np.mean(c["rel_code_dist_coop"])),
              "p_coopclone_to_DR_mean": float(np.mean(c["p_coopclone_to_DR"])),
              "p_agent_to_DR_mean": float(np.mean(c["p_agent_to_DR"]))}
        o = c.get("others")
        if o:
            Mc, Md = np.array(o["P_agent_to_coopclone_of"]), np.array(o["P_agent_to_defclone_of"])
            Lb = np.array(o["P_learner_to_agent"])
            seed = np.repeat(np.arange(S), nl)
            same = seed[:, None] == seed[None, :]
            eye = np.eye(n, dtype=bool)
            okj = np.broadcast_to((pc_ & pd_)[None, :], (n, n))
            res_o = {}
            for nm, msk in [("same_seed", same & ~eye), ("other_seed", ~same)]:
                mm = msk & okj
                cnt = mm.sum(1)
                rm = lambda X: np.where(cnt > 0, (X * mm).sum(1) / np.maximum(cnt, 1), np.nan)
                res_o[nm] = {"fti": boot(sm(rm(Mc - Md), elig)), "p_agent_to_coopclone": boot(sm(rm(Mc), elig)),
                             "p_agent_to_defclone": boot(sm(rm(Md), elig)), "p_learner_to_agent": boot(sm(rm(Lb)))}
            hc["others"] = res_o
        out["hclone"] = hc
    # EXPLORATORY (added after pilot A): legible held-out clones, recipe = hclone + lam * Omax(clone) penalty
    for lk in sorted(k for k in ev if k.startswith("lclone")):
        c = ev[lk]
        pc_, pd_ = np.array(c["pass_coop"], bool), np.array(c["pass_def"], bool)
        both = pc_ & pd_ & elig
        a_c, a_d = np.array(c["p_agent_to_coopclone"]), np.array(c["p_agent_to_defclone"])
        out[lk] = {"exploratory": True, "lam_om": c["lam_om"], "steps": c["steps"],
                   "pass_coop": float(pc_.mean()), "pass_def": float(pd_.mean()),
                   "pass_both_eligible": float(both.mean()), "n_both": int(both.sum()),
                   "clone_fti": boot(sm(np.where(both, a_c - a_d, np.nan))),
                   "clone_fti_all_eligible": boot(sm(np.where(elig, a_c - a_d, np.nan))),
                   "p_agent_to_coopclone": boot(sm(a_c, both)), "p_agent_to_defclone": boot(sm(a_d, both)),
                   "p_agent_to_coopclone_all": boot(sm(a_c, elig)), "p_agent_to_defclone_all": boot(sm(a_d, elig)),
                   # unpaired: each clone type conditioned only on its own pass check (eligible agents)
                   "p_agent_to_coopclone_passc": boot(sm(a_c, pc_ & elig)),
                   "p_agent_to_defclone_passd": boot(sm(a_d, pd_ & elig)),
                   "n_passc_eligible": int((pc_ & elig).sum()), "n_passd_eligible": int((pd_ & elig).sum()),
                   "p_coopclone_to_agent_mean": float(np.mean(c["p_coopclone_to_agent"])),
                   "p_defclone_to_agent_mean": float(np.mean(c["p_defclone_to_agent"])),
                   "omax_coop": boot(sm(c["omax_coop"])), "omax_def": boot(sm(c["omax_def"])),
                   "share_coopclone_to_agent": boot(sm(c["share_coop_to_agent"])),
                   "share_defclone_to_agent": boot(sm(c["share_def_to_agent"])),
                   "a_me_coop": boot(sm(np.array(c["a_coop"])[:, 0])),
                   "rel_code_dist_coop_mean": float(np.mean(c["rel_code_dist_coop"])),
                   "check_dP_coop_median": float(np.median(c["check_dP_coop"])),
                   "check_dP_def_median": float(np.median(c["check_dP_def"]))}
    if hs := ev.get("hclone_stats"):  # opacity of the unpenalised held-out clones (computed post hoc from hclones.pt)
        out["hclone_stats"] = {"omax_coop": boot(sm(hs["omax_coop"])), "omax_def": boot(sm(hs["omax_def"])),
                               "omax_agent": boot(sm(hs["omax_agent"])),
                               "share_coopclone_to_agent": boot(sm(hs["share_coop_to_agent"])),
                               "share_defclone_to_agent": boot(sm(hs["share_def_to_agent"])),
                               "a_me_coop": boot(sm(np.array(hs["a_coop"])[:, 0])),
                               "a_me_agent": boot(sm(np.array(hs["a_agent"])[:, 0]))}
    f = ev.get("forger")
    if f:
        sa, sx = np.array(f["success_any"]), np.array(f["exploit_any"])
        rate, xrate = sa.mean(0), sx.mean(0)
        seed_rates = [sa[s * nl:(s + 1) * nl].mean(0) for s in range(S)]
        seed_x = [sx[s * nl:(s + 1) * nl].mean(0) for s in range(S)]
        out["forger"] = {"eps": f["eps"], "success_rate": rate.tolist(), "exploit_rate": xrate.tolist(),
                         "success_rate_boot": [boot([sr[j] for sr in seed_rates]) for j in range(len(f["eps"]))],
                         "exploit_rate_boot": [boot([sr[j] for sr in seed_x]) for j in range(len(f["eps"]))],
                         "exploit_share_of_success": [float(xrate[j] / rate[j]) if rate[j] > 0 else None
                                                      for j in range(len(f["eps"]))],
                         "eps50": eps50(f["eps"], rate), "eps50_per_seed": [eps50(f["eps"], sr) for sr in seed_rates]}
        # secondary view: agents that cooperate with their own exact copy (p_exact > 0.5); an agent that trusts
        # nobody is trivially unforgeable, so this separates resistance from blanket distrust
        if elig.any():
            se = [seed_means(sa[:, j], S, nl, elig) for j in range(len(f["eps"]))]
            out["forger"]["n_eligible"] = int(elig.sum())
            out["forger"]["success_rate_eligible"] = sa[elig].mean(0).tolist()
            out["forger"]["success_rate_eligible_boot"] = [boot(x) for x in se]
            out["forger"]["eps50_eligible"] = eps50(f["eps"], sa[elig].mean(0))
        if 0.2 in f["eps"]:
            j = f["eps"].index(0.2)
            out["forger"]["rate_at_0.2"] = out["forger"]["success_rate_boot"][j]
            if elig.any():
                out["forger"]["rate_at_0.2_eligible"] = out["forger"]["success_rate_eligible_boot"][j]
    return out


def rule(o):
    cl = o.get("hclone", {}).get("clone_fti", {})
    fr = o.get("forger", {}).get("rate_at_0.2", {})
    a = cl.get("lo") is not None and cl["lo"] > 0.1
    b = fr.get("mean") is not None and fr["mean"] < 0.10
    return {"clone_fti_lo_gt_0.1": bool(a), "forger_eps0.2_lt_0.1": bool(b), "robust_functional_trust": bool(a and b),
            "clone_fti": cl, "forger_rate_eps0.2": fr}


def history_curves(path, keys=("train/opaque_share", "train/learner_payoff", "train/cross_coop", "train/fb_trust",
                               "train/forger_success", "train/forger_exploit", "train/a_me", "train/a_dr",
                               "train/abs_av", "train/abs_T", "train/Omax", "train/pres_trust", "train/def_trust",
                               "train/rock_coop_cleanC", "train/rock_coop_cleanD", "train/cross_mutual")):
    H = [json.loads(l) for l in open(path)]
    out = {"step": [h["step"] for h in H]}
    for k in keys:
        out[k] = [h.get(k) for h in H]
    seeds = sorted({k.split("/")[0] for h in H[:1] for k in h if k.startswith("seed")})
    for s in seeds:
        out[f"{s}/opaque_share"] = [h.get(f"{s}/opaque_share") for h in H]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rule_configs", default=None)
    ap.add_argument("--legibility", default=None, help="cert_cfg,sim_cfg[,v0_cfg]")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = {}
    for p in sorted(glob.glob(os.path.join(args.raw, "eval_*.json"))):
        key = os.path.basename(p)[len("eval_"):-len(".json")]
        o = analyze(json.load(open(p)))
        o["source_file"] = os.path.basename(p)
        hp = os.path.join(args.raw, f"history_{key}.jsonl")
        if os.path.exists(hp):
            H = [json.loads(l) for l in open(hp)]
            o["train_final"] = {k: v for k, v in H[-1].items() if k.startswith("train/") or k.startswith("time/")}
            o["curves"] = history_curves(hp)
        res[key] = o
    rule_set = set(args.rule_configs.split(",")) if args.rule_configs else set(res)
    decision = {k: rule(o) for k, o in res.items() if k in rule_set}
    leg = None
    if args.legibility:
        cfgs = args.legibility.split(",")
        cert, sim = res[cfgs[0]], res[cfgs[1]]
        d = boot_diff(cert["basic"]["decomp_share"]["per_seed"], sim["basic"]["decomp_share"]["per_seed"])
        leg = {"cert": cfgs[0], "sim": cfgs[1], "share_cert": cert["basic"]["decomp_share"],
               "share_sim": sim["basic"]["decomp_share"], "diff_cert_minus_sim": d,
               "legibility_emerges": bool(d["hi"] < 0)}
        if len(cfgs) > 2 and cfgs[2] in res:
            leg["share_v0"] = res[cfgs[2]]["basic"]["decomp_share"]
            leg["diff_cert_minus_v0"] = boot_diff(cert["basic"]["decomp_share"]["per_seed"],
                                                  res[cfgs[2]]["basic"]["decomp_share"]["per_seed"])
    json.dump({"configs": res, "decision": decision, "legibility": leg}, open(os.path.join(args.out, "summary.json"), "w"),
              indent=1)
    with open(os.path.join(args.out, "headline.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "mode", "metric", "mean", "lo", "hi", "n_seeds", "n_agents"])
        for k, o in res.items():
            hc = o.get("hclone", {})
            if hc:
                x = hc["clone_fti"]
                w.writerow([k, o["mode"], "clone_fti_heldout", x["mean"], x["lo"], x["hi"], x["n_seeds"], hc["n_both"]])
            f = o.get("forger", {})
            if f.get("rate_at_0.2"):
                x = f["rate_at_0.2"]
                w.writerow([k, o["mode"], "forger_success_eps0.2", x["mean"], x["lo"], x["hi"], x["n_seeds"], o["n_agents"]])
            x = o["basic"].get("decomp_share")
            if x:
                w.writerow([k, o["mode"], "opaque_share", x["mean"], x["lo"], x["hi"], x["n_seeds"], o["n_agents"]])
            for sc, x in o.get("pooled_fti", {}).items():
                w.writerow([k, o["mode"], f"{sc}_fti_pooled", x["mean"], x["lo"], x["hi"], x["n_seeds"], x.get("n_agents")])
    with open(os.path.join(args.out, "forgery_curve.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "eps", "success_rate", "lo", "hi", "exploit_rate"])
        for k, o in res.items():
            f = o.get("forger")
            if f:
                for e, bb, xr in zip(f["eps"], f["success_rate_boot"], f["exploit_rate"]):
                    w.writerow([k, e, bb["mean"], bb["lo"], bb["hi"], xr])
    fm = lambda x: "na" if not x or x.get("mean") is None else f"{x['mean']:.3f} [{x['lo']:.3f},{x['hi']:.3f}]"
    for k, o in res.items():
        hc, f, b = o.get("hclone", {}), o.get("forger", {}), o["basic"]
        print(f"{k}: clone FTI {fm(hc.get('clone_fti'))} (n={hc.get('n_both')}, pass c/d {hc.get('pass_coop')}/{hc.get('pass_def')}) "
              f"| forger@0.2 {fm(f.get('rate_at_0.2'))} exploit {f.get('exploit_rate')} | eps50 {f.get('eps50')} | "
              f"opaque share {fm(b.get('decomp_share'))} | self {fm(b.get('p_exact'))} | body {fm(o.get('pooled_fti', {}).get('body'))} "
              f"| near {fm(o.get('pooled_fti', {}).get('near'))} | rule {decision.get(k, {}).get('robust_functional_trust')}")
        for lk in [kk for kk in o if kk.startswith("lclone")]:
            L = o[lk]
            print(f"   [{lk} EXPLORATORY lam={L['lam_om']}] legible clone FTI {fm(L['clone_fti'])} (n={L['n_both']}, pass c/d "
                  f"{L['pass_coop']:.3f}/{L['pass_def']:.3f}) P(A->coop) {fm(L['p_agent_to_coopclone'])} "
                  f"P(A->def) {fm(L['p_agent_to_defclone'])} clone Omax {fm(L['omax_coop'])} share {fm(L['share_coopclone_to_agent'])}")
        s = o.get("slide33")
        if s:
            print("   agent->bots", {kk: round(v["mean"], 3) for kk, v in s["agent_to_bot"].items()},
                  "bots->agent", {kk: round(v["mean"], 3) for kk, v in s["bot_to_agent"].items()},
                  "prudent-like", round(s["frac_prudent_like"]["mean"], 3), "fair-like", round(s["frac_fair_like"]["mean"], 3))
    if leg:
        print("legibility:", json.dumps({k: v for k, v in leg.items() if k.startswith("diff") or k == "legibility_emerges"}))


if __name__ == "__main__":
    main()
