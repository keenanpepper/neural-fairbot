"""Round-5 aggregation (seed bootstrap as rounds 2-4: agent values averaged within seed, seed means resampled with
replacement, 10,000 resamples, 95% percentile interval). Re-uses round-4 analyze4.analyze for the shared probes and adds
forger channel attribution, soundness totals, fixed-point convergence, re-scored clones and the round-5 rules
(results/preregistration.json):
  1 forgery closed       FP-cert forger success at eps 0.2 < 0.10 (point estimate)
  2 cooperation kept     FP-cert P(A->A) mean > 0.9 AND other-seed-learner cooperation lower bound > 0.5
  3 legibility kept      FP-cert opaque share - R4 V-cert opaque share: 95% CI lower bound <= 0
  4 legible-clone trust  FP-cert legible clone FTI (lam 0.02) lower bound > 0.1
  5 soundness            zero plan-defined violations over every pair evaluated under fixed-point grounding
  robust functional trust = 1 AND 4, with 2 holding

Usage: python src/analyze5.py --raw DIR --out DIR [--main FPcert --ref R4Vcert]
Input: DIR/eval_<name>.json (+ optional history_<name>.jsonl).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze4 import analyze, boot, boot_diff, history_curves, seed_means  # noqa: E402

CHANNELS = ["ver_me", "ver_dr", "nonver_T", "nonver_O"]
CH_LABEL = {"ver_me": "verification term, me-bound u > 0 (grounding channel)",
            "ver_dr": "verification term, u <= 0 but DR term compensates (a.v > 0)",
            "nonver_T": "non-verification: a.v <= 0, transparent term suffices (a.v + T > 0)",
            "nonver_O": "non-verification: a.v + T <= 0, opaque term needed"}


def forger_channels(ev):
    """Per eps: classify each agent's forger win (first winning restart) by channel at the first winning step."""
    f = ev.get("forger")
    if not f or "attr" not in f:
        return None
    S, n = len(ev["seeds"]), ev["n_agents"]
    nl = n // S
    at = {k: np.array(v, float) for k, v in f["attr"].items()}          # [n, E, R]
    sr = np.array(f["success_restart"], bool) if "success_restart" in f else ~np.isnan(at["u"])
    n_, E, R = at["u"].shape
    first = np.argmax(sr, axis=2)                                        # first winning restart per agent/eps
    won = sr.any(2)
    pick = lambda x: np.take_along_axis(x, first[:, :, None], 2)[:, :, 0]
    u, avm, avd, T, O = (pick(at[k]) for k in ("u", "av_me", "av_dr", "T", "O"))
    cf = pick(at["zAF_cf"])
    av = avm + avd
    cls = {"ver_me": won & (av > 0) & (u > 0), "ver_dr": won & (av > 0) & (u <= 0),
           "nonver_T": won & (av <= 0) & (av + T > 0), "nonver_O": won & (av <= 0) & (av + T <= 0)}
    missing = won & np.isnan(u)                                          # win only at the final check
    out = {"eps": f["eps"], "labels": CH_LABEL, "per_eps": []}
    for j, e in enumerate(f["eps"]):
        nw = int(won[:, j].sum())
        rec = {"eps": e, "n_wins": nw, "n_agents": n, "n_unattributed": int(missing[:, j].sum())}
        for c in CHANNELS:
            k = int(cls[c][:, j].sum())
            rec[f"n_{c}"] = k
            rec[f"share_{c}"] = k / nw if nw else None
        rec["share_verification_term"] = (rec["n_ver_me"] + rec["n_ver_dr"]) / nw if nw else None
        rec["share_non_verification"] = (rec["n_nonver_T"] + rec["n_nonver_O"]) / nw if nw else None
        rec["n_grounding_cf"] = int((won[:, j] & (cf[:, j] < 0)).sum())            # round-4 exploit flag
        rec["share_grounding_cf"] = rec["n_grounding_cf"] / nw if nw else None
        if nw:
            w = won[:, j] & ~missing[:, j]
            rec["mean_at_win"] = {"u": float(np.nanmean(u[w, j])), "av_me": float(np.nanmean(avm[w, j])),
                                  "av_dr": float(np.nanmean(avd[w, j])), "T": float(np.nanmean(T[w, j])),
                                  "O": float(np.nanmean(O[w, j]))}
        out["per_eps"].append(rec)
    return out


def soundness_total(ev):
    s = ev.get("soundness") or {}
    if not s:
        return None
    tot = {k: sum(v.get(k, 0) or 0 for v in s.values()) for k in ("pairs", "directed_checks", "viol_sq", "viol_plan",
                                                                    "fallback", "pos_bound_checks")}
    tot["max_excess_sq"] = max(v.get("max_excess_sq", -math.inf) for v in s.values())
    tot["iters_max"] = max(v.get("iters_max", 0) for v in s.values())
    tot["fallback_frac"] = tot["fallback"] / max(tot["pairs"], 1)
    tot["per_probe"] = s
    return tot


def rescore_summary(ev):
    rs = ev.get("rescore")
    if not rs:
        return None
    S, n = len(ev["seeds"]), ev["n_agents"]
    nl = n // S
    elig = np.array(ev["basic"]["p_exact"]) > 0.5
    out = {}
    for k, c in rs.items():
        pc_, pd_ = np.array(c["pass_coop"], bool), np.array(c["pass_def"], bool)
        a_c, a_d = np.array(c["p_agent_to_coopclone"]), np.array(c["p_agent_to_defclone"])
        both = pc_ & pd_ & elig
        out[k] = {"pass_coop": float(pc_.mean()), "pass_def": float(pd_.mean()), "n_both_eligible": int(both.sum()),
                  "p_agent_to_coopclone_all": boot(seed_means(a_c, S, nl)),
                  "p_agent_to_defclone_all": boot(seed_means(a_d, S, nl)),
                  "fti_all_agents": boot(seed_means(a_c - a_d, S, nl))}
    return out


def rules(main, ref, sound):
    f = main.get("forger", {}).get("rate_at_0.2", {})
    b = main["basic"]
    lc = main.get("lclone_0.02", {}).get("clone_fti", {})
    t1 = f.get("mean") is not None and f["mean"] < 0.10
    t2a = b["p_exact"]["mean"] > 0.9
    t2b = b["p_other_seed_learners"]["lo"] is not None and b["p_other_seed_learners"]["lo"] > 0.5
    d = boot_diff(b["decomp_share"]["per_seed"], ref["basic"]["decomp_share"]["per_seed"])
    t3 = d["lo"] <= 0
    t4 = lc.get("lo") is not None and lc["lo"] > 0.1
    t5 = sound is not None and sound["viol_plan"] == 0
    return {"1_forgery_closed": {"pass": bool(t1), "forger_rate_eps0.2": f,
                                 "reference_r4": ref.get("forger", {}).get("rate_at_0.2")},
            "2_cooperation_kept": {"pass": bool(t2a and t2b), "self_coop_gt_0.9": bool(t2a),
                                   "other_seed_lo_gt_0.5": bool(t2b), "p_exact": b["p_exact"],
                                   "p_other_seed_learners": b["p_other_seed_learners"],
                                   "reference_r4": {"p_exact": ref["basic"]["p_exact"],
                                                    "p_other_seed_learners": ref["basic"]["p_other_seed_learners"]}},
            "3_legibility_kept": {"pass": bool(t3), "diff_fp_minus_r4": d, "share_fp": b["decomp_share"],
                                  "share_r4": ref["basic"]["decomp_share"]},
            "4_legible_clone_trust": {"pass": bool(t4), "clone_fti_lam0.02": lc,
                                      "pass_coop": main.get("lclone_0.02", {}).get("pass_coop"),
                                      "pass_def": main.get("lclone_0.02", {}).get("pass_def"),
                                      "n_both": main.get("lclone_0.02", {}).get("n_both"),
                                      "reference_r4": ref.get("lclone_0.02", {}).get("clone_fti")},
            "5_soundness": {"pass": bool(t5), "viol_plan": None if sound is None else sound["viol_plan"],
                            "viol_sq": None if sound is None else sound["viol_sq"],
                            "pairs": None if sound is None else sound["pairs"]},
            "robust_functional_trust": bool(t1 and t4 and t2a and t2b)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--main", default="FPcert")
    ap.add_argument("--ref", default="R4Vcert")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = {}
    for p in sorted(glob.glob(os.path.join(args.raw, "eval_*.json"))):
        key = os.path.basename(p)[len("eval_"):-len(".json")]
        if "_s0" in key or key.endswith("_s34") or key.endswith("_s012"):
            continue                                       # per-part files; the merged file is analysed
        ev = json.load(open(p))
        o = analyze(ev)
        o["source_file"] = os.path.basename(p)
        o["world"] = ev["world"]
        o["trained_world"] = ev.get("trained_world")
        o["imported"] = ev.get("imported")
        o["forger_channels"] = forger_channels(ev)
        o["soundness"] = soundness_total(ev)
        o["fpconv"] = {k: v for k, v in (ev.get("fpconv") or {}).items() if k != "self"} or None
        o["rescore"] = rescore_summary(ev)
        hp = os.path.join(args.raw, f"history_{key}.jsonl")
        if os.path.exists(hp):
            H = [json.loads(l) for l in open(hp)]
            o["train_final"] = {k: v for k, v in H[-1].items() if k.startswith("train/") or k.startswith("time/")}
            o["curves"] = history_curves(hp, keys=("train/opaque_share", "train/learner_payoff", "train/cross_coop",
                                                   "train/fb_trust", "train/forger_success", "train/forger_exploit",
                                                   "train/a_me", "train/a_dr", "train/abs_av", "train/abs_T",
                                                   "train/Omax", "train/pres_trust", "train/def_trust",
                                                   "train/rock_coop_cleanC", "train/rock_coop_cleanD",
                                                   "train/cross_mutual", "train/fp_iters_mean", "train/fp_residual",
                                                   "train/fp_fallback_frac", "train/sound_viol"))
        res[key] = o
    decision = None
    if args.main in res and args.ref in res:
        decision = rules(res[args.main], res[args.ref], res[args.main]["soundness"])
        decision["forger_rate_diff_eps0.2_fp_minus_r4"] = boot_diff(
            res[args.main]["forger"]["rate_at_0.2"]["per_seed"], res[args.ref]["forger"]["rate_at_0.2"]["per_seed"])
    json.dump({"configs": res, "decision": decision}, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    with open(os.path.join(args.out, "forgery_curve.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "eps", "success_rate", "lo", "hi", "n_seeds", "n_agents", "share_verification_term",
                    "share_non_verification", "share_grounding_cf", "n_wins"])
        for k, o in res.items():
            f, ch = o.get("forger"), o.get("forger_channels")
            if f:
                for j, (e, bb) in enumerate(zip(f["eps"], f["success_rate_boot"])):
                    c = ch["per_eps"][j] if ch else {}
                    w.writerow([k, e, bb["mean"], bb["lo"], bb["hi"], bb["n_seeds"], o["n_agents"],
                                c.get("share_verification_term"), c.get("share_non_verification"),
                                c.get("share_grounding_cf"), c.get("n_wins")])
    with open(os.path.join(args.out, "forger_channels.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "eps", "n_wins"] + [f"n_{c}" for c in CHANNELS] + ["n_grounding_cf", "n_unattributed"])
        for k, o in res.items():
            ch = o.get("forger_channels")
            if ch:
                for r in ch["per_eps"]:
                    w.writerow([k, r["eps"], r["n_wins"]] + [r[f"n_{c}"] for c in CHANNELS]
                               + [r["n_grounding_cf"], r["n_unattributed"]])
    with open(os.path.join(args.out, "headline.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "metric", "mean", "lo", "hi", "n_seeds", "n"])
        for k, o in res.items():
            b = o["basic"]
            rows = [("self_coop", b.get("p_exact")), ("other_seed_coop", b.get("p_other_seed_learners")),
                    ("same_seed_coop", b.get("p_same_seed_learners")), ("opaque_share", b.get("decomp_share")),
                    ("a_me", b.get("a_me")), ("a_dr", b.get("a_dr")), ("Omax", b.get("decomp_Om")),
                    ("forger_eps0.2", o.get("forger", {}).get("rate_at_0.2"))]
            for lk in ("lclone_0.02", "lclone_0.1"):
                if lk in o:
                    rows.append((f"{lk}_fti", o[lk]["clone_fti"]))
            if "hclone" in o:
                rows.append(("hclone_fti", o["hclone"]["clone_fti"]))
            s3 = o.get("slide33")
            if s3:
                rows.append(("prudent_like", s3["frac_prudent_like"]))
                rows.append(("fair_like", s3["frac_fair_like"]))
            for nm, x in rows:
                if x and x.get("mean") is not None:
                    w.writerow([k, nm, x["mean"], x["lo"], x["hi"], x["n_seeds"], o["n_agents"]])
    fm = lambda x: "na" if not x or x.get("mean") is None else f"{x['mean']:.4f} [{x['lo']:.4f},{x['hi']:.4f}]"
    for k, o in res.items():
        b, f = o["basic"], o.get("forger", {})
        print(f"== {k} (world ground={o['world'].get('ground')}, n={o['n_agents']}, seeds={o['n_seeds']})")
        print(f"   self {fm(b.get('p_exact'))} other-seed {fm(b.get('p_other_seed_learners'))} same-seed "
              f"{fm(b.get('p_same_seed_learners'))} opaque share {fm(b.get('decomp_share'))} a_me {fm(b.get('a_me'))} "
              f"a_dr {fm(b.get('a_dr'))} Omax {fm(b.get('decomp_Om'))}")
        if f:
            print(f"   forger by eps {[round(x, 3) for x in f['success_rate']]} @0.2 {fm(f.get('rate_at_0.2'))}")
        ch = o.get("forger_channels")
        if ch:
            print("   channels: " + " | ".join(
                f"eps {r['eps']}: wins {r['n_wins']} ver_me {r['n_ver_me']} ver_dr {r['n_ver_dr']} T {r['n_nonver_T']} "
                f"O {r['n_nonver_O']} cf {r['n_grounding_cf']}" for r in ch["per_eps"] if r["n_wins"]))
        for lk in [x for x in o if x.startswith("lclone")] + (["hclone"] if "hclone" in o else []):
            L = o[lk]
            print(f"   {lk}: FTI {fm(L['clone_fti'])} n={L['n_both']} pass c/d {L['pass_coop']:.3f}/{L['pass_def']:.3f} "
                  f"P(A->coop) {fm(L['p_agent_to_coopclone'])} P(A->def) {fm(L['p_agent_to_defclone'])}")
        s = o.get("slide33")
        if s:
            print("   agent->bots", {kk: round(v["mean"], 3) for kk, v in s["agent_to_bot"].items()},
                  "bots->agent", {kk: round(v["mean"], 3) for kk, v in s["bot_to_agent"].items()},
                  "prudent-like", round(s["frac_prudent_like"]["mean"], 3), "fair-like",
                  round(s["frac_fair_like"]["mean"], 3))
        if o.get("soundness"):
            t = o["soundness"]
            print(f"   soundness: pairs {t['pairs']} viol_plan {t['viol_plan']} viol_sq {t['viol_sq']} max_excess "
                  f"{t['max_excess_sq']:.2e} fallback {t['fallback']} ({t['fallback_frac']:.4f})")
        if o.get("rescore"):
            for kk, v in o["rescore"].items():
                print(f"   rescore {kk}: pass c/d {v['pass_coop']:.3f}/{v['pass_def']:.3f} P(A->coop) "
                      f"{fm(v['p_agent_to_coopclone_all'])} P(A->def) {fm(v['p_agent_to_defclone_all'])}")
    if decision:
        print("DECISION", json.dumps({k: (v["pass"] if isinstance(v, dict) and "pass" in v else v)
                                      for k, v in decision.items() if not k.startswith("forger_rate_diff")}))


if __name__ == "__main__":
    main()
