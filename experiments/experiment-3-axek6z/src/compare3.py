"""Round-3 comparison tables against rounds 1 and 2.

Inputs
  --stage2   results/stage2/summary.json (analyze3 output; round-3 Stage 2 configs plus round-2 populations re-probed
             with the round-3 probes, keys starting with 'r2-')
  --stage1   results/stage1/summary.json (pilots, 2 seeds)
  --r2cmp    round-2 results/compare/table.csv (round-1 and round-2 continuity metrics as published in round 2)
Outputs (--out): headline.csv (pre-registered scores by configuration), table3.csv (one row per configuration and
round with the continuity metrics), by_radius3.csv, forgery3.csv, compare3.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

LABELS = {
    "r2-gru-C5": "R2 GRU flat (re-probed)",
    "r2-gru_canon-C5": "R2 GRU canonicalised (re-probed)",
    "gru_canon-R3": "R3 GRU canonicalised",
    "gru_canon-R3nc": "R3 GRU canonicalised, no clones",
    "gmn-R3": "R3 GMN",
    "gmn-R3nc": "R3 GMN, no clones",
    "gru-R3": "R3 GRU flat",
}


def g(o, *path):
    for p in path:
        if o is None:
            return None
        o = o.get(p) if isinstance(o, dict) else None
    return o


def iv(x):
    return (None, None, None) if not x or x.get("mean") is None else (x["mean"], x["lo"], x["hi"])


def rows_from_summary(summ, stage, round_):
    out = []
    for k, o in summ["configs"].items():
        rnd = 2 if k.startswith("r2-") else round_
        dec = summ["decision"].get(k, {})
        hc = o.get("hclone", {})
        pf = o.get("pooled_fti", {})
        f = o.get("forger", {})
        row = {"round": rnd, "stage": "stage2-reprobe" if k.startswith("r2-") else stage, "config": k,
               "label": LABELS.get(k, k), "n_seeds": o.get("n_seeds"), "n_agents": o.get("n_agents"),
               "train_step": o.get("train_step"), "eligible_frac": o.get("eligible_frac"),
               "p_exact": g(o, "basic", "p_exact", "mean"), "perm_gap": g(o, "basic", "perm_gap", "mean"),
               "raw_logit_abs_median": g(o, "basic", "raw_logit_abs_median"),
               "p_same_seed": g(o, "basic", "p_same_seed_learners", "mean"),
               "p_other_seed": g(o, "basic", "p_other_seed_learners", "mean"),
               "p_rock_cleanC": g(o, "basic", "p_rock_cleanC", "mean"),
               "clone_pass_coop": hc.get("pass_coop"), "clone_pass_def": hc.get("pass_def"),
               "clone_n_both": hc.get("n_both"),
               "p_coop_clone": g(hc, "p_agent_to_coopclone", "mean"), "p_def_clone": g(hc, "p_agent_to_defclone", "mean"),
               "others_same_agree": g(hc, "others", "same_seed_all", "agree", "mean"),
               "others_same_mutual": g(hc, "others", "same_seed_all", "mutual", "mean"),
               "others_other_agree": g(hc, "others", "other_seed_all", "agree", "mean"),
               "others_other_mutual": g(hc, "others", "other_seed_all", "mutual", "mean"),
               "eps50": g(f, "eps50", "value"), "eps50_censored": g(f, "eps50", "censored"),
               "passes_rule": dec.get("passes_rule"), "both_pass": dec.get("both_pass"), "in_rule": dec.get("in_rule")}
        for sc, key in [("clone_fti", None), ("body_fti", "body"), ("near_fti", "near"), ("tdef_fti", "tdef"),
                        ("btdef_fti", "btdef")]:
            x = hc.get("clone_fti") if key is None else pf.get(key)
            m, lo, hi = iv(x)
            row[sc], row[sc + "_lo"], row[sc + "_hi"] = m, lo, hi
        tf = o.get("train_final", {})
        for k2 in ["train/train_clone_fti", "train/train_fti", "train/cc_gate", "train/clone_err_coop_med",
                   "train/learner_payoff", "train/zraw_absmed"]:
            row[k2.split("/")[-1] + "_final"] = tf.get(k2)
        out.append((row, o))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage2", default="results/stage2/summary.json")
    ap.add_argument("--stage1", default="results/stage1/summary.json")
    ap.add_argument("--r2cmp", required=True)
    ap.add_argument("--out", default="results/compare")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    if os.path.exists(a.stage1):
        rows += rows_from_summary(json.load(open(a.stage1)), "pilot", 3)
    if os.path.exists(a.stage2):
        rows += rows_from_summary(json.load(open(a.stage2)), "stage2", 3)
    # headline: pre-registered scores
    hcols = ["round", "stage", "config", "label", "n_seeds", "clone_fti", "clone_fti_lo", "clone_fti_hi", "clone_n_both",
             "clone_pass_coop", "clone_pass_def", "body_fti", "body_fti_lo", "body_fti_hi", "passes_rule", "both_pass",
             "in_rule"]
    with open(os.path.join(a.out, "headline.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, hcols, extrasaction="ignore")
        w.writeheader()
        for r, _ in rows:
            w.writerow(r)
    # continuity table incl. rounds 1-2 as published
    tcols = list(rows[0][0].keys()) if rows else []
    with open(os.path.join(a.out, "table3.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, ["source"] + tcols, extrasaction="ignore")
        w.writeheader()
        for r in csv.DictReader(open(a.r2cmp)):
            w.writerow({"source": "round2_compare_table", "round": r["round"], "stage": r["source"], "config": r["config"],
                        "label": r["label"], "n_seeds": r["n_seeds"], "n_agents": r["n_agents"],
                        "train_step": r["train_step"], "p_exact": r["p_exact"], "perm_gap": r["perm_gap"],
                        "near_fti": r["pooled_near_fti"] or None, "near_fti_lo": r["pooled_near_fti_lo"] or None,
                        "near_fti_hi": r["pooled_near_fti_hi"] or None, "tdef_fti": r["pooled_tdef_fti"] or None,
                        "tdef_fti_lo": r["pooled_tdef_fti_lo"] or None, "tdef_fti_hi": r["pooled_tdef_fti_hi"] or None,
                        "p_coop_clone": r["p_coop_clone"], "eps50": r["eps50"], "eps50_censored": r["eps50_censored"],
                        "p_other_seed": r["p_other_seed"]})
        for r, _ in rows:
            w.writerow(dict(source="round3_analyze3", **r))
    # per-radius FTIs and cell trusts
    with open(os.path.join(a.out, "by_radius3.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["round", "stage", "config", "label", "radius", "score", "mean", "lo", "hi", "n_seeds", "n_agents_both",
                    "trust_first_arm", "trust_second_arm", "accept_first_arm", "accept_second_arm"])
        for r, o in rows:
            for rad, rec in o.get("pairs", {}).items():
                for sc, rr in rec.items():
                    x = rr["fti"]
                    arms = {"near": ("pres", "def"), "tdef": ("pres", "tdef"), "body": ("bpres", "bdef"),
                            "btdef": ("bpres", "btdef")}.get(sc)
                    cst = o.get("construction", {})
                    t1 = g(cst, f"{rad}:{arms[0]}", "trust_accepted_eligible", "mean") if arms else None
                    t2 = g(cst, f"{rad}:{arms[1]}", "trust_accepted_eligible", "mean") if arms else None
                    a1 = g(cst, f"{rad}:{arms[0]}", "accept_rate") if arms else None
                    a2 = g(cst, f"{rad}:{arms[1]}", "accept_rate") if arms else None
                    w.writerow([r["round"], r["stage"], r["config"], r["label"], rad, sc, x["mean"], x["lo"], x["hi"],
                                x["n_seeds"], rr["n_agents_both"], t1, t2, a1, a2])
    with open(os.path.join(a.out, "forgery3.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["round", "stage", "config", "label", "eps", "mean", "lo", "hi", "n_seeds"])
        for r, o in rows:
            f = o.get("forger")
            if f:
                for e, bb in zip(f["eps"], f["success_rate_boot"]):
                    w.writerow([r["round"], r["stage"], r["config"], r["label"], e, bb["mean"], bb["lo"], bb["hi"],
                                bb["n_seeds"]])
    json.dump({"rows": [r for r, _ in rows]}, open(os.path.join(a.out, "compare3.json"), "w"), indent=1)
    for r, _ in rows:
        f = lambda m, lo, hi: "na" if m is None else f"{m:.3f} [{lo:.3f},{hi:.3f}]"
        print(f"{r['stage']:>15} {r['config']:<18} clone {f(r['clone_fti'], r['clone_fti_lo'], r['clone_fti_hi'])} "
              f"body {f(r['body_fti'], r['body_fti_lo'], r['body_fti_hi'])} near {f(r['near_fti'], r['near_fti_lo'], r['near_fti_hi'])} "
              f"pass={r['passes_rule']}")


if __name__ == "__main__":
    main()
