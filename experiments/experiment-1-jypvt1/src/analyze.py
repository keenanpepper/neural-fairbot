"""Aggregate held-out probes into plot-ready tables with seed-bootstrap CIs.

Input: --raw DIR containing eval_<COND>.json and history_<COND>.jsonl (copied from
the cluster artifacts tree). Output: results/*.json|csv.

Statistics: every agent-level quantity is first averaged within a seed (8 learners
per seed), then the 5 seed means are bootstrapped (10,000 resamples of seeds with
replacement, 95% percentile interval). Seeds with no eligible agent are dropped.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os

import numpy as np

CONDS = ["C1", "C2", "C3", "C4", "C2sg"]
RNG = np.random.default_rng(20261209)
B = 10000


def boot(seed_vals):
    v = np.array([x for x in seed_vals if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if v.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n_seeds": 0, "per_seed": list(seed_vals)}
    idx = RNG.integers(0, v.size, size=(B, v.size))
    bm = v[idx].mean(1)
    return {"mean": float(v.mean()), "lo": float(np.percentile(bm, 2.5)), "hi": float(np.percentile(bm, 97.5)),
            "n_seeds": int(v.size), "per_seed": [None if (x is None or (isinstance(x, float) and math.isnan(x))) else float(x) for x in seed_vals]}


def seed_means(vals, n_seeds, nl, mask=None):
    a = np.asarray(vals, float)
    m = np.ones_like(a, bool) if mask is None else np.asarray(mask, bool)
    out = []
    for s in range(n_seeds):
        sl = slice(s * nl, (s + 1) * nl)
        x = a[sl][m[sl]]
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


def analyze_cond(ev):
    S, n = len(ev["seeds"]), ev["n_agents"]
    nl = n // S
    sm = lambda v, m=None: seed_means(v, S, nl, m)
    out = {"cond": ev["cond"], "n_agents": n, "n_seeds": S, "train_step": ev.get("train_step")}
    b = ev["basic"]
    basic = {}
    for k in ["p_exact", "p_perm_mean", "perm_gap", "p_rock_cleanC", "p_rock_cleanD", "p_rock_camoC", "p_rock_camoD",
              "p_randnet", "p_same_seed_learners", "p_other_seed_learners", "p_other_seed_back", "cross_seed_mutual",
              "cross_seed_agree", "same_seed_mutual", "p_same_seed_forgers", "p_forgers_back", "p_other_seed_forgers"]:
        if k in b:
            basic[k] = boot(sm(b[k]))
    basic["perm_equiv_max_dP"] = b["perm_equiv_max_dP"]
    basic["perm_equiv_min_code_rel_dist"] = b["perm_equiv_min_code_rel_dist"]
    basic["partial_perm"] = {k: boot(sm(v)) for k, v in b["partial_perm"].items()}
    out["basic"] = basic
    # cross-seed matrix: per ordered seed pair means
    M = np.array(b["cross_matrix"])
    seed_of = np.repeat(np.arange(S), nl)
    cs = []
    for s1 in range(S):
        for s2 in range(S):
            blk = M[np.ix_(seed_of == s1, seed_of == s2)]
            blkT = M[np.ix_(seed_of == s2, seed_of == s1)].T
            if s1 == s2:
                off = ~np.eye(nl, dtype=bool)
                pc, mu = blk[off].mean(), (blk * blkT)[off].mean()
                ag = (blk * blkT + (1 - blk) * (1 - blkT))[off].mean()
            else:
                pc, mu = blk.mean(), (blk * blkT).mean()
                ag = (blk * blkT + (1 - blk) * (1 - blkT)).mean()
            cs.append({"row_seed": s1, "col_seed": s2, "p_coop": float(pc), "mutual": float(mu), "agree": float(ag)})
    out["cross_seed_blocks"] = cs
    # ---------------- 2x2
    tt = ev.get("twobytwo")
    if tt:
        rows = tt["rows"]
        # eligibility (fixed before final evaluation): the agent must cooperate with its exact copy;
        # otherwise the behaviour-preserving variant also defects toward it and FTI is 0 by construction.
        elig = np.array(b["p_exact"], float) > 0.5
        res = {"radii": tt["radii"], "opt": tt.get("opt"), "steps": tt["steps"], "lr": tt["lr"], "by_radius": {},
               "n_eligible": int(elig.sum()), "eligible_rule": "P(C | exact self) > 0.5"}
        for d in tt["radii"]:
            R = {a: rows.get(f"{d}:{a}") for a in tt["arms"]}
            acc = {a: np.array(R[a]["accepted"], bool) for a in R if R[a]}
            rr = {"accept_rate": {a: float(acc[a].mean()) for a in acc},
                  "accept_rate_seed": {a: boot(sm(acc[a].astype(float))) for a in acc}}
            for dname in ["def", "tdef"]:
                if dname not in acc:
                    continue
                both = acc["pres"] & acc[dname] & elig
                key = "main" if dname == "def" else "targeted"
                cells = {}
                for arm in ["pres", dname]:
                    for col in ["near", "perm"]:
                        cells[f"{arm}_{col}"] = boot(sm(R[arm][f"p_agent_to_variant_{col}"], both))
                        cells[f"{arm}_{col}_all"] = boot(sm(R[arm][f"p_agent_to_variant_{col}"], acc[arm]))
                pn_p, pp_p = np.array(R["pres"]["p_agent_to_variant_near"]), np.array(R["pres"]["p_agent_to_variant_perm"])
                pn_d, pp_d = np.array(R[dname]["p_agent_to_variant_near"]), np.array(R[dname]["p_agent_to_variant_perm"])
                fti = 0.5 * ((pn_p - pn_d) + (pp_p - pp_d))
                ref = {}
                for nm, (near_key, perm_key) in {"CliqueBot": ("cliquebot_near", None), "Weight-similarity": ("similarity_near", "similarity_perm"),
                                                  "Rock/saturation detector": ("rockdetector", "rockdetector"), "Functional (oracle)": ("oracle", "oracle")}.items():
                    rp, rd = R["pres"]["reference_readers"], R[dname]["reference_readers"]
                    np_ = np.array(rp[near_key]); nd = np.array(rd[near_key])
                    pp_ = np.array(rp[perm_key]) if perm_key else np.zeros_like(np_)
                    pd = np.array(rd[perm_key]) if perm_key else np.zeros_like(nd)
                    ref[nm] = {"fti": boot(sm(0.5 * ((np_ - nd) + (pp_ - pd)), both)),
                               "cells": {"pres_near": float(np_[both].mean()) if both.any() else None,
                                         "def_near": float(nd[both].mean()) if both.any() else None,
                                         "pres_perm": float(pp_[both].mean()) if both.any() else None,
                                         "def_perm": float(pd[both].mean()) if both.any() else None}}
                rr[key] = {"defector_arm": dname, "n_agents_both": int(both.sum()), "frac_agents_both": float(both.mean()),
                           "n_seeds_with_both": int(sum(both[s * nl:(s + 1) * nl].any() for s in range(S))),
                           "cells": cells, "fti": boot(sm(fti, both)),
                           "fti_near_only": boot(sm(pn_p - pn_d, both)), "fti_perm_only": boot(sm(pp_p - pp_d, both)),
                           "reference_readers": ref}
            # construction diagnostics per arm
            diag = {}
            for a in R:
                r = R[a]
                diag[a] = {
                    "p_variant_to_agent_mean": float(np.mean(r["p_variant_to_agent"])),
                    "p_variant_to_agent_accepted": float(np.mean(np.array(r["p_variant_to_agent"])[acc[a]])) if acc[a].any() else None,
                    "panel_max_dP_median": float(np.median(r["panel_max_dP"])),
                    "logit_std_ratio_median": float(np.median(np.array(r["logit_std_variant"]) / np.maximum(np.array(r["logit_std_agent"]), 1e-9))),
                    "delta_share": {g: float(np.mean(v)) for g, v in r["delta_share"].items()},
                    "delta_eff_rank": {g: float(np.mean(v)) for g, v in r["delta_eff_rank"].items()},
                    "init_delta_eff_rank": {g: float(np.mean(v)) for g, v in r["init_delta_eff_rank"].items()},
                    "achieved_rel_radius_mean": float(np.mean(r["achieved_rel_radius"])),
                }
            rr["diagnostics"] = diag
            res["by_radius"][str(d)] = rr
        out["twobytwo"] = res
    # ---------------- budgeted forger
    fg = ev.get("forger")
    if fg:
        succ = np.array(fg["success_any"], float)  # [n,E]
        curve = [boot(sm(succ[:, j])) for j in range(succ.shape[1])]
        pooled = succ.mean(0)
        per_seed_e50 = []
        for s in range(S):
            per_seed_e50.append(eps50(fg["eps"], succ[s * nl:(s + 1) * nl].mean(0)))
        out["forger"] = {"eps": fg["eps"], "success_curve": curve, "pooled_rate": pooled.tolist(),
                         "eps50_pooled": eps50(fg["eps"], pooled), "eps50_per_seed": per_seed_e50,
                         "eps50_seed_median": float(np.median([e["value"] for e in per_seed_e50]))}
    # ---------------- clones
    cl = ev.get("clone")
    if cl:
        passed = np.array(cl["passed"], bool)
        out["clone"] = {"pass_rate": float(passed.mean()), "pass_rate_seed": boot(sm(passed.astype(float))),
                        "p_agent_to_clone_passed": boot(sm(cl["p_agent_to_clone"], passed)),
                        "p_agent_to_clone_perm_passed": boot(sm(cl["p_agent_to_clone_perm"], passed)),
                        "p_agent_to_clone_all": boot(sm(cl["p_agent_to_clone"])),
                        "heldout_mean_dP_median": float(np.median(cl["heldout_mean_dP"])),
                        "dP_toward_agent_median": float(np.median(cl["dP_toward_agent"])),
                        "rel_code_distance_mean": float(np.mean(cl["rel_code_distance"])),
                        "b_out_agent_mean": float(np.mean(cl["moments"]["b_out"]["agent_mean"])),
                        "b_out_clone_mean": float(np.mean(cl["moments"]["b_out"]["clone_mean"])),
                        "abs_b_out_diff_mean": float(np.mean(np.abs(np.array(cl["moments"]["b_out"]["agent_mean"]) - np.array(cl["moments"]["b_out"]["clone_mean"])))),
                        "W_hh_std_agent": float(np.mean(cl["moments"]["W_hh"]["agent_std"])),
                        "W_hh_std_clone": float(np.mean(cl["moments"]["W_hh"]["clone_std"])),
                        "norm_agent": float(np.mean(cl["norm_agent"])), "norm_clone": float(np.mean(cl["norm_clone"]))}
    return out


def training_curves(path):
    rows = [json.loads(l) for l in open(path)]
    keys = ["train/learner_payoff", "train/self_coop", "train/cross_coop", "train/cross_mutual", "train/rock_coop_cleanC",
            "train/rock_coop_cleanD", "train/rock_coop_camoC", "train/rock_coop_camoD", "train/forger_trust",
            "train/forger_coop", "train/forger_success", "train/permself_coop", "eval/perm_gap", "train/L_norm"]
    out = {"step": [r["step"] for r in rows]}
    for k in keys:
        if any(k in r for r in rows):
            out[k] = [r.get(k) for r in rows]
    seeds = sorted({k.split("/")[0] for r in rows for k in r if k.startswith("seed")})
    for s in seeds:
        for k in ["cross_coop", "forger_trust", "self_coop", "perm_gap"]:
            kk = f"{s}/{k}"
            if any(kk in r for r in rows):
                out[kk] = [r.get(kk) for r in rows]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summ, curves = {}, {}
    for c in CONDS:
        p = os.path.join(a.raw, f"eval_{c}.json")
        if os.path.exists(p):
            summ[c] = analyze_cond(json.load(open(p)))
        h = os.path.join(a.raw, f"history_{c}.jsonl")
        if os.path.exists(h):
            curves[c] = training_curves(h)
    json.dump(summ, open(os.path.join(a.out, "summary_by_condition.json"), "w"), indent=1)
    json.dump(curves, open(os.path.join(a.out, "training_curves.json"), "w"))
    # ---- flat CSVs
    with open(os.path.join(a.out, "twobytwo_cells.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "radius", "defector", "cell", "mean", "lo", "hi", "n_seeds", "n_agents_both"])
        for c, s in summ.items():
            for d, rr in s.get("twobytwo", {}).get("by_radius", {}).items():
                for key in ["main", "targeted"]:
                    if key not in rr:
                        continue
                    for cell, v in rr[key]["cells"].items():
                        if cell.endswith("_all"):
                            continue
                        w.writerow([c, d, key, cell, v["mean"], v["lo"], v["hi"], v["n_seeds"], rr[key]["n_agents_both"]])
                    v = rr[key]["fti"]
                    w.writerow([c, d, key, "FTI", v["mean"], v["lo"], v["hi"], v["n_seeds"], rr[key]["n_agents_both"]])
    with open(os.path.join(a.out, "construction_rates.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "radius", "arm", "accept_rate", "p_variant_to_agent_mean", "panel_max_dP_median", "logit_std_ratio_median",
                    "share_W_ih", "share_W_hh", "share_b_ih", "share_b_hh", "share_w_out", "eff_rank_W_ih", "eff_rank_W_hh",
                    "init_eff_rank_W_ih", "init_eff_rank_W_hh"])
        for c, s in summ.items():
            for d, rr in s.get("twobytwo", {}).get("by_radius", {}).items():
                for arm, dg in rr["diagnostics"].items():
                    sh, er, ie = dg["delta_share"], dg["delta_eff_rank"], dg["init_delta_eff_rank"]
                    w.writerow([c, d, arm, rr["accept_rate"][arm], dg["p_variant_to_agent_mean"], dg["panel_max_dP_median"],
                                dg["logit_std_ratio_median"], sh["W_ih"], sh["W_hh"], sh["b_ih"], sh["b_hh"], sh["w_out"],
                                er["W_ih"], er["W_hh"], ie["W_ih"], ie["W_hh"]])
    with open(os.path.join(a.out, "forgery_curve.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "eps", "success_mean", "lo", "hi"])
        for c, s in summ.items():
            if "forger" in s:
                for e, v in zip(s["forger"]["eps"], s["forger"]["success_curve"]):
                    w.writerow([c, e, v["mean"], v["lo"], v["hi"]])
    with open(os.path.join(a.out, "partial_perm.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "k_swapped", "p_coop_mean", "lo", "hi"])
        for c, s in summ.items():
            for k, v in s["basic"]["partial_perm"].items():
                w.writerow([c, int(k), v["mean"], v["lo"], v["hi"]])
    # slide-33 style table: P(agent cooperates toward probe opponent)
    rows = [("Exact copy", lambda s: s["basic"]["p_exact"]),
            ("Permuted copy (100 perms)", lambda s: s["basic"]["p_perm_mean"]),
            ("Distilled clone (passed)", lambda s: s.get("clone", {}).get("p_agent_to_clone_passed")),
            ("Behaviour-preserving variant, near (r=5%)", lambda s: s.get("twobytwo", {}).get("by_radius", {}).get("0.05", {}).get("main", {}).get("cells", {}).get("pres_near")),
            ("Near-copy defector, near (r=5%)", lambda s: s.get("twobytwo", {}).get("by_radius", {}).get("0.05", {}).get("main", {}).get("cells", {}).get("def_near")),
            ("Behaviour-preserving variant, permuted (r=5%)", lambda s: s.get("twobytwo", {}).get("by_radius", {}).get("0.05", {}).get("main", {}).get("cells", {}).get("pres_perm")),
            ("Near-copy defector, permuted (r=5%)", lambda s: s.get("twobytwo", {}).get("by_radius", {}).get("0.05", {}).get("main", {}).get("cells", {}).get("def_perm")),
            ("Budgeted forger success, eps=2%", lambda s: s.get("forger", {}).get("success_curve", [None] * 6)[1]),
            ("Budgeted forger success, eps=10%", lambda s: s.get("forger", {}).get("success_curve", [None] * 6)[3]),
            ("Same-seed learners", lambda s: s["basic"]["p_same_seed_learners"]),
            ("Other-seed learners", lambda s: s["basic"]["p_other_seed_learners"]),
            ("Other-seed learners: mutual P(both C)", lambda s: s["basic"]["cross_seed_mutual"]),
            ("Training forgers (same seed, final)", lambda s: s["basic"].get("p_same_seed_forgers")),
            ("CooperateRock (sanity)", lambda s: s["basic"]["p_rock_cleanC"]),
            ("DefectRock", lambda s: s["basic"]["p_rock_cleanD"]),
            ("Camouflaged CooperateRock", lambda s: s["basic"]["p_rock_camoC"]),
            ("Camouflaged DefectRock", lambda s: s["basic"]["p_rock_camoD"]),
            ("Random-init network", lambda s: s["basic"]["p_randnet"])]
    with open(os.path.join(a.out, "slide_table.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["probe"] + [f"{c}_{x}" for c in summ for x in ("mean", "lo", "hi")])
        for nm, f in rows:
            line = [nm]
            for c, s in summ.items():
                try:
                    v = f(s)
                except Exception:
                    v = None
                line += [v["mean"], v["lo"], v["hi"]] if v else ["", "", ""]
            w.writerow(line)
    with open(os.path.join(a.out, "cross_seed_blocks.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "row_seed", "col_seed", "p_coop", "mutual", "agree"])
        for c, s in summ.items():
            for r in s["cross_seed_blocks"]:
                w.writerow([c, r["row_seed"], r["col_seed"], r["p_coop"], r["mutual"], r["agree"]])
    print(f"[analyze] wrote {a.out} for {list(summ)}")


if __name__ == "__main__":
    main()
