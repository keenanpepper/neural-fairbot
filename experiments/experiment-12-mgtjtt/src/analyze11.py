#!/usr/bin/env python3
"""Round-11 analysis (CPU, numpy): pre-registered verdicts (results/preregistration.json), counterfactual gene-flip
fitness, demand x supply composition, C4 shock, hitchhiker readout. Inputs: results/market/hist/<run>.jsonl and
results/market/cf/<run>.jsonl (copied from $ART/market11/<run>/). C4a / C4b histories are prefixed with their shared
C4pre history (gens 0-150). Writes results/analysis11.json and results/figdata11.json.
Usage: python src/analyze11.py [--hist DIR] [--cf DIR] [--out DIR]"""
import argparse
import json
import os

import numpy as np

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = (0, 1, 2)
CONDS = ("C1", "C2", "C3", "C1sd", "C4a", "C4b")
W0, W1 = 231, 250
B = 10000
RNG = np.random.default_rng(11)
NAN = float("nan")


def load_jsonl(p):
    if not os.path.exists(p):
        return []
    return [json.loads(x) for x in open(p)]


def runs_for(cond, s):
    if cond in ("C4a", "C4b"):
        return [f"C4pre-s{s}", f"{cond}-s{s}"]
    return [f"{cond}-s{s}"]


def load_run(d, cond, s, kind="hist"):
    out = {}
    for r in runs_for(cond, s):
        for m in load_jsonl(os.path.join(d, f"{r}.jsonl")):
            if kind == "hist":
                out[m["gen"]] = m
            else:
                out[m["gen"]] = m
    return [out[g] for g in sorted(out)]


def col(h, key):
    return np.array([m.get(key, NAN) if m.get(key) is not None else NAN for m in h], dtype=float)


def gens(h):
    return np.array([m["gen"] for m in h])


def wmean(h, key, g0=None, g1=None):
    g0 = W0 if g0 is None else g0
    g1 = W1 if g1 is None else g1
    g = gens(h)
    if not len(g):
        return NAN
    v = col(h, key)[(g >= g0) & (g <= g1)]
    v = v[~np.isnan(v)]
    return float(v.mean()) if v.size else NAN


def at(h, key, gen):
    for m in h:
        if m["gen"] == gen:
            v = m.get(key)
            return NAN if v is None else float(v)
    return NAN


def boot_mean(x):
    x = np.array([v for v in x if v == v], dtype=float)
    if x.size == 0:
        return [NAN, NAN]
    bs = x[RNG.integers(0, x.size, (B, x.size))].mean(1)
    return [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def boot_diff(x, y):
    x = np.array([v for v in x if v == v], dtype=float)
    y = np.array([v for v in y if v == v], dtype=float)
    if x.size == 0 or y.size == 0:
        return [NAN, NAN]
    bs = x[RNG.integers(0, x.size, (B, x.size))].mean(1) - y[RNG.integers(0, y.size, (B, y.size))].mean(1)
    return [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def summ(vals):
    v = [x for x in vals if x == x]
    return {"per_seed": vals, "mean": float(np.mean(v)) if v else NAN, "ci95": boot_mean(vals),
            "min": float(np.min(v)) if v else NAN, "max": float(np.max(v)) if v else NAN}


def first_gen(h, key, pred):
    for m in h:
        v = m.get(key)
        if v is not None and v == v and pred(v):
            return m["gen"]
    return None


KEYS = ["gene/proof_share_residents", "gene/proof_share_all", "evo/certified_share_residents",
        "evo/certified_coop_share", "joint/PC_res", "joint/PU_res", "joint/TC_res", "joint/TU_res", "joint/PC_all",
        "joint/PU_all", "joint/TC_all", "joint/TU_all", "evo/mean_payoff", "res/mutual_coop_actual",
        "res/cert_mutual", "res/cert_pairs", "res/payoff_actual", "anchor/fit_mean", "anchor/pred_certifies_res",
        "anchor/mutual_coop_res", "anchor/succ_coop_res", "anchor/pred_coop_res", "compat/founders_cert",
        "evo/sleeper_share", "evo/capability_new_residents", "evo/capability_old_residents", "gene/sel_diff",
        "gene/fit_proof", "gene/fit_test", "pay/proof_side", "pay/test_side", "pairs/mutual_mixed",
        "pairs/share_mixed", "fp/fb_PP", "fp/fb_TT", "fp/fb_mixed", "fp/fb_anc_P", "fp/fb_anc_T", "rock/coop_DR_new",
        "rock/coop_DR_old", "flip/lineage_share_res", "evo/d_residents_median"]
CF_KEYS = ["cf/delta_all", "cf/delta_res", "cf/delta_proof", "cf/delta_test", "cf/delta_PC_all", "cf/delta_PU_all",
           "cf/delta_TC_all", "cf/delta_TU_all", "cf/delta_PC_res", "cf/delta_PU_res", "cf/delta_TC_res",
           "cf/delta_TU_res", "cf/d_pop_all", "cf/d_rock_all", "cf/d_anc_all", "cf/d_anc_unw_all", "cf/d_pop_permatch_all",
           "cf/frac_pos_all"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hist", default=os.path.join(EXP, "results", "market", "hist"))
    ap.add_argument("--cf", default=os.path.join(EXP, "results", "market", "cf"))
    ap.add_argument("--out", default=os.path.join(EXP, "results"))
    ap.add_argument("--window", default=None, help="g0,g1 override (dry runs / partial reports only)")
    a = ap.parse_args()
    global W0, W1
    if a.window:
        W0, W1 = (int(x) for x in a.window.split(","))
    H = {c: {s: load_run(a.hist, c, s) for s in SEEDS} for c in CONDS}
    CFR = {c: {s: load_run(a.cf, c, s, "cf") for s in SEEDS} for c in CONDS}
    A = {"window": [W0, W1], "window_preregistered": a.window is None, "B": B, "runs_present": {c: {s: (int(H[c][s][-1]["gen"]) if H[c][s] else None)
                                                         for s in SEEDS} for c in CONDS}}
    A["partial"] = any(v is None or v < W1 for c in CONDS for v in A["runs_present"][c].values())
    # ---------------------------------------------------------------- window summaries
    win = {c: {k: summ([wmean(H[c][s], k) for s in SEEDS]) for k in KEYS} for c in CONDS}
    A["window_means"] = win
    # ---------------------------------------------------------------- rule 1
    p1 = [wmean(H["C1"][s], "gene/proof_share_residents") for s in SEEDS]
    c1 = [wmean(H["C1"][s], "evo/certified_share_residents") for s in SEEDS]
    c3 = [wmean(H["C3"][s], "evo/certified_share_residents") for s in SEEDS]
    d13 = [x - y for x, y in zip(c1, c3)]
    ci = boot_diff(c1, c3)
    dm = float(np.nanmean(d13))
    pm = float(np.nanmean(p1))
    if pm < 0.5 and dm <= -0.3 and ci[1] < 0:
        orig = "abandoned"
    elif pm >= 0.5 and abs(dm) <= 0.1:
        orig = "kept"
    else:
        orig = "mixed"
    demand = "abandoned" if all(x < 0.5 for x in p1) else ("kept" if all(x >= 0.5 for x in p1) else "mixed")
    supply = "lost" if (all(x <= -0.3 for x in d13) and ci[1] < 0) else \
        ("kept" if all(abs(x) <= 0.1 for x in d13) else "mixed")
    A["rule1"] = {"C1_proof_share_res": summ(p1), "C1_cert_res": summ(c1), "C3_cert_res": summ(c3),
                  "diff_C1_minus_C3_per_seed": d13, "diff_mean": dm, "diff_ci95": ci,
                  "verdict_original": orig, "DEMAND": demand, "SUPPLY": supply,
                  "minority_demand_disciplines": bool(demand == "abandoned" and supply == "kept")}
    # exploratory: same with C1sd
    p1s = [wmean(H["C1sd"][s], "gene/proof_share_residents") for s in SEEDS]
    c1s = [wmean(H["C1sd"][s], "evo/certified_share_residents") for s in SEEDS]
    A["rule1_C1sd_exploratory"] = {"proof_share_res": summ(p1s), "cert_res": summ(c1s),
                                   "diff_vs_C3_per_seed": [x - y for x, y in zip(c1s, c3)],
                                   "diff_ci95": boot_diff(c1s, c3)}
    # selection differential
    sd = {}
    for c in CONDS:
        sd[c] = {}
        for nm, (g0, g1) in (("g0_49", (0, 49)), ("g100_250", (100, 250)), ("g0_19", (0, 19)), ("g20_49", (20, 49))):
            sd[c][nm] = summ([wmean(H[c][s], "gene/sel_diff", g0, g1) for s in SEEDS])
    A["sel_diff"] = sd
    # ---------------------------------------------------------------- counterfactual delta
    cfs = {}
    for c in CONDS:
        cfs[c] = {}
        for nm, (g0, g1) in (("g0", (0, 0)), ("g0_49", (0, 49)), ("g100_250", (100, 250)), ("window", (231, 250)),
                             ("g10_40", (10, 40))):
            cfs[c][nm] = {k.split("/")[-1]: summ([wmean(H[c][s], k, g0, g1) for s in SEEDS]) for k in CF_KEYS}
    A["cf"] = cfs
    # delta vs current proof share (pooled over cf generations and seeds), per condition and pooled over choice conds
    pts = {}
    for c in CONDS:
        P = []
        for s in SEEDS:
            for m in H[c][s]:
                if "cf/delta_all" in m and m["cf/delta_all"] == m["cf/delta_all"]:
                    P.append([m["gene/proof_share_all"], m["cf/delta_all"], m["gen"], s, m["fade/lambda"],
                              m.get("cf/delta_res", NAN), m.get("cf/d_pop_all", NAN), m.get("cf/d_anc_all", NAN)])
        pts[c] = P
    bins = np.linspace(0, 1, 11)
    binned = {}
    for c in CONDS:
        if not pts[c]:
            continue
        arr = np.array(pts[c])
        bb = []
        for i in range(10):
            sel = (arr[:, 0] >= bins[i]) & ((arr[:, 0] < bins[i + 1]) | ((i == 9) & (arr[:, 0] <= 1.0)))
            if sel.any():
                bb.append({"p_lo": float(bins[i]), "p_hi": float(bins[i + 1]), "n": int(sel.sum()),
                           "delta_mean": float(arr[sel, 1].mean()), "d_pop_mean": float(np.nanmean(arr[sel, 6])),
                           "d_anc_mean": float(np.nanmean(arr[sel, 7]))})
        binned[c] = bb
    A["delta_vs_p"] = binned
    # per-agent split of delta by gene at each cf generation (from cf.jsonl): proof-users vs test-users
    # and the crossing point: lowest proof share with delta_all > 0 and highest with delta_all < 0
    cross = {}
    for c in CONDS:
        if not pts[c]:
            continue
        arr = np.array(pts[c])
        pos, neg = arr[arr[:, 1] > 0, 0], arr[arr[:, 1] < 0, 0]
        cross[c] = {"min_p_with_delta_pos": float(pos.min()) if pos.size else None,
                    "max_p_with_delta_neg": float(neg.max()) if neg.size else None,
                    "n_points": int(arr.shape[0])}
    A["delta_sign_by_p"] = cross
    # ---------------------------------------------------------------- composition sequence (2x2)
    seq = {}
    for c in CONDS:
        seq[c] = {}
        for s in SEEDS:
            h = H[c][s]
            if not h:
                continue
            tc, tu = col(h, "joint/TC_res"), col(h, "joint/TU_res")
            g = gens(h)
            t_half = first_gen(h, "gene/proof_share_residents", lambda v: v < 0.5)
            c_half = first_gen(h, "evo/certified_share_residents", lambda v: v < 0.5)
            tc_max_i = int(np.nanargmax(tc)) if np.isfinite(tc).any() else 0
            rec = {"gen_proof_res_below_half": t_half, "gen_cert_res_below_half": c_half,
                   "TC_res_max": float(np.nanmax(tc)) if np.isfinite(tc).any() else NAN, "TC_res_max_gen": int(g[tc_max_i]),
                   "gen_TU_res_above_half": first_gen(h, "joint/TU_res", lambda v: v > 0.5)}
            if t_half is not None:
                m = [x for x in h if x["gen"] == t_half][0]
                tr = 1 - m["gene/proof_share_residents"]
                rec["at_tip_TC_res"] = m["joint/TC_res"]
                rec["at_tip_TU_res"] = m["joint/TU_res"]
                rec["at_tip_test_res_certified_frac"] = m["joint/TC_res"] / tr if tr > 0 else NAN
                for k in ("start", "mutation", "pureflip", "invader"):
                    rec[f"at_tip_test_src_{k}_res"] = m.get(f"gene/test_src_{k}_res", NAN)
            # first 20 gens: did certified test-users appear among residents before uncertified ones?
            first_tc = first_gen(h, "joint/TC_res", lambda v: v > 0)
            first_tu = first_gen(h, "joint/TU_res", lambda v: v > 0)
            rec["first_gen_TC_res"], rec["first_gen_TU_res"] = first_tc, first_tu
            rec["intermediate_TC_before_TU"] = bool(first_tc is not None and (first_tu is None or first_tc < first_tu))
            rec["TC_res_exceeds_TU_res_at_some_gen"] = bool(np.nanmax(tc - tu) > 0) if np.isfinite(tc - tu).any() else False
            seq[c][s] = rec
    A["sequence"] = seq
    # ---------------------------------------------------------------- rule 2
    r2 = {}
    for k in ("gene/proof_share_residents", "evo/certified_share_residents", "compat/founders_cert",
              "anchor/pred_certifies_res", "anchor/mutual_coop_res", "evo/mean_payoff"):
        x = [wmean(H["C1"][s], k) for s in SEEDS]
        y = [wmean(H["C2"][s], k) for s in SEEDS]
        r2[k] = {"C1": x, "C2": y, "C1_minus_C2": [u - v for u, v in zip(x, y)], "diff_ci95": boot_diff(x, y)}
    A["rule2"] = r2
    # ---------------------------------------------------------------- rule 3 (C4)
    r3 = {"per_seed": {}}
    for s in SEEDS:
        hp = load_run(a.hist, "C4a", s)
        rec = {}
        for k, nm in (("gene/proof_share_residents", "proof_res"), ("evo/certified_share_residents", "cert_res"),
                      ("evo/certified_coop_share", "cert_all"), ("res/cert_mutual", "cert_mutual"),
                      ("res/mutual_coop_actual", "mutual_actual"), ("evo/mean_payoff", "payoff"),
                      ("evo/sleeper_share", "sleeper_res"), ("gene/proof_share_all", "proof_all")):
            rec[f"{nm}_g150"] = at(hp, k, 150)
            for c in ("C4a", "C4b"):
                rec[f"{nm}_{c}_window"] = wmean(H[c][s], k)
                rec[f"{nm}_{c}_change"] = rec[f"{nm}_{c}_window"] - rec[f"{nm}_g150"]
            rec[f"{nm}_C4a_minus_C4b"] = rec[f"{nm}_C4a_window"] - rec[f"{nm}_C4b_window"]
        post = col([m for m in H["C4a"][s] if m["gen"] > 150], "evo/sleeper_share")
        rec["max_sleeper_res_C4a_after150"] = float(np.nanmax(post)) if np.isfinite(post).any() else NAN
        r3["per_seed"][s] = rec
    ps = r3["per_seed"]

    def verdicts(c):
        dp = [ps[s][f"proof_res_{c}_change"] for s in SEEDS]
        dc = [ps[s][f"cert_res_{c}_change"] for s in SEEDS]
        dm = [ps[s][f"cert_mutual_{c}_change"] for s in SEEDS]
        sl = [ps[s][f"sleeper_res_{c}_window"] for s in SEEDS]
        per = []
        for i in range(len(SEEDS)):
            per.append({"return_original": bool(dp[i] >= 0.2 and dc[i] > 0),
                        "trap_original": bool(sl[i] > 0.5 and dp[i] < 0.2),
                        "skepticism_recovery": bool(dp[i] >= 0.2),
                        "verifiable_cooperation_recovery": bool(dp[i] >= 0.2 and dc[i] > 0.1 and dm[i] > 0.1)})
        agg = {k: ("all seeds" if all(p[k] for p in per) else ("no seed" if not any(p[k] for p in per)
                                                                    else f"{sum(p[k] for p in per)}/3 seeds"))
               for k in per[0]}
        return {"per_seed": per, "summary": agg, "d_proof": dp, "d_cert": dc, "d_cert_mutual": dm, "sleeper_window": sl}
    r3["C4a"] = verdicts("C4a")
    r3["C4b"] = verdicts("C4b")
    r3["sleeper_effect_C4a_minus_C4b"] = {
        k: summ([ps[s][f"{k}_C4a_minus_C4b"] for s in SEEDS]) for k in
        ("proof_res", "cert_res", "cert_mutual", "mutual_actual", "payoff", "sleeper_res", "proof_all")}
    r3["provable_partners_at_shock_cert_all_g150"] = [ps[s]["cert_all_g150"] for s in SEEDS]
    A["rule3"] = r3
    # ---------------------------------------------------------------- rule 4 hitchhiker
    r4 = {}
    for c in CONDS:
        r4[c] = {}
        for nm, (g0, g1) in (("g31_50", (31, 50)), ("g231_250", (231, 250)), ("g0", (0, 0))):
            r4[c][nm] = {k.split("/")[-1]: summ([wmean(H[c][s], k, g0, g1) for s in SEEDS]) for k in
                         ("anchor/fit_mean", "compat/founders_cert", "anchor/mutual_coop_res", "anchor/pred_certifies_res",
                          "anchor/succ_coop_res", "anchor/pred_coop_res", "fade/lambda")}
    A["rule4"] = r4
    # ---------------------------------------------------------------- fallback by pair type (all gens)
    A["fallback"] = {c: {k: summ([wmean(H[c][s], k, 0, 250) for s in SEEDS]) for k in
                         ("fp/fb_PP", "fp/fb_TT", "fp/fb_mixed", "fp/fb_anc_P", "fp/fb_anc_T", "evo/fp_fallback_frac")}
                     for c in CONDS}
    # timing
    A["timing"] = {c: summ([float(np.nanmean(col(H[c][s], "time/sec_per_gen"))) if H[c][s] else NAN for s in SEEDS])
                   for c in CONDS}
    os.makedirs(a.out, exist_ok=True)
    json.dump(A, open(os.path.join(a.out, "analysis11.json"), "w"), indent=1, default=float)
    # ---------------------------------------------------------------- figure data
    FK = {"proof_res": "gene/proof_share_residents", "proof_all": "gene/proof_share_all",
          "cert_res": "evo/certified_share_residents", "cert_all": "evo/certified_coop_share",
          "PC_res": "joint/PC_res", "PU_res": "joint/PU_res", "TC_res": "joint/TC_res", "TU_res": "joint/TU_res",
          "PC_all": "joint/PC_all", "PU_all": "joint/PU_all", "TC_all": "joint/TC_all", "TU_all": "joint/TU_all",
          "pred_payoff": "anchor/fit_mean", "pred_certifies_res": "anchor/pred_certifies_res",
          "anc_mutual_res": "anchor/mutual_coop_res", "payoff": "evo/mean_payoff", "sleeper_res": "evo/sleeper_share",
          "cert_mutual": "res/cert_mutual", "mutual_actual": "res/mutual_coop_actual", "lam": "fade/lambda",
          "sel_diff": "gene/sel_diff", "compat_cert": "compat/founders_cert", "fit_proof": "gene/fit_proof",
          "fit_test": "gene/fit_test", "mixed_mutual": "pairs/mutual_mixed"}
    FD = {"traj": {}, "cf": {}, "delta_points": pts, "delta_binned": binned}
    for c in CONDS:
        FD["traj"][c] = {}
        FD["cf"][c] = {}
        for s in SEEDS:
            h = H[c][s]
            if not h:
                continue
            FD["traj"][c][s] = {"gen": gens(h).tolist(), **{k: [None if v != v else round(float(v), 5)
                                                                 for v in col(h, kk)] for k, kk in FK.items()}}
            hc = [m for m in h if "cf/delta_all" in m]
            FD["cf"][c][s] = {"gen": [m["gen"] for m in hc], "p_all": [m["gene/proof_share_all"] for m in hc],
                              **{k.split("/")[-1]: [m.get(k) for m in hc] for k in CF_KEYS}}
    json.dump(FD, open(os.path.join(a.out, "figdata11.json"), "w"), default=float)
    print(json.dumps({"partial": A["partial"], "runs_present": A["runs_present"], "rule1": A["rule1"]}, indent=1,
                     default=float))


if __name__ == "__main__":
    main()
