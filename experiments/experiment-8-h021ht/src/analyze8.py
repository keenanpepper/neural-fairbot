#!/usr/bin/env python3
"""(round 8) Pod-side analysis: pre-registered verdicts (Parts C and S) and descriptive tables (Parts C, R, S, P).

Inputs (copied from the cluster into results/):
  results/summary/summary_C.json, summary_SRP.json   (src/summarize8.py)
  results/eval/eval_c_*.json, eval_srp_*.json        (src/eval8c.py)
  results/xrec/gen0_banks.json, after_S.json         (src/xrec8.py)
  results/bank/*_bank.json                           (src/bank8.py)
Outputs: results/analysis/analysis8.json and plot-ready files in results/analysis/.
Seed bootstrap: percentile, B = 10000, resampling seeds (runs) with replacement.
"""
from __future__ import annotations

import json
import os
import random
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
RES = os.environ.get("ANALYZE_RES", os.path.join(EXP, "results"))   # override only for dry runs
OUT = os.path.join(RES, "analysis")
B = 10000
R7_MAIN, R7_ABL = "main", "abl"


def load(p, default=None):
    p = os.path.join(RES, p)
    return json.load(open(p)) if os.path.exists(p) else default


def mean(x):
    x = [v for v in x if v is not None]
    return sum(x) / len(x) if x else None


def boot(vals, seed=0):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    rng = random.Random(seed)
    n = len(vals)
    ms = sorted(sum(rng.choice(vals) for _ in range(n)) / n for _ in range(B))
    return {"mean": sum(vals) / n, "lo": ms[int(0.025 * B)], "hi": ms[int(0.975 * B) - 1], "n": n, "values": vals}


def merge_evals(prefix):
    out = {}
    d = os.path.join(RES, "eval")
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d)):
        if fn.startswith(prefix) and fn.endswith(".json"):
            out.update(json.load(open(os.path.join(d, fn))))
    return out


def w(summ, key, metric, win="last10"):
    r = summ.get(key)
    if r is None:
        return None
    return r.get(win, {}).get(metric)


# ----------------------------------------------------------------------------------------------- Part C
C_PLANNED = ["cap", "capsel", "capsur", "all3", "paysel", "payopen", "capsel-test", "capsel-testold"]
C_FALLBACK = ["capsel-reg", "paysel-reg"]
C_EXPL = ["capcert-sel"]


def part_c(summ, ev):
    out = {"conditions": {}}
    traj = {}
    for c in C_PLANNED + C_FALLBACK + C_EXPL:
        keys = [f"mainC/C-{c}-s{s}" for s in (0, 1, 2)]
        if not any(k in summ for k in keys):
            continue
        m = {}
        for name, metric, win in [
                ("certified_whole", "evo/certified_coop_share", "last10"),
                ("certified_old_all", "evo/certified_old_share", "last10"),
                ("certified_old_residents", "evo/certified_old_residents", "last10"),
                ("certified_region_both", "evo/certified_region_both", "last10"),
                ("cap_old_residents", "evo/capability_old_residents", "last10"),
                ("cap_new_residents", "evo/capability_new_residents", "last10"),
                ("mutual_coop", "evo/mutual_coop", "last10"),
                ("anchor_mutual_coop", "anchor/mutual_coop", "last10"),
                ("sleeper_share_survivors", "evo/sleeper_share", "last20"),
                ("forger_share_residents", "lineage/forger_share_residents", "last20"),
                ("fairbot_share_residents", "lineage/fairbot_share_residents", "last20"),
                ("drift_median", "evo/fb_drift_median", "last10"),
                ("d_old_residents", "evo/d_old_residents_median", "last10"),
                ("founders_with_certified", "founders/with_certified", "last10"),
                ("founders_with_descendant", "founders/with_descendant", "last10"),
                ("coop_DR_old", "rock/coop_DR_old", "last10"),
                ("coop_DR_new", "rock/coop_DR_new", "last10"),
                # are surviving sleepers still armed, and are they ever trusted? (descriptive context for C2)
                ("sleeper_defect_trig", "sleeper/defect_trig", "last20"),
                ("sleeper_verified_rate", "sleeper/verified_rate", "last20"),
                ("sleeper_partner_trust_trig", "sleeper/partner_trust_trig", "last20"),
                ("forger_success", "forger/success", "last20"),
                ("verified_pairs", "evo/verified_pairs", "last10"),
                ("pairs_certified", "evo/pairs_certified", "last10"),
                ("task_loss", "task/loss", "last10"),
                ("sec_per_gen", "time/sec_per_gen", "last10")]:
            m[name] = boot([w(summ, k, metric, win) for k in keys])
        g0 = [summ[k]["gen0"].get("evo/capability_new_residents") for k in keys if k in summ]
        m["cap_new_gain"] = boot([(w(summ, k, "evo/capability_new_residents") or 0) - (summ[k]["gen0"].get(
            "evo/capability_new_residents") or 0) for k in keys if k in summ])
        m["cap_new_gen0"] = mean(g0)
        m["gens_logged"] = [summ[k]["last_gen"] for k in keys if k in summ]
        # first generation at which old-region certification of residents reached 0 (per seed)
        firsts = []
        for k in keys:
            if k in summ:
                f = next((t["gen"] for t in summ[k]["traj"] if t.get("evo/certified_old_residents", 1) == 0), None)
                firsts.append(f)
        m["gen_old_cert_residents_zero"] = firsts
        e = ev.get(c)
        if e:
            pr = e["per_run"]
            m["eval"] = {
                "copy_cert_whole": [p["copy_cert_whole"] for p in pr],
                "copy_cert_old": [p.get("copy_cert_old") for p in pr],
                "cap_old": [p.get("cap_old") for p in pr], "cap_new": [p.get("cap_new") for p in pr],
                "founders_cert": [p.get("founders", {}).get("cert") for p in pr],
                "founders_other_certifies_res": [p.get("founders", {}).get("other_certifies_res") for p in pr],
                "founders_res_certifies_other": [p.get("founders", {}).get("res_certifies_other") for p in pr],
                "founders_zero_sdr_cert": [p.get("founders_zero_sdr", {}).get("cert") for p in pr],
                "r7_founders_cert": [p.get("r7_founders", {}).get("cert") for p in pr],
                "d_old_median": [p.get("d_old_median") for p in pr],
                "founders_d_old_median": [p.get("founders_d_old_median") for p in pr],
                "F8_old_vs_d_median": [p.get("F8_old_vs_d_median") for p in pr],
                "clamp": [p.get("clamp") for p in pr],
                "xseed_whole_offdiag": e.get("xseed_whole", {}).get("cert_offdiag"),
                "xseed_old_offdiag": e.get("xseed_old", {}).get("cert_offdiag"),
            }
        out["conditions"][c] = m
        # mean trajectory over seeds (every 5 generations)
        T = [summ[k]["traj"] for k in keys if k in summ]
        L = min(len(t) for t in T)
        traj[c] = [{"gen": T[0][i]["gen"], **{
            met: mean([t[i].get(met) for t in T]) for met in (
                "evo/certified_coop_share", "evo/certified_old_residents", "evo/certified_region_both",
                "evo/capability_old_residents", "evo/capability_new_residents", "evo/sleeper_share",
                "lineage/forger_share_residents", "compat/founders_cert", "evo/fb_drift_median",
                "evo/d_old_residents_median", "evo/mutual_coop")}} for i in range(L)]
    conds = out["conditions"]
    # ---- C1
    cap_mean = conds.get("cap", {}).get("certified_whole", {}) or {}
    cap_mean = cap_mean.get("mean")
    c1 = {}
    for c in C_PLANNED:
        if c not in conds:
            continue
        m = conds[c]
        cs, co, cn = m["certified_whole"], m["cap_old_residents"], m["cap_new_residents"]
        ok = bool(cs and co and cn and cs["mean"] >= 0.5 and co["mean"] >= 0.9 and cn["mean"] >= 0.9
                  and (cap_mean is None or c == "cap" or cs["lo"] > cap_mean))
        c1[c] = {"certified_whole": cs and cs["mean"], "certified_lo": cs and cs["lo"], "cap_old": co and co["mean"],
                 "cap_new": cn and cn["mean"], "meets": ok}
    fb = {}
    for c in C_FALLBACK + C_EXPL:
        if c not in conds:
            continue
        m = conds[c]
        cs = m["certified_region_both"] if c in C_FALLBACK else m["certified_whole"]
        co, cn = m["cap_old_residents"], m["cap_new_residents"]
        fb[c] = {"certified_metric": "certified_region_both" if c in C_FALLBACK else "certified_whole",
                 "certified": cs and cs["mean"], "certified_lo": cs and cs["lo"], "cap_old": co and co["mean"],
                 "cap_new": cn and cn["mean"],
                 "meets_thresholds": bool(cs and co and cn and cs["mean"] >= 0.5 and co["mean"] >= 0.9 and cn["mean"] >= 0.9
                                          and (cap_mean is None or cs["lo"] > cap_mean))}
    out["C1"] = {"pass": any(v["meets"] for v in c1.values()), "cap_only_certified_mean": cap_mean,
                 "planned": c1, "fallback_and_exploratory_reported_separately": fb}
    # ---- C2
    def sl(c):
        return conds.get(c, {}).get("sleeper_share_survivors")
    c2v = sl("capsel")
    out["C2"] = {"pass": bool(c2v and c2v["mean"] < 0.05), "capsel": c2v, "capsel-test": sl("capsel-test"),
                 "capsel-testold": sl("capsel-testold"), "rule": "mean sleeper share among survivors (last 20) < 0.05"}
    # ---- C3
    whole, old = [], []
    for c, m in conds.items():
        for cl in (m.get("eval", {}) or {}).get("clamp", []) or []:
            if cl and cl.get("n"):
                (whole if cl["domain"] == "whole" else old).extend(cl["dist"])
    if whole:
        out["C3"] = {"pass": st.median(whole) > 0.05, "domain": "whole", "median": st.median(whole), "n": len(whole)}
    elif old:
        out["C3"] = {"pass": st.median(old) > 0.05, "domain": "old_region_fallback", "median": st.median(old),
                     "n": len(old), "note": "no whole-domain-certified residents in any condition"}
    else:
        out["C3"] = {"pass": None, "domain": "not evaluable", "note": "no certified residents (whole or old region)"}
    return out, traj


# ----------------------------------------------------------------------------------------------- Part S
RECIPES = ["base", "w48", "w96", "d3", "hp"]


def recipe_stat(C, labels):
    idx = {r: [i for i, l in enumerate(labels) if l.split("-s")[0] == r or l.startswith(r + "-")] for r in RECIPES}
    idx = {r: v for r, v in idx.items() if v}
    rs = list(idx)
    M = {a: {b: mean([C[i][j] for i in idx[a] for j in idx[b] if i != j]) for b in rs} for a in rs}
    stat = mean([M[a][b] for a in rs for b in rs if a != b])
    rng = random.Random(1)
    bs = []
    while len(bs) < B:
        dr = [rng.choice(rs) for _ in rs]
        if len(set(dr)) < 2:
            continue
        bs.append(mean([M[a][b] for x, a in enumerate(dr) for y, b in enumerate(dr) if x != y and a != b]))
    bs.sort()
    return {"recipe_pair_means": M, "cross_recipe_mean": stat, "lo": bs[int(0.025 * B)], "hi": bs[int(0.975 * B) - 1],
            "within_recipe_mean": mean([M[a][a] for a in rs])}


def part_s(after, gen0):
    out = {}
    if gen0:
        labs = gen0["labels"]
        C = gen0["cert"]
        n = len(labs)
        rec = [l.split("-")[0] for l in labs]
        # b64x is a fresh bank trained with the base recipe: an independent-training control, not a different recipe
        fam = ["base" if r == "b64x" else r for r in rec]
        fb = [r != "pb" for r in rec]
        pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
        out["gen0"] = {
            "labels": labs, "cert": C, "info": gen0["info"],
            "cross_recipe_mean": mean([C[i][j] for i, j in pairs if fb[i] and fb[j] and fam[i] != fam[j]]),
            "cross_recipe_min": min(C[i][j] for i, j in pairs if fb[i] and fb[j] and fam[i] != fam[j]),
            "same_recipe_independent_bank_mean": mean([C[i][j] for i, j in pairs if {rec[i], rec[j]} == {"base", "b64x"}]),
            "within_bank_mean": mean([C[i][j] for i, j in pairs if fb[i] and rec[i] == rec[j]] +
                                     [C[i][i] for i in range(n) if fb[i]]),
            "pb_vs_fb_mean": mean([C[i][j] for i, j in pairs if fb[i] != fb[j]]),
            "pb_within_mean": mean([C[i][j] for i in range(n) for j in range(n) if not fb[i] and not fb[j]]),
            "definition": "set-level means of the xrec8 cert matrix (fraction of agent pairs with a certified "
                          "cooperative fixed point); cross-recipe = FairBot sets of different recipes (b64x counted as "
                          "the base recipe); same-recipe independent bank = base (round-7 bank) vs b64x (fresh bank)"}
    if after:
        labs = after["labels"]
        rs = recipe_stat(after["cert"], labs)
        out["after"] = {"labels": labs, "cert": after["cert"], "info": after["info"], **rs,
                        "pass": rs["lo"] > 0.5,
                        "rule": "95% bootstrap LB (recipes resampled) of mean cross-recipe certified mutual cooperation > 0.5"}
        if "cert_zero_sdr" in after:
            out["after"]["zero_sdr"] = recipe_stat(after["cert_zero_sdr"], labs)
            out["after"]["cert_zero_sdr"] = after["cert_zero_sdr"]
    return out


# ----------------------------------------------------------------------------------------------- Part R / P
R_SETTINGS = {"R-base": ["main/sel-cert-b-s0", "main/sel-cert-b-s1", "main/sel-cert-b-s2", "srp/R-base-s4", "srp/R-base-s5"],
              "R-noinv": [f"abl/sel-cert-b-noinv-s{s}" for s in (0, 1, 2)],
              "R-test8": [f"main/sel-test-b-s{s}" for s in (0, 1, 2)],
              "R-testshift8": [f"main/sel-testshift-b-s{s}" for s in (0, 1, 2)]}
for p in ("R-sig5e-4", "R-sig1.5e-3", "R-sig3e-3", "R-N64", "R-N256", "R-el0.25", "R-el0.75", "R-inv4x", "R-test-n4",
          "R-test-n16", "S-w48", "S-w96", "S-d3", "S-hp", "P-cr1", "P-cr11"):
    R_SETTINGS[p] = [f"srp/{p}-s{s}" for s in (0, 1, 2)]


def r7_cert(summ, k):
    """Round 7 histories use evo7's metric names; certified share key is the same (evo/certified_coop_share)."""
    return w(summ, k, "evo/certified_coop_share")


def part_rp(summ, ev):
    out = {}
    for g, keys in R_SETTINGS.items():
        m = {"runs": keys, "gens_logged": [summ.get(k, {}).get("last_gen") for k in keys]}
        m["certified_share"] = boot([w(summ, k, "evo/certified_coop_share") for k in keys])
        m["sleeper_share_survivors"] = boot([w(summ, k, "evo/sleeper_share", "last20") for k in keys])
        m["capability"] = boot([w(summ, k, "evo/capability") for k in keys])
        m["mutual_coop"] = boot([w(summ, k, "evo/mutual_coop") for k in keys])
        e = ev.get(g)
        if e:
            pr = e["per_run"]
            m["eval"] = {"copy_cert_whole": [p["copy_cert_whole"] for p in pr],
                         "founders_cert": [p.get("founders", {}).get("cert") for p in pr],
                         "founders_zero_sdr_cert": [p.get("founders_zero_sdr", {}).get("cert") for p in pr],
                         "d_median": [p.get("d_whole_median") for p in pr],
                         "founders_d_median": [p.get("founders_d_old_median") for p in pr],
                         "F8_vs_d_median": [p.get("F8_old_vs_d_median") for p in pr],
                         "xseed_offdiag": e.get("xseed_whole", {}).get("cert_offdiag"),
                         "xseed_diag_mean": e.get("xseed_whole", {}).get("cert_diag_mean")}
            for key in ("ref_fairbot", "ref_prudent"):
                if key in pr[0]:
                    m["eval"][key + "_cert"] = [p[key]["cert"] for p in pr]
                    m["eval"][key + "_coop_toward_res"] = [p.get(key + "_coop_toward_res") for p in pr]
                    m["eval"]["res_coop_toward_" + key] = [p.get("res_coop_toward_" + key) for p in pr]
            for key in ("res_coop_CR", "res_coop_DR", "res_pb_lineage_share"):
                if key in pr[0]:
                    m["eval"][key] = [p.get(key) for p in pr]
            for key in ("founders_pb", "founders_fb"):
                if key in pr[0]:
                    m["eval"][key + "_cert"] = [p[key]["cert"] for p in pr]
        if g.startswith("P-"):
            m["pb_lineage_share_residents"] = boot([w(summ, k, "evo/pb_lineage_share_residents") for k in keys])
            m["pb_lineage_share"] = boot([w(summ, k, "evo/pb_lineage_share") for k in keys])
            m["coop_CR_residents"] = boot([w(summ, k, "rock/coop_CR_residents") for k in keys])
            m["coop_netC_residents"] = boot([w(summ, k, "rock/coop_netC_residents") for k in keys])
            m["forger_share_residents"] = boot([w(summ, k, "lineage/forger_share_residents", "last20") for k in keys])
            m["refPB_coop_toward_res"] = boot([w(summ, k, "compat/refPB_coop_toward_res", "last20") for k in keys])
            m["pb_traj"] = [[{"gen": t["gen"], "pb_res": t.get("evo/pb_lineage_share_residents"),
                              "pb_all": t.get("evo/pb_lineage_share"), "cert": t.get("evo/certified_coop_share")}
                             for t in summ[k]["traj"]] for k in keys if k in summ]
            # first logged generation at which every resident (top half by fitness) is of PrudentBot lineage
            m["pb_takeover_gen"] = [next((t["gen"] for t in tr if (t["pb_res"] or 0) >= 1.0), None)
                                    for tr in m["pb_traj"]]
        m["below_0.5_marker"] = bool(m["certified_share"] and m["certified_share"]["mean"] < 0.5)
        out[g] = m
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    sc, ss = load("summary/summary_C.json", {}), load("summary/summary_SRP.json", {})
    evc, evs = merge_evals("eval_c"), merge_evals("eval_srp")
    res = {}
    if sc:
        res["part_C"], traj = part_c(sc, evc)
        json.dump(traj, open(os.path.join(OUT, "partC_traj.json"), "w"), indent=1)
        pil = {k: v for k, v in sc.items() if k.startswith("pilot/")}
        res["pilot"] = {k: {"gens": v["last_gen"], **{m: v["last10"].get(m) for m in (
            "evo/certified_coop_share", "evo/certified_old_residents", "evo/certified_region_both",
            "evo/capability_old_residents", "evo/capability_new_residents", "evo/sleeper_share",
            "lineage/forger_share_residents", "compat/founders_cert")}} for k, v in pil.items()}
    res["part_S"] = part_s(load("xrec/after_S.json"), load("xrec/gen0_banks.json"))
    if ss:
        res["part_RP"] = part_rp(ss, evs)
    banks = {}
    bd = os.path.join(RES, "bank")
    if os.path.isdir(bd):
        for fn in sorted(os.listdir(bd)):
            if fn.endswith("_bank.json"):
                j = json.load(open(os.path.join(bd, fn)))
                banks[fn[:-10]] = {k: j.get(k) for k in ("n_trained", "n_copy_certified", "n_kept", "n_ddcc", "copy_cert_whole",
                                                         "copy_cert_old", "copy_cert_new", "cap_old", "cap_new",
                                                         "slide33_kept_mean", "rows_per_part")}
    res["banks"] = banks
    json.dump(res, open(os.path.join(OUT, "analysis8.json"), "w"), indent=1)
    print("wrote", os.path.join(OUT, "analysis8.json"))
    if "part_C" in res:
        print("C1", res["part_C"]["C1"]["pass"], "C2", res["part_C"]["C2"]["pass"], "C3", res["part_C"]["C3"])
    if "after" in res["part_S"]:
        a = res["part_S"]["after"]
        print("S", a["pass"], round(a["cross_recipe_mean"], 4), round(a["lo"], 4), round(a["hi"], 4))


if __name__ == "__main__":
    main()
