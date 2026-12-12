#!/usr/bin/env python3
"""(round 11b, pod-side) Verdicts, recovery times, ancestry decomposition and plot-ready trajectories.

Input : collected.json from src/collect11b.py (cluster-side reducer), path as argv[1].
Output: results/analysis11b.json (verdicts + tables) and results/traj11b.json (plot-ready per-gen series).

Decision rule (accepted plan, operationalised before any restore/control result was inspected):
  * Primary predecessor-facing measures: 1 payoff = anchor/fit_mean, 2 mutual = anchor/mutual_coop_res,
    3 certifies = anchor/pred_certifies_res.
  * Normalised recovery nr(t) = (x(t) - collapsed_s) / (maintained - collapsed_s); collapsed_s = the source run's
    Round 11 logged value at the start generation (250 for R/K/P, 150 for E), maintained = C2 pooled over seeds 0-2,
    gens 231-250.
  * Final level = mean of x over the last 20 generations (rel 131-150), normalised.
  * Recovery time = first relative generation where the 5-gen rolling mean of nr reaches 0.5 / 0.9 (censored).
  * Per measure and condition: Reversible = every restore seed's final nr >= 0.9 and every paired control's
    final nr < 0.5; Hysteresis = final nr < 0.5 in a majority of restore seeds; otherwise Partial.
  * Paired controls: R and P vs K (same gen-250 checkpoint, lambda 0). E vs the exact lambda-0 continuation of its
    gen-150 checkpoint = Round 11 gens 151-250 followed by K gens 251-300 (the K run reproduces Round 11 from gen 250).
  * Measures 4 (evo/certified_share_residents) and 5 (gene/proof_share_residents), the joint 2x2 and cf deltas are
    reported separately, not as recovery failures.
"""
import json
import math
import os
import sys

from statistics import fmean as _fmean

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
NG = 150
PRIMARY = {"payoff": "anchor/fit_mean", "mutual": "anchor/mutual_coop_res", "certifies": "anchor/pred_certifies_res"}
SECOND = {"wd_cert": "evo/certified_share_residents", "proof_demand": "gene/proof_share_residents",
          "PC": "joint/PC_res", "PU": "joint/PU_res", "TC": "joint/TC_res", "TU": "joint/TU_res",
          "delta_res": "cf/delta_res", "pred_coop": "anchor/pred_coop_res", "succ_coop": "anchor/succ_coop_res",
          "capability_new": "evo/capability_new", "sleeper": "evo/sleeper_share", "mean_payoff": "evo/mean_payoff",
          "compat_res": "r11b/compat_res_share", "a0_alive": "r11b/a0_alive",
          "sigma": "evo/sigma", "mut_success": "evo/mut_success"}
ALLK = {**PRIMARY, **SECOND}
CONDS = ("C1", "C1sd")
SEEDS = (0, 1, 2)


def series(h, key, g_lo, g_hi):
    """dict gen -> value for g_lo <= gen <= g_hi (None skipped)."""
    out = {}
    if h is None:
        return out
    for g, v in zip(h["gen"], h[key]):
        if g_lo <= g <= g_hi and v is not None:
            out[int(g)] = float(v)
    return out


def at_or_before(h, key, g):
    best = None
    for gg, v in zip(h["gen"], h[key]):
        if gg <= g and v is not None:
            best = float(v)
    return best


def fmean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(_fmean(xs)) if xs else None


def main():
    col = json.load(open(sys.argv[1]))
    runs, r11 = col["runs"], col["r11"]
    os.makedirs(RES, exist_ok=True)

    # maintained baseline: C2 pooled gens 231-250
    base = {}
    for m, k in ALLK.items():
        vals, per_seed = [], {}
        for s in SEEDS:
            ser = series(r11[f"C2-s{s}"], k, 231, 250)
            per_seed[s] = fmean(list(ser.values()))
            vals += list(ser.values())
        base[m] = {"pooled": fmean(vals), "per_seed": per_seed, "n_values": len(vals),
                   "last_gen": {s: r11[f"C2-s{s}"]["gen"][-1] for s in SEEDS}}

    # per-run trajectories on the relative axis 1..150
    def run_traj(name, g0, key):
        h = runs[name]["hist"] if name in runs else None
        return series(h, key, g0 + 1, g0 + NG)

    def control_traj(arm, cond, s, key):
        if arm in ("R", "P"):
            return run_traj(f"K-{cond}-s{s}", 250, key)
        if arm == "E":  # exact lambda-0 continuation of the gen-150 checkpoint
            a = series(r11[f"{cond}-s{s}"], key, 151, 250)
            b = run_traj(f"K-{cond}-s{s}", 250, key)
            a.update(b)
            return a
        raise ValueError(arm)

    def rel(ser, g0):
        return {g - g0: v for g, v in ser.items()}

    def summarise(relser, c, m_level, n_expected=NG):
        """final-20 level and crossing times from a rel-gen series."""
        if not relser:
            return {"n": 0}
        t_max = max(relser)
        ts = sorted(relser)
        last = [t for t in ts if t > t_max - 20]
        fin = fmean([relser[t] for t in last])
        den = (m_level - c)
        nr = {t: (relser[t] - c) / den for t in ts} if abs(den) > 1e-12 else {}
        roll = {}
        for t in ts:
            w = [nr[u] for u in range(t - 4, t + 1) if u in nr]
            if len(w) == 5:
                roll[t] = float(_fmean(w))
        cross = {}
        for thr in (0.5, 0.9):
            hit = [t for t in sorted(roll) if roll[t] >= thr]
            cross[str(thr)] = hit[0] if hit else None
        return {"n": len(ts), "t_max": t_max, "complete": t_max >= n_expected, "final_raw": fin,
                "final_nr": (fin - c) / den if (fin is not None and abs(den) > 1e-12) else None,
                "cross": cross, "censor_at": t_max}

    out = {"baseline": base, "collapsed": {}, "runs": {}, "verdicts": {}, "paired": {}, "ancestry": {},
           "secondary": {}, "e_vs_r": {}, "start": {}, "status": {}}
    traj = {"baseline": {m: base[m]["pooled"] for m in ALLK}, "runs": {}, "controls": {}, "r11_pre": {}}

    for name, r in runs.items():
        out["status"][name] = {"n_gens": r["n_gens"], "done": r["done"],
                               "last_gen": r["hist"]["gen"][-1] if r["hist"] and r["hist"]["gen"] else None}
        st = r["start"]
        out["start"][name] = {k: st.get(k) for k in ("arm", "src_name", "src_gen", "lam_const", "compat_res_mean",
                                                     "mutual_res_mean", "n_compat_res", "n_compat_all", "n_any_res",
                                                     "n_any_all")}
        if "purge" in st:
            out["start"][name]["purge"] = st["purge"]

    arms = {"R": 250, "K": 250, "E": 150, "P": 250}
    for arm, g0 in arms.items():
        for cond in CONDS:
            for s in SEEDS:
                name = f"{arm}-{cond}-s{s}"
                if name not in runs:
                    continue
                rr = {}
                for m, k in ALLK.items():
                    c = at_or_before(r11[f"{cond}-s{s}"], k, g0)
                    out["collapsed"].setdefault(f"{cond}-s{s}-g{g0}", {})[m] = c
                    ser = rel(run_traj(name, g0, k), g0)
                    traj["runs"].setdefault(name, {})[m] = [[t, ser[t]] for t in sorted(ser)]
                    if m in PRIMARY:
                        rr[m] = summarise(ser, c, base[m]["pooled"])
                        if arm in ("R", "E", "P"):
                            cser = rel(control_traj(arm, cond, s, k), g0)
                            rr[m]["control"] = summarise(cser, c, base[m]["pooled"])
                            if arm == "E":
                                traj["controls"].setdefault(name, {})[m] = [[t, cser[t]] for t in sorted(cser)]
                    else:
                        rr[m] = {"final_raw": fmean([ser[t] for t in ser if t > max(ser) - 20]) if ser else None,
                                 "collapsed": c}
                out["runs"][name] = rr
    # Round 11 context: C1/C1sd gens 0-250 for the long-view plot
    for cond in CONDS + ("C2",):
        for s in SEEDS:
            h = r11[f"{cond}-s{s}"]
            traj["r11_pre"][f"{cond}-s{s}"] = {m: [[g, v] for g, v in zip(h["gen"], h[k]) if v is not None]
                                               for m, k in {**PRIMARY, "sigma": "evo/sigma"}.items() if k in h}

    # verdicts
    for arm in ("R", "E", "P"):
        for cond in CONDS:
            names = [f"{arm}-{cond}-s{s}" for s in SEEDS if f"{arm}-{cond}-s{s}" in out["runs"]]
            if not names:
                continue
            per = {}
            for m in PRIMARY:
                rest = [out["runs"][n][m].get("final_nr") for n in names]
                ctrl = [out["runs"][n][m]["control"].get("final_nr") for n in names]
                complete = all(out["runs"][n][m].get("complete") for n in names)
                rv = [x for x in rest if x is not None]
                cv = [x for x in ctrl if x is not None]
                if len(rv) == 0:
                    v = "no data"
                elif all(x >= 0.9 for x in rv) and len(rv) == 3 and cv and all(x < 0.5 for x in cv):
                    v = "reversible"
                elif sum(x < 0.5 for x in rv) * 2 > len(rv):
                    v = "hysteresis"
                else:
                    v = "partial"
                per[m] = {"verdict": v, "restore_final_nr": rest, "control_final_nr": ctrl, "n_seeds": len(rv),
                          "complete": complete,
                          "cross50": [out["runs"][n][m]["cross"]["0.5"] if out["runs"][n][m]["n"] else None for n in names],
                          "cross90": [out["runs"][n][m]["cross"]["0.9"] if out["runs"][n][m]["n"] else None for n in names],
                          "t_max": [out["runs"][n][m].get("t_max") for n in names]}
            vs = {per[m]["verdict"] for m in PRIMARY}
            overall = vs.pop() if len(vs) == 1 else "mixed"
            out["verdicts"][f"{arm}-{cond}"] = {"overall": overall, "per_measure": per, "runs": names}

    # paired restore - control differences (raw final-20), per seed
    for arm in ("R", "E", "P"):
        for cond in CONDS:
            for m in PRIMARY:
                d = []
                for s in SEEDS:
                    n = f"{arm}-{cond}-s{s}"
                    if n in out["runs"] and out["runs"][n][m].get("final_raw") is not None \
                            and out["runs"][n][m]["control"].get("final_raw") is not None:
                        d.append(out["runs"][n][m]["final_raw"] - out["runs"][n][m]["control"]["final_raw"])
                if d:
                    out["paired"][f"{arm}-{cond}-{m}"] = {"diffs": d, "mean": fmean(d), "min": min(d), "max": max(d)}

    # ancestry decomposition (R and P runs, and E): final-20 means of compatible-resident shares by ancestor class
    for name, r in runs.items():
        if name.startswith("K-") or not r["anc"]:
            continue
        rows = r["anc"]
        tmax = rows[-1]["gen"]
        last = [x for x in rows if x["gen"] > tmax - 20]
        d = {k: fmean([x[k] for x in last]) for k in ("res_compat_canc", "res_compat_ianc", "res_compat_ent",
                                                      "res_share_canc", "res_share_ianc", "res_share_ent",
                                                      "res_mut_canc", "res_mut_ianc", "res_mut_ent",
                                                      "res_compat_n_anc", "all_compat_canc", "all_compat_ianc",
                                                      "all_compat_ent")}
        tot = sum(d[k] or 0 for k in ("res_compat_canc", "res_compat_ianc", "res_compat_ent"))
        d["res_compat_total"] = tot
        d["frac_expansion"] = (d["res_compat_canc"] / tot) if tot > 0 else None
        d["frac_reacquisition"] = (d["res_compat_ianc"] / tot) if tot > 0 else None
        d["frac_entrant"] = (d["res_compat_ent"] / tot) if tot > 0 else None
        d["start_n_compat_res"] = r["start"]["n_compat_res"]
        d["start_n_compat_all"] = r["start"]["n_compat_all"]
        d["last_gen"] = tmax
        out["ancestry"][name] = d
        traj.setdefault("anc", {})[name] = {k: [[x["gen"], x[k]] for x in rows]
                                            for k in ("res_compat_canc", "res_compat_ianc", "res_compat_ent",
                                                      "res_share_canc")}

    # secondary measures, final-20 raw, by arm x cond (mean over seeds) + C2 baseline
    for arm in arms:
        for cond in CONDS:
            names = [f"{arm}-{cond}-s{s}" for s in SEEDS if f"{arm}-{cond}-s{s}" in out["runs"]]
            if names:
                out["secondary"][f"{arm}-{cond}"] = {m: {"per_seed": [out["runs"][n][m]["final_raw"] for n in names],
                                                         "mean": fmean([out["runs"][n][m]["final_raw"] for n in names])}
                                                     for m in SECOND}
    out["secondary"]["C2-baseline"] = {m: {"mean": base[m]["pooled"], "per_seed": list(base[m]["per_seed"].values())}
                                       for m in SECOND}

    # E vs R
    for cond in CONDS:
        for m in PRIMARY:
            e = [out["runs"].get(f"E-{cond}-s{s}", {}).get(m, {}) for s in SEEDS]
            r = [out["runs"].get(f"R-{cond}-s{s}", {}).get(m, {}) for s in SEEDS]
            out["e_vs_r"][f"{cond}-{m}"] = {"E_final_nr": [x.get("final_nr") for x in e],
                                            "R_final_nr": [x.get("final_nr") for x in r],
                                            "E_cross50": [x.get("cross", {}).get("0.5") for x in e],
                                            "R_cross50": [x.get("cross", {}).get("0.5") for x in r],
                                            "E_cross90": [x.get("cross", {}).get("0.9") for x in e],
                                            "R_cross90": [x.get("cross", {}).get("0.9") for x in r]}

    # POST HOC lead/lag: when does the compatible share rise vs when does the self-adapted sigma fall (R and E runs)
    def first_cross(ser, thr, below=False, w=5):
        ts = sorted(ser)
        for i in range(len(ts)):
            win = [ser[t] for t in ts[max(0, i - w + 1):i + 1]]
            mv = sum(win) / len(win)
            if (mv <= thr) if below else (mv >= thr):
                return ts[i]
        return None
    for name in sorted(out["runs"]):
        if name[0] not in "RE":
            continue
        g0 = arms[name[0]]
        cs = {t: v for t, v in traj["runs"][name]["compat_res"]}
        sg = {t: v for t, v in traj["runs"][name]["sigma"]}
        out.setdefault("sigma_lag", {})[name] = {
            "sigma_start": sg[min(sg)] if sg else None, "sigma_final": fmean([sg[t] for t in sg if t > max(sg) - 20]) if sg else None,
            "compat_cross_0.1": first_cross(cs, 0.1), "compat_cross_0.5": first_cross(cs, 0.5),
            "sigma_below_0.004": first_cross(sg, 0.004, below=True), "sigma_below_0.0025": first_cross(sg, 0.0025, below=True),
            "certifies_cross50": out["runs"][name]["certifies"]["cross"]["0.5"] if out["runs"][name]["certifies"]["n"] else None,
            "start_gen": g0}
    # POST HOC: Round 11 sigma by phase (pooled over seeds) and the gen where the 5-gen rolling sigma first exceeds 0.004
    for cond in CONDS + ("C2",):
        d = {}
        for lab, lo, hi in (("pre_fade_1_40", 1, 40), ("fade_41_100", 41, 100), ("post_101_125", 101, 125),
                            ("late_231_250", 231, 250)):
            vals = []
            for s in SEEDS:
                vals += list(series(r11[f"{cond}-s{s}"], "evo/sigma", lo, hi).values())
            d[lab] = fmean(vals)
        d["cross_above_0.004"] = [first_cross(series(r11[f"{cond}-s{s}"], "evo/sigma", 0, 250), 0.004) for s in SEEDS]
        d["lambda_zero_gen"] = next((int(g) for g, v in zip(r11[f"{cond}-s0"]["gen"], r11[f"{cond}-s0"]["fade/lambda"])
                                     if v is not None and v <= 0), None)
        out.setdefault("sigma_r11", {})[cond] = d
    json.dump(out, open(os.path.join(RES, "analysis11b.json"), "w"), indent=1)
    json.dump(traj, open(os.path.join(RES, "traj11b.json"), "w"))
    # console summary
    print("C2 baseline:", {m: round(base[m]["pooled"], 4) for m in PRIMARY})
    for k, v in out["verdicts"].items():
        print(k, v["overall"], {m: (v["per_measure"][m]["verdict"],
                                    [None if x is None else round(x, 3) for x in v["per_measure"][m]["restore_final_nr"]],
                                    [None if x is None else round(x, 3) for x in v["per_measure"][m]["control_final_nr"]],
                                    v["per_measure"][m]["cross50"], v["per_measure"][m]["cross90"], v["per_measure"][m]["t_max"])
                                for m in PRIMARY})
    for k, v in out["ancestry"].items():
        print("anc", k, {kk: (None if vv is None else round(vv, 3)) for kk, vv in v.items()})
    for k, v in out.get("sigma_r11", {}).items():
        print("sigma_r11", k, v)
    for k, v in out.get("sigma_lag", {}).items():
        print("lag", k, v)
    for k, v in out["status"].items():
        print("status", k, v)


if __name__ == "__main__":
    main()
