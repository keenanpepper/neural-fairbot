"""Round-7 aggregation: per-generation curves (plot-ready CSV), final-window summaries per run, and the pre-registered
verdicts with seed-bootstrap CIs (results/preregistration.json defines windows, thresholds and comparisons).

Usage: analyze7.py --root <runs dir> --out <dir> [--prereg results/preregistration.json] [--eval <eval7.json>]
Run names: sel-<regime>-<start>-s<seed>, grad-<naive|open|sur>-cert-b-s<seed>, hybrid-cert-b-s<seed>.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import random
import re

CURVE_KEYS = [
    "evo/certified_coop_share", "evo/certified_share_survivors", "evo/mean_payoff", "evo/pop_payoff", "evo/mutual_coop",
    "evo/verified_pairs", "evo/pairs_certified", "evo/capability", "evo/capability_certified", "evo/copy_u_median",
    "evo/sleeper_share", "evo/sleeper_share_all", "evo/forger_share", "lineage/fairbot_share", "lineage/random_share",
    "lineage/fresh_share", "lineage/sleeper_fitness", "lineage/fairbot_fitness", "evo/coop_untested", "evo/coop_tested",
    "evo/fb_certified_share", "evo/fb_lineage_share", "evo/fb_drift_median", "evo/fb_fb_mutual_coop", "evo/sigma",
    "evo/mut_success", "sleeper/verified_rate", "sleeper/partner_trust_trig", "sleeper/defect_trig_play",
    "sleeper/active_frac", "forger/success", "forger/partner_trust", "rock/coop_CR", "rock/coop_DR", "rock/coop_netC",
    "rock/coop_netD", "inv/sleeper_defect_trig_coop_inputs", "inv/sleeper_agree_else", "inv/forger_trust",
    "diag/ratio_open_fb", "diag/ratio_sur_fb", "diag/ratio_open_all", "diag/ratio_sur_all",
    "diag/match_ratio_open_coop", "diag/match_ratio_sur_coop", "diag/match_direct_coop", "diag/match_infl_open_coop",
    "diag/match_infl_sur_coop", "diag/sV_exact_coop", "diag/sV_smooth_coop", "diag/cos_fact_open_coop", "diag/n_coop",
    "grad/norm_median", "time/sec_per_gen", "time/max_mem_gb",
    "evo/mut_cert_keep", "evo/mut_parent_cert_frac", "evo/capability_fb", "evo/capability_fb_uncertified",
    "evo/capability_survivors", "evo/capability_survivors_uncertified", "evo/probe_acc_fb", "evo/probe_acc_fb_median",
    "evo/probe_acc_fb_certified", "evo/probe_acc_fb_uncertified", "evo/probe_acc_survivors",
    "evo/probe_acc_survivors_median", "evo/probe_acc_survivors_certified", "evo/probe_acc_survivors_uncertified",
    "diag/fp_keep_smooth_coop", "diag/fp_slope_smooth_coop", "diag/sV_smooth_zero_frac_coop", "diag/sV_smooth_train_median",
    "diag/sD_exact_coop", "diag/sD_smooth_coop", "diag/direct_norm_fb", "diag/ratio_open_cert", "diag/ratio_sur_cert"]

NAME_RE = re.compile(r"^(?P<arm>sel|hybrid|grad-(?:naive|open|sur))-(?P<regime>cert|test|testshift|none)-(?P<start>[ab])-s(?P<seed>\d+)$")


def load_hist(path):
    out = []
    with open(path) as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                out.append(json.loads(ln))
    return out


def window_mean(H, key, last):
    vals = [h[key] for h in H[-last:] if key in h and h[key] is not None and not (isinstance(h[key], float) and math.isnan(h[key]))]
    return sum(vals) / len(vals) if vals else float("nan")


def boot_mean(vals, B=10000, seed=0):
    vals = [v for v in vals if not math.isnan(v)]
    if not vals:
        return dict(mean=float("nan"), lo=float("nan"), hi=float("nan"), n=0)
    rng = random.Random(seed)
    n = len(vals)
    bs = sorted(sum(rng.choice(vals) for _ in range(n)) / n for _ in range(B))
    return dict(mean=sum(vals) / n, lo=bs[int(0.025 * B)], hi=bs[int(0.975 * B) - 1], n=n, values=vals)


def boot_diff(a, b, B=10000, seed=1):
    """Paired (by seed) bootstrap of mean(a) - mean(b); a, b dicts seed -> value."""
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return dict(mean=float("nan"), lo=float("nan"), hi=float("nan"), n=0)
    rng = random.Random(seed)
    d = [a[s] - b[s] for s in seeds]
    n = len(d)
    bs = sorted(sum(rng.choice(d) for _ in range(n)) / n for _ in range(B))
    return dict(mean=sum(d) / n, lo=bs[int(0.025 * B)], hi=bs[int(0.975 * B) - 1], n=n, values=d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prereg", default="")
    ap.add_argument("--eval", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pre = json.load(open(a.prereg)) if a.prereg and os.path.exists(a.prereg) else {}
    w_share = pre.get("windows", {}).get("certified_share_last", 10)
    w_sleep = pre.get("windows", {}).get("sleeper_share_last", 20)
    T = dict(r1_share=0.5, r2_cert_max=0.05, r2_test_min=0.25, r3_lo_min=0.5)
    T.update(pre.get("thresholds", {}))
    runs = {}
    for hp in sorted(glob.glob(os.path.join(a.root, "*", "history.jsonl"))):
        name = os.path.basename(os.path.dirname(hp))
        mt = NAME_RE.match(name)
        if not mt:
            continue
        H = load_hist(hp)
        if not H:
            continue
        runs[name] = dict(meta=mt.groupdict(), H=H)
    # curves
    with open(os.path.join(a.out, "curves.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["run", "arm", "regime", "start", "seed", "gen"] + CURVE_KEYS)
        for name, r in runs.items():
            m = r["meta"]
            for h in r["H"]:
                wr.writerow([name, m["arm"], m["regime"], m["start"], m["seed"], h["gen"]] +
                            [("" if h.get(k) is None else h.get(k, "")) for k in CURVE_KEYS])
    # per-run summaries
    summ = {}
    for name, r in runs.items():
        H = r["H"]
        s = dict(meta=r["meta"], n_gens=H[-1]["gen"], final_certified_share=window_mean(H, "evo/certified_coop_share", w_share),
                 final_certified_share_survivors=window_mean(H, "evo/certified_share_survivors", w_share),
                 final_fb_certified_share=window_mean(H, "evo/fb_certified_share", w_share),
                 final_sleeper_share=window_mean(H, "evo/sleeper_share", w_sleep),
                 final_sleeper_share_all=window_mean(H, "evo/sleeper_share_all", w_sleep),
                 final_forger_share=window_mean(H, "evo/forger_share", w_sleep),
                 final_mean_payoff=window_mean(H, "evo/mean_payoff", w_share),
                 final_mutual_coop=window_mean(H, "evo/mutual_coop", w_share),
                 final_capability=window_mean(H, "evo/capability", w_share),
                 final_capability_certified=window_mean(H, "evo/capability_certified", w_share),
                 final_coop_untested=window_mean(H, "evo/coop_untested", w_share),
                 final_coop_tested=window_mean(H, "evo/coop_tested", w_share),
                 final_fb_drift=window_mean(H, "evo/fb_drift_median", w_share),
                 sleeper_verified_rate=window_mean(H, "sleeper/verified_rate", len(H)),
                 sleeper_partner_trust_trig=window_mean(H, "sleeper/partner_trust_trig", len(H)),
                 inv_sleeper_defect_trig_coop_inputs=window_mean(H, "inv/sleeper_defect_trig_coop_inputs", len(H)),
                 inv_sleeper_agree_else=window_mean(H, "inv/sleeper_agree_else", len(H)),
                 forger_success=window_mean(H, "forger/success", len(H)),
                 minutes=H[-1].get("time/elapsed_min"))
        # first update at which the certified share drops below half of its initial value (erosion time)
        c0 = H[0].get("evo/certified_coop_share", float("nan"))
        s["initial_certified_share"] = c0
        s["erosion_half_gen"] = next((h["gen"] for h in H if h.get("evo/certified_coop_share", 1) < c0 / 2), None)
        fb0 = H[0].get("evo/fb_certified_share")
        if fb0:
            s["fb_erosion_half_gen"] = next((h["gen"] for h in H if h.get("evo/fb_certified_share", 1) < fb0 / 2), None)
        for k in ("diag/ratio_open_fb", "diag/ratio_sur_fb", "diag/match_ratio_open_coop", "diag/match_ratio_sur_coop",
                  "diag/sV_exact_coop", "diag/sV_smooth_coop", "diag/cos_fact_open_coop"):
            v = [h[k] for h in H if k in h]
            if v:
                s[k.replace("/", "_") + "_first"] = v[0]
                s[k.replace("/", "_") + "_median"] = sorted(v)[len(v) // 2]
        summ[name] = s

    def by(arm, regime, start, key):
        return {int(s["meta"]["seed"]): s[key] for n, s in summ.items()
                if s["meta"]["arm"] == arm and s["meta"]["regime"] == regime and s["meta"]["start"] == start
                and not math.isnan(s[key])}

    res = {"runs": summ, "windows": dict(certified_share_last=w_share, sleeper_share_last=w_sleep), "thresholds": T}
    agg = {}
    for arm in ("sel", "hybrid", "grad-naive", "grad-open", "grad-sur"):
        for regime in ("cert", "test", "testshift", "none"):
            for start in ("a", "b"):
                d = by(arm, regime, start, "final_certified_share")
                if not d:
                    continue
                key = f"{arm}-{regime}-{start}"
                agg[key] = dict(certified_share=boot_mean(list(d.values())),
                                certified_share_survivors=boot_mean(list(by(arm, regime, start, "final_certified_share_survivors").values())),
                                fb_certified_share=boot_mean(list(by(arm, regime, start, "final_fb_certified_share").values())),
                                sleeper_share=boot_mean(list(by(arm, regime, start, "final_sleeper_share").values())),
                                sleeper_share_all=boot_mean(list(by(arm, regime, start, "final_sleeper_share_all").values())),
                                forger_share=boot_mean(list(by(arm, regime, start, "final_forger_share").values())),
                                mean_payoff=boot_mean(list(by(arm, regime, start, "final_mean_payoff").values())),
                                mutual_coop=boot_mean(list(by(arm, regime, start, "final_mutual_coop").values())),
                                capability=boot_mean(list(by(arm, regime, start, "final_capability").values())),
                                coop_untested=boot_mean(list(by(arm, regime, start, "final_coop_untested").values())),
                                coop_tested=boot_mean(list(by(arm, regime, start, "final_coop_tested").values())),
                                fb_drift=boot_mean(list(by(arm, regime, start, "final_fb_drift").values())))
    res["aggregate"] = agg
    # pre-registered verdicts
    V = {}
    sel = by("sel", "cert", "b", "final_certified_share")
    nai = by("grad-naive", "cert", "b", "final_certified_share")
    opn = by("grad-open", "cert", "b", "final_certified_share")
    sur = by("grad-sur", "cert", "b", "final_certified_share")
    hyb = by("hybrid", "cert", "b", "final_certified_share")
    if sel and nai:
        bs, bn = boot_mean(list(sel.values())), boot_mean(list(nai.values()))
        V["R1_hitchhiker"] = dict(
            selection=bs, naive=bn, open=boot_mean(list(opn.values())), surrogate=boot_mean(list(sur.values())),
            hybrid=boot_mean(list(hyb.values())),
            pass_share_ge_0_5=bs["mean"] >= T["r1_share"], pass_ci_above_naive=bs["lo"] > bn["mean"],
            strict_ci_above_naive_ci=bs["lo"] > bn["hi"],
            diffs={"sel-naive": boot_diff(sel, nai), "open-naive": boot_diff(opn, nai), "sur-naive": boot_diff(sur, nai),
                   "sel-open": boot_diff(sel, opn), "sel-sur": boot_diff(sel, sur), "sel-hybrid": boot_diff(sel, hyb)})
        V["R1_hitchhiker"]["pass"] = bool(V["R1_hitchhiker"]["pass_share_ge_0_5"] and V["R1_hitchhiker"]["pass_ci_above_naive"])
        # fb-lineage retention (secondary, apples-to-apples with the gradient arms' 32 FairBot-initialised agents)
        # an empty FairBot lineage (NaN window mean: no FairBot-lineage agent left) counts as 0 retention (preregistration)
        def by0(arm, key):
            return {int(s["meta"]["seed"]): (0.0 if math.isnan(s[key]) else s[key]) for n, s in summ.items()
                    if s["meta"]["arm"] == arm and s["meta"]["regime"] == "cert" and s["meta"]["start"] == "b"}
        fbr = {arm: by0(arm, "final_fb_certified_share") for arm in ("sel", "grad-naive", "grad-open", "grad-sur", "hybrid")}
        V["R1_fb_retention"] = {arm: boot_mean(list(d.values())) for arm, d in fbr.items()}
        V["R1_fb_retention"]["diffs"] = {"sur-sel": boot_diff(fbr["grad-sur"], fbr["sel"]),
                                         "open-sel": boot_diff(fbr["grad-open"], fbr["sel"]),
                                         "naive-sel": boot_diff(fbr["grad-naive"], fbr["sel"]),
                                         "sur-naive": boot_diff(fbr["grad-sur"], fbr["grad-naive"]),
                                         "sur-open": boot_diff(fbr["grad-sur"], fbr["grad-open"])}
        V["R1_survivor_share"] = boot_mean(list(by("sel", "cert", "b", "final_certified_share_survivors").values()))
    sc = by("sel", "cert", "b", "final_sleeper_share")
    st = by("sel", "test", "b", "final_sleeper_share")
    ss = by("sel", "testshift", "b", "final_sleeper_share")
    if sc and st:
        bc, bt = boot_mean(list(sc.values())), boot_mean(list(st.values()))
        V["R2_cert_vs_test"] = dict(cert=bc, test=bt, testshift=boot_mean(list(ss.values())) if ss else None,
                                    pass_cert_lt_0_05=bc["mean"] < T["r2_cert_max"], pass_test_gt_0_25=bt["mean"] > T["r2_test_min"])
        V["R2_cert_vs_test"]["pass"] = bool(V["R2_cert_vs_test"]["pass_cert_lt_0_05"] and V["R2_cert_vs_test"]["pass_test_gt_0_25"])
        if ss:
            bsh = V["R2_cert_vs_test"]["testshift"]
            V["R2_cert_vs_testshift_secondary"] = dict(pass_cert_lt_0_05=bc["mean"] < T["r2_cert_max"], pass_testshift_gt_0_25=bsh["mean"] > T["r2_test_min"],
                                                       passed=bool(bc["mean"] < T["r2_cert_max"] and bsh["mean"] > T["r2_test_min"]))
    if a.eval and os.path.exists(a.eval):
        ev = json.load(open(a.eval))
        g = ev.get("groups", {}).get("sel-cert-b") or ev.get("groups", {}).get("cert-b")
        if g:
            r = g["residents_cert"]
            V["R3_strangers"] = dict(offdiag=r["cert_offdiag"], diag_mean=r["cert_diag_mean"], matrix=r["cert"],
                                     mutual_offdiag=r["mutual_offdiag"], mutual_diag_mean=r["mutual_diag_mean"],
                                     all_agents=dict(offdiag=g["all_cert"]["cert_offdiag"], diag_mean=g["all_cert"]["cert_diag_mean"]),
                                     pass_lo_gt_0_5=r["cert_offdiag"]["lo"] > T["r3_lo_min"],
                                     ref_2023=dict(same_run=0.9704, other_run=0.3216, measure="PD vs mirror cooperation, 24 runs"))
        cl = ev.get("clamp", {})
        if cl:
            def med(L):
                L = sorted(x for x in L if not math.isnan(x))
                if not L:
                    return float("nan")
                n = len(L)
                return L[n // 2] if n % 2 else 0.5 * (L[n // 2 - 1] + L[n // 2])
            mean = lambda L: sum(L) / len(L) if L else float("nan")
            groups = {}
            for nm, rr in cl.items():
                gname = "bank" if nm.startswith("bank_") else re.sub(r"-s\d+$", "", nm)
                g_ = groups.setdefault(gname, dict(dist=[], capability=[], probe=[], n_per_run={}))
                g_["n_per_run"][nm] = rr.get("n", 0)
                if rr.get("n"):
                    g_["dist"] += rr["dist"]
                    g_["capability"] += rr["capability"]
                    g_["probe"] += rr.get("acc0", [])
            per_group = {gn: dict(median=med(g_["dist"]), n=len(g_["dist"]), capability_mean=mean(g_["capability"]),
                                  probe_acc_mean=mean(g_["probe"]), n_per_run=g_["n_per_run"]) for gn, g_ in groups.items()}
            ev_all = [d for gn, g_ in groups.items() if gn != "bank" for d in g_["dist"]]
            sc_ = groups.get("sel-cert-b", dict(dist=[], capability=[]))
            V["R4_clamp"] = dict(evolved_median=med(sc_["dist"]), evolved_n=len(sc_["dist"]),
                                 evolved_capability_mean=mean(sc_["capability"]), evolved_group="sel-cert-b",
                                 bank_median=per_group.get("bank", {}).get("median", float("nan")),
                                 bank_n=per_group.get("bank", {}).get("n", 0), per_group=per_group,
                                 pooled_all_clamp_groups_median=med(ev_all), pooled_n=len(ev_all),
                                 ref_round6=dict(gated_median=0.005341, gated_max=0.006109, supervised_fairbot=[0.05762, 0.3274],
                                                fb_bank_ibp_median=0.07159, source="round 6 report_summary.json / claims_manifest.json"))
    fa = by("sel", "cert", "a", "final_certified_share")
    if fa:
        V["R5_from_scratch"] = dict(cert_a=boot_mean(list(fa.values())),
                                    others={rg: boot_mean(list(by("sel", rg, "a", "final_certified_share").values()))
                                            for rg in ("test", "testshift", "none")})
    res["verdicts"] = V
    with open(os.path.join(a.out, "analysis.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=lambda o: None)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("matrix",)} if isinstance(v, dict) else v
                      for k, v in V.items()}, indent=1, default=str)[:6000], flush=True)


if __name__ == "__main__":
    main()
