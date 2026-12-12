"""Round-10 analysis (pod-side, CPU, numpy): pre-registered verdicts P1-P3 and the descriptive PrudentBot-vs-FairBot
comparison with round 9. Inputs: results/market/hist/<run>.jsonl, results/market/eval10.json, results/stage1/stage1.json,
results/probe/probe10.json and round 9's results (analysis9.json, market/hist, market/eval9.json, stage1/stage1.json).
Writes results/analysis10.json. Rules and windows: results/preregistration.json.

    python3 src/analyze10.py
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R9W = "/srv/silico-state/_shared/silico/experiments/exp_01m9kv5z4xfc28ssxkdpcnc8tt/worktree/experiments/experiment-9-cnc8tt"
REG = ("cert", "testold", "test")
SEEDS = (0, 1, 2)
B = 10000


def boot(vals, B=B, seed=0):
    v = np.asarray([x for x in vals if x is not None and x == x], float)
    if v.size == 0:
        return dict(mean=float("nan"), lo=float("nan"), hi=float("nan"), n=0, vals=[])
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, v.size, (B, v.size))].mean(1)
    return dict(mean=float(v.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=int(v.size),
                vals=[float(x) for x in v])


def load_hist(path):
    if not os.path.exists(path):
        return None
    return [json.loads(ln) for ln in open(path)]


def is_share(key):
    return key.startswith("lineage/") and (key.endswith("_share") or key.endswith("_share_residents"))


def win(H, key, g0, g1):
    if is_share(key):
        v = [h.get(key, 0.0) for h in H if g0 <= h["gen"] <= g1]
    else:
        v = [h[key] for h in H if g0 <= h["gen"] <= g1 and key in h and h[key] == h[key]]
    return float(np.mean(v)) if v else float("nan")


def first_gen(H, cond):
    for h in H:
        if cond(h):
            return h["gen"]
    return None


def events(H):
    g = lambda k: (lambda h: h.get(k, 0.0))
    e = dict(
        ft_residents_zero=first_gen(H, lambda h: g("lineage/ft_share_residents")(h) == 0.0),
        slsucc_residents_zero_after_gen0=first_gen(H, lambda h: h["gen"] > 0 and g("lineage/slsucc_share_residents")(h) == 0.0),
        sleeper_residents_ge_half=first_gen(H, lambda h: g("evo/sleeper_share")(h) >= 0.5),
        sleeper_residents_all=first_gen(H, lambda h: g("evo/sleeper_share")(h) >= 1.0),
        certified_residents_lt_half=first_gen(H, lambda h: g("evo/certified_share_residents")(h) < 0.5),
        certified_residents_zero=first_gen(H, lambda h: g("evo/certified_share_residents")(h) == 0.0),
        warm_residents_all=first_gen(H, lambda h: g("lineage/warm_share_residents")(h) >= 1.0),
        scratch_residents_all=first_gen(H, lambda h: g("lineage/scratch_share_residents")(h) >= 1.0),
        certlin_residents_all=first_gen(H, lambda h: g("evo/lineage_share_certified_residents")(h) >= 1.0),
        cr_coop_res_gt_half=first_gen(H, lambda h: g("rock/coop_CR_residents")(h) > 0.5),
        drcert_res_lt_half=first_gen(H, lambda h: "evo/drcert_both_residents" in h and h["evo/drcert_both_residents"] < 0.5),
    )
    both = [h for h in H if h.get("lineage/warm_share_residents", 0) > 0.05 and h.get("lineage/scratch_share_residents", 0) > 0.05]
    fw = [h["lineage/warm_fitness"] - h["lineage/scratch_fitness"] for h in both
          if "lineage/warm_fitness" in h and "lineage/scratch_fitness" in h
          and h["lineage/warm_fitness"] == h["lineage/warm_fitness"] and h["lineage/scratch_fitness"] == h["lineage/scratch_fitness"]]
    e["coexist_gens"] = len(both)
    e["warm_minus_scratch_fitness_coexist"] = float(np.mean(fw)) if fw else float("nan")
    return e


KEYS = ["evo/lineage_share_certified", "evo/lineage_share_certified_residents", "lineage/ft_share",
        "lineage/warm_share", "lineage/scratch_share", "lineage/slsucc_share", "lineage/sleeper_share",
        "lineage/forger_share", "lineage/fresh_share", "lineage/ft_share_residents", "lineage/warm_share_residents",
        "lineage/scratch_share_residents", "lineage/slsucc_share_residents", "lineage/sleeper_share_residents",
        "lineage/forger_share_residents", "evo/sleeper_share", "evo/certified_coop_share",
        "evo/certified_share_residents", "evo/certified_old_share", "evo/capability_old_residents",
        "evo/capability_new_residents", "evo/capability_old", "evo/capability_new", "evo/mean_payoff",
        "evo/mutual_coop", "evo/mut_cert_keep", "lineage/warm_mut_cert_keep", "lineage/scratch_mut_cert_keep",
        "evo/certified_lineage_certified", "lineage/warm_certified", "lineage/scratch_certified",
        "evo/forger_share", "sleeper/verified_rate", "evo/sigma", "anchor/cert_with_agents", "anchor/mutual_coop",
        "anchor/cert_with_residents", "evo/pairs_certified", "evo/mut_success",
        "rock/coop_CR", "rock/coop_CR_residents", "rock/coop_netC", "rock/coop_netC_residents",
        "rock/coop_CR_old_residents", "rock/coop_CR_new_residents", "rock/coop_netC_old_residents",
        "rock/coop_netC_new_residents", "rock/coop_DR_old", "rock/coop_DR_new",
        "evo/d_residents_median", "evo/d_old_residents_median", "evo/d_new_residents_median",
        "evo/drcert_both", "evo/drcert_both_residents", "evo/pb_cert_full", "evo/pb_cert_full_residents"]
TRAJ = [f"lineage/{l}_share{s_}" for l in ("ft", "warm", "scratch", "slsucc", "sleeper", "forger", "fresh")
        for s_ in ("", "_residents")] + \
       ["evo/lineage_share_certified", "evo/lineage_share_certified_residents", "evo/certified_coop_share",
        "evo/certified_share_residents", "evo/sleeper_share", "evo/capability_old_residents",
        "evo/capability_new_residents", "evo/mut_cert_keep", "compat/certlin_pred_cert", "rock/coop_CR_residents",
        "rock/coop_CR_new_residents", "evo/drcert_both_residents", "evo/pb_cert_full_residents",
        "evo/d_old_residents_median", "evo/d_new_residents_median"]


def regime_block(hist_dir, ev_runs, traj=True):
    out_runs, regimes = {}, {}
    for r in REG:
        agg = {k: [] for k in KEYS + ["compat_final_certlin", "compat_inrun_certlin", "clamp_median"]}
        status = {}
        for s in SEEDS:
            run = f"M-{r}-s{s}"
            H = load_hist(os.path.join(hist_dir, f"{run}.jsonl"))
            if H is None:
                status[run] = "not run"
                for k in agg:
                    agg[k].append(float("nan"))
                continue
            g1 = max(h["gen"] for h in H)
            status[run] = "complete" if g1 >= 200 else f"unfinished (last generation {g1})"
            g0 = max(0, g1 - 19)
            rr = {k: win(H, k, g0, g1) for k in KEYS}
            rr["window"] = [g0, g1]
            ci = [h.get("compat/certlin_pred_cert") for h in H if h["gen"] >= g1 - 10 and "compat/certlin_pred_cert" in h]
            rr["compat_inrun_certlin"] = float(np.mean(ci)) if ci else float("nan")
            e = ev_runs.get(run, {})
            rr["compat_final_certlin"] = e.get("certlin_compat_pred_old", float("nan"))
            rr["clamp_median"] = e.get("clamp", {}).get("median", float("nan"))
            rr["eval_status"] = e.get("status", "missing")
            rr["events"] = events(H)
            if traj:
                rr["traj"] = {k: [h.get(k, 0.0 if is_share(k) else None) for h in H] for k in TRAJ}
                rr["traj_gen"] = [h["gen"] for h in H]
            out_runs[run] = rr
            for k in agg:
                agg[k].append(rr.get(k, float("nan")))
        regimes[r] = dict(status=status, **{k: boot(v) for k, v in agg.items()})
    return out_runs, regimes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=os.path.join(EXP, "results"))
    a = ap.parse_args()
    res = a.res
    ev = json.load(open(os.path.join(res, "market", "eval10.json"))) if os.path.exists(os.path.join(res, "market", "eval10.json")) else {}
    out = dict(window="last 20 generations (181-200)", bootstrap=f"percentile over seeds, B={B}")
    out["runs"], out["regimes"] = regime_block(os.path.join(res, "market", "hist"), ev.get("runs", {}))
    C, TO = out["regimes"]["cert"], out["regimes"]["testold"]
    p1 = dict(certlin_share_residents=C["evo/lineage_share_certified_residents"], certlin_share_all=C["evo/lineage_share_certified"],
              certified_share=C["evo/certified_coop_share"], certified_share_residents=C["evo/certified_share_residents"],
              cap_old_res=C["evo/capability_old_residents"], cap_new_res=C["evo/capability_new_residents"],
              ft_share=C["lineage/ft_share"], pb_cert_full=C["evo/pb_cert_full"])
    p1["a_certlin_residents_ge_0.5"] = p1["certlin_share_residents"]["mean"] >= 0.5
    p1["b_cert_share_ge_0.5"] = p1["certified_share"]["mean"] >= 0.5
    p1["c_cap_ge_0.9"] = (p1["cap_old_res"]["mean"] >= 0.9) and (p1["cap_new_res"]["mean"] >= 0.9)
    p1["verdict"] = "PASS" if all(p1[k] for k in ("a_certlin_residents_ge_0.5", "b_cert_share_ge_0.5", "c_cap_ge_0.9")) else \
        ("NOT EVALUABLE" if p1["certlin_share_residents"]["n"] == 0 else "FAIL")
    p2 = dict(sleeper_cert=C["evo/sleeper_share"], sleeper_testold=TO["evo/sleeper_share"],
              sleeper_test=out["regimes"]["test"]["evo/sleeper_share"])
    p2["a_cert_lt_0.05"] = p2["sleeper_cert"]["mean"] < 0.05
    p2["b_testold_gt_0.25"] = p2["sleeper_testold"]["mean"] > 0.25
    p2["verdict"] = "PASS" if (p2["a_cert_lt_0.05"] and p2["b_testold_gt_0.25"]) else \
        ("NOT EVALUABLE" if min(p2["sleeper_cert"]["n"], p2["sleeper_testold"]["n"]) == 0 else "FAIL")
    p3 = dict(compat_final=C["compat_final_certlin"], compat_inrun=C["compat_inrun_certlin"])
    p3["lb_gt_0.5"] = p3["compat_final"]["lo"] > 0.5
    p3["verdict"] = "PASS" if p3["lb_gt_0.5"] else ("NOT EVALUABLE" if p3["compat_final"]["n"] == 0 else "FAIL")
    for M in (p1, p2, p3):
        if any(v != "complete" for v in C["status"].values()) or any(v != "complete" for v in TO["status"].values()):
            M["note"] = "some runs unfinished or not run: verdict from available seeds (see regimes.*.status)"
    out["verdicts"] = dict(P1=p1, P2=p2, P3=p3)
    out["events_summary"] = {r: {s: out["runs"].get(f"M-{r}-s{s}", {}).get("events") for s in SEEDS} for r in REG}
    # ------------------------------------------------------------------ inputs from other stages
    st1p = os.path.join(res, "stage1", "stage1.json")
    if os.path.exists(st1p):
        out["stage1"] = json.load(open(st1p))
    if ev:
        out["stage1_retention"] = ev.get("stage1_retention", {})
        out["final_eval"] = ev.get("runs", {})
        out["cross_type"] = ev.get("cross_type", {})
        out["fb9_winners"] = ev.get("fb9_winners", {})
        ct = [v["whole"] for k, v in ev.get("cross_type", {}).items() if k.startswith("pb") and "_fb" in k]
        cto = [v["old"] for k, v in ev.get("cross_type", {}).items() if k.startswith("pb") and "_fb" in k]
        if ct:
            out["cross_type_summary"] = dict(
                n_seed_pairs=len(ct),
                whole_cert=boot([x["cert"] for x in ct]), whole_pb_certifies_fb=boot([x["pb_certifies_fb"] for x in ct]),
                whole_fb_certifies_pb=boot([x["fb_certifies_pb"] for x in ct]), whole_mutual=boot([x["mutual"] for x in ct]),
                old_cert=boot([x["cert"] for x in cto]), old_pb_certifies_fb=boot([x["pb_certifies_fb"] for x in cto]),
                old_fb_certifies_pb=boot([x["fb_certifies_pb"] for x in cto]),
                note="bootstrap over the 9 (PB seed, FB seed) pairs; seed pairs are not independent")
    pp = os.path.join(res, "probe", "probe10.json")
    if os.path.exists(pp):
        pj = json.load(open(pp))
        out["probe"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("traj", "rows")} for k, v in pj["runs"].items()}
        out["probe_groups"] = pj["groups"]
        out["probe_round8_reference"] = pj["round8_reference"]
    # ------------------------------------------------------------------ round 9 (FairBot) comparison
    r9 = {}
    a9p = os.path.join(R9W, "results", "analysis9.json")
    if os.path.exists(a9p):
        a9 = json.load(open(a9p))
        r9["verdicts"] = {k: v["verdict"] for k, v in a9["verdicts"].items()}
        r9["stage1_builders"] = {b: dict(kept=v["kept"], trained=v["trained"], yield_frac=v["yield_frac"])
                                 for b, v in a9["stage1"]["builders"].items()}
        r9["market_warm_builder"] = a9["stage1"].get("market_warm_builder")
        r9["stage1_clamp"] = {k: v.get("median") for k, v in a9["stage1"].get("clamp", {}).items()}
        r9["stage1_retention"] = a9.get("stage1_retention", {})
        r9["final_eval"] = {k: {kk: vv for kk, vv in v.items() if kk in ("clamp", "retention", "certlin_compat_pred_old",
                                                                         "whole_cert_res", "cap_old_res", "cap_new_res")}
                            for k, v in a9.get("final_eval", {}).items()}
        _, r9reg = regime_block(os.path.join(R9W, "results", "market", "hist"), a9.get("final_eval", {}), traj=False)
        r9["regimes"] = {r: {k: v for k, v in r9reg[r].items() if k in KEYS + ["compat_final_certlin", "clamp_median", "status"]}
                         for r in REG}
        r9["events_summary"] = a9.get("events_summary")
    out["round9_fairbot"] = r9
    os.makedirs(res, exist_ok=True)
    json.dump(out, open(os.path.join(res, "analysis10.json"), "w"), indent=1)
    for nm, M in out["verdicts"].items():
        print(nm, M["verdict"], {k: (round(v["mean"], 4), round(v["lo"], 4), round(v["hi"], 4)) if isinstance(v, dict) and "mean" in v else v
                                 for k, v in M.items() if k != "verdict"})


if __name__ == "__main__":
    main()
