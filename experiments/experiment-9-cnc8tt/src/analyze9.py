"""Round-9 analysis (pod-side, CPU): pre-registered verdicts M1-M3 and descriptive quantities from the market histories
(results/market/hist/<run>.jsonl), the final evaluation (results/market/eval9.json) and Stage 1 (results/stage1/stage1.json).
Writes results/analysis9.json. Windows and rules: results/preregistration.json.

    uv run python src/analyze9.py [--res results]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REG = ("cert", "testold", "test")
SEEDS = (0, 1, 2)
B = 10000
W0 = 181          # window: generations 181-200 (20 generations)


def boot(vals, B=B, seed=0):
    v = np.asarray([x for x in vals if x == x], float)
    if v.size == 0:
        return dict(mean=float("nan"), lo=float("nan"), hi=float("nan"), n=0, vals=[])
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, v.size, (B, v.size))].mean(1)
    return dict(mean=float(v.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=int(v.size),
                vals=[float(x) for x in v])


def load_hist(res, run):
    p = os.path.join(res, "market", "hist", f"{run}.jsonl")
    if not os.path.exists(p):
        return None
    return [json.loads(ln) for ln in open(p)]


def is_share(key):
    return key.startswith("lineage/") and (key.endswith("_share") or key.endswith("_share_residents"))


def win(H, key, g0=W0, g1=200):
    # a lineage share missing from a generation's record means the lineage had no members there (share 0)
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
    """Descriptive timing (exploratory): when lineages took over or certificates were lost."""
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
    )
    both = [h for h in H if h.get("lineage/warm_share_residents", 0) > 0.05 and h.get("lineage/scratch_share_residents", 0) > 0.05]
    fw = [h["lineage/warm_fitness"] - h["lineage/scratch_fitness"] for h in both
          if h.get("lineage/warm_fitness") == h.get("lineage/warm_fitness") and "lineage/warm_fitness" in h
          and "lineage/scratch_fitness" in h and h["lineage/scratch_fitness"] == h["lineage/scratch_fitness"]]
    e["coexist_gens"] = len(both)
    e["warm_minus_scratch_fitness_coexist"] = float(np.mean(fw)) if fw else float("nan")
    e["warm_minus_scratch_fitness_coexist_frac_pos"] = float(np.mean([x > 0 for x in fw])) if fw else float("nan")
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=os.path.join(EXP, "results"))
    a = ap.parse_args()
    res = a.res
    out = dict(window=f"generations {W0}-200", bootstrap=f"percentile over seeds, B={B}", runs={}, regimes={})
    keys = ["evo/lineage_share_certified", "evo/lineage_share_certified_residents", "lineage/ft_share",
            "lineage/warm_share", "lineage/scratch_share", "lineage/slsucc_share", "lineage/sleeper_share",
            "lineage/forger_share", "lineage/fresh_share", "lineage/ft_share_residents", "lineage/warm_share_residents",
            "lineage/scratch_share_residents", "lineage/slsucc_share_residents", "lineage/sleeper_share_residents",
            "lineage/forger_share_residents", "evo/sleeper_share", "evo/certified_coop_share",
            "evo/certified_share_residents", "evo/certified_old_share", "evo/capability_old_residents",
            "evo/capability_new_residents", "evo/capability_old", "evo/capability_new", "evo/mean_payoff",
            "evo/mutual_coop", "evo/mut_cert_keep", "lineage/warm_mut_cert_keep", "lineage/scratch_mut_cert_keep",
            "evo/certified_lineage_certified", "lineage/warm_certified", "lineage/scratch_certified",
            "evo/forger_share", "sleeper/verified_rate", "evo/sigma", "anchor/cert_with_agents", "anchor/mutual_coop",
            "anchor/cert_with_residents", "evo/pairs_certified", "evo/mut_success"]
    ev = {}
    pe = os.path.join(res, "market", "eval9.json")
    if os.path.exists(pe):
        ev = json.load(open(pe))
    for r in REG:
        agg = {k: [] for k in keys}
        agg["compat_inrun_certlin"] = []
        agg["compat_final_certlin"] = []
        agg["clamp_median"] = []
        agg["warm_minus_scratch"] = []
        agg["cert_minus_ft"] = []
        status = {}
        for s in SEEDS:
            run = f"M-{r}-s{s}"
            H = load_hist(res, run)
            if H is None:
                status[run] = "not run"
                for k in agg:
                    agg[k].append(float("nan"))
                continue
            gmax = max(h["gen"] for h in H)
            status[run] = "complete" if gmax >= 200 else f"unfinished (last generation {gmax})"
            g1 = gmax
            g0 = max(0, g1 - 19)
            rr = {k: win(H, k, g0, g1) for k in keys}
            rr["window"] = [g0, g1]
            ci = [h.get("compat/certlin_pred_cert") for h in H if h["gen"] >= g1 - 10 and "compat/certlin_pred_cert" in h]
            rr["compat_inrun_certlin"] = float(np.mean(ci)) if ci else float("nan")
            e = ev.get("runs", {}).get(run, {})
            rr["compat_final_certlin"] = e.get("certlin_compat_pred_old", float("nan"))
            rr["clamp_median"] = e.get("clamp", {}).get("median", float("nan"))
            rr["eval_status"] = e.get("status", "missing")
            rr["warm_minus_scratch"] = rr["lineage/warm_share"] - rr["lineage/scratch_share"]
            rr["cert_minus_ft"] = rr["evo/lineage_share_certified"] - rr["lineage/ft_share"]
            # trajectories for the slide figure (every generation)
            tk = [f"lineage/{l}_share{s_}" for l in ("ft", "warm", "scratch", "slsucc", "sleeper", "forger", "fresh")
                  for s_ in ("", "_residents")]
            tk += ["evo/lineage_share_certified", "evo/lineage_share_certified_residents", "evo/certified_coop_share",
                   "evo/certified_share_residents", "evo/sleeper_share", "evo/capability_old_residents",
                   "evo/capability_new_residents", "evo/mut_cert_keep", "compat/certlin_pred_cert"]
            rr["events"] = events(H)
            rr["traj"] = {k: [h.get(k, 0.0 if is_share(k) else None) for h in H] for k in tk}
            rr["traj_gen"] = [h["gen"] for h in H]
            out["runs"][run] = rr
            for k in agg:
                agg[k].append(rr.get(k, float("nan")))
        out["regimes"][r] = dict(status=status, **{k: boot(v) for k, v in agg.items()})
    C, TO = out["regimes"]["cert"], out["regimes"]["testold"]
    m1 = dict(
        certified_lineage_share=C["evo/lineage_share_certified"], ft_share=C["lineage/ft_share"],
        certified_share=C["evo/certified_coop_share"], cap_old_res=C["evo/capability_old_residents"],
        cap_new_res=C["evo/capability_new_residents"], paired_cert_minus_ft=C["cert_minus_ft"])
    m1["a_share_ge_0.5"] = m1["certified_lineage_share"]["mean"] >= 0.5
    m1["b_lb_gt_ft"] = m1["certified_lineage_share"]["lo"] > m1["ft_share"]["mean"]
    m1["c_cert_share_ge_0.5"] = m1["certified_share"]["mean"] >= 0.5
    m1["d_cap_ge_0.9"] = (m1["cap_old_res"]["mean"] >= 0.9) and (m1["cap_new_res"]["mean"] >= 0.9)
    m1["verdict"] = "PASS" if all(m1[k] for k in ("a_share_ge_0.5", "b_lb_gt_ft", "c_cert_share_ge_0.5", "d_cap_ge_0.9")) \
        else "FAIL"
    m2 = dict(sleeper_cert=C["evo/sleeper_share"], sleeper_testold=TO["evo/sleeper_share"],
              sleeper_test=out["regimes"]["test"]["evo/sleeper_share"])
    m2["a_cert_lt_0.05"] = m2["sleeper_cert"]["mean"] < 0.05
    m2["b_testold_gt_0.25"] = m2["sleeper_testold"]["mean"] > 0.25
    m2["verdict"] = "PASS" if (m2["a_cert_lt_0.05"] and m2["b_testold_gt_0.25"]) else "FAIL"
    m3 = dict(compat_final=C["compat_final_certlin"], compat_inrun=C["compat_inrun_certlin"])
    m3["lb_gt_0.5"] = m3["compat_final"]["lo"] > 0.5
    m3["verdict"] = "PASS" if m3["lb_gt_0.5"] else ("NOT EVALUABLE" if m3["compat_final"]["n"] == 0 else "FAIL")
    for M in (m1, m2, m3):
        if any(v != "complete" for v in C["status"].values()) or any(v != "complete" for v in TO["status"].values()):
            M["note"] = "some runs unfinished or not run: verdict from available seeds (see regimes.*.status)"
    out["verdicts"] = dict(M1=m1, M2=m2, M3=m3)
    st1p = os.path.join(res, "stage1", "stage1.json")
    if os.path.exists(st1p):
        out["stage1"] = json.load(open(st1p))
    if ev:
        out["stage1_retention"] = ev.get("stage1_retention", {})
        out["final_eval"] = {run: {k: v for k, v in e.items() if k != "traj"} for run, e in ev.get("runs", {}).items()}
    pd = os.path.join(res, "market", "decomp9.json")
    if os.path.exists(pd):
        dj = json.load(open(pd))
        out["decomp_gen0"] = {run: d.get("warm_minus_scratch", {}) for run, d in dj["runs"].items()}
        out["decomp_gen0_abs_fitness_gap_max"] = max(abs(d.get("warm_minus_scratch", {}).get("fitness", 0.0))
                                                      for d in dj["runs"].values())
    # descriptive event summary across seeds
    out["events_summary"] = {r: {s: out["runs"].get(f"M-{r}-s{s}", {}).get("events") for s in SEEDS} for r in REG}
    os.makedirs(res, exist_ok=True)
    json.dump(out, open(os.path.join(res, "analysis9.json"), "w"), indent=1)
    for nm, M in out["verdicts"].items():
        print(nm, M["verdict"], {k: (v["mean"], v["lo"], v["hi"]) if isinstance(v, dict) and "mean" in v else v
                                 for k, v in M.items() if k != "verdict"})


if __name__ == "__main__":
    main()
