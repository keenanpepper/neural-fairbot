#!/usr/bin/env python3
"""(round 8) Write plot-ready data.json for each report figure bundle from results/, then render each bundle's plot.py.

usage: figdata8.py [name ...]     (default: every figure whose inputs exist)
Every figure's plot.py reads only its own data.json, so presentation changes never need this script or the cluster.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
RES = os.environ.get("FIGDATA_RES", os.path.join(EXP, "results"))   # override only for dry runs
FIG = os.environ.get("FIGDATA_FIG", os.path.join(EXP, "figures"))


def load(p):
    p = os.path.join(RES, p)
    return json.load(open(p)) if os.path.exists(p) else None


def write(name, data):
    d = os.path.join(FIG, name)
    os.makedirs(d, exist_ok=True)
    json.dump(data, open(os.path.join(d, "data.json"), "w"), indent=1)
    src = os.path.join(EXP, "figures", name, "plot.py")
    if os.path.abspath(d) != os.path.dirname(src):      # dry run: always use the current plot.py
        shutil.copy(src, os.path.join(d, "plot.py"))
    return d


# --------------------------------------------------------------------------------------------- drift budget (CPU)
FEAS_LABEL = {"adam1e-3_cert": ("Adam", 1e-3, "certified", "residents"),
              "adam1e-4_two": ("Adam", 1e-4, "two-sided", "residents"),
              "sgd1e-1": ("SGD", 1e-1, "one-sided", "residents"),
              "sgd1e-2": ("SGD", 1e-2, "one-sided", "residents"),
              "sgd1e-3": ("SGD", 1e-3, "one-sided", "residents"),
              "sgd1e-4": ("SGD", 1e-4, "one-sided", "residents"),
              "bank_adam1e-3": ("Adam", 1e-3, "one-sided", "R7 bank"),
              "bank_adam1e-3_cert": ("Adam", 1e-3, "certified", "R7 bank"),
              "bank_adam1e-4": ("Adam", 1e-4, "one-sided", "R7 bank"),
              "bank_sgd1e-3": ("SGD", 1e-3, "one-sided", "R7 bank")}


def fig_drift_budget():
    f = load("feas/feas8.json")
    if not f:
        return None
    rows = []
    for k, (opt, lr, loss, start) in FEAS_LABEL.items():
        v = f["runs"][k]
        c0 = v[0]["capN"]
        lost = next(p for p in v if p["certO"] < 0.5)
        sk = next((p for p in v if isinstance(p["capN"], float) and not math.isnan(p["capN"]) and p["capN"] >= c0 + 0.1), None)
        rows.append({"run": k, "label": f"{opt} {lr:g}, {loss}, {start}", "optimizer": opt, "lr": lr, "loss": loss,
                     "start": start, "drift_cert_lost": lost["drift"], "step_cert_lost": lost["t"],
                     "drift_skill": sk["drift"] if sk else None, "step_skill": sk["t"] if sk else None,
                     "drift_final": v[-1]["drift"], "capN_start": c0, "capN_final": v[-1]["capN"],
                     "first_measured_drift": v[1]["drift"]})
    return write("c_drift_budget", {
        "source": "results/feas/feas8.json (scratch/feas8.py; 8 cores, grown 4x8 game, CPU)",
        "definitions": {"drift_cert_lost": "median relative weight drift at the first measured step where the old-region "
                                           "copy-certified share of the 8 cores is below 0.5 (an upper bound when it is "
                                           "the first measured step)",
                        "drift_skill": "drift at the first measured step where new-region capability is at least "
                                       "start + 0.1 (None: never within the run)"},
        "excluded": {"sgd1": "SGD lr 1 diverged (NaN capability)"}, "rows": rows})


# --------------------------------------------------------------------------------------------- Part C
COND_STYLE = {  # label, color (figures/entity_colors.json), dash, width
    "cap": ("capability training only", "#C4650D", "solid", 2.5),
    "capsel": ("capability + selection", "#4E728A", "solid", 2.5),
    "capsur": ("capability + surrogate gradient", "#2E6E4E", "solid", 2.5),
    "all3": ("all three", "#988453", "solid", 2.5),
    "paysel": ("payoff only, selection", "#7495AB", "solid", 2.5),
    "payopen": ("payoff only, open gradient", "#B9605B", "solid", 2.5),
    "capsel-test": ("capability + selection, sampled test", "#4E728A", "dash", 1.5),
    "capsel-testold": ("capability + selection, old-region test", "#4E728A", "dot", 1.5),
    "capsel-reg": ("capability + selection, per-region cert (fallback)", "#4E728A", "dashdot", 1.5),
    "paysel-reg": ("payoff only, selection, per-region cert (fallback)", "#7495AB", "dash", 1.5),
    "capcert-sel": ("certified-loss training + selection (exploratory)", "#84713A", "solid", 2.5),
}
GROW_FB_COLOR = "#31362E"
# the slide shows every Part C condition; testing variants and per-region fallbacks use thinner dashed lines
SLIDE_EXCLUDE = ()  # all 11 conditions (accepted plan: one line per condition)


def fig_c_slide():
    traj = load("analysis/partC_traj.json")
    if not traj:
        return None
    conds = []
    for c, (lab, col, dash, wd) in COND_STYLE.items():
        if c not in traj or c in SLIDE_EXCLUDE:
            continue
        conds.append({"cond": c, "label": lab, "color": col, "dash": dash, "width": wd,
                      "points": [{"gen": t["gen"], "cap_new": t.get("evo/capability_new_residents"),
                                  "cert_whole": t.get("evo/certified_coop_share"),
                                  "cert_old_res": t.get("evo/certified_old_residents")} for t in traj[c]]})
    start = sum(c["points"][0]["cap_new"] for c in conds) / len(conds)
    gb = load("bank/grow_fb_bank.json")
    ref = None
    if gb:
        ref = {"label": "FairBots trained from scratch on the grown game (reference)", "color": GROW_FB_COLOR,
               "cap_new": gb.get("cap_new"), "cap_old": gb.get("cap_old"), "copy_cert_whole": gb.get("copy_cert_whole"),
               "copy_cert_old": gb.get("copy_cert_old"), "n": gb.get("n_trained")}
    return write("c_slide", {
        "source": "results/analysis/partC_traj.json (src/analyze8.py: seed means of results/summary/summary_C.json "
                  "trajectories, 3 seeds per condition); reference from results/bank/grow_fb_bank.json",
        "start_cap_new": start, "conditions": conds, "grow_fb": ref,
        "alt": "Two stacked panels with new-region capability of residents on the x axis. Top: whole-domain certified "
               "share; bottom: old-region certified share of residents. One line per Part C condition, seed means "
               "over generations."})


# --------------------------------------------------------------------------------------------- Part C2 (sleepers)
C2_ORDER = ["capsel", "capsel-test", "capsel-testold", "cap", "capsur", "all3", "paysel", "payopen", "capsel-reg",
            "paysel-reg", "capcert-sel"]


def ci(b):
    return None if not b else {"mean": b["mean"], "lo": b["lo"], "hi": b["hi"], "n": b["n"]}


def fig_c_sleepers():
    a = load("analysis/analysis8.json")
    if not a or "part_C" not in a:
        return None
    conds = a["part_C"]["conditions"]
    rows = []
    for c in C2_ORDER:
        if c not in conds:
            continue
        m = conds[c]
        lab, col, dash, _ = COND_STYLE[c]
        rows.append({"cond": c, "label": lab, "color": col, "sleeper_share": ci(m.get("sleeper_share_survivors")),
                     "sleeper_verified_rate": ci(m.get("sleeper_verified_rate")),
                     "sleeper_defect_trig": ci(m.get("sleeper_defect_trig"))})
    return write("c_sleepers", {
        "source": "results/analysis/analysis8.json part_C.conditions (seed bootstrap over 3 seeds; last 20 generations)",
        "rule": a["part_C"]["C2"]["rule"], "c2_pass": a["part_C"]["C2"]["pass"], "rows": rows,
        "alt": "Two panels, one row per Part C condition. Left: sleeper share among surviving agents with seed-bootstrap "
               "95% intervals and the 0.05 rule line. Right: fraction of surviving sleepers' pairings in which a partner "
               "verified (trusted) them."})


# --------------------------------------------------------------------------------------------- Part S
RECIPE_NAME = {"base": "base (R7 bank)", "b64x": "base (fresh bank)", "w48": "width 48", "w96": "width 96",
               "d3": "depth 3", "hp": "other training settings", "pb": "PrudentBot"}


def recipe_of(label):
    r = label.split("-")[0]
    return RECIPE_NAME.get(r, r)


def recipe_matrix(labels, C, info=None):
    rs = []
    for l in labels:
        r = recipe_of(l)
        if r not in rs:
            rs.append(r)
    idx = {r: [i for i, l in enumerate(labels) if recipe_of(l) == r] for r in rs}
    M = [[None] * len(rs) for _ in rs]
    for x, a_ in enumerate(rs):
        for y, b_ in enumerate(rs):
            v = [C[i][j] for i in idx[a_] for j in idx[b_] if i != j and C[i][j] is not None]
            M[x][y] = sum(v) / len(v) if v else None
    n = {r: (sum(info[labels[i]]["n"] for i in v) if info else len(v)) for r, v in idx.items()}
    return rs, M, n


def fig_s_heat():
    a = load("analysis/analysis8.json")
    if not a or not a.get("part_S"):
        return None
    S = a["part_S"]
    panels = []
    for key, title in (("gen0", "before evolution (bank cores)"), ("after", "after evolution (residents)")):
        if key in S:
            rs, M, n = recipe_matrix(S[key]["labels"], S[key]["cert"], S[key].get("info"))
            panels.append({"key": key, "title": title, "recipes": rs, "matrix": M, "n_per_recipe": n})
    if not panels:
        return None
    return write("s_heat", {
        "source": "results/analysis/analysis8.json part_S (cert matrices from results/xrec/gen0_banks.json and "
                  "after_S.json, src/xrec8.py); cell = mean certified mutual cooperation over agent pairs of the two "
                  "recipes (self-pairs excluded)",
        "panels": panels, "after_rule": S.get("after", {}).get("rule"), "after_pass": S.get("after", {}).get("pass"),
        "cross_recipe_after": {k: S.get("after", {}).get(k) for k in ("cross_recipe_mean", "lo", "hi")},
        "alt": "Heatmaps of certified mutual cooperation between FairBot recipes, before and after evolution. Rows and "
               "columns are recipes; off-diagonal cells are cross-recipe pairs."})


# --------------------------------------------------------------------------------------------- Part R
R_LABEL = [("R-base", "round-7 default (5 seeds)", "default"),
           ("R-sig5e-4", "mutation size fixed 5e-4", "mutation"), ("R-sig1.5e-3", "mutation size fixed 1.5e-3", "mutation"),
           ("R-sig3e-3", "mutation size fixed 3e-3", "mutation"),
           ("R-N64", "population 64", "population"), ("R-N256", "population 256", "population"),
           ("R-el0.25", "elite fraction 0.25", "elite"), ("R-el0.75", "elite fraction 0.75", "elite"),
           ("R-noinv", "no invaders (round-7 ablation)", "invaders"), ("R-inv4x", "4x invader pressure", "invaders"),
           ("R-test-n4", "sampled testing, 4 contexts", "testing"),
           ("R-test8", "sampled testing, 8 contexts (round 7)", "testing"),
           ("R-test-n16", "sampled testing, 16 contexts", "testing"),
           ("R-testshift8", "shifted testing, 8 contexts (round 7)", "testing"),
           ("S-w48", "core width 48", "core recipe"), ("S-w96", "core width 96", "core recipe"),
           ("S-d3", "depth 3", "core recipe"), ("S-hp", "other certified-training settings", "core recipe")]


def fig_r_map():
    a = load("analysis/analysis8.json")
    if not a or "part_RP" not in a:
        return None
    R = a["part_RP"]
    rows = []
    for g, lab, grp in R_LABEL:
        m = R.get(g)
        if not m or not m.get("certified_share"):
            continue
        ev = m.get("eval") or {}
        xs = ev.get("xseed_offdiag")
        rows.append({"setting": g, "label": lab, "group": grp, "certified_share": ci(m["certified_share"]),
                     "sleeper_share": ci(m.get("sleeper_share_survivors")), "capability": ci(m.get("capability")),
                     "strangers_cert": ({k: xs.get(k) for k in ("mean", "lo", "hi")} if isinstance(xs, dict) else None),
                     "gens_logged": m.get("gens_logged")})
    return write("r_map", {
        "source": "results/analysis/analysis8.json part_RP (seed bootstrap; certified share = mean of the last 10 "
                  "generations, sleeper share = last 20; strangers = cross-seed certified mutual cooperation from "
                  "src/eval8c.py)", "rows": rows,
        "alt": "Robustness map: one row per setting (one factor changed from round 7's selection-under-certification "
               "default). Panels: certified cooperative share, sleeper share among survivors, and cross-seed "
               "certified cooperation, with seed-bootstrap 95% intervals."})


# --------------------------------------------------------------------------------------------- Part P
def fig_p_lineage():
    a = load("analysis/analysis8.json")
    if not a or "part_RP" not in a:
        return None
    R = a["part_RP"]
    series = []
    for g, lab, col in (("P-cr1", "CooperateRock weight 1", "#4E728A"), ("P-cr11", "CooperateRock weight 11", "#C4650D")):
        m = R.get(g)
        if not m or not m.get("pb_traj"):
            continue
        T = m["pb_traj"]
        L = min(len(t) for t in T)
        def mn(i, k):
            v = [t[i][k] for t in T if t[i].get(k) is not None]
            return sum(v) / len(v) if v else None
        series.append({"setting": g, "label": lab, "color": col,
                       "points": [{"gen": T[0][i]["gen"], "pb_res": mn(i, "pb_res"), "cert": mn(i, "cert")}
                                  for i in range(L)],
                       "final_pb_res": ci(m.get("pb_lineage_share_residents"))})
    if not series:
        return None
    return write("p_lineage", {
        "source": "results/analysis/analysis8.json part_RP P-cr1 / P-cr11 pb_traj (seed means of summary_SRP "
                  "trajectories)", "series": series,
        "alt": "PrudentBot-lineage share of residents over generations in the mixed FairBot/PrudentBot population, for "
               "two CooperateRock weights; dotted lines show the certified cooperative share."})


FIGS = {"c_drift_budget": fig_drift_budget, "c_slide": fig_c_slide, "c_sleepers": fig_c_sleepers, "s_heat": fig_s_heat,
        "r_map": fig_r_map, "p_lineage": fig_p_lineage}


def main():
    names = sys.argv[1:] or list(FIGS)
    for n in names:
        d = FIGS[n]()
        if d is None:
            print(f"[figdata8] skip {n}: inputs missing")
            continue
        subprocess.run([sys.executable, os.path.join(d, "plot.py")], check=True, cwd=EXP)
        print(f"[figdata8] {n} -> {d}")


if __name__ == "__main__":
    main()
