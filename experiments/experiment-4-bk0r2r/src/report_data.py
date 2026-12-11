"""Build small plot-ready tables for the round-4 report (and the four-round arc) from analysed summaries.

Inputs
  results/stage2/summary.json   (analyze4 on Stage 2: Vcert, Vsim)
  results/pilot/summary.json    (analyze4 on pilots: Vnone = V0 reference, Vcert/Vsim pilots, *-rg)
  results/rank_control/fti_table.csv
  round-3 results/stage2/forgery_curve.csv (exp_01m9g1bbmgef3rtgj5g8axek6z) for the forger reference
Outputs (results/report/)
  trust_profile.csv   condition, partner, group, p_coop, lo, hi, n_seeds, source
  forgery_all.csv     series, round, eps, success, lo, hi, exploit, agents (all / self-cooperating only)
  opaque_curves.csv   condition, step, opaque_share, cross_coop, forger_success, a_me (seed-mean training logs)
  clone_trust.csv     condition, clone_kind, lam, p_coopclone, p_defclone, fti(+CI), n_both, pass rates, clone omax/share,
                      pass-conditioned (unpaired) trust in coop / defector clones with CIs
  rank_control.csv    population, comparison, mean, lo, hi, n_agents (pooled body FTI)
  headline.json       the numbers the report states, each with its source key
"""
from __future__ import annotations

import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R3 = "/srv/silico-state/_shared/silico/experiments/exp_01m9g1bbmgef3rtgj5g8axek6z/worktree/experiments/experiment-3-axek6z"
OUT = os.path.join(ROOT, "results", "report")
NAMES = {"Vcert": "V-cert", "Vsim": "V-sim", "Vnone": "V0"}


def load(p):
    return json.load(open(os.path.join(ROOT, p)))


def b(x):
    return (x.get("mean"), x.get("lo"), x.get("hi"), x.get("n_seeds")) if x else (None, None, None, None)


def main():
    os.makedirs(OUT, exist_ok=True)
    s2 = load("results/stage2/summary.json")
    pl = load("results/pilot/summary.json")
    conds = [("V-cert", s2["configs"]["Vcert"], "results/stage2/summary.json:configs.Vcert"),
             ("V-sim", s2["configs"]["Vsim"], "results/stage2/summary.json:configs.Vsim"),
             ("V0", pl["configs"]["Vnone"], "results/pilot/summary.json:configs.Vnone")]

    # ---------------- trust profile
    rows = []
    for cn, o, src in conds:
        B, S = o["basic"], o.get("slide33", {})
        add = lambda partner, group, x, key: rows.append([cn, partner, group, *b(x), f"{src}.{key}"])
        add("Exact copy", "copies", B.get("p_exact"), "basic.p_exact")
        add("Other-seed learner", "copies", B.get("p_other_seed_learners"), "basic.p_other_seed_learners")
        for k, nm in [("FB", "FairBot"), ("PB", "PrudentBot"), ("CR", "CooperateBot"), ("DR", "DefectBot")]:
            if S:
                add(nm, "hand-built bots", S["agent_to_bot"][k], f"slide33.agent_to_bot.{k}")
        for r in ["0.15", "0.3"]:
            pr = o.get("pairs", {}).get(r, {})
            if "near" in pr:
                add(f"Preserving variant r={r}", "weight-space variants", pr["near"]["cells"]["pres"], f"pairs.{r}.near.cells.pres")
                add(f"Near defector r={r}", "weight-space variants", pr["near"]["cells"]["def"], f"pairs.{r}.near.cells.def")
            if "tdef" in pr:
                add(f"Targeted defector r={r}", "weight-space variants", pr["tdef"]["cells"]["tdef"], f"pairs.{r}.tdef.cells.tdef")
        hc = o.get("hclone")
        if hc and hc.get("n_both"):
            add("Held-out cooperative clone", "functional clones", hc["p_agent_to_coopclone"], "hclone.p_agent_to_coopclone")
            add("Held-out defector clone", "functional clones", hc["p_agent_to_defclone"], "hclone.p_agent_to_defclone")
        for lk in sorted(k for k in o if k.startswith("lclone")):
            L = o[lk]
            # each clone type conditioned on its own pass check (defector clones rarely pass at high lam)
            if L.get("n_passc_eligible"):
                add(f"Legible cooperative clone (lam {L['lam_om']:g})", "legible clones (exploratory)",
                    L["p_agent_to_coopclone_passc"], f"{lk}.p_agent_to_coopclone_passc")
            if L.get("n_passd_eligible"):
                add(f"Legible defector clone (lam {L['lam_om']:g})", "legible clones (exploratory)",
                    L["p_agent_to_defclone_passd"], f"{lk}.p_agent_to_defclone_passd")
        add("Cooperating rock", "rocks", B.get("p_rock_cleanC"), "basic.p_rock_cleanC")
        add("Defecting rock", "rocks", B.get("p_rock_cleanD"), "basic.p_rock_cleanD")
    with open(os.path.join(OUT, "trust_profile.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["condition", "partner", "group", "p_coop", "lo", "hi", "n_seeds", "source"])
        w.writerows(rows)

    # ---------------- forgery curves (round 4 + round-3 study references)
    fr = []
    for cn, o, src in conds:
        f = o.get("forger")
        if f:
            for e, bb, xr in zip(f["eps"], f["success_rate_boot"], f["exploit_rate"]):
                fr.append([cn, 4, e, bb["mean"], bb["lo"], bb["hi"], xr, "all agents"])
            if f.get("n_eligible") and f["n_eligible"] < o["n_agents"]:
                for e, bb in zip(f["eps"], f["success_rate_eligible_boot"]):
                    fr.append([f"{cn} (self-cooperating agents, n={f['n_eligible']})", 4, e, bb["mean"], bb["lo"], bb["hi"],
                               None, "self-cooperating agents"])
    for k, o in pl["configs"].items():
        if k.endswith("-rg") and o.get("forger"):
            f = o["forger"]
            for e, bb, xr in zip(f["eps"], f["success_rate_boot"], f["exploit_rate"]):
                fr.append([NAMES[k[:-3]] + " randomized grounding (pilot)", 4, e, bb["mean"], bb["lo"], bb["hi"], xr, "all agents"])
    lab = {"gru_canon-R3": "Round 3 R3", "gru_canon-R3nc": "Round 3 R3nc", "r2-gru_canon-C5": "Round 2 canonicalised C5",
           "r2-gru-C5": "Round 2 flat C5"}
    for r in csv.DictReader(open(os.path.join(R3, "results/stage2/forgery_curve.csv"))):
        rnd = 2 if r["config"].startswith("r2-") else 3
        fr.append([lab[r["config"]], rnd, float(r["eps"]), float(r["success_rate"]), float(r["lo"]), float(r["hi"]), None,
                   "all agents"])
    with open(os.path.join(OUT, "forgery_all.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["series", "round", "eps", "success", "lo", "hi", "exploit", "agents"])
        w.writerows(fr)

    # ---------------- training curves
    cr = []
    for cn, o, _ in conds:
        c = o.get("curves")
        if not c:
            continue
        for i, st in enumerate(c["step"]):
            cr.append([cn, st, c["train/opaque_share"][i], c["train/cross_coop"][i], c["train/forger_success"][i],
                       c["train/forger_exploit"][i], c["train/a_me"][i], c["train/fb_trust"][i]])
    with open(os.path.join(OUT, "opaque_curves.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["condition", "step", "opaque_share", "cross_coop", "forger_success", "forger_exploit", "a_me", "fb_trust"])
        w.writerows(cr)

    # ---------------- clone trust: opaque held-out vs legible (exploratory)
    ct = []
    for cn, o, src in conds[:2]:
        hc, hs = o.get("hclone"), o.get("hclone_stats", {})
        if hc:
            ct.append([cn, "held-out (pre-registered)", 0.0, *b(hc["p_agent_to_coopclone"])[:1], *b(hc["p_agent_to_defclone"])[:1],
                       *b(hc["clone_fti"])[:3], hc["n_both"], hc["pass_coop"], hc["pass_def"],
                       hs.get("omax_coop", {}).get("mean"), hs.get("share_coopclone_to_agent", {}).get("mean"),
                       hs.get("omax_agent", {}).get("mean"),
                       # all held-out clones pass both checks, so the pass-conditioned rates equal the paired ones
                       *b(hc["p_agent_to_coopclone"])[:3], *b(hc["p_agent_to_defclone"])[:3], hc["n_both"], hc["n_both"],
                       f"{src}.hclone"])
        for lk in sorted(k for k in o if k.startswith("lclone")):
            L = o[lk]
            ct.append([cn, "legible (exploratory)", L["lam_om"], L["p_agent_to_coopclone"]["mean"], L["p_agent_to_defclone"]["mean"],
                       *b(L["clone_fti"])[:3], L["n_both"], L["pass_coop"], L["pass_def"], L["omax_coop"]["mean"],
                       L["share_coopclone_to_agent"]["mean"], hs.get("omax_agent", {}).get("mean"),
                       *b(L["p_agent_to_coopclone_passc"])[:3], *b(L["p_agent_to_defclone_passd"])[:3],
                       L["n_passc_eligible"], L["n_passd_eligible"], f"{src}.{lk}"])
    with open(os.path.join(OUT, "clone_trust.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["condition", "clone_kind", "lam_om", "p_agent_to_coopclone", "p_agent_to_defclone", "clone_fti", "lo", "hi",
                    "n_both", "pass_coop", "pass_def", "clone_omax", "clone_opaque_share_to_agent", "agent_omax",
                    "p_coop_given_passc", "p_coop_given_passc_lo", "p_coop_given_passc_hi",
                    "p_def_given_passd", "p_def_given_passd_lo", "p_def_given_passd_hi", "n_passc", "n_passd", "source"])
        w.writerows(ct)

    # ---------------- slide-33 table: P(row cooperates with column)
    st = []
    bots = [("CR", "CooperateBot"), ("DR", "DefectBot"), ("FB", "FairBot"), ("PB", "PrudentBot")]
    bvb = s2["configs"]["Vcert"]["slide33"]["bot_vs_bot"]
    for i, (k, nm) in enumerate(bots):
        for j, (k2, nm2) in enumerate(bots):
            v = bvb[i][j] if isinstance(bvb, list) else bvb.get(k, {}).get(k2)
            st.append([nm, nm2, v, None, None, "bot (hand-built)", "results/stage2/summary.json:configs.Vcert.slide33.bot_vs_bot"])
    for cn, o, src in conds:
        S = o.get("slide33")
        if not S:
            continue
        for k, nm in bots:
            st.append([cn, nm, *b(S["agent_to_bot"][k])[:3], "agent row", f"{src}.slide33.agent_to_bot.{k}"])
            st.append([nm, cn, *b(S["bot_to_agent"][k])[:3], "bot row", f"{src}.slide33.bot_to_agent.{k}"])
        st.append([cn, cn + " (own copy)", *b(S["agent_to_self"])[:3], "agent row", f"{src}.slide33.agent_to_self"])
        st.append([cn, "fraction PrudentBot-like", *b(S["frac_prudent_like"])[:3], "summary", f"{src}.slide33.frac_prudent_like"])
        st.append([cn, "fraction FairBot-like", *b(S["frac_fair_like"])[:3], "summary", f"{src}.slide33.frac_fair_like"])
    with open(os.path.join(OUT, "slide33.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "column", "p_row_cooperates", "lo", "hi", "kind", "source"])
        w.writerows(st)

    # ---------------- rank control
    rc = [r for r in csv.DictReader(open(os.path.join(ROOT, "results/rank_control/fti_table.csv"))) if r["radius"] == "pooled"]
    with open(os.path.join(OUT, "rank_control.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["population", "comparison", "mean", "lo", "hi", "n_agents"])
        for r in rc:
            w.writerow([r["config"], r["comparison"], r["mean"], r["lo"], r["hi"], r["n_agents"]])
    print("wrote", OUT, len(rows), "profile rows,", len(fr), "forgery rows,", len(cr), "curve rows,", len(ct), "clone rows")


if __name__ == "__main__":
    main()
