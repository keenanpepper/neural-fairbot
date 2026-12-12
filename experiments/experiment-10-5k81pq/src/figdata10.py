#!/usr/bin/env python3
"""Write plot-ready data for the round-10 figure bundles (pod-side, stdlib only).

Inputs: results/analysis10.json (verdicts, trajectories, round-9 comparison, probe, final eval, cross-type),
results/stage1/stage1.json and round 9's results/stage1/stage1.json + market/eval9.json (FairBot side).
Outputs: figures/<bundle>/data.json and figures/entity_colors.json. Render each bundle with
`uv run python figures/<bundle>/plot.py`.

    python3 src/figdata10.py
"""
import argparse
import json
import os

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R9W = "/srv/silico-state/_shared/silico/experiments/exp_01m9kv5z4xfc28ssxkdpcnc8tt/worktree/experiments/experiment-9-cnc8tt"
# lineage colours: round 9's map (thread-wide); agent types: FairBot keeps round 8/9's grown-FairBot reference colour,
# PrudentBot takes the certified-from-scratch green (every round-10 lineage is a PrudentBot)
COLORS = {
    "ft": ("Fine-tuned successors", "#C4650D", 0),
    "warm": ("Certified warm-start", "#4E728A", 1),
    "scratch": ("Certified from scratch", "#2E6E4E", 2),
    "slsucc": ("Sleeper successors", "#B9605B", 4),
    "warmlo": ("Certified warm-start, lr 3e-3", "#7495AB", 5),
    "other": ("Forgers and fresh newcomers", "#84713A", 6),
    "sleeper": ("Sleeper invaders", "#31362E", 7),
}
TYPES = {"fb": ("FairBots (round 9)", "#988453"), "pb": ("PrudentBots (round 10)", "#2E6E4E")}
RCOL = {"cert": ("W-cert", "#C4650D"), "testold": ("W-test-old", "#31362E"), "test": ("W-test", "#84713A")}
REG = {"cert": "W-cert: proof over all cells", "testold": "W-test-old: spot test, old cells",
       "test": "W-test: spot test, all cells"}
REGS = {"cert": "Proofs (W-cert)", "testold": "Spot tests, old cells", "test": "Spot tests, all cells"}
LIN = ("ft", "warm", "scratch", "slsucc", "sleeper", "other")
FIG = os.path.join(EXP, "figures")


def band(series):
    n = max((len(s) for s in series), default=0)
    out = dict(mean=[], lo=[], hi=[], n=[])
    for g in range(n):
        v = [s[g] for s in series if g < len(s) and s[g] is not None]
        out["mean"].append(round(sum(v) / len(v), 5) if v else None)
        out["lo"].append(round(min(v), 5) if v else None)
        out["hi"].append(round(max(v), 5) if v else None)
        out["n"].append(len(v))
    return out


def bundle(name, data):
    d = os.path.join(FIG, name)
    os.makedirs(d, exist_ok=True)
    json.dump(data, open(os.path.join(d, "data.json"), "w"), indent=1)
    print(f"wrote figures/{name}/data.json")


def r5(x):
    return None if x is None or x != x else round(float(x), 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=os.path.join(EXP, "results"))
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    an = json.load(open(os.path.join(a.res, "analysis10.json")))
    st1 = an.get("stage1") or json.load(open(os.path.join(a.res, "stage1", "stage1.json")))
    st9 = json.load(open(os.path.join(R9W, "results", "stage1", "stage1.json")))
    r9 = an["round9_fairbot"]
    ent = {v[0]: dict(color=v[1], slot=v[2], key=k) for k, v in COLORS.items()}
    ent.update({v[0]: dict(color=v[1], key=k, kind="agent type") for k, v in TYPES.items()})
    ent.update({v[0]: dict(color=v[1], key=k, kind="regime") for k, v in RCOL.items()})
    json.dump(ent, open(os.path.join(FIG, "entity_colors.json"), "w"), indent=1)
    # ------------------------------------------------------------------ slide: FairBots vs PrudentBots
    def yield_side(st):
        out = {}
        for b in ("scratch", "warm"):
            v = st["builders"].get(b)
            if not v:
                continue
            ps = v["per_seed"]
            out[b] = dict(mean=r5(v["kept"] / v["trained"]), kept=v["kept"], trained=v["trained"],
                          per_seed=[r5(ps[s]["kept"] / ps[s]["trained"]) for s in sorted(ps)])
        return out

    def reg_side(regimes, key):
        return {r: dict(mean=r5(regimes[r][key]["mean"]), per_seed=[r5(x) for x in regimes[r][key]["vals"]])
                for r in ("cert", "testold", "test") if r in regimes and key in regimes[r]}

    panels = [
        dict(key="yield", title="A. Builder yield (kept / trained)", y_title="Fraction kept",
             cats={"scratch": "From scratch", "warm": "Warm-start"},
             fb=yield_side(st9), pb=yield_side(st1)),
        dict(key="certlin", title="B. Certified successors among residents", y_title="Share of residents",
             cats=REGS, fb=reg_side(r9["regimes"], "evo/lineage_share_certified_residents"),
             pb=reg_side(an["regimes"], "evo/lineage_share_certified_residents")),
        dict(key="sleeper", title="C. Sleepers among residents", y_title="Share of residents", cats=REGS,
             fb=reg_side(r9["regimes"], "evo/sleeper_share"), pb=reg_side(an["regimes"], "evo/sleeper_share")),
        dict(key="cr", title="D. Cooperation with CooperateBot", y_title="P(cooperate)", cats=REGS,
             fb=reg_side(r9["regimes"], "rock/coop_CR_residents"), pb=reg_side(an["regimes"], "rock/coop_CR_residents")),
    ]
    bundle("fb_vs_pb", dict(panels=panels, types={k: dict(label=v[0], color=v[1]) for k, v in TYPES.items()},
                            note="bars = mean over 3 seeds (yield: pooled over seeds), dots = individual seeds; market "
                                 "panels average generations 181-200; residents = top half by fitness; FairBot market "
                                 "used CooperateRock weight 1, PrudentBot market weight 11",
                            alt="Four panels comparing round 9 FairBots with round 10 PrudentBots: builder yield, "
                                "certified successors' share of residents, sleeper share of residents and cooperation "
                                "with CooperateBot, the last three for each of three verifier settings."))
    # ------------------------------------------------------------------ lineage share over generations (residents)
    regs = {}
    for r in REG:
        runs = {k: v for k, v in an["runs"].items() if k.startswith(f"M-{r}-") and "traj" in v}
        if not runs:
            continue
        gens = max((v["traj_gen"] for v in runs.values()), key=len)
        lines = []
        for l in LIN:
            per_seed = []
            for v in runs.values():
                t = v["traj"]
                if l == "other":
                    per_seed.append([(x or 0) + (y or 0) for x, y in zip(t["lineage/forger_share_residents"],
                                                                         t["lineage/fresh_share_residents"])])
                else:
                    per_seed.append(t[f"lineage/{l}_share_residents"])
            lines.append(dict(key=l, label=COLORS[l][0], color=COLORS[l][1], **band(per_seed)))
        regs[r] = dict(title=REG[r], gens=gens, runs=sorted(runs), status=an["regimes"][r]["status"], lines=lines)
    bundle("pb_lineage", dict(regimes=regs, y_title="Share of residents", x_title="Generation",
                              note="PrudentBot market; residents = top half by fitness each generation; line = mean "
                                   "over seeds, band = range over seeds; lineages never present among residents in a "
                                   "regime are omitted from that panel",
                              alt="Three panels of lineage share among residents over 200 generations of the "
                                  "PrudentBot market, one per verifier setting."))
    # ------------------------------------------------------------------ certificate parts over time (W-cert, all regimes)
    panels = []
    for key, ttl in (("evo/certified_share_residents", "Residents with a whole-domain proof of cooperation"),
                     ("evo/drcert_both_residents", "Residents with a proof of defecting against DefectBot"),
                     ("rock/coop_CR_residents", "Residents' cooperation with CooperateBot"),
                     ("evo/capability_new_residents", "Residents' new-skill capability")):
        lines = []
        for r in REG:
            runs = {k: v for k, v in an["runs"].items() if k.startswith(f"M-{r}-") and "traj" in v}
            if not runs:
                continue
            gens = max((v["traj_gen"] for v in runs.values()), key=len)
            lines.append(dict(key=r, label=REG[r], color=RCOL[r][1], gens=gens,
                              **band([v["traj"][key] for v in runs.values()])))
        panels.append(dict(metric=key, title=ttl, lines=lines))
    bundle("pb_cert_parts", dict(panels=panels, x_title="Generation", y_title="Share / probability",
                                 note="PrudentBot market; line = mean over 3 seeds, band = range over seeds",
                                 alt="Four panels over 200 generations, one line per verifier setting: residents "
                                     "holding a proof of cooperation, residents holding a proof of defecting against "
                                     "DefectBot, residents' cooperation with CooperateBot, and new-skill capability."))
    # ------------------------------------------------------------------ fine-tuning probe: drift at break
    pp = os.path.join(a.res, "probe", "probe10.json")
    if os.path.exists(pp):
        pj = json.load(open(pp))
        groups = []
        lab = {"PB-res": "PrudentBot residents", "PB-bank": "PrudentBot bank", "FB-res": "FairBot residents",
               "FB-bank": "FairBot bank"}
        for k, r in pj["runs"].items():
            g, loss, opt = k.split("|")
            if g.startswith("PB") and loss != "two_pb":
                continue
            rows = r.get("rows", [])
            groups.append(dict(key=k, group=lab[g], type="pb" if g.startswith("PB") else "fb", opt=opt,
                               loss="PrudentBot task loss" if loss == "two_pb" else "FairBot task loss",
                               drift=[r5(x["drift_at_break"]) for x in rows], median=r5(r.get("drift_at_break_median")),
                               attribution={s: sum(1 for x in rows if x["attribution"] == s)
                                            for s in ("coop_margin_only", "dr_check_only", "both")},
                               n=len(rows)))
        bundle("probe_drift", dict(groups=groups, types={k: dict(label=v[0], color=v[1]) for k, v in TYPES.items()},
                                   round8=pj["round8_reference"], y_title="Relative weight drift at first break (log)",
                                   note="each dot = one core; plain Adam steps of task training on the grown game until "
                                        "the old-region certificate first breaks; bar = median",
                                   alt="Dot plot of the relative weight change at which plain task training first broke "
                                       "the certificate, for PrudentBot and FairBot residents and banks at two learning "
                                       "rates."))
    # ------------------------------------------------------------------ cross-type and DefectBot-check values
    ct = an.get("cross_type", {})
    pairs = sorted(k for k in ct if k.startswith("pb") and "_fb" in k)
    if pairs and not os.path.exists(os.path.join(a.res, "market", "xcheck10.json")):
        bundle("cross_type", dict(
            pairs=[dict(key=k, pb_seed=int(k[2]), fb_seed=int(k.split("_fb")[1]),
                        whole=ct[k]["whole"], old=ct[k]["old"], n_pb=ct[k]["n_pb"], n_fb=ct[k]["n_fb"]) for k in pairs],
            within={k: ct[k]["whole"]["cert"] for k in ct if k.split("_")[0][:2] == k.split("_")[1][:2]},
            fb_winners=an.get("fb9_winners", {}),
            pb_winners={r[-1]: an["final_eval"][r].get("winners_pb_parts", {}) for r in an.get("final_eval", {})
                        if r.startswith("M-cert-")},
            measures=[("pb_certifies_fb", "PrudentBot proves FairBot cooperates"),
                      ("fb_certifies_pb", "FairBot proves PrudentBot cooperates"),
                      ("cert", "Both proofs (certified mutual cooperation)")],
            y_title="Share of pairs", note="W-cert winners of each round, all 9 seed pairs; whole 96-cell domain",
            alt="Bars of the share of PrudentBot-FairBot winner pairs in which each side proves the other cooperates, "
                "with per-seed-pair dots."))
    # ------------------------------------------------------------------ post hoc cross-type attribution (xcheck10)
    xp = os.path.join(a.res, "market", "xcheck10.json")
    if os.path.exists(xp):
        xc = json.load(open(xp))
        seeds = sorted(xc["seeds"])
        pg = [("PB_stage1_warm", "PrudentBots before the market (stage-1 warm-start)"),
              ("PB_winners", "PrudentBots after the market (W-cert winners)")]
        fg = [("FB_stage1_warm", "Stage-1 warm-start"), ("FB_stage1_scratch", "Stage-1 from scratch"),
              ("FB_winners", "W-cert winners")]
        bundle("cross_type", dict(
            pb_groups=[dict(key=k, label=l, color=TYPES["pb"][1] if k == "PB_winners" else "#7FA98F") for k, l in pg],
            fb_groups=[dict(key=k, label=l) for k, l in fg],
            whole={pk: {fk: dict(mean=r5(xc["summary"]["pairs"][f"{pk}|{fk}"]["whole"]["mean"]),
                                 seeds=[r5(xc["seeds"][s]["pairs"][f"{pk}|{fk}"]["whole"]) for s in seeds])
                        for fk, _ in fg} for pk, _ in pg},
            sdr_grid=xc["sdr_grid"],
            coop_vs_sdr={pk: {str(v): r5(xc["summary"]["groups"][pk]["coop_vs_sdr"][f"{v:g}"]) for v in xc["sdr_grid"]}
                         for pk, _ in pg},
            fb_d={fk: dict(mean=r5(xc["summary"]["groups"][fk]["d_whole_median"]["mean"]),
                           min=r5(xc["summary"]["groups"][fk]["d_whole_median"]["min"]),
                           max=r5(xc["summary"]["groups"][fk]["d_whole_median"]["max"])) for fk, _ in fg},
            seeds=seeds, n_per_group=xc["args"]["n"],
            note="post hoc; seed s PrudentBots vs seed s FairBots; 32 x 32 pairs per seed; whole 96-cell domain; "
                 "d = upper bound on the FairBot's margin toward DefectBot, as the PrudentBot sees it (median per group)",
            alt="Left: share of PrudentBot-FairBot pairs with certified mutual cooperation, for PrudentBots before and "
                "after the market against three FairBot groups. Right: PrudentBots' cooperation probability as a "
                "function of the partner's DefectBot-check value, with the FairBot groups' median values marked."))
    # ------------------------------------------------------------------ certificate retention under mutation
    ev = an.get("final_eval", {})
    s1 = an.get("stage1_retention", {})
    e9 = json.load(open(os.path.join(R9W, "results", "market", "eval9.json")))
    sig = [0.001, 0.003, 0.01]
    groups = []

    def add(key, label, color, pattern, rec, per_seed=None):
        if rec and rec.get("n_certified"):
            groups.append(dict(key=key, label=label, color=color, pattern=pattern, n=rec["n_certified"],
                               keep=[r5(rec.get(f"keep_sigma_{s:g}")) for s in sig], per_seed=per_seed))
    add("fb_scratch", "FairBot from scratch (stage 1)", TYPES["fb"][1], "", e9["stage1_retention"].get("scratch"))
    add("pb_scratch", "PrudentBot from scratch (stage 1)", TYPES["pb"][1], "", s1.get("scratch"))
    add("fb_warm", "FairBot warm-start (stage 1)", TYPES["fb"][1], ".", e9["stage1_retention"].get("warm"))
    add("pb_warm", "PrudentBot warm-start (stage 1)", TYPES["pb"][1], ".", s1.get("warm"))
    for side, E, col in (("fb", e9["runs"], TYPES["fb"][1]), ("pb", ev, TYPES["pb"][1])):
        win = [E[r]["retention"] for r in sorted(E) if r.startswith("M-cert-") and E[r].get("retention", {}).get("n_certified")]
        if win:
            groups.append(dict(key=f"{side}_win", label=f"{TYPES[side][0].split(' (')[0]} W-cert winners (gen 200)",
                               color=col, pattern="/", n=sum(w["n_certified"] for w in win),
                               keep=[r5(sum(w[f"keep_sigma_{s:g}"] for w in win) / len(win)) for s in sig],
                               per_seed=[[r5(w[f"keep_sigma_{s:g}"]) for w in win] for s in sig]))
    bundle("retention", dict(sigmas=sig, groups=groups, y_title="Mutants still certified",
                             x_title="Relative mutation size σ",
                             note="copy certificate over the whole 96-cell domain; 16 mutants per certified core",
                             alt="Share of mutants that keep their whole-domain certificate at three mutation sizes, "
                                 "for FairBot and PrudentBot stage-1 cores and market winners."))


if __name__ == "__main__":
    main()
