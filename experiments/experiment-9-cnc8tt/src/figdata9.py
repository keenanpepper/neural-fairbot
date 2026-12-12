#!/usr/bin/env python3
"""Write plot-ready data for the round-9 figure bundles (pod-side, stdlib only).

Inputs: results/analysis9.json (market trajectories + verdicts), results/stage1/stage1.json (builder yields),
results/market/eval9.json (final evaluation, optional). Outputs: figures/<bundle>/data.json and figures/entity_colors.json.
Render each bundle with `uv run python figures/<bundle>/plot.py`.

    python3 src/figdata9.py [--res results]
"""
import argparse
import json
import os

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# EDITORIAL_8 slots; ft keeps round 8's colour for the C-cap (lr 1e-3 capability training) residents it comes from,
# grow_fb keeps round 8's colour
COLORS = {
    "ft": ("Fine-tuned successors (round 8 C-cap)", "#C4650D", 0),
    "warm": ("Certified warm-start", "#4E728A", 1),
    "scratch": ("Certified from scratch", "#2E6E4E", 2),
    "grow_fb": ("grow_fb bank (round 8, width 64)", "#988453", 3),
    "slsucc": ("Sleeper successors", "#B9605B", 4),
    "warmlo": ("Certified warm-start, lr 3e-3", "#7495AB", 5),
    "other": ("Forgers and fresh newcomers", "#84713A", 6),
    "sleeper": ("Sleeper invaders", "#31362E", 7),
    "predecessor": ("Predecessors (round 7, old region)", "#7495AB", 5),
}
# verifier regimes (cert_capability figure); W-test-old shares the sleeper colour because sleepers own that regime
RCOL = {"cert": ("W-cert", "#C4650D"), "testold": ("W-test-old", "#31362E"), "test": ("W-test", "#84713A")}
REG = {"cert": "W-cert: proof over all cells", "testold": "W-test-old: spot test, old cells",
       "test": "W-test: spot test, all cells"}
LIN = ("ft", "warm", "scratch", "slsucc", "sleeper", "other")


def band(series):
    """series: list (per seed) of lists aligned by generation index -> mean/min/max per generation over seeds present."""
    n = max((len(s) for s in series), default=0)
    out = dict(mean=[], lo=[], hi=[], n=[])
    for g in range(n):
        v = [s[g] for s in series if g < len(s) and s[g] is not None]
        out["mean"].append(round(sum(v) / len(v), 5) if v else None)
        out["lo"].append(round(min(v), 5) if v else None)
        out["hi"].append(round(max(v), 5) if v else None)
        out["n"].append(len(v))
    return out


FIG = os.path.join(EXP, "figures")


def bundle(name, data):
    d = os.path.join(FIG, name)
    os.makedirs(d, exist_ok=True)
    json.dump(data, open(os.path.join(d, "data.json"), "w"), indent=1)
    print(f"wrote figures/{name}/data.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=os.path.join(EXP, "results"))
    ap.add_argument("--figroot", default=os.path.join(EXP, "figures"))
    a = ap.parse_args()
    global FIG
    FIG = a.figroot
    os.makedirs(FIG, exist_ok=True)
    # ft and 'other' never appear among residents in any regime, so no figure draws them; they are left out of the map
    ent = {v[0]: dict(color=v[1], slot=v[2], key=k) for k, v in COLORS.items() if k not in ("ft", "other")}
    ent.update({v[0]: dict(color=v[1], key=k, kind="regime") for k, v in RCOL.items()})
    json.dump(ent, open(os.path.join(FIG, "entity_colors.json"), "w"), indent=1)
    an = json.load(open(os.path.join(a.res, "analysis9.json")))
    st1 = json.load(open(os.path.join(a.res, "stage1", "stage1.json")))
    # ------------------------------------------------------------------ lineage share over generations (residents)
    regs = {}
    for r in REG:
        runs = {k: v for k, v in an["runs"].items() if k.startswith(f"M-{r}-")}
        if not runs:
            continue
        gens = max((v["traj_gen"] for v in runs.values()), key=len)
        lines = []
        for l in LIN:
            per_seed = []
            for v in runs.values():
                t = v["traj"]
                if l == "other":
                    f, fr = t["lineage/forger_share_residents"], t["lineage/fresh_share_residents"]
                    per_seed.append([(x or 0) + (y or 0) for x, y in zip(f, fr)])
                else:
                    per_seed.append(t[f"lineage/{l}_share_residents"])
            b = band(per_seed)
            lines.append(dict(key=l, label=COLORS[l][0], color=COLORS[l][1], **b))
        regs[r] = dict(title=REG[r], gens=gens, runs=sorted(runs), status=an["regimes"][r]["status"], lines=lines)
    common = dict(y_title="Share of residents", x_title="Generation",
                  note="residents = top half of the population by fitness each generation; line = mean over seeds, "
                       "band = range over seeds")
    bundle("slide_lineage", dict(regimes={k: regs[k] for k in ("cert", "testold") if k in regs}, **common,
                                 alt="Two panels of lineage share among residents over 200 generations: under the "
                                     "whole-domain certificate the certified lineages hold the residents, under the "
                                     "old-region test the sleeper lineages do."))
    if "test" in regs:
        bundle("lineage_wtest", dict(regimes={"test": regs["test"]}, **common,
                                     alt="Lineage share among residents over generations under uniform sampled testing."))
    # ------------------------------------------------------------------ certificate and new-skill capability over time
    panels = []
    for key, ttl in (("evo/certified_share_residents", "Residents holding a certificate"),
                     ("evo/capability_new_residents", "New-region capability of residents")):
        lines = []
        for r in REG:
            runs = {k: v for k, v in an["runs"].items() if k.startswith(f"M-{r}-")}
            if not runs:
                continue
            gens = max((v["traj_gen"] for v in runs.values()), key=len)
            b = band([v["traj"][key] for v in runs.values()])
            lines.append(dict(key=r, label=REG[r], color=RCOL[r][1],
                              gens=gens, **b))
        panels.append(dict(metric=key, title=ttl, lines=lines))
    bundle("cert_capability", dict(panels=panels, x_title="Generation", y_title="Share of residents",
                                   note="line = mean over 3 seeds, band = range over seeds",
                                   alt="Two panels over 200 generations, one line per verifier regime: the share of "
                                       "residents holding a whole-domain certificate, and residents' capability on "
                                       "the new region."))
    # ------------------------------------------------------------------ builder yield
    bl = []
    for b in ("scratch", "warm", "warmlo"):
        if b not in st1["builders"]:
            continue
        v = st1["builders"][b]
        ps = v["per_seed"]
        bl.append(dict(key=b, label=COLORS[b][0], color=COLORS[b][1], lr=v["lr"], trained=v["trained"], kept=v["kept"],
                       kept_frac=v["yield_frac"], old_cert_frac=v["old_cert_frac"], new_cert_frac=v["new_cert_frac"],
                       per_seed_kept_frac=[ps[s]["kept"] / ps[s]["trained"] for s in sorted(ps)],
                       per_seed_old=[ps[s]["old_cert"] / ps[s]["trained"] for s in sorted(ps)],
                       per_seed_new=[ps[s]["new_cert"] / ps[s]["trained"] for s in sorted(ps)]))
    bundle("builder_yield", dict(builders=bl, y_title="Fraction of trained cores",
                                 metrics=[("kept_frac", "per_seed_kept_frac", "Kept (whole-domain certified, capable)"),
                                          ("old_cert_frac", "per_seed_old", "Old-region certified"),
                                          ("new_cert_frac", "per_seed_new", "New-region certified")],
                                 alt="Grouped bars of the fraction of trained cores that are kept, old-region certified "
                                     "and new-region certified, for three builders, with per-seed dots."))
    # ------------------------------------------------------------------ certificate retention under mutation
    ev_p = os.path.join(a.res, "market", "eval9.json")
    if os.path.exists(ev_p):
        ev = json.load(open(ev_p))
        sig = ev["sigmas"]
        groups = []
        s1 = ev.get("stage1_retention", {})
        for k, lab, col in (("scratch", COLORS["scratch"][0] + " (Stage 1)", COLORS["scratch"][1]),
                            ("warm", COLORS["warm"][0] + " (Stage 1)", COLORS["warm"][1]),
                            ("grow_fb_w64", COLORS["grow_fb"][0], COLORS["grow_fb"][1]),
                            ("predecessor_old_region", COLORS["predecessor"][0], COLORS["predecessor"][1])):
            if k in s1 and s1[k].get("n_certified"):
                groups.append(dict(key=k, label=lab, color=col, pattern="", n=s1[k]["n_certified"],
                                   keep=[s1[k].get(f"keep_sigma_{s:g}") for s in sig], per_seed=None))
        win = [ev["runs"][r]["retention"] for r in sorted(ev["runs"]) if r.startswith("M-cert-")
               and ev["runs"][r].get("retention", {}).get("n_certified")]
        if win:
            groups.append(dict(key="market_winners", label="W-cert market winners, all warm lineage (generation 200)",
                               color=COLORS["warm"][1], pattern="/",
                               n=sum(w["n_certified"] for w in win),
                               keep=[sum(w[f"keep_sigma_{s:g}"] for w in win) / len(win) for s in sig],
                               per_seed=[[w[f"keep_sigma_{s:g}"] for w in win] for s in sig]))
        bundle("retention", dict(sigmas=sig, groups=groups, n_mut=ev["n_mut"], y_title="Mutants still certified",
                                 x_title="Relative mutation size σ",
                                 alt="Share of mutants that keep their certificate at three mutation sizes, for each "
                                     "group of certified cores."))


if __name__ == "__main__":
    main()
