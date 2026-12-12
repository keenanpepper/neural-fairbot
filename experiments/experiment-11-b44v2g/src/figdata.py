"""Extract plot-ready data for the synthesis figure pack from the source experiments' recorded results.

Reads only recorded artifacts in the read-only source worktrees and writes figures/<name>/data.json.
Run from the experiment dir:  uv run python src/figdata.py
"""
import glob
import json
import os

import numpy as np

ROOT = "/srv/silico-state/_shared/silico/experiments"
R7 = f"{ROOT}/exp_01m9jp40mzejsrypyv5jmyn53r/worktree/experiments/experiment-7-myn53r"
R8 = f"{ROOT}/exp_01m9kangnhfh1r3qp45ch021ht/worktree/experiments/experiment-8-h021ht"
R9 = f"{ROOT}/exp_01m9kv5z4xfc28ssxkdpcnc8tt/worktree/experiments/experiment-9-cnc8tt"
R10 = f"{ROOT}/exp_01m9m17cmqe4bsaa1shb5k81pq/worktree/experiments/experiment-10-5k81pq"
OUT = "figures"


def load(p):
    with open(p) as f:
        return json.load(f)


def save(name, data):
    os.makedirs(f"{OUT}/{name}", exist_ok=True)
    with open(f"{OUT}/{name}/data.json", "w") as f:
        json.dump(data, f, indent=1)
    print("wrote", name)


# ---------------------------------------------------------------- 1. four-agent grid
def four_agents():
    s33 = load(f"{R7}/figures/slide33/data.json")
    i = s33["rows"].index("FairBot bank (founders)")
    fb_built = s33["p"][i][:4]  # CooperateBot, DefectBot, FairBot ref, PrudentBot ref
    banks = load(f"{R8}/results/build/banks_summary.json")
    pbk = banks["recipes"]["pb"]["slide33_kept_mean"]
    pb_built = [pbk["CR"], pbk["DR"], pbk["fairbot"], pbk["prudent"]]
    rp = load(f"{R8}/results/analysis/analysis8.json")["part_RP"]

    def row(ev):
        return [float(np.mean(ev[k])) for k in
                ["res_coop_CR", "res_coop_DR", "res_coop_toward_ref_fairbot", "res_coop_toward_ref_prudent"]]

    save("four_agents", {
        "cols": ["CooperateBot", "DefectBot", "FairBot", "PrudentBot"],
        "panels": [
            {"title": "The theory (Löbian bots)", "rows": ["CooperateBot", "DefectBot", "FairBot", "PrudentBot"],
             "z": [[1, 1, 1, 1], [0, 0, 0, 0], [1, 0, 1, 1], [0, 0, 1, 1]], "exact": True},
            {"title": "Our certified networks, as built", "rows": ["FairBot network", "PrudentBot network"],
             "z": [fb_built, pb_built], "exact": False},
            {"title": "After 200 generations of selection under certification",
             "rows": ["Evolved FairBots", "Evolved PrudentBots"],
             "z": [row(rp["R-base"]["eval"]), row(rp["P-cr11"]["eval"])], "exact": False},
        ],
        "sources": {
            "FairBot network": "round 7 figures/slide33/data.json, row 'FairBot bank (founders)' (32 founders x 3 seeds)",
            "PrudentBot network": "round 8 results/build/banks_summary.json recipes.pb.slide33_kept_mean (80 kept cores)",
            "Evolved FairBots": "round 8 analysis8.json part_RP['R-base'].eval, mean of 5 seeds' final residents",
            "Evolved PrudentBots": "round 8 analysis8.json part_RP['P-cr11'].eval, mean of 3 seeds' final residents",
            "opponents": "FairBot and PrudentBot columns are the round-6 hand-built certified reference networks",
        },
    })


# ---------------------------------------------------------------- 2. gradient vs selection (round 7)
def gradient_vs_selection():
    d = load(f"{R7}/figures/fb_retention/data.json")
    labels = {
        "sel-cert-b": "Selection (copy the fittest agents)",
        "grad-naive-cert-b": "Gradient descent",
        "grad-open-cert-b": "Gradient through the partner's exact verifier",
        "grad-sur-cert-b": "Gradient through a smoothed verifier",
        "hybrid-cert-b": "Selection plus exact gradient steps",
    }
    series = []
    for s in d["series"]:
        c = d["curves"][s["key"]]
        series.append({"key": s["key"], "label": labels[s["key"]],
                       "x": [p["gen"] for p in c], "mean": [p["mean"] for p in c],
                       "lo": [p["lo"] for p in c], "hi": [p["hi"] for p in c]})
    save("gradient_vs_selection", {
        "series": series, "n_seeds": d["n_seeds"],
        "y_title": "FairBot lineage still certified",
        "x_title": "Generation (selection) or update (gradient)",
        "source": "round 7 figures/fb_retention/data.json (from results/main/curves.csv); "
                  "extinct lineage counts as 0; band = range over 3 seeds",
    })


# ---------------------------------------------------------------- 3. cliff schematic (no data)
def cliff():
    x = np.linspace(-6, 6, 241)
    from math import erf
    exact = (1 / (1 + np.exp(-12 * x))).tolist()
    smooth = [0.5 * (1 + erf(v / (2 * np.sqrt(2)))) for v in x]  # step convolved with N(0, 2^2)
    a = load(f"{R7}/results/main/analysis.json")
    meas = {}
    for s in range(3):
        r = a["runs"][f"grad-sur-cert-b-s{s}"]
        meas[f"s{s}"] = {"exact_sensitivity": r.get("diag_sV_exact_coop_first"),
                         "smoothed_sensitivity": r.get("diag_sV_smooth_coop_first")}
    save("cliff_schematic", {
        "x": x.tolist(), "exact": exact, "smoothed": smooth, "fairbot_x": 3.0,
        "schematic": True,
        "measured_round7": meas,
        "note": "Schematic. Curves are illustrative functions (a steep logistic and the same step smoothed with "
                "Gaussian noise of s.d. 2, the round-7 surrogate's sigma); the measured sensitivities on "
                "cooperative FairBot pairs are listed under measured_round7.",
    })


# ---------------------------------------------------------------- 4. ancestor compatibility (round 7 ablation)
def ancestor_compat():
    c = load(f"{R7}/results/abl/followup7.json")["compat"]
    labels = {"orig": "Founders gone (original runs)", "noinv": "Founders gone, no invaders",
              "anc": "Founders kept as opponents", "imm": "Founders kept and can reproduce"}
    bars = []
    for k in ["orig", "noinv", "anc", "imm"]:
        s = c[k]["summary"]
        bars.append({"key": k, "label": labels[k], "mean": s["vs_own_bank"],
                     "per_seed": s.get("per_seed_vs_own_bank"), "cross_seed": s["cross_seed"]})
    save("ancestor_compat", {
        "bars": bars, "y_title": "Certified cooperation with own founders",
        "source": "round 7 results/abl/followup7.json compat.<cond>.summary.vs_own_bank; final residents, 3 seeds",
    })


# ---------------------------------------------------------------- 5. drift budget (round 8)
def drift_budget():
    d = load(f"{R8}/figures/c_drift_budget/data.json")
    start = {"residents": "evolved agents", "R7 bank": "bank cores"}
    rows = []
    for r in d["rows"]:
        lab = r["label"]
        opt, rest = lab.split(", ", 1)
        loss, st = rest.rsplit(", ", 1)
        opt_name, lr = opt.split(" ")
        rows.append({**r, "short": f"{opt_name} lr {lr}, {loss} loss, {start[st]}"})
    save("drift_budget", {
        "rows": rows, "definitions": d["definitions"],
        "source": "round 8 figures/c_drift_budget/data.json (results/feas/feas8.json; 8 cores per run, grown 4x8 game, CPU)",
    })


# ---------------------------------------------------------------- 6/7. market (rounds 9 and 10)
def hist(root, regime):
    runs = []
    for p in sorted(glob.glob(f"{root}/results/market/hist/M-{regime}-s*.jsonl")):
        rows = [json.loads(line) for line in open(p)]
        runs.append(rows)
    return runs


def market_lineage():
    groups = {
        "certified": ["lineage/warm_share_residents", "lineage/scratch_share_residents"],
        "finetuned": ["lineage/ft_share_residents"],
        "sleepers": ["lineage/slsucc_share_residents", "lineage/sleeper_share_residents"],
        "proof": ["evo/certified_share_residents"],
    }
    out = {"types": {}, "regimes": ["cert", "testold", "test"]}
    for t, root in [("fb", R9), ("pb", R10)]:
        out["types"][t] = {}
        for reg in out["regimes"]:
            runs = hist(root, reg)
            gens = [r["gen"] for r in runs[0]]
            lines = {}
            for g, keys in groups.items():
                per = np.array([[sum(float(row.get(k, 0.0) or 0.0) for k in keys) for row in run] for run in runs])
                lines[g] = {"mean": per.mean(0).round(5).tolist(), "lo": per.min(0).round(5).tolist(),
                            "hi": per.max(0).round(5).tolist()}
            out["types"][t][reg] = {"gens": gens, "n_seeds": len(runs), "lines": lines}
    out["source"] = ("rounds 9 and 10 results/market/hist/M-<regime>-s{0,1,2}.jsonl; residents = top half by "
                     "fitness; certified = warm-start + from-scratch rebuilt lineages; sleepers = sleeper "
                     "successors + sleeper invaders; line = mean over 3 seeds, band = range")
    save("market_lineage", out)


def proofs_vs_tests():
    a9 = load(f"{R9}/results/analysis9.json")["regimes"]
    a10 = load(f"{R10}/results/analysis10.json")["regimes"]
    metrics = [("evo/certified_share_residents", "Residents holding a proof"),
               ("evo/sleeper_share", "Residents that are sleepers"),
               ("evo/capability_new_residents", "Skill on the new task")]
    out = {"regimes": ["cert", "testold", "test"],
           "regime_labels": {"cert": "Proof required", "testold": "Spot tests, old skills only",
                             "test": "Spot tests, everywhere"},
           "metrics": []}
    for key, title in metrics:
        m = {"key": key, "title": title, "fb": {}, "pb": {}}
        for reg in out["regimes"]:
            m["fb"][reg] = {"mean": a9[reg][key]["mean"], "vals": a9[reg][key]["vals"]}
            m["pb"][reg] = {"mean": a10[reg][key]["mean"], "vals": a10[reg][key]["vals"]}
        out["metrics"].append(m)
    out["source"] = ("round 9 results/analysis9.json and round 10 results/analysis10.json, regimes.<regime>.<metric>; "
                     "generations 181-200, 3 seeds")
    save("proofs_vs_tests", out)


# ---------------------------------------------------------------- 8. strangers (round 8 Part S)
def strangers():
    d = load(f"{R8}/figures/s_heat/data.json")
    p0, p1 = d["panels"]
    names = p1["recipes"]
    idx = [p0["recipes"].index(n) for n in names]
    before = [[p0["matrix"][i][j] for j in idx] for i in idx]
    pretty = {"base (R7 bank)": "Base recipe", "width 48": "Narrower (48)", "width 96": "Wider (96)",
              "depth 3": "Deeper (3 layers)", "other training settings": "Other training settings"}
    save("strangers", {
        "recipes": [pretty[n] for n in names],
        "before": before, "after": p1["matrix"],
        "cross_recipe_before": load(f"{R8}/results/analysis/analysis8.json")["part_S"]["gen0"]["cross_recipe_mean"],
        "cross_recipe_after": d["cross_recipe_after"],
        "source": "round 8 figures/s_heat/data.json (analysis8.json part_S); before panel restricted to the five "
                  "FairBot recipes that were evolved; cell = mean certified mutual cooperation over agent pairs",
    })


if __name__ == "__main__":
    four_agents()
    gradient_vs_selection()
    cliff()
    ancestor_compat()
    drift_budget()
    market_lineage()
    proofs_vs_tests()
    strangers()
