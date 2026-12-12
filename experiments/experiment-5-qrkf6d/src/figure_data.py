"""Build plot-ready data.json for the round-5 report figure bundles (figures/<name>/data.json) from results/.
Run from the experiment dir: python src/figure_data.py   (then each figures/<name>/plot.py renders its bundle)."""
import csv
import json
import os

R = "results"
CONDS = [("R4Vcert", "Round 4 V-cert"), ("FPcert", "FP-cert from scratch"), ("FPcert-w1000", "FP-cert, 1k warm-up"),
         ("FPcert-w2500", "FP-cert, 2.5k warm-up")]


def rd(p):
    return list(csv.DictReader(open(p)))


def dump(name, obj):
    os.makedirs(os.path.join("figures", name), exist_ok=True)
    json.dump(obj, open(os.path.join("figures", name, "data.json"), "w"), indent=1)


# 1 forger wins by channel at eps 0.2 (share of agents), 2 forgery curve
ch = {(r["config"], float(r["eps"])): r for r in rd(os.path.join(R, "final", "forger_channels.csv"))}
cur = rd(os.path.join(R, "final", "forgery_curve.csv"))
n_agents = {r["config"]: int(r["n_agents"]) for r in cur}
n_seeds = {r["config"]: int(r["n_seeds"]) for r in cur}
rows = []
for key, label in CONDS:
    c = ch[(key, 0.2)]
    n = n_agents[key]
    rows.append({"config": key, "label": label, "n_agents": n, "n_seeds": n_seeds[key], "n_wins": int(c["n_wins"]),
                 **{k: int(c[f"n_{k}"]) for k in ("ver_me", "ver_dr", "nonver_T", "nonver_O")},
                 **{f"share_{k}": int(c[f"n_{k}"]) / n for k in ("ver_me", "ver_dr", "nonver_T", "nonver_O")}})
dump("forger_channels", {"eps": 0.2, "rows": rows, "source": "results/final/forger_channels.csv"})
crow = []
for key, label in CONDS:
    for r in cur:
        if r["config"] == key:
            crow.append({"config": key, "label": label, "eps": float(r["eps"]), "success": float(r["success_rate"]),
                         "lo": float(r["lo"]), "hi": float(r["hi"]), "n_seeds": int(r["n_seeds"]),
                         "n_agents": int(r["n_agents"])})
dump("forgery_curve", {"rows": crow, "source": "results/final/forgery_curve.csv"})

# 3 training trajectories (pilot histories, every 50 steps)
tr = rd(os.path.join(R, "pilot_warm", "pilot_curves.csv"))
lab = dict(CONDS)
lab["R4Vcert"] = "Round 4 V-cert pilot (optimistic)"
trows = [{"run": r["run"], "label": lab[r["run"]], "step": int(r["step"]), "metric": r["metric"],
          "value": float(r["value"])} for r in tr
         if r["run"] in lab and r["metric"] in ("cross_coop", "a_me", "Omax")]
dump("coop_training", {"rows": trows, "warmup_switch_steps": {"FPcert-w1000": 1000, "FPcert-w2500": 2500},
                       "source": "results/pilot_warm/pilot_curves.csv"})

# 4 fixed-point diagnosis scatter (all ordered learner pairs, final pilot agents)
pl = {"R4Vcert-pilot": "Round 4 V-cert pilot agents (under FP)", "FPcert": "FP-cert from scratch",
      "FPcert-w1000": "FP-cert, 1k warm-up", "FPcert-w2500": "FP-cert, 2.5k warm-up"}
prow = [{"pop": r["pop"], "label": pl[r["pop"]], "cls": r["cls"], "c": float(r["cA"]), "cX": float(r["cX"]), "u": float(r["u_fp"]),
         "p_fp": float(r["p_fp"]), "p_opt": float(r["p_opt"]), "kA": float(r["kA"])}
        for r in rd(os.path.join(R, "diagnosis", "pairs.csv"))]
dump("fp_diagnosis", {"rows": prow, "source": "results/diagnosis/pairs.csv"})
print("ok", len(rows), len(crow), len(trows), len(prow))
