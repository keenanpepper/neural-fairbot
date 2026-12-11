#!/usr/bin/env python3
"""Post-hoc ablation summary (CPU): original sel-cert-b vs invaders off (noinv) vs frozen ancestors (anc) vs immortal
ancestors (imm). Reads the original runs from results/main/curves.csv and the ablation histories (copies of
$ART/abl/<run>/history.jsonl) from --hist_dir; writes a compact curve file results/abl/curves_abl.csv (selected
columns, all four conditions) and results/abl/ablation_summary.json (final-window means with seed bootstrap and
paired-by-seed differences vs the original). Windows follow the pre-registration: last 10 generations for shares,
payoff and drift; last 20 for sleeper/forger shares.

Usage: apy src/ablation7.py --hist_dir <dir with sel-cert-b-{noinv,anc,imm}-s{0,1,2}.jsonl>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze7 import boot_mean  # noqa: E402

COLS = ["evo/certified_coop_share", "evo/certified_share_survivors", "evo/mean_payoff", "evo/pop_payoff", "evo/mutual_coop",
        "evo/capability", "evo/sleeper_share", "evo/sleeper_share_all", "evo/forger_share", "evo/fb_certified_share",
        "evo/fb_lineage_share", "evo/fb_drift_median", "evo/sigma", "evo/mut_success", "evo/mut_cert_keep",
        "forger/success", "sleeper/verified_rate", "lineage/fairbot_share", "anchor/cert_with_agents",
        "anchor/cert_with_fb", "anchor/cert_with_survivors", "anchor/mutual_coop", "anchor/agent_payoff",
        "anchor/anchor_payoff", "anchor/fit_mean", "anchor/fit_minus_agent_fit", "anchor/parent_frac",
        "anchor/qualify_frac"]
WIN = {k: 10 for k in COLS}
WIN.update({"evo/sleeper_share": 20, "evo/sleeper_share_all": 20, "evo/forger_share": 20, "forger/success": 20})
CONDS = [("orig", "sel-cert-b"), ("noinv", "sel-cert-b-noinv"), ("anc", "sel-cert-b-anc"), ("imm", "sel-cert-b-imm")]


def fnum(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hist_dir", required=True)
    ap.add_argument("--out", default="results/abl")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    H = {}
    rows = list(csv.DictReader(open("results/main/curves.csv")))
    for s in (0, 1, 2):
        r = sorted((x for x in rows if x["run"] == f"sel-cert-b-s{s}"), key=lambda x: int(x["gen"]))
        H[("orig", s)] = [{"gen": int(x["gen"]), **{k: fnum(x.get(k)) for k in COLS}} for x in r]
    for cond, pre in CONDS[1:]:
        for s in (0, 1, 2):
            p = os.path.join(a.hist_dir, f"{pre}-s{s}.jsonl")
            if not os.path.exists(p):
                print(f"[ablation7] missing {p}")
                continue
            H[(cond, s)] = [{"gen": int(d["gen"]), **{k: fnum(d.get(k)) for k in COLS}}
                            for d in (json.loads(ln) for ln in open(p))]
    with open(os.path.join(a.out, "curves_abl.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "seed", "gen"] + COLS)
        for (cond, s), hs in sorted(H.items()):
            for h in hs:
                w.writerow([cond, s, h["gen"]] + ["" if h[k] is None else f"{h[k]:.6g}" for k in COLS])
    summ = {}
    for cond, _ in CONDS:
        summ[cond] = {}
        for k in COLS:
            per = {}
            for s in (0, 1, 2):
                hs = H.get((cond, s))
                if not hs:
                    continue
                vals = [h[k] for h in hs[-WIN[k]:] if h[k] is not None]
                if k in ("evo/fb_certified_share",):            # extinct lineage counts 0 (as in analyze7)
                    vals = [0.0 if h[k] is None else h[k] for h in hs[-WIN[k]:]]
                if vals:
                    per[s] = sum(vals) / len(vals)
            if per:
                summ[cond][k] = boot_mean(list(per.values()))
                summ[cond][k]["per_seed"] = per
    # paired differences vs orig
    diffs = {}
    for cond, _ in CONDS[1:]:
        diffs[cond] = {}
        for k in ("evo/certified_coop_share", "evo/fb_certified_share", "evo/fb_drift_median", "evo/sleeper_share",
                  "evo/forger_share", "evo/mean_payoff", "evo/pop_payoff", "evo/mutual_coop"):
            if k in summ[cond] and k in summ["orig"]:
                a_, b_ = summ[cond][k]["per_seed"], summ["orig"][k]["per_seed"]
                ss = sorted(set(a_) & set(b_))
                diffs[cond][k] = boot_mean([a_[s] - b_[s] for s in ss])
    # drift trajectory at snapshot generations (median FB drift, mean over seeds)
    traj = {}
    for cond, _ in CONDS:
        traj[cond] = {}
        for g in (10, 25, 50, 100, 150, 200):
            v = [next((h["evo/fb_drift_median"] for h in H[(cond, s)] if h["gen"] == g), None)
                 for s in (0, 1, 2) if (cond, s) in H]
            v = [x for x in v if x is not None]
            traj[cond][str(g)] = sum(v) / len(v) if v else None
    out = dict(windows={k: WIN[k] for k in COLS}, summary=summ, diffs_vs_orig=diffs, drift_traj=traj,
               note="post hoc; orig = pre-registered sel-cert-b main runs; noinv = n_sleeper = n_forger = 0; anc = 32 "
                    "frozen ancestor cores as extra members; imm = immortal ancestors that may parent mutants. evo/mean_payoff is the "
                    "fitness, which in anc/imm includes the anchor matches (about 47% of matches); evo/pop_payoff and "
                    "evo/mutual_coop use population matches only and are comparable across conditions")
    json.dump(out, open(os.path.join(a.out, "ablation_summary.json"), "w"), indent=1)
    for cond, _ in CONDS:
        print(cond, {k.split("/")[-1]: round(v["mean"], 4) for k, v in summ[cond].items()
                     if k in ("evo/certified_coop_share", "evo/fb_certified_share", "evo/fb_drift_median",
                              "evo/sleeper_share", "evo/forger_share", "evo/mean_payoff", "anchor/cert_with_agents",
                              "anchor/parent_frac", "evo/sigma")})
    print("drift", json.dumps(traj))


if __name__ == "__main__":
    main()
