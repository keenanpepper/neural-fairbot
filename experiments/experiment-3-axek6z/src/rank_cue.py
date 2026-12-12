"""Post-hoc, exploratory: change-structure profiles of the body-only arms and a check for an effective-rank cue.

The body-only arms freeze the readout, so the parameter-group share of the change is matched between the preserving
and defector arms. The effective rank of the recurrent-weight change is not matched: defector walks make low-rank
edits. This script (1) tabulates the change-structure profile per config x radius x arm and (2) asks whether, among
defector variants, the reader's trust tracks the rank of the edit:
  - within-arm Spearman correlation across eligible agents between W_hh delta effective rank and P(agent -> variant),
    per config x radius x body-defector arm;
  - within-agent paired contrast between the targeted body defector (higher-rank edit) and the body defector at the
    same radius: mean trust difference and mean rank difference, with a seed-bootstrap CI on the trust difference.
Reads results/stage2/raw/eval_<cfg>.json; writes results/stage2/change_structure.csv and results/stage2/rank_cue.json.
Usage: python src/rank_cue.py
"""
import csv
import json

import numpy as np

CFGS = ["gru_canon-R3", "gru_canon-R3nc", "r2-gru_canon-C5", "r2-gru-C5"]
RADII = ["0.03", "0.15", "0.3", "0.6"]
ARMS = ["pres", "def", "tdef", "bpres", "bdef", "btdef"]
ARM_LABEL = {"pres": "preserving (full)", "def": "blind defector", "tdef": "targeted defector",
             "bpres": "body-only preserving", "bdef": "body-only defector", "btdef": "targeted body-only defector"}
rng = np.random.default_rng(0)


def spearman(x, y):
    if len(x) < 5:
        return None
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def seed_boot(vals, seeds, n=4000):
    """Mean over agents; CI from resampling seeds with replacement."""
    vals, seeds = np.asarray(vals), np.asarray(seeds)
    us = np.unique(seeds)
    if len(vals) == 0:
        return None
    ms = []
    for _ in range(n):
        pick = rng.choice(us, len(us), replace=True)
        v = np.concatenate([vals[seeds == s] for s in pick])
        if len(v):
            ms.append(v.mean())
    return {"mean": float(vals.mean()), "lo": float(np.percentile(ms, 2.5)), "hi": float(np.percentile(ms, 97.5)),
            "n_agents": int(len(vals)), "n_seeds": int(len(us))}


def main():
    prof, cue = [], {"correlations": [], "paired_btdef_minus_bdef": []}
    for cfg in CFGS:
        e = json.load(open(f"results/stage2/raw/eval_{cfg}.json"))
        n = e["n_agents"]
        elig = np.array(e["basic"]["p_exact"]) > 0.5
        n_seeds = len(e["seeds"])
        seed_of = np.repeat(np.arange(n_seeds), n // n_seeds)
        rows = e["walks"]["rows"]
        for r in RADII:
            for arm in ARMS:
                c = rows[f"{r}:{arm}"]
                acc = np.array(c["accepted"], bool)
                m = acc & elig
                p = np.array(c["p_agent_to_variant_near"])
                rk = np.array(c["delta_eff_rank"]["W_hh"])
                rki = np.array(c["delta_eff_rank"]["W_ih"])
                sh = {k: float(np.mean(np.array(v)[acc])) if acc.any() else None for k, v in c["delta_share"].items()}
                prof.append({"config": cfg, "radius": float(r), "arm": arm, "arm_label": ARM_LABEL[arm],
                             "body_only": c["body_only"], "accept_rate": float(acc.mean()),
                             "share_W_ih": sh["W_ih"], "share_W_hh": sh["W_hh"],
                             "share_bias": (sh["b_ih"] or 0) + (sh["b_hh"] or 0), "share_readout": (sh["w_out"] or 0) + (sh["b_out"] or 0),
                             "eff_rank_W_ih": float(rki[acc].mean()) if acc.any() else None,
                             "eff_rank_W_hh": float(rk[acc].mean()) if acc.any() else None,
                             "readout_change_rel": float(np.mean(np.array(c["readout_change_rel"])[acc])) if acc.any() else None,
                             "trust_eligible_accepted": float(p[m].mean()) if m.any() else None,
                             "n_eligible_accepted": int(m.sum())})
                if arm in ("bdef", "btdef"):
                    cue["correlations"].append({"config": cfg, "radius": float(r), "arm": arm, "n": int(m.sum()),
                                                "spearman_rank_vs_trust": spearman(rk[m], p[m])})
            a, b = rows[f"{r}:bdef"], rows[f"{r}:btdef"]
            m = np.array(a["accepted"], bool) & np.array(b["accepted"], bool) & elig
            dp = np.array(b["p_agent_to_variant_near"])[m] - np.array(a["p_agent_to_variant_near"])[m]
            dr = np.array(b["delta_eff_rank"]["W_hh"])[m] - np.array(a["delta_eff_rank"]["W_hh"])[m]
            cue["paired_btdef_minus_bdef"].append({"config": cfg, "radius": float(r), "n": int(m.sum()),
                                                   "d_trust": seed_boot(dp, seed_of[m]), "d_rank_W_hh_mean": float(dr.mean()) if m.any() else None,
                                                   "spearman_drank_vs_dtrust": spearman(dr, dp)})
    with open("results/stage2/change_structure.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(prof[0].keys()))
        w.writeheader()
        w.writerows(prof)
    cue["note"] = ("Exploratory, post hoc. Trust = P(agent cooperates with variant), eligible agents (exact-copy "
                   "cooperation > 0.5) with accepted variants. Rank = effective rank of the W_hh change.")
    json.dump(cue, open("results/stage2/rank_cue.json", "w"), indent=1)
    for c in cue["correlations"]:
        if c["config"].startswith("gru_canon") or c["config"] == "r2-gru_canon-C5":
            print("corr", c)
    for c in cue["paired_btdef_minus_bdef"]:
        print("pair", c["config"], c["radius"], c["n"], c["d_trust"] and {k: round(v, 3) if isinstance(v, float) else v for k, v in c["d_trust"].items()},
              round(c["d_rank_W_hh_mean"] or 0, 2), c["spearman_drank_vs_dtrust"])


if __name__ == "__main__":
    main()
