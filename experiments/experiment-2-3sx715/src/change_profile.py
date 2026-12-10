"""Post-hoc: where in the weights do the probe variants differ from the agent, and does that track trust?

For each Stage 2 config, radius and probe arm: mean share of ||delta||^2 in each parameter group (accepted variants),
the agent's mean P(C) toward the variant, and within-arm Spearman correlation between the readout-weight (w_out)
share and P(C) over accepted variants (agents pooled across seeds; descriptive only, not seed-bootstrapped).
Output: results/change_profile.json and results/change_profile.csv. Not part of the pre-registered analysis.
"""
import csv
import json
import os

import numpy as np
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out, rows_csv = {}, []
for c in ["gru-C5", "gru_canon-C5"]:
    ev = json.load(open(os.path.join(ROOT, "results", "stage2", "raw", f"eval_{c}.json")))
    rows = ev["pairs"]["rows"]
    out[c] = {}
    for r in ["0.03", "0.15", "0.3", "0.6"]:
        for arm in ["pres", "def", "tdef"]:
            R = rows[f"{r}:{arm}"]
            acc = np.array(R["accepted"], bool)
            p = np.array(R["p_agent_to_variant_near"])[acc]
            sh = {k: float(np.mean(np.array(v)[acc])) for k, v in R["delta_share"].items()}
            w = np.array(R["delta_share"]["w_out"])[acc]
            rho = spearmanr(w, p) if acc.sum() >= 5 and np.std(p) > 0 else None
            rec = {"n_accepted": int(acc.sum()), "p_agent_to_variant": float(p.mean()), "delta_share": sh,
                   "delta_eff_rank": {k: float(np.mean(np.array(v)[acc])) for k, v in R["delta_eff_rank"].items()},
                   "spearman_wout_vs_trust": None if rho is None else float(rho.correlation),
                   "spearman_p": None if rho is None else float(rho.pvalue)}
            out[c][f"{r}:{arm}"] = rec
            rows_csv.append({"config": c, "radius": float(r), "arm": arm, "n_accepted": rec["n_accepted"],
                             "p_agent_to_variant": rec["p_agent_to_variant"], "share_w_out": sh["w_out"],
                             "share_W_hh": sh["W_hh"], "share_W_ih": sh["W_ih"],
                             "eff_rank_W_hh": rec["delta_eff_rank"]["W_hh"],
                             "spearman_wout_vs_trust": rec["spearman_wout_vs_trust"], "spearman_p": rec["spearman_p"]})
json.dump(out, open(os.path.join(ROOT, "results", "change_profile.json"), "w"), indent=1)
with open(os.path.join(ROOT, "results", "change_profile.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows_csv[0]))
    w.writeheader()
    w.writerows(rows_csv)
for r in rows_csv:
    print(f"{r['config']:13s} r={r['radius']:<5} {r['arm']:5s} n={r['n_accepted']:2d} P={r['p_agent_to_variant']:.3f} "
          f"w_out={r['share_w_out']:.2f} W_hh={r['share_W_hh']:.2f} rankWhh={r['eff_rank_W_hh']:.1f} "
          f"rho={r['spearman_wout_vs_trust'] if r['spearman_wout_vs_trust'] is None else round(r['spearman_wout_vs_trust'], 2)} "
          f"p={r['spearman_p'] if r['spearman_p'] is None else '%.1e' % r['spearman_p']}")
