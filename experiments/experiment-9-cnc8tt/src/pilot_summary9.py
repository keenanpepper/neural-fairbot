#!/usr/bin/env python3
"""Summarise the 50-generation Stage 2 pilot (results/pilot/hist/P-*.jsonl) -> results/pilot/pilot_summary.json."""
import json
import os
import statistics as st

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ["evo/lineage_share_certified", "evo/lineage_share_certified_residents", "evo/certified_coop_share",
        "evo/certified_share_residents", "evo/sleeper_share", "evo/capability_old_residents",
        "evo/capability_new_residents", "lineage/ft_share", "lineage/warm_share", "lineage/scratch_share",
        "lineage/slsucc_share", "lineage/sleeper_share", "evo/mut_cert_keep", "evo/mean_payoff", "evo/sigma",
        "compat/certlin_pred_cert"]
out = {}
for nm in ("P-cert-s0", "P-testold-s0"):
    h = [json.loads(l) for l in open(os.path.join(EXP, "results/pilot/hist", nm + ".jsonl"))]
    last = h[-10:]
    r = dict(generations=h[-1]["gen"], sec_per_gen_median=st.median(x["time/sec_per_gen"] for x in h[1:]),
             elapsed_min=h[-1]["time/elapsed_min"], max_mem_gb=max(x["time/max_mem_gb"] for x in h),
             note="2 runs shared one H200; window = last 10 generations (41-50); a lineage key absent in a "
                  "generation means the lineage had no members (counted as 0)")
    for k in KEYS:
        if k.startswith("lineage/"):
            v = [x.get(k, 0.0) for x in last]
        else:
            v = [x[k] for x in last if x.get(k) is not None]
        if v:
            r[k + "_last10_mean"] = round(sum(v) / len(v), 4)
    r["trajectory"] = {k: [(x["gen"], round(x.get(k, 0.0), 4)) for x in h[::5]]
                       for k in ("evo/lineage_share_certified", "lineage/warm_share", "lineage/scratch_share",
                                 "lineage/slsucc_share", "lineage/ft_share", "evo/sleeper_share", "evo/certified_coop_share")}
    out[nm] = r
json.dump(out, open(os.path.join(EXP, "results/pilot/pilot_summary.json"), "w"), indent=1)
for nm, r in out.items():
    print(nm, {k: v for k, v in r.items() if k != "trajectory"})
