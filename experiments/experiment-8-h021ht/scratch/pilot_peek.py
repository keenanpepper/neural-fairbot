import json
import os
import sys

keys = ["evo/certified_coop_share", "evo/certified_old_residents", "evo/certified_region_both", "evo/capability_old_residents",
        "evo/capability_new_residents", "evo/mutual_coop", "anchor/mutual_coop", "compat/founders_cert", "evo/sleeper_share",
        "lineage/forger_share_residents", "evo/fb_drift_median", "evo/d_old_residents_median", "evo/copy_u_median"]
short = ["cert", "certO_r", "certReg", "capO_r", "capN_r", "mutual", "anc_mut", "fcompat", "sleep", "forg_r", "drift", "dOld",
         "u_med"]
d = sys.argv[1]
for fn in sorted(os.listdir(d)):
    if not fn.endswith(".jsonl") or "history" in fn:
        continue
    H = [json.loads(line) for line in open(os.path.join(d, fn)) if line.strip()]
    print(f"== {fn[:-6]} ({len(H)} gens)")
    print("gen  " + " ".join(f"{s:>8s}" for s in short))
    last = {}
    for h in H:
        for k in keys:
            if k in h:
                last[k] = h[k]
        if h["gen"] in (0, 1, 2, 5, 10, 20, 40, 60, 80, 99, 100) or h is H[-1]:
            print(f"{h['gen']:4d} " + " ".join(f"{last[k]:8.4f}" if isinstance(last.get(k), (int, float)) else f"{'-':>8s}"
                                              for k in keys))
