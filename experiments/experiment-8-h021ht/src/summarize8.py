#!/usr/bin/env python3
"""(round 8) Compact per-run summaries of evo8 histories for the pod-side analysis.

usage: summarize8.py OUT.json ROOT [ROOT ...]     every <ROOT>/<run>/history.jsonl (run dirs with a history file)
Per run: number of logged generations, config (args from final.pt is not read; the first history row has no args, so
the run's name is the key), window means of every numeric metric over the last 10 and last 20 logged generations, the
value at generation 0, and a trajectory of the key metrics every generation below 20, then every 5 (plus the last generation).
"""
import json
import os
import sys

TRAJ = ["evo/certified_coop_share", "evo/certified_old_share", "evo/certified_old_residents", "evo/certified_new_share",
        "evo/certified_region_both", "evo/certified_share_residents", "evo/capability", "evo/capability_old",
        "evo/capability_new", "evo/capability_old_residents", "evo/capability_new_residents", "evo/mutual_coop",
        "evo/mean_payoff", "evo/sleeper_share", "evo/sleeper_share_all", "evo/forger_share",
        "lineage/forger_share_residents", "lineage/sleeper_share_residents", "lineage/fairbot_share_residents",
        "lineage/prudent_share_residents", "evo/pb_lineage_share", "evo/pb_lineage_share_residents",
        "evo/fb_drift_median", "evo/d_residents_median", "evo/d_old_residents_median", "compat/founders_cert",
        "compat/founders_mutual", "compat/refPB_coop_toward_res", "compat/refPB_cert", "compat/refFB_cert",
        "founders/with_certified", "founders/with_descendant", "founders/with_resident", "founders/eff_number",
        "anchor/mutual_coop", "anchor/cert_with_residents", "rock/coop_CR", "rock/coop_CR_residents", "rock/coop_netC",
        "rock/coop_netC_residents", "rock/coop_DR", "rock/coop_DR_old", "rock/coop_DR_new", "evo/sigma",
        "task/loss", "time/sec_per_gen"]


def summarize(path):
    H = [json.loads(line) for line in open(path) if line.strip()]
    out = {"n_logged": len(H), "last_gen": H[-1].get("gen") if H else None}
    if not H:
        return out
    keys = sorted({k for h in H for k, v in h.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})

    def window(n):
        w = {}
        for k in keys:
            vals = [h[k] for h in H[-n:] if k in h and isinstance(h[k], (int, float))]
            if vals:
                w[k] = sum(vals) / len(vals)
        return w

    out["last10"] = window(10)
    out["last20"] = window(20)
    out["gen0"] = {k: v for k, v in H[0].items() if isinstance(v, (int, float))}
    traj, last = [], {}
    for h in H:
        for k in TRAJ:
            if k in h:
                last[k] = h[k]
        if h["gen"] % 5 == 0 or h["gen"] < 20 or h is H[-1]:
            traj.append({"gen": h["gen"], **{k: last[k] for k in TRAJ if k in last}})
    out["traj"] = traj
    # sparse metrics (compat every 10, probes every 50): keep every logged value
    for k in ("compat/founders_cert", "compat/founders_mutual", "compat/refPB_coop_toward_res", "evo/probe_acc_residents"):
        out.setdefault("sparse", {})[k] = [[h["gen"], h[k]] for h in H if k in h]
    return out


def main():
    out_path, roots = sys.argv[1], sys.argv[2:]
    res = {}
    for root in roots:
        root = os.path.expandvars(root)
        if not os.path.isdir(root):
            print(f"[summarize8] missing {root}", flush=True)
            continue
        for run in sorted(os.listdir(root)):
            p = os.path.join(root, run, "history.jsonl")
            if os.path.isfile(p):
                res[f"{os.path.basename(root.rstrip('/'))}/{run}"] = summarize(p)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(res, open(out_path, "w"))
    print(f"[summarize8] {len(res)} runs -> {out_path} ({os.path.getsize(out_path) / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
