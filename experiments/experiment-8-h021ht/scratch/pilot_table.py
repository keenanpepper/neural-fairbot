"""Pilot (seed 3, 100 gens) table from the copied histories in results/pilot/hist/."""
import json
import os

d = "results/pilot/hist"
keys = {"cert_whole": "evo/certified_coop_share", "cert_old_res": "evo/certified_old_residents",
        "cert_region_both": "evo/certified_region_both", "cap_old_res": "evo/capability_old_residents",
        "cap_new_res": "evo/capability_new_residents", "mutual": "evo/mutual_coop", "anchor_mutual": "anchor/mutual_coop",
        "founders_cert": "compat/founders_cert", "sleeper": "evo/sleeper_share",
        "forger_res": "lineage/forger_share_residents", "drift": "evo/fb_drift_median",
        "d_old": "evo/d_old_residents_median"}
out = {}
for fn in sorted(os.listdir(d)):
    if not fn.endswith(".jsonl") or "history" in fn:
        continue
    H = [json.loads(line) for line in open(os.path.join(d, fn)) if line.strip()]
    name = fn[:-6]
    r = {"n_gens": len(H) - 1}
    for s, k in keys.items():
        v = [h[k] for h in H[-10:] if isinstance(h.get(k), (int, float))]
        r[s + "_last10"] = sum(v) / len(v) if v else None
    lost = [h["gen"] for h in H if isinstance(h.get("evo/certified_old_residents"), (int, float))
            and h["evo/certified_old_residents"] < 0.5]
    r["gen_old_cert_lost"] = lost[0] if lost else None
    r["max_cert_whole"] = max((h.get("evo/certified_coop_share", 0) or 0) for h in H)
    out[name] = r
json.dump({"seed": 3, "gens": 100,
           "source": "results/pilot/hist/<run>.jsonl (copied from $ART/pilot/<run>/history.jsonl)", "runs": out},
          open("results/pilot/pilot_table.json", "w"), indent=1)
for n, r in out.items():
    fr = r["forger_res_last10"] if r["forger_res_last10"] is not None else -1
    am = r["anchor_mutual_last10"] if r["anchor_mutual_last10"] is not None else -1
    print(f"{n:22s} certW {r['cert_whole_last10']:.3f} max {r['max_cert_whole']:.3f} certO {r['cert_old_res_last10']:.3f} "
          f"capO {r['cap_old_res_last10']:.3f} capN {r['cap_new_res_last10']:.3f} mut {r['mutual_last10']:.3f} "
          f"anc {am:.3f} sleep {r['sleeper_last10']:.3f} forg {fr:.3f} lost@{r['gen_old_cert_lost']}")
