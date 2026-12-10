"""Plot-ready body FTI by training step (post-hoc snapshot diagnostic).

Reads results/snaps/summary.json (analyze3 output over eval_snaps evals named <cfg>@s<step>), the Stage 2 full
evaluation (results/stage2/summary.json, 20k-step final populations and the round-2 re-probes) and the Stage 1 pilot
summary (5k steps, seeds 0-1), and writes figures/body_fti_by_step/data.json and results/snaps/body_fti_by_step.csv.
Usage: python src/make_snap_data.py
"""
import csv
import json
import os

SCORES = ["body", "btdef"]


def ci(c, sc):
    v = c.get("pooled_fti", {}).get(sc)
    if not v:
        return None
    return {"mean": v["mean"], "lo": v["lo"], "hi": v["hi"], "n_seeds": v.get("n_seeds"), "n_agents": v.get("n_agents")}


def main():
    snaps = json.load(open("results/snaps/summary.json"))["configs"]
    s2 = json.load(open("results/stage2/summary.json"))["configs"]
    s1 = json.load(open("results/stage1/summary.json"))["configs"]
    rows = []
    for name, c in snaps.items():
        cfg, st = name.split("@s")
        for sc in SCORES:
            v = ci(c, sc)
            if v:
                rows.append({"config": cfg, "source": "snapshot body-only probe (5 seeds)", "step": int(st), "score": sc, **v})
    for cfg in ["gru_canon-R3", "gru_canon-R3nc"]:
        for src, summ, step in [("Stage 2 full evaluation (5 seeds)", s2, 20000), ("Stage 1 pilot (seeds 0-1)", s1, 5000)]:
            if cfg in summ:
                for sc in SCORES:
                    v = ci(summ[cfg], sc)
                    if v:
                        rows.append({"config": cfg, "source": src, "step": step, "score": sc, **v})
    refs = []
    for cfg in ["r2-gru_canon-C5", "r2-gru-C5"]:
        if cfg in s2:
            for sc in SCORES:
                v = ci(s2[cfg], sc)
                if v:
                    refs.append({"config": cfg, "score": sc, **v})
    basic = []
    for name, c in snaps.items():
        cfg, st = name.split("@s")
        pe = c["basic"]["p_exact"]
        basic.append({"config": cfg, "step": int(st), "p_exact": pe["mean"], "p_exact_lo": pe["lo"], "p_exact_hi": pe["hi"],
                      "eligible_frac": c.get("eligible_frac"), "n_agents_body": c["pooled_fti"]["body"]["n_agents"]})
    basic.sort(key=lambda r: (r["config"], r["step"]))
    # Same 20k weights probed twice with independently drawn walk variants (snapshot run vs Stage 2 full evaluation).
    replicate = []
    for cfg in ["gru_canon-R3", "gru_canon-R3nc"]:
        a = next((r for r in rows if r["config"] == cfg and r["score"] == "body" and r["step"] == 20000
                  and r["source"].startswith("snapshot")), None)
        b = next((r for r in rows if r["config"] == cfg and r["score"] == "body" and r["source"].startswith("Stage 2")), None)
        if a and b:
            replicate.append({"config": cfg, "snapshot_probe": a["mean"], "full_eval_probe": b["mean"],
                              "abs_diff": abs(a["mean"] - b["mean"])})
    os.makedirs("figures/body_fti_by_step", exist_ok=True)
    json.dump({"rows": rows, "round2_refs": refs, "basic": basic, "same_weights_replicate": replicate, "threshold": 0.1,
               "source": ["results/snaps/summary.json", "results/stage2/summary.json", "results/stage1/summary.json"]},
              open("figures/body_fti_by_step/data.json", "w"), indent=1)
    with open("results/snaps/body_fti_by_step.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["config", "source", "step", "score", "mean", "lo", "hi", "n_seeds", "n_agents"])
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["config"], r["score"], r["source"], r["step"])):
            w.writerow(r)
    with open("results/snaps/snap_basic.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(basic[0].keys()))
        w.writeheader()
        w.writerows(basic)
    json.dump({"same_weights_replicate": replicate, "basic": basic}, open("results/snaps/snap_extras.json", "w"), indent=1)
    print(f"[make_snap_data] {len(rows)} rows, {len(refs)} round-2 refs, replicate {replicate}")


if __name__ == "__main__":
    main()
