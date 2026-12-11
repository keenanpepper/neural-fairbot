"""Summarise the exploratory erosion probe (results/erosion_raw/<run>/erosion_probe*.json) into results/erosion/.

Per run (FairBot-initialised IBP-cert replay at a given learning rate):
  * per agent: the first snapshot step at which its copy-pair cooperation is below 0.5 ("loss step"), the relative
    weight drift from step 0 at that snapshot, and its step-0 clamp distance; the ratio clamp / drift;
  * medians of the drift group shares (where training moved the weights) and of the step-0 clamp-edit shares;
  * the trajectory table (step, cooperating fraction, certified copy cooperation, capability, drift, clamp median,
    and with the legib file: CROWN gap, cells certified and cells truly cooperative at s_me in [4, 8]).
Writes results/erosion/summary.json and results/erosion/trajectory.csv.
Run from the experiment dir: python src/analyze_erosion.py
"""
import csv
import json
import os
import statistics as st

RAW, OUT = "results/erosion_raw", "results/erosion"
RUNS = {"fbi-lr1e-4": 1e-4, "fbi-lr1e-5": 1e-5}
# Exploratory controls (configs/erosion_ctrl_job.sh): same replay at Adam lr 1e-4 with the logit penalty off (zpen0),
# and additionally with learner cross-play only (xonly: no rocks, forgers or sleepers). Probed without clamp, so the
# per-agent rows come from erosion_probe_legib.json.
CONTROLS = {"fbi-lr1e-4-zpen0": 1e-4, "fbi-lr1e-4-xonly-zpen0": 1e-4}


def q(x, p):
    x = sorted(x)
    k = (len(x) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(x) - 1)
    return x[lo] + (x[hi] - x[lo]) * (k - lo)


def main():
    os.makedirs(OUT, exist_ok=True)
    summ, table = {}, []
    for run, lr in RUNS.items():
        p = os.path.join(RAW, run, "erosion_probe.json")
        if not os.path.exists(p):
            continue
        rows = sorted(json.load(open(p))["rows"], key=lambda r: r["step"])
        lg = {}
        pl = os.path.join(RAW, run, "erosion_probe_legib.json")
        if os.path.exists(pl):
            lg = {r["step"]: r for r in json.load(open(pl))["rows"]}
        n = len(rows[0]["copy_coop"])
        c0 = rows[0]["clamp_dist"]
        loss_step, loss_drift, ratio = [], [], []
        for i in range(n):
            for r in rows:
                if r["step"] > 0 and r["copy_coop"][i] < 0.5:
                    loss_step.append(r["step"])
                    loss_drift.append(r["drift_rel"][i])
                    ratio.append(c0[i] / r["drift_rel"][i])
                    break
        last = rows[-1]
        summ[run] = dict(
            lr=lr, n_agents=n, n_lost=len(loss_step), snapshot_steps=[r["step"] for r in rows],
            loss_step_median=st.median(loss_step), loss_step_min=min(loss_step), loss_step_max=max(loss_step),
            loss_drift_median=st.median(loss_drift), loss_drift_min=min(loss_drift), loss_drift_max=max(loss_drift),
            loss_drift_q25=q(loss_drift, 0.25), loss_drift_q75=q(loss_drift, 0.75),
            clamp0_median=st.median(c0), clamp0_min=min(c0), clamp0_max=max(c0),
            clamp_over_drift_median=st.median(ratio), clamp_over_drift_min=min(ratio),
            clamp_shares_step0_median=rows[0]["clamp_shares_median"],
            drift_shares_median_last=last["drift_shares_median"], last_step=last["step"],
            capability_last=last["capability"], drift_last_median=last["drift_rel_median"],
            clamp_median_while_eligible=[r.get("clamp_dist_median") for r in rows if r["eligible"] > 0],
        )
        for r in rows:
            row = dict(run=run, lr=lr, step=r["step"], scaled_step=r["step"] * lr / 1e-4,
                       coop_frac=sum(c > 0.5 for c in r["copy_coop"]) / n, copy_certified=r["copy_certified_mean"],
                       other_certified=r["other_certified"], capability=r["capability"],
                       drift_median=r["drift_rel_median"], eligible=r["eligible"],
                       clamp_median=r.get("clamp_dist_median"))
            L = lg.get(r["step"])
            if L:
                for nm in ("common_4_8", "copy_interval"):
                    s = L.get(f"legib_{nm}_summary")
                    if s:
                        for k, v in s.items():
                            row[f"{nm}_{k}"] = v
            table.append(row)
        if lg:
            s0, sl = lg[min(lg)], lg[max(lg)]
            summ[run]["legib_common_4_8_step0"] = s0.get("legib_common_4_8_summary")
            summ[run]["legib_common_4_8_last"] = sl.get("legib_common_4_8_summary")
    # controls vs the lr 1e-4 replay, all from the legib probe (snapshots every 5 steps) and the training history
    ctl = {}
    for run in ["fbi-lr1e-4", *CONTROLS]:
        pl = os.path.join(RAW, run, "erosion_probe_legib.json")
        if not os.path.exists(pl):
            continue
        rows = sorted(json.load(open(pl))["rows"], key=lambda r: r["step"])
        n = len(rows[0]["copy_coop"])
        ls, ld = [], []
        for i in range(n):
            for r in rows:
                if r["step"] > 0 and r["copy_coop"][i] < 0.5:
                    ls.append(r["step"])
                    ld.append(r["drift_rel"][i])
                    break
        frac = {r["step"]: sum(c > 0.5 for c in r["copy_coop"]) / n for r in rows}
        hist = [json.loads(x) for x in open(os.path.join(RAW, run, "history.jsonl"))]
        first_zero = next((st_ for st_, f in sorted(frac.items()) if f == 0), None)
        first_below = next((st_ for st_, f in sorted(frac.items()) if f < 0.5), None)
        last = rows[-1]
        ctl[run] = dict(
            lr=RUNS.get(run, CONTROLS.get(run)), n_agents=n, n_lost=len(ls), loss_step_median=st.median(ls),
            loss_step_min=min(ls), loss_step_max=max(ls), loss_drift_median=st.median(ld),
            coop_frac_below_half_step=first_below, coop_frac_zero_step=first_zero,
            coop_frac_at={k: frac[k] for k in (10, 20, 25, 30, 50, 100) if k in frac},
            capability_last=last["capability"], drift_last_median=last["drift_rel_median"],
            cells_certified_4_8_last=last["legib_common_4_8_summary"]["cells_certified"],
            crown_gap_4_8_last=last["legib_common_4_8_summary"]["crown_gap_median"],
            learner_payoff_first=hist[0]["train/learner_payoff"], learner_payoff_last=hist[-1]["train/learner_payoff"],
            learner_payoff_min=min(h["train/learner_payoff"] for h in hist),
            F8_median_first=hist[0]["map/F8_median"], F8_median_last=hist[-1]["map/F8_median"],
            history_first_step=hist[0]["step"], history_last_step=hist[-1]["step"])
    summ["controls_lr1e-4"] = ctl
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    keys = []
    for r in table:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(OUT, "trajectory.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(table)
    for run, s in summ.items():
        if run == "controls_lr1e-4":
            for c, v in s.items():
                print("control", c, {k: (round(x, 5) if isinstance(x, float) else x) for k, x in v.items()})
            continue
        print(run, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in s.items()
                    if not isinstance(v, (dict, list))})


if __name__ == "__main__":
    main()
