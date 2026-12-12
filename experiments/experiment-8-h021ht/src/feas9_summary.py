#!/usr/bin/env python3
"""(round 8, exploratory) Summarise the CPU feasibility probe outputs results/feas9/<name>.json (src/feas9.py) into
results/feas9/feas9_summary.json and print a markdown table.

Per (a)/(b) run (8 cores, 2000 steps): new-region capability at step 0 / final / max over the log, old-region
capability final, old-region copy-certified share final, whole-domain copy-certified share final and max, median
relative weight drift of the original weights final, norm of the added units, first logged step at which the mean
per-core step size fell below 1e-8 (steps effectively stalled), median old-region certified margin u and DefectRock
check d at step 0 and final.
Per (c) run: medians over cores (residents / bank) of the first certificate-breaking plain step.
"""
from __future__ import annotations

import json
import os
import re
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(os.path.dirname(HERE), "results", "feas9")
ORDER = ["a_two_res", "a_cert_res", "a_two_bank", "b_rand_new", "b_rand_all", "b_gated_new", "b_gated_all",
         "b_gated_new_cert"]


def desc(a):
    if a["mode"] == "filt":
        return f"certificate-filtered steps, {a['loss']} loss, from {'R7 residents' if a['src'] == 'res' else 'R7 bank'}"
    return (f"grow +{a['add']} units ({a['init']} init), train {a['train']}, {a['loss']} loss, certificate-filtered, "
            f"from {'R7 residents' if a['src'] == 'res' else 'R7 bank'}")


def interim(n, lg):
    L = []
    for ln in open(lg):
        m = re.match(r"\[(\S+)\] t=(\d+) (.*) \((\S+) min\)", ln.strip())
        if m:
            kv = dict(x.split("=") for x in m.group(3).split())
            L.append({"t": int(m.group(2)), **{k: float(v) for k, v in kv.items()}, "minutes": float(m.group(4))})
    z, f = L[0], L[-1]
    best = max(L, key=lambda r: r["capN"])
    stall = next((r["t"] for r in L if r["t"] > 0 and r["lr"] < 1e-8), None)
    return {"run": n, "in_progress": True, "source": f"results/feas9/logs/{n}.log", "steps": f["t"], "capN_0": z["capN"],
            "capN_final": f["capN"], "capN_max": best["capN"], "capN_max_step": best["t"], "capO_final": f["capO"],
            "certO_final": f["certO"], "certW_final": f["certW"], "certW_max": max(r["certW"] for r in L),
            "drift_final": f["drift"], "new_norm_final": f["new"], "stall_step": stall, "u_old_0": z["uO"],
            "u_old_final": f["uO"], "d_old_0": z["dO"], "d_old_final": f["dO"], "accept_rate_final": f["acc"],
            "minutes": f["minutes"]}


def main():
    rows, diag, missing = [], {}, []
    for n in ORDER:
        p = os.path.join(D, n + ".json")
        if not os.path.exists(p):
            lg = os.path.join(D, "logs", n + ".log")
            if os.path.exists(lg):      # still running: interim row from the progress log (flagged)
                rows.append(interim(n, lg))
            missing.append(n)
            continue
        j = json.load(open(p))
        L = j["log"]
        f, z = L[-1], L[0]
        stall = next((r["t"] for r in L if r["t"] > 0 and r["lr_mean"] < 1e-8), None)
        best = max(L, key=lambda r: r["capN"])
        rows.append({"run": n, "desc": desc(j["args"]), "steps": f["t"], "capN_0": z["capN"], "capN_final": f["capN"],
                     "capN_max": best["capN"], "capN_max_step": best["t"], "capO_final": f["capO"],
                     "certO_final": f["certO"], "certW_final": f["certW"], "certW_max": max(r["certW"] for r in L),
                     "drift_final": f["drift"], "new_norm_final": f.get("new_norm"), "stall_step": stall,
                     "u_old_0": z["u_old_median"], "u_old_final": f["u_old_median"], "d_old_0": z["d_old_median"],
                     "d_old_final": f["d_old_median"], "accept_rate_final": f["accept_rate"],
                     "capN_per_core_final": j["final"]["capN"], "minutes": j["minutes"]})
    for n in ("c_diag_adam", "c_diag_sgd"):
        p = os.path.join(D, n + ".json")
        if os.path.exists(p):
            j = json.load(open(p))
            diag[n] = {"median": j["median"], "n_rows": len(j["rows"]),
                       "break_steps": [r["break_step"] for r in j["rows"]],
                       "drift_at_break": [r["drift_at_break"] for r in j["rows"]]}
        else:
            missing.append(n)
    out = {"source": "results/feas9/<run>.json from src/feas9.py (CPU job 54167, configs/feas9.json); exploratory",
           "rows": rows, "diag": diag, "missing": missing}
    json.dump(out, open(os.path.join(D, "feas9_summary.json"), "w"), indent=1)
    print("| run | capN step 0 | capN final | capN max | old cert final | whole cert max | drift final | stall step |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['run']}{' (step ' + str(r['steps']) + ', running)' if r.get('in_progress') else ''} | {r['capN_0']:.4f} | {r['capN_final']:.4f} | {r['capN_max']:.4f} (t {r['capN_max_step']}) | "
              f"{r['certO_final']:.3f} | {r['certW_max']:.3f} | {r['drift_final']:.2e} | {r['stall_step']} |")
    for n, v in diag.items():
        m = v["median"]
        print(n, {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in m[k].items()} for k in m})
    print("missing:", missing)


if __name__ == "__main__":
    main()
