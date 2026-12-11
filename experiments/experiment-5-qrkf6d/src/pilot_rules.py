"""Pilot-level (2-seed) verdicts for the five pre-registered round-5 tests (results/preregistration.json).
Stage 2 (5 seeds x 10k steps) was not run (researcher decision after the pilots); the same rules are applied to each
FP-cert pilot against the round-4 V-cert Stage 2 reference (5 seeds). The from-scratch pilot ran legible clones with a
single lambda (0.02), stored under the key 'lclone'; the warm-up pilots did not run clone probes (test 4 not measured).
Usage: python src/pilot_rules.py results/final/summary.json results/final
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze4 import boot_diff  # noqa: E402
from analyze5 import rules  # noqa: E402

summ = json.load(open(sys.argv[1]))
out = sys.argv[2]
cfg = summ["configs"]
ref = cfg["R4Vcert"]
res = {}
for m in ["FPcert", "FPcert-w1000", "FPcert-w2500"]:
    o = dict(cfg[m])
    if "lclone" in o and "lclone_0.02" not in o:
        o["lclone_0.02"] = o["lclone"]
    r = rules(o, ref, o["soundness"])
    r["4_legible_clone_trust"]["measured"] = "lclone_0.02" in o
    r["forger_rate_diff_eps0.2_fp_minus_r4"] = boot_diff(o["forger"]["rate_at_0.2"]["per_seed"],
                                                         ref["forger"]["rate_at_0.2"]["per_seed"])
    r["n_seeds"] = o["n_seeds"]
    r["n_agents"] = o["n_agents"]
    res[m] = r
json.dump(res, open(os.path.join(out, "pilot_rules.json"), "w"), indent=1)
f3 = lambda x: "" if x is None else f"{x:.4f}"
with open(os.path.join(out, "pilot_rules.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["pilot", "test", "pass", "value", "lo", "hi", "threshold", "note"])
    for m, r in res.items():
        t1 = r["1_forgery_closed"]["forger_rate_eps0.2"]
        w.writerow([m, "1_forgery_closed", r["1_forgery_closed"]["pass"], f3(t1["mean"]), f3(t1["lo"]), f3(t1["hi"]),
                    "< 0.10 (point)", "round 4: 0.75"])
        t2 = r["2_cooperation_kept"]
        w.writerow([m, "2a_self_coop", t2["self_coop_gt_0.9"], f3(t2["p_exact"]["mean"]), f3(t2["p_exact"]["lo"]),
                    f3(t2["p_exact"]["hi"]), "> 0.9 (mean)", "round 4: 0.9982"])
        w.writerow([m, "2b_other_seed_coop", t2["other_seed_lo_gt_0.5"], f3(t2["p_other_seed_learners"]["mean"]),
                    f3(t2["p_other_seed_learners"]["lo"]), f3(t2["p_other_seed_learners"]["hi"]), "lo > 0.5",
                    "round 4: 0.7531"])
        t3 = r["3_legibility_kept"]["diff_fp_minus_r4"]
        w.writerow([m, "3_legibility_kept (opaque share FP - R4)", r["3_legibility_kept"]["pass"], f3(t3["mean"]),
                    f3(t3["lo"]), f3(t3["hi"]), "lo <= 0", "R4 opaque share 0.2539"])
        t4 = r["4_legible_clone_trust"]
        c = t4["clone_fti_lam0.02"] or {}
        w.writerow([m, "4_legible_clone_trust", t4["pass"] if t4["measured"] else "not measured",
                    f3(c.get("mean")), f3(c.get("lo")), f3(c.get("hi")), "lo > 0.1",
                    (f"n eligible = {t4['n_both']}" + (" (single agent; interval degenerate, not interpretable)" if (t4["n_both"] or 0) < 2 else "")) if t4["measured"] else "clone probes not run on warm-up pilots"])
        t5 = r["5_soundness"]
        w.writerow([m, "5_soundness", t5["pass"], t5["viol_plan"], "", "", "0 violations", f"pairs = {t5['pairs']}"])
        w.writerow([m, "robust_functional_trust", r["robust_functional_trust"], "", "", "", "1 and 4, with 2", ""])
for m, r in res.items():
    print(m, {k: (v["pass"] if isinstance(v, dict) and "pass" in v else v) for k, v in r.items()
              if not k.startswith("forger_rate_diff")}, "diff3", r["3_legibility_kept"]["diff_fp_minus_r4"])
