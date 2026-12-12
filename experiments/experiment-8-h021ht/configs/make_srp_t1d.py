"""(round 8) Trimmed replacement for job 54218 (srp_t1c), per the planner's time reprioritisation (deadline: report
written from whatever is finished by 09:00 UTC Dec 12).

Kept: every task-0 evo run of configs/srp.json (already started in job 53730; runs that paused at the 150-minute cap
resume from ckpt.pt, finished runs exit immediately), the extra base seeds R-base-s4 / R-base-s5, and the Part S runs
not yet started (S-w48 x3, S-hp x3, S-d3-s1) so the post-evolution cross-recipe test has all 5 recipes x 3 seeds.
Dropped (never started, reported as not run): R-N256-s2, R-inv4x x3, P-cr1 x3, R-test-n4 x3, R-N64-s0/s1,
R-sig1.5e-3-s0/s2, R-sig5e-4-s1, R-sig3e-3-s1, R-el0.25-s0/s2, R-el0.75-s1.
Run arguments are identical to configs/srp.json except the pause cap (--max_minutes 150 -> 180) so the job ends well
before the report deadline, and S-hp's founder count (see below). The idempotent src/bankfix8.py guard still runs
first (resubmitted as job after 54272 because the guard's gen-0 check needed the bank-size fix).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ART = "$SILICO_EXPERIMENT_ARTIFACTS_DIR"
R7 = "/shared/artifacts/silico/experiments/_flat/exp_01m9jp40mzejsrypyv5jmyn53r"
KEEP_T1 = ["S-d3-s1", "S-hp-s0", "S-hp-s1", "S-hp-s2", "S-w48-s0", "S-w48-s1", "S-w48-s2", "R-base-s4", "R-base-s5"]
spec = json.load(open(os.path.join(HERE, "srp.json")))
t0 = [n for n in spec["tasks"][0] if n != "bankfix"]
assert all(n in spec["tasks"][1] for n in KEEP_T1)
dropped = [n for n in spec["tasks"][1] if n not in KEEP_T1]
by = {r["name"]: r for r in spec["runs"]}
runs = [by[n] for n in t0] + [by[n] for n in KEEP_T1]
# hp2 kept only 18/256 copy-certified cores (bankfix log): S-hp uses 6 distinct founders per seed (rows 6*seed..6*seed+5,
# disjoint across seeds, cycled to fill the FairBot share) instead of 32 -- reported as a deviation.
runs = [dict(r, args=r["args"] + ["--fb_unique", "6"]) if r["name"].startswith("S-hp-") else r for r in runs]
assert not any("cmd" in r for r in runs)
common = list(spec["common"])
i = common.index("--max_minutes")
common[i + 1] = "180"
out = {"root": spec["root"], "concurrency": 40, "threads": spec["threads"],
       "pre": [["src/bankfix8.py", f"{ART}/bank", f"{ART}/xrec", R7]], "common": common, "runs": runs, "post": [],
       "dropped_not_run": dropped}
json.dump(out, open(os.path.join(HERE, "srp_t1d.json"), "w"), indent=1)
print(f"wrote srp_t1d.json: {len(t0)} task-0 resumes/skips + {len(KEEP_T1)} task-1 runs; dropped {len(dropped)}: {dropped}")
