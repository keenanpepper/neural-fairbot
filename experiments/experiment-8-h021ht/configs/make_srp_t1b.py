"""(round 8) Resubmission of Part S/R/P task 1 (replaces job 53849 before it started): the same 28 runs as
configs/srp.json task 1, plus a "pre" guard that reruns the idempotent src/bankfix8.py (hp2 / w48b banks, w48all merge,
gen-0 cross-recipe check), so S-w48 / S-hp find their banks even if task 0 hit its time limit while building them.
Submitted after both task 0 (bankfix owner) and Part C task 0 finish (at most 2 GPUs at a time).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ART = "$SILICO_EXPERIMENT_ARTIFACTS_DIR"
R7 = "/shared/artifacts/silico/experiments/_flat/exp_01m9jp40mzejsrypyv5jmyn53r"
spec = json.load(open(os.path.join(HERE, "srp.json")))
names = spec["tasks"][1]
runs = [r for r in spec["runs"] if r["name"] in names]
assert len(runs) == len(names) and not any("cmd" in r for r in runs)
out = {"root": spec["root"], "concurrency": len(runs), "threads": spec["threads"],
       "pre": [["src/bankfix8.py", f"{ART}/bank", f"{ART}/xrec", R7]], "common": spec["common"], "runs": runs,
       "post": []}
json.dump(out, open(os.path.join(HERE, "srp_t1b.json"), "w"), indent=1)
print(f"wrote srp_t1b.json: {len(runs)} runs + bankfix guard")
