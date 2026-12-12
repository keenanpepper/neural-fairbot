"""(round 8) Replaces job 54174 (srp_t1b) before it started: the same 28 Part S/R/P task-1 runs, plus every task-0 evo
run of configs/srp.json so the task-0 runs that paused at their 150-minute cap (job 53730: ~23 runs + bank training on
one GPU, 35-65 s per generation) resume from ckpt.pt; runs whose final.pt exists exit immediately ("[skip]").
Only the pause cap changes (--max_minutes 150 -> 250); run arguments are otherwise identical to configs/srp.json, so
resumed runs continue the same trajectories. The idempotent src/bankfix8.py guard still runs first.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ART = "$SILICO_EXPERIMENT_ARTIFACTS_DIR"
R7 = "/shared/artifacts/silico/experiments/_flat/exp_01m9jp40mzejsrypyv5jmyn53r"
spec = json.load(open(os.path.join(HERE, "srp.json")))
t0 = [n for n in spec["tasks"][0] if n != "bankfix"]
t1 = spec["tasks"][1]
by = {r["name"]: r for r in spec["runs"]}
runs = [by[n] for n in t0] + [by[n] for n in t1]      # resumes / skips first, then task 1 (cost-descending order)
assert not any("cmd" in r for r in runs) and len(runs) == len(t0) + len(t1)
common = list(spec["common"])
i = common.index("--max_minutes")
common[i + 1] = "250"
out = {"root": spec["root"], "concurrency": 40, "threads": spec["threads"],
       "pre": [["src/bankfix8.py", f"{ART}/bank", f"{ART}/xrec", R7]], "common": common, "runs": runs, "post": []}
json.dump(out, open(os.path.join(HERE, "srp_t1c.json"), "w"), indent=1)
print(f"wrote srp_t1c.json: {len(t0)} task-0 resumes/skips + {len(t1)} task-1 runs, max_minutes 250, bankfix guard")
