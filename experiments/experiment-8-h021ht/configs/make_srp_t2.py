"""(round 8) Restore part of the trimmed S/R/P runs on a GPU that would otherwise sit idle while Part C finishes
(decision recorded in the 'restore trimmed runs' checkpoint): -> configs/srp_t2.json for launch8.py.

Runs (arguments identical to configs/srp.json): P-cr1 x3 (Part P comparison: CooperateRock weight 1 vs 11),
R-sig1.5e-3-s0/s2, R-N64-s0/s1, R-el0.25-s0/s2 (bring the single-seed Part R settings to 3 seeds).
Pause cap --max_minutes 75 (runs that hit it are evaluated from their latest snapshot and flagged "unfinished").
Still not run: R-N256-s2, R-inv4x x3, R-test-n4 x3, R-sig5e-4-s1, R-sig3e-3-s1, R-el0.75-s1.
Post (same job, so the Part C evaluation is not delayed): eval8c on the affected groups -> eval_srp/eval_srp_t2.json
(later file overrides the same group keys in analyze8's merge) and summarize8 over srp + round 7 main/abl.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ART = "$SILICO_EXPERIMENT_ARTIFACTS_DIR"
R7 = "/shared/artifacts/silico/experiments/_flat/" + "exp_01m9jp40mzejsrypyv5jmyn53r"
SRP = f"{ART}/srp"
NEW = ["P-cr1-s0", "P-cr1-s1", "P-cr1-s2", "R-sig1.5e-3-s0", "R-sig1.5e-3-s2", "R-N64-s0", "R-N64-s1",
       "R-el0.25-s0", "R-el0.25-s2"]
spec = json.load(open(os.path.join(HERE, "srp.json")))
by = {r["name"]: r for r in spec["runs"]}
runs = [by[n] for n in NEW]
common = list(spec["common"])
common[common.index("--max_minutes") + 1] = "75"
S3 = lambda p: ",".join(f"{p}-s{s}" for s in (0, 1, 2))
ev = ["src/eval8c.py", "--out", f"{ART}/eval_srp", "--name", "eval_srp_t2", "--clamp_n", "0"]
for g in ("P-cr1", "R-sig1.5e-3", "R-N64", "R-el0.25"):
    ev += ["--group", f"{g}={SRP}:{S3(g)}"]
post = [ev, ["src/summarize8.py", f"{ART}/summary/summary_SRP.json", SRP, f"{R7}/main", f"{R7}/abl"]]
out = {"root": spec["root"], "concurrency": 40, "threads": spec["threads"], "pre": [], "common": common, "runs": runs,
       "post": post, "still_not_run": ["R-N256-s2", "R-inv4x-s0", "R-inv4x-s1", "R-inv4x-s2", "R-test-n4-s0",
                                       "R-test-n4-s1", "R-test-n4-s2", "R-sig5e-4-s1", "R-sig3e-3-s1", "R-el0.75-s1"]}
json.dump(out, open(os.path.join(HERE, "srp_t2.json"), "w"), indent=1)
print(f"wrote srp_t2.json: {len(runs)} runs, post {len(post)}")
