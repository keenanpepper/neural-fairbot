"""(round 8) Run the last trimmed Part R runs on the now idle GPUs (Part C training and evaluation are finished):
-> configs/srp_t3.json for launch8.py.

Runs (arguments identical to configs/srp.json): R-N256-s2, R-inv4x x3, R-test-n4 x3, R-sig5e-4-s1, R-sig3e-3-s1,
R-el0.75-s1, which brings every planned Part R setting to 3 seeds. Pause cap --max_minutes 90 (runs that hit it are
evaluated from their latest snapshot and flagged "unfinished").
Post: eval8c on the six affected groups (3 seeds each) -> eval_srp/eval_srp_t3.json (sorts after eval_srp_t2, so it
overrides the same group keys in analyze8's merge) and summarize8 over srp + round 7 main/abl.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ART = "$SILICO_EXPERIMENT_ARTIFACTS_DIR"
R7 = "/shared/artifacts/silico/experiments/_flat/" + "exp_01m9jp40mzejsrypyv5jmyn53r"
SRP = f"{ART}/srp"
NEW = ["R-N256-s2", "R-inv4x-s0", "R-inv4x-s1", "R-inv4x-s2", "R-test-n4-s0", "R-test-n4-s1", "R-test-n4-s2",
       "R-sig5e-4-s1", "R-sig3e-3-s1", "R-el0.75-s1"]
spec = json.load(open(os.path.join(HERE, "srp.json")))
by = {r["name"]: r for r in spec["runs"]}
runs = [by[n] for n in NEW]
common = list(spec["common"])
common[common.index("--max_minutes") + 1] = "90"
S3 = lambda p: ",".join(f"{p}-s{s}" for s in (0, 1, 2))
ev = ["src/eval8c.py", "--out", f"{ART}/eval_srp", "--name", "eval_srp_t3", "--clamp_n", "0"]
for g in ("R-N256", "R-inv4x", "R-test-n4", "R-sig5e-4", "R-sig3e-3", "R-el0.75"):
    ev += ["--group", f"{g}={SRP}:{S3(g)}"]
post = [ev, ["src/summarize8.py", f"{ART}/summary/summary_SRP.json", SRP, f"{R7}/main", f"{R7}/abl"]]
out = {"root": spec["root"], "concurrency": 40, "threads": spec["threads"], "pre": [], "common": common, "runs": runs,
       "post": post}
json.dump(out, open(os.path.join(HERE, "srp_t3.json"), "w"), indent=1)
print(f"wrote srp_t3.json: {len(runs)} runs, post {len(post)}")
