"""Round-8 evaluation of the Part S / R / P populations -> configs/evalSRP.json (launch8.py "cmd" entries, one GPU).

eval8c groups (final residents = top half by fitness, up to 48 per run; no clamp): every Part R setting (3 seeds;
base = round 7 sel-cert-b seeds 0-2 + round 8 seeds 4, 5), the reused round 7 settings (invaders off, W-test 8 contexts,
shifted W-test), the Part S recipes and the two Part P settings. Runs given as absolute paths override the group root.
xrec8 'after_S': 15 x 15 heterogeneous certified cross-play between the final residents of the 5 Part S recipes x 3
seeds (base = round 7 main/sel-cert-b-s{0,1,2}), with s_DR zeroed as a diagnostic.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ART = "$SILICO_EXPERIMENT_ARTIFACTS_DIR"
R7 = "/shared/artifacts/silico/experiments/_flat/exp_01m9jp40mzejsrypyv5jmyn53r"
SRP = f"{ART}/srp"
S3 = lambda p: ",".join(f"{p}-s{s}" for s in (0, 1, 2))
R7r = lambda sub, p: ",".join(f"{R7}/{sub}/{p}-s{s}" for s in (0, 1, 2))

groups = {
    "R-base": f"{SRP}:{R7r('main', 'sel-cert-b')},R-base-s4,R-base-s5",
    "R-noinv": f"{SRP}:{R7r('abl', 'sel-cert-b-noinv')}",
    "R-test8": f"{SRP}:{R7r('main', 'sel-test-b')}",
    "R-testshift8": f"{SRP}:{R7r('main', 'sel-testshift-b')}",
}
# trimmed per the planner's reprioritisation (configs/srp_t1d.json "dropped_not_run"): R-inv4x, R-test-n4 and P-cr1
# were not run; several R settings have 1-2 seeds. eval8c / xrec8 skip runs without output and evaluate runs paused at
# the time limit from their latest snapshot (flagged "unfinished").
for p in ("R-sig5e-4", "R-sig1.5e-3", "R-sig3e-3", "R-N64", "R-N256", "R-el0.25", "R-el0.75",
          "R-test-n16", "S-w48", "S-w96", "S-d3", "S-hp", "P-cr11"):
    groups[p] = f"{SRP}:{S3(p)}"

# split the groups over a few concurrent eval8c processes (rough cost: N256 and the wide / deep recipes are larger)
bins = [["R-base", "R-N256"], ["S-w96", "S-d3", "R-noinv", "P-cr11"],
        ["R-sig5e-4", "R-sig1.5e-3", "R-sig3e-3", "S-w48", "R-test8"],
        ["R-N64", "R-el0.25", "R-el0.75", "R-testshift8"], ["R-test-n16", "S-hp"]]
assert sorted(sum(bins, [])) == sorted(groups)
runs = []
for i, b in enumerate(bins):
    cmd = ["src/eval8c.py", "--out", f"{ART}/eval_srp", "--name", f"eval_srp_{i}", "--clamp_n", "0"]
    for g in b:
        cmd += ["--group", f"{g}={groups[g]}"]
    runs.append({"name": f"eval_srp_{i}", "cmd": cmd})
xr = ["src/xrec8.py", "--out", f"{ART}/xrec", "--name", "after_S", "--max_n", "32", "--M", "32"]
for s in (0, 1, 2):
    xr += ["--set", f"base-s{s}=64:{R7}/main/sel-cert-b-s{s}/final.pt:res"]
for rec, arch in (("w48", "48"), ("w96", "96"), ("d3", "64x64x64"), ("hp", "64")):
    for s in (0, 1, 2):
        xr += ["--set", f"{rec}-s{s}={arch}:{SRP}/S-{rec}-s{s}/final.pt:res"]
runs.append({"name": "xrec_after_S", "cmd": xr})
runs.append({"name": "summ_srp", "cmd": ["src/summarize8.py", f"{ART}/summary/summary_SRP.json", SRP, f"{R7}/main",
                                         f"{R7}/abl"]})
spec = {"root": f"{ART}/eval_srp_logs", "concurrency": len(runs), "threads": 2, "pre": [], "common": [], "runs": runs,
        "post": []}
json.dump(spec, open(os.path.join(HERE, "evalSRP.json"), "w"), indent=1)
print(f"wrote evalSRP.json: {len(runs)} processes, {len(groups)} groups")
