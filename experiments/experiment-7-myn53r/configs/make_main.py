"""Generate configs/main.json (36 runs split into GPU tasks) and configs/main_post.json (eval + analysis) for launch7.py.

Usage: python configs/make_main.py --gens_b 200 --gens_a 200 [--tasks 2] [--extra "..."] [--root main]
Runs: sel x {cert,test,testshift,none} x {a,b} x seeds 0-2 (24), grad {naive,open,sur} cert b x 3 (9),
hybrid cert b x 3 (3; --gchunk 64 because the open-path unroll on FairBot-heavy populations needs ~98 GB at
gchunk 512). Runs are assigned to --tasks GPU tasks by a greedy balance of the pilot's measured run time, and the
memory-heavy runs (open-path gradient ~20 GB, hybrid) are spread across tasks. main_post.json (no runs) holds eval7
(stranger cross-play groups, clamp distance with FairBot-bank baseline) and analyze7 with the preregistration; it is
submitted as a separate job that depends on the population job.
"""
import argparse
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--gens_b", type=int, required=True)
ap.add_argument("--gens_a", type=int, required=True)
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--root", default="main")
ap.add_argument("--tasks", type=int, default=2)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--max_minutes", type=float, default=130)
ap.add_argument("--extra", default="", help="extra args appended to every evo7 run")
ap.add_argument("--grad_extra", default="", help="extra args appended to grad/hybrid runs")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "main.json"))
ap.add_argument("--out_post", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "main_post.json"))
a = ap.parse_args()

ART = "$SILICO_EXPERIMENT_ARTIFACTS_DIR"
root = f"{ART}/{a.root}"
seeds = [int(s) for s in a.seeds.split(",")]
ex = a.extra.split() if a.extra else []
gex = a.grad_extra.split() if a.grad_extra else []
# pilot wall minutes per 100 generations (9 runs sharing one H200, results/pilot/analysis.json); a-start runs of
# regimes other than cert were not piloted and use the b-start value
PILOT_MIN = {"sel-cert-b": 11.8, "sel-test-b": 6.8, "sel-testshift-b": 6.7, "sel-none-b": 4.3, "sel-cert-a": 8.8,
             "sel-test-a": 6.8, "sel-testshift-a": 6.7, "sel-none-a": 4.3, "grad-naive": 4.1, "grad-open": 6.4,
             "grad-sur": 14.7, "hybrid": 15.0}
HEAVY = {"grad-open", "hybrid"}
runs = []
first = True
for start in ("b", "a"):
    G = a.gens_b if start == "b" else a.gens_a
    for reg in ("cert", "test", "testshift", "none"):
        for s in seeds:
            args = ["--arm", "sel", "--regime", reg, "--start", start, "--seed", str(s), "--gens", str(G)] + ex
            if first:
                args += ["--wandb_register", "1"]
                first = False
            runs.append({"name": f"sel-{reg}-{start}-s{s}", "args": args, "kind": f"sel-{reg}-{start}", "G": G})
for g in ("naive", "open", "sur"):
    for s in seeds:
        runs.append({"name": f"grad-{g}-cert-b-s{s}", "kind": f"grad-{g}", "G": a.gens_b,
                     "args": ["--arm", "grad", "--grad", g, "--regime", "cert", "--start", "b", "--seed", str(s),
                              "--gens", str(a.gens_b), "--diag_every", "10"] + ex + gex})
for s in seeds:
    runs.append({"name": f"hybrid-cert-b-s{s}", "kind": "hybrid", "G": a.gens_b,
                 "args": ["--arm", "hybrid", "--regime", "cert", "--start", "b", "--seed", str(s),
                          "--gens", str(a.gens_b), "--diag_every", "25", "--gchunk", "64"] + ex + gex})

# greedy balance: heavy-memory runs round-robin first, then the rest by descending cost onto the lightest task
cost = {r["name"]: PILOT_MIN[r["kind"]] * r["G"] / 100 for r in runs}
tasks = [[] for _ in range(a.tasks)]
load = [0.0] * a.tasks
heavy = [r for r in runs if r["kind"] in HEAVY]
light = sorted([r for r in runs if r["kind"] not in HEAVY], key=lambda r: -cost[r["name"]])
for i, r in enumerate(sorted(heavy, key=lambda r: (r["kind"], r["name"]))):
    t = i % a.tasks
    tasks[t].append(r["name"])
    load[t] += cost[r["name"]]
for r in light:
    t = min(range(a.tasks), key=lambda j: load[j])
    tasks[t].append(r["name"])
    load[t] += cost[r["name"]]
# launch order inside a task: longest first
order = {n: i for i, n in enumerate(sorted(cost, key=lambda n: -cost[n]))}
tasks = [sorted(t, key=lambda n: order[n]) for t in tasks]
runs_sorted = sorted(runs, key=lambda r: order[r["name"]])


def grp(label, pref):
    return ["--group", f"{label}=" + ",".join(f"{pref}-s{s}" for s in seeds)]


ev = ["src/eval7.py", "--root", root, "--out", f"{root}/eval"]
for reg in ("cert", "test", "testshift", "none"):
    for start in ("b", "a"):
        ev += grp(f"sel-{reg}-{start}", f"sel-{reg}-{start}")
for g in ("naive", "open", "sur"):
    ev += grp(f"grad-{g}", f"grad-{g}-cert-b")
ev += grp("hybrid", "hybrid-cert-b")
clamp = [f"sel-cert-b-s{s}" for s in seeds] + [f"sel-cert-a-s{s}" for s in seeds] + \
        [f"grad-sur-cert-b-s{s}" for s in seeds] + [f"grad-open-cert-b-s{s}" for s in seeds] + \
        [f"hybrid-cert-b-s{s}" for s in seeds]
ev += ["--clamp_runs", ",".join(clamp), "--fb_bank", f"{ART}/bank/fb_bank.pt", "--fb_seeds", a.seeds]

common = ["--fb_bank", f"{ART}/bank/fb_bank.pt", "--rock_bank", f"{ART}/bank/code_rocks.pt",
          "--wandb", "1", "--wandb_project", "prisoner-exp-exp_01m9jp40mzejsrypyv5jmyn53r", "--device", "cuda",
          "--max_minutes", str(a.max_minutes)]
cfg = {"root": root, "concurrency": max(len(t) for t in tasks), "threads": a.threads, "pre": [], "common": common,
       "runs": [{"name": r["name"], "args": r["args"]} for r in runs_sorted], "tasks": tasks, "post": [],
       "est_minutes_per_task_9way_contention": [round(x, 1) for x in load]}
post = {"root": root, "concurrency": 1, "threads": 8, "pre": [], "common": [], "runs": [],
        "post": [ev, ["src/analyze7.py", "--root", root, "--out", f"{root}/analysis",
                      "--prereg", "results/preregistration.json", "--eval", f"{root}/eval/eval7.json"]]}
json.dump(cfg, open(a.out, "w"), indent=1)
json.dump(post, open(a.out_post, "w"), indent=1)
print(f"wrote {a.out}: {len(runs)} runs in {a.tasks} tasks {[len(t) for t in tasks]} load {[round(x) for x in load]} "
      f"(pilot-contention minutes), gens_b={a.gens_b} gens_a={a.gens_a}; and {a.out_post}")
