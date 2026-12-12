#!/usr/bin/env python3
"""Write configs/smoke.json and configs/main.json for src/launch11b.py (round 11b)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = "/shared/artifacts/silico/experiments/_flat/exp_01m9mtq09tfzprzaxg4ymgtjtt/market11"
EID = "exp_01m9n042wkfk6bvh4hf8aj4zba"
NG = 150


def run(name, cond, seed, g0, lam, gens=None, extra=()):
    return {"name": name, "args": ["--resume_pop", f"{SRC}/{cond}-s{seed}/pop_g{g0:03d}.pt", "--lam_const", str(lam),
                                   "--gens", str(gens if gens is not None else g0 + NG)] + list(extra)}


def main():
    S = "$SILICO_EXPERIMENT_ARTIFACTS_DIR/smoke11b"
    smoke = {"root": S, "concurrency": 4, "threads": 2, "common": ["--wandb", "0", "--pop_every", "0"], "runs": [
        run("S-ctrl240-C1-s0", "C1", 0, 240, 0.0, gens=245, extra=["--arm", "ctrl_check"]),
        run("S-restore-C1-s0", "C1", 0, 250, 1.0, gens=252, extra=["--arm", "restore"]),
        run("S-purge-C1-s0", "C1", 0, 250, 1.0, gens=251, extra=["--arm", "purged", "--purge", "1"]),
        run("S-restore-C1sd-s0", "C1sd", 0, 250, 1.0, gens=251, extra=["--arm", "restore"]),
    ]}
    json.dump(smoke, open(os.path.join(HERE, "smoke.json"), "w"), indent=1)

    M = "$SILICO_EXPERIMENT_ARTIFACTS_DIR/market11b"
    # tasks 0-3: restore + control from gen 250 (priority), 4-5: restore-early from gen 150, 6: purged restore
    main_runs = []
    for cond in ("C1", "C1sd"):
        for s in range(3):
            reg = ["--wandb_register", "1"] if (cond == "C1" and s == 0) else []
            main_runs.append(run(f"R-{cond}-s{s}", cond, s, 250, 1.0, extra=["--arm", "restore"] + reg))
            main_runs.append(run(f"K-{cond}-s{s}", cond, s, 250, 0.0, extra=["--arm", "control"]))
    early = [run(f"E-{cond}-s{s}", cond, s, 150, 1.0, extra=["--arm", "restore_early"])
             for cond in ("C1", "C1sd") for s in range(3)]
    purged = [run(f"P-C1-s{s}", "C1", s, 250, 1.0, extra=["--arm", "purged", "--purge", "1"]) for s in range(3)]
    runs = main_runs + early + purged
    names = [r["name"] for r in runs]
    tasks = [names[i:i + 3] for i in range(0, len(names), 3)]
    main_ = {"root": M, "concurrency": 3, "threads": 2,
             "common": ["--wandb", "1", "--wandb_project", f"prisoner-exp-{EID}", "--pop_every", "25"],
             "runs": runs, "tasks": tasks}
    json.dump(main_, open(os.path.join(HERE, "main.json"), "w"), indent=1)
    print("wrote smoke.json, main.json;", len(runs), "runs in", len(tasks), "tasks:", tasks)


def split_jobs():
    """Re-split (2026-12-12 ~11:45 UTC, planner direction): independent 1-GPU jobs packing 6 runs per GPU.
    C1 R/K runs execute in the interactive session via int_c1.json; jobs2.json task 0 = C1sd R/K,
    task 1 = P-C1 + E-C1, task 2 = E-C1sd. Same run args as main.json; --max_minutes 75 checkpoints before the limit."""
    m = json.load(open(os.path.join(HERE, "main.json")))
    runs = []
    for r in m["runs"]:
        a = list(r["args"])
        if "--wandb_register" in a:  # registration moves to R-C1sd-s0 (C1 runs are interactive, no W&B)
            i = a.index("--wandb_register")
            del a[i:i + 2]
        runs.append({"name": r["name"], "args": a})
    tasks = [[f"{k}-C1sd-s{s}" for s in range(3) for k in ("R", "K")],
             [f"P-C1-s{s}" for s in range(3)] + [f"E-C1-s{s}" for s in range(3)],
             [f"E-C1sd-s{s}" for s in range(3)]]
    keep = {n for t in tasks for n in t}
    runs = [r for r in runs if r["name"] in keep]
    for r in runs:
        if r["name"] == "R-C1sd-s0":
            r["args"] += ["--wandb_register", "1"]
    j = {"root": m["root"], "concurrency": 6, "threads": 2,
         "common": m["common"] + ["--max_minutes", "75"], "runs": runs, "tasks": tasks}
    json.dump(j, open(os.path.join(HERE, "jobs2.json"), "w"), indent=1)
    print("wrote jobs2.json:", tasks)


if __name__ == "__main__":
    main()
    split_jobs()
