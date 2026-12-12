#!/usr/bin/env python3
"""(round 11b; copy of launch11 with a "script" spec key, default evo11b.py) Run a list of evo runs concurrently on one GPU (bounded concurrency). Adapted from round 9's launch9:
runs may declare "after": <run name> (start only once that run finished with rc 0; used for the C4a / C4b branches,
which resume from the C4 pre-shock run's gen-150 population checkpoint).

Usage: launch11.py SPEC.json [task_index]
SPEC = {"root": ..., "concurrency": 4, "threads": 2, "common": [evo11 args], "runs": [{"name", "args", "after"?}],
        "tasks": [[run names], ...]}
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def expand(x):
    return [os.path.expandvars(str(a)) for a in x]


def main():
    spec = json.load(open(sys.argv[1]))
    task = int(sys.argv[2]) if len(sys.argv) > 2 else int(os.environ.get("SILICO_TASK_INDEX", os.environ.get("SLURM_ARRAY_TASK_ID", "-1")))
    root = os.path.expandvars(spec["root"])
    os.makedirs(root, exist_ok=True)
    env = dict(os.environ)
    th = str(spec.get("threads", 2))
    env.update(OMP_NUM_THREADS=th, MKL_NUM_THREADS=th, PYTHONUNBUFFERED="1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    print(f"[launch] root={root} task={task} SILICO_EXPERIMENT_ARTIFACTS_DIR={os.environ.get('SILICO_EXPERIMENT_ARTIFACTS_DIR')}",
          flush=True)
    try:
        import torch
        print(f"[launch] torch {torch.__version__} cuda={torch.cuda.is_available()} "
              f"devices={torch.cuda.device_count()} {torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}",
              flush=True)
    except Exception as e:
        print(f"[launch] torch check failed: {e}", flush=True)
    try:
        from silico.slurm_telemetry import report_progress
    except Exception:
        report_progress = None
    runs = spec["runs"]
    if "tasks" in spec and task >= 0:
        names = set(spec["tasks"][task])
        runs = [r for r in runs if r["name"] in names]
    common = spec.get("common", [])
    queue = list(runs)
    active = []
    done, total = 0, len(runs)
    conc = int(spec.get("concurrency", 4))
    t_start = time.time()
    rcs = {}
    while queue or active:
        for run in list(queue):
            if len(active) >= conc:
                break
            dep = run.get("after")
            if dep and dep not in rcs:
                continue
            queue.remove(run)
            name = run["name"]
            if dep and rcs[dep] != 0:
                print(f"[launch] skip {name}: dependency {dep} failed", flush=True)
                rcs[name] = 99
                done += 1
                continue
            out = os.path.join(root, name)
            log = open(os.path.join(root, name + ".log"), "a")
            cmd = [sys.executable, os.path.join(HERE, spec.get("script", "evo11b.py"))] + expand(common) + expand(run["args"]) + \
                ["--out", out, "--name", name]
            active.append((name, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), time.time()))
            print(f"[launch] started {name}: {' '.join(cmd)}", flush=True)
        time.sleep(10)
        for p in list(active):
            rc = p[1].poll()
            if rc is not None:
                done += 1
                rcs[p[0]] = rc
                print(f"[launch] {p[0]} finished rc={rc} after {(time.time() - p[2]) / 60:.1f} min ({done}/{total})",
                      flush=True)
                active.remove(p)
                if report_progress is not None:
                    report_progress(step=done, total_steps=total, phase="populations")
    print(f"[launch] all runs finished in {(time.time() - t_start) / 60:.1f} min; failures: "
          f"{[k for k, v in rcs.items() if v != 0]}", flush=True)
    sys.exit(1 if any(v != 0 for v in rcs.values()) else 0)


if __name__ == "__main__":
    main()
