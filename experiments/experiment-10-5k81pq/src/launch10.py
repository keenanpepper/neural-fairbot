#!/usr/bin/env python3
"""(round 10) Run a list of evo10 runs (or generic commands: run entries with "cmd") concurrently on one GPU (bounded concurrency), then optional post commands.

Usage: launch7.py SPEC.json [task_index]
SPEC = {"root": <out root, may use $SILICO_EXPERIMENT_ARTIFACTS_DIR>, "concurrency": 4, "threads": 2,
        "pre": [[argv...], ...]           run sequentially first (e.g. src/bank7.py),
        "common": [evo7 args...]          appended to every run,
        "runs": [{"name": ..., "args": [evo7 args...]}, ...],
        "tasks": [[run names...], ...]    optional split for fan-out (task_index selects one list),
        "post": [[argv...], ...]}         run after all runs (e.g. eval7 / analyze7).
Each run writes <root>/<name>/ and logs <root>/<name>.log. Progress telemetry = runs finished / total.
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
    if task <= 0:
        for pre in spec.get("pre", []):
            t0 = time.time()
            r = subprocess.run([sys.executable] + expand(pre), env=env)
            print(f"[launch] pre {pre[0]} rc={r.returncode} {time.time() - t0:.0f}s", flush=True)
            if r.returncode != 0:
                sys.exit(r.returncode)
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
        while queue and len(active) < conc:
            run = queue.pop(0)
            name = run["name"]
            out = os.path.join(root, name)
            log = open(os.path.join(root, name + ".log"), "a")
            if "cmd" in run:
                cmd = [sys.executable] + expand(run["cmd"])
            else:
                cmd = [sys.executable, os.path.join(HERE, "evo10.py")] + expand(common) + expand(run["args"]) + \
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
    if task <= 0:
        for post in spec.get("post", []):
            t0 = time.time()
            r = subprocess.run([sys.executable] + expand(post), env=env)
            print(f"[launch] post {post[0]} rc={r.returncode} {time.time() - t0:.0f}s", flush=True)
    sys.exit(1 if any(v != 0 for v in rcs.values()) else 0)


if __name__ == "__main__":
    main()
