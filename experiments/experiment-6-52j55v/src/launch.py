#!/usr/bin/env python3
"""Run several train6 (+ eval6) jobs concurrently on one GPU and wait for all of them.

Usage: launch.py SPEC.json  where SPEC = {"root": <out root>, "pre": [[argv...], ...] (run sequentially first),
"runs": [{"name": ..., "train": [train6 args...], "eval": [eval6 args...] or null}, ...], "threads": 2}
Each run writes <root>/<name>/ (train6 --out) and logs <root>/<name>.log; eval writes <root>/<name>/eval.json.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def expand(x):
    return [os.path.expandvars(a) for a in x]


def main():
    spec = json.load(open(sys.argv[1]))
    root = os.path.expandvars(spec["root"])
    os.makedirs(root, exist_ok=True)
    env = dict(os.environ)
    th = str(spec.get("threads", 2))
    env.update(OMP_NUM_THREADS=th, MKL_NUM_THREADS=th)
    print(f"[launch] root={root} SILICO_EXPERIMENT_ARTIFACTS_DIR={os.environ.get('SILICO_EXPERIMENT_ARTIFACTS_DIR')}",
          flush=True)
    for pre in spec.get("pre", []):
        t0 = time.time()
        args = expand(pre)
        if "--out" in args and os.path.exists(args[args.index("--out") + 1]):
            print(f"[launch] pre {pre[0]} skipped: {args[args.index('--out') + 1]} exists", flush=True)
            continue
        r = subprocess.run([sys.executable] + expand(pre), env=env)
        print(f"[launch] pre {pre[0]} rc={r.returncode} {time.time() - t0:.0f}s", flush=True)
    procs = []
    for run in spec["runs"]:
        name = run["name"]
        out = os.path.join(root, name)
        log = open(os.path.join(root, name + ".log"), "a")
        cmd = f"{sys.executable} {HERE}/train6.py " + " ".join(f"'{a}'" for a in expand(run["train"])) + f" --out '{out}'"
        if run.get("wait_for"):                          # start only once an input written by another job exists
            wf = os.path.expandvars(run["wait_for"])
            cmd = f"while [ ! -f '{wf}' ]; do sleep 20; done; echo '[wait] {wf} ready'; " + cmd
        if run.get("eval") is not None:
            cmd += (f" && {sys.executable} {HERE}/eval6.py --run_dir '{out}' --out '{out}' --name {name} "
                    + " ".join(f"'{a}'" for a in expand(run["eval"])))
        procs.append((name, subprocess.Popen(["bash", "-c", cmd], stdout=log, stderr=subprocess.STDOUT, env=env), time.time()))
        print(f"[launch] started {name}: {cmd}", flush=True)
    while procs:
        time.sleep(30)
        for p in list(procs):
            rc = p[1].poll()
            if rc is not None:
                print(f"[launch] {p[0]} finished rc={rc} after {(time.time() - p[2]) / 60:.1f} min", flush=True)
                procs.remove(p)


if __name__ == "__main__":
    main()
