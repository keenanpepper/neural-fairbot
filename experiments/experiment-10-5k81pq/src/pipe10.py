#!/usr/bin/env python3
"""(round 10) Market pipeline for one managed fan-out task: wait for Stage 1, run the market with dynamic run claims,
then the final evaluation (run once, by the task that finishes the last run).

Usage: python src/pipe10.py configs/market.json [task_index]      (task index also read from SILICO_TASK_INDEX)

Why: the cluster queue was full, so the market job is queued while the Stage-1 job (54830: build10 train, then an
assemble that stops at the final successors.pt save) is still waiting or running. Queueing both at once overlaps
their waits. To keep this experiment at <= 2 GPUs, a task other than 0 exits at once if Stage 1 is not ready when
it starts; task 0 then claims every run.

1. Stage 1 readiness, polled every 30 s ($ART/stage1):
   ready      stage1.json has key "sec" (assemble finished).
   assemble   trained.pt exists and the Stage-1 job's assemble log ended (Traceback / done) or is stale > 5 min
              -> claim "stage1_assemble" and run `build10.py assemble` (current code) -> assemble_pipe.log.
   resume     train_state.pt exists, trained.pt does not, train.log stale > 10 min (Stage-1 job died)
              -> claim "stage1_train" and resume `build10.py train`, then assemble.
   empty      no Stage-1 files after --max_wait_empty minutes -> exit 3 (task 0); other tasks exit 0 at once.
2. Market types = stage1.json["market_types"] (pre-registered rule: the warm builder is dropped if it kept 0 cores).
3. Runs in cert-first order; a run is claimed by atomic creation of $ROOT/.claims/<run>; at most `concurrency`
   concurrent runs per task. Each finished run writes $ROOT/.done/<run> (with its return code).
4. A task with nothing active and nothing unclaimed checks whether every run has a .done marker; if so it claims
   "eval" and runs eval10 (-> $ROOT/eval10.json, eval10.log).
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["M-cert-s0", "M-cert-s1", "M-cert-s2", "M-testold-s0", "M-test-s0", "M-testold-s1", "M-test-s1",
         "M-testold-s2", "M-test-s2"]


def expand(x):
    return [os.path.expandvars(str(a)) for a in x]


def claim(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.environ.get('SLURM_JOB_ID', '')} {time.time():.0f}\n".encode())
    os.close(fd)
    return True


def age_min(p):
    return (time.time() - os.path.getmtime(p)) / 60 if os.path.exists(p) else None


def tail(p, n=4000):
    if not os.path.exists(p):
        return ""
    with open(p, "rb") as f:
        f.seek(max(0, os.path.getsize(p) - n))
        return f.read().decode(errors="replace")


def stage1_ready(s1):
    p = os.path.join(s1, "stage1.json")
    try:
        return "sec" in json.load(open(p))
    except Exception:
        return False


def run_logged(cmd, log, env):
    t0 = time.time()
    with open(log, "a") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
    print(f"[pipe] {' '.join(cmd[1:3])} rc={rc} {time.time() - t0:.0f}s -> {log}", flush=True)
    return rc


def ensure_stage1(s1, task, env, max_wait_empty):
    b10 = os.path.join(HERE, "build10.py")
    t0 = time.time()
    while True:
        if stage1_ready(s1):
            return True
        trained = os.path.exists(os.path.join(s1, "trained.pt"))
        state = os.path.exists(os.path.join(s1, "train_state.pt"))
        alog = os.path.join(s1, "assemble.log")
        atail = tail(alog)
        a_age = age_min(alog)
        t_age = age_min(os.path.join(s1, "train.log"))
        # the Stage-1 job's assemble has ended (or never started after training finished)
        if trained and (("Traceback" in atail) or ("[assemble] done" in atail) or a_age is None and
                        (age_min(os.path.join(s1, "trained.pt")) or 0) > 5 or (a_age is not None and a_age > 5)):
            if claim(os.path.join(s1, ".claims", "stage1_assemble")):
                print("[pipe] Stage-1 job ended without a complete assemble; running build10 assemble", flush=True)
                rc = run_logged([sys.executable, b10, "assemble", "--out", s1], os.path.join(s1, "assemble_pipe.log"), env)
                if rc != 0 or not stage1_ready(s1):
                    print("[pipe] assemble failed", flush=True)
                    sys.exit(4)
                return True
        elif state and not trained and t_age is not None and t_age > 10:
            if claim(os.path.join(s1, ".claims", "stage1_train")):
                print(f"[pipe] train.log stale {t_age:.1f} min without trained.pt; resuming build10 train", flush=True)
                rc = run_logged([sys.executable, b10, "train", "--out", s1], os.path.join(s1, "train_resume.log"), env)
                if rc != 0:
                    sys.exit(4)
                continue
        elif not trained and not state and t_age is None:
            if task > 0:
                print("[pipe] Stage 1 not started; task > 0 exits so task 0 runs every run (<= 2 GPUs)", flush=True)
                sys.exit(0)
            if (time.time() - t0) / 60 > max_wait_empty:
                print(f"[pipe] no Stage-1 files after {max_wait_empty} min; exit", flush=True)
                sys.exit(3)
        if task > 0 and not os.path.exists(os.path.join(s1, ".claims", "stage1_assemble")) and \
                not os.path.exists(os.path.join(s1, ".claims", "stage1_train")):
            print("[pipe] Stage-1 job still running; task > 0 exits so task 0 runs every run (<= 2 GPUs)", flush=True)
            sys.exit(0)
        if int(time.time() - t0) % 300 < 30:
            print(f"[pipe] waiting for Stage 1: trained={trained} state={state} train.log age={t_age} "
                  f"assemble.log age={a_age} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        time.sleep(30)


def main():
    spec = json.load(open(sys.argv[1]))
    task = int(sys.argv[2]) if len(sys.argv) > 2 else int(os.environ.get("SILICO_TASK_INDEX",
                                                                        os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    art = os.environ["SILICO_EXPERIMENT_ARTIFACTS_DIR"]
    s1 = os.path.join(art, "stage1")
    root = os.path.expandvars(spec["root"])
    os.makedirs(root, exist_ok=True)
    env = dict(os.environ)
    th = str(spec.get("threads", 2))
    env.update(OMP_NUM_THREADS=th, MKL_NUM_THREADS=th, PYTHONUNBUFFERED="1",
               PYTHONPATH=HERE + os.pathsep + env.get("PYTHONPATH", ""))
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    print(f"[pipe] task={task} root={root} stage1={s1} job={os.environ.get('SLURM_JOB_ID')}", flush=True)
    try:
        import torch
        print(f"[pipe] torch {torch.__version__} cuda={torch.cuda.is_available()} devices={torch.cuda.device_count()} "
              f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}", flush=True)
    except Exception as e:
        print(f"[pipe] torch check failed: {e}", flush=True)
    try:
        from silico.slurm_telemetry import report_progress
    except Exception:
        report_progress = None

    ensure_stage1(s1, task, env, float(os.environ.get("PIPE_MAX_WAIT_EMPTY", "60")))
    st1 = json.load(open(os.path.join(s1, "stage1.json")))
    types = st1.get("market_types", "ft,warm,scratch,slsucc")
    common = list(spec.get("common", []))
    i = common.index("--market_types")
    if common[i + 1] != types:
        print(f"[pipe] market types {common[i + 1]} -> {types} (stage1.json, pre-registered rule)", flush=True)
        common[i + 1] = types
    runs = {r["name"]: r for r in spec["runs"]}
    order = [n for n in ORDER if n in runs] + [n for n in runs if n not in ORDER]
    conc = int(spec.get("concurrency", 5))
    cdir, ddir = os.path.join(root, ".claims"), os.path.join(root, ".done")
    os.makedirs(ddir, exist_ok=True)
    active, rcs, t_start = [], {}, time.time()
    while True:
        while len(active) < conc:
            nxt = next((n for n in order if not os.path.exists(os.path.join(cdir, n)) and claim(os.path.join(cdir, n))),
                       None)
            if nxt is None:
                break
            run = runs[nxt]
            out = os.path.join(root, nxt)
            log = open(os.path.join(root, nxt + ".log"), "a")
            cmd = [sys.executable, os.path.join(HERE, "evo10.py")] + expand(common) + expand(run["args"]) + \
                ["--out", out, "--name", nxt]
            active.append((nxt, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), time.time()))
            print(f"[pipe] task {task} started {nxt}: {' '.join(cmd)}", flush=True)
        if not active:
            break
        time.sleep(10)
        for p in list(active):
            rc = p[1].poll()
            if rc is not None:
                rcs[p[0]] = rc
                with open(os.path.join(ddir, p[0]), "w") as fh:
                    fh.write(f"rc={rc} task={task} min={(time.time() - p[2]) / 60:.1f}\n")
                active.remove(p)
                ndone = len(os.listdir(ddir))
                print(f"[pipe] {p[0]} finished rc={rc} after {(time.time() - p[2]) / 60:.1f} min "
                      f"({ndone}/{len(order)} runs done overall)", flush=True)
                if report_progress is not None:
                    report_progress(step=ndone, total_steps=len(order), phase="market")
    print(f"[pipe] task {task}: my runs finished in {(time.time() - t_start) / 60:.1f} min; "
          f"failures {[k for k, v in rcs.items() if v != 0]}", flush=True)
    done = set(os.listdir(ddir))
    if all(n in done for n in order):
        if claim(os.path.join(root, ".claims", "eval")):
            rc = run_logged([sys.executable, os.path.join(HERE, "eval10.py"), "--root", root, "--runs", ",".join(order),
                             "--stage1", s1, "--out", root], os.path.join(root, "eval10.log"), env)
            print(f"[pipe] eval10 rc={rc}", flush=True)
            if rc != 0:
                sys.exit(5)
    else:
        print(f"[pipe] runs still active elsewhere: {[n for n in order if n not in done]}; eval left to that task",
              flush=True)
    sys.exit(1 if any(v != 0 for v in rcs.values()) else 0)


if __name__ == "__main__":
    main()
