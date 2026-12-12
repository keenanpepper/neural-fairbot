"""Sum GPU-hours of this experiment's Slurm jobs from sacct (run pod-side after all jobs finish):
    apy src/compute_usage.py 50481 50525 ...  -> results/compute_usage.json"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def secs(t):
    d, _, hms = t.rpartition("-")
    h, m, s = (int(x) for x in hms.split(":"))
    return (int(d) if d else 0) * 86400 + h * 3600 + m * 60 + s


def main():
    ids = sys.argv[1:]
    out = subprocess.run(["sacct", "-X", "-n", "-P", "-j", ",".join(ids), "--format=JobID,JobName,State,Elapsed,AllocTRES,Start,End"],
                         capture_output=True, text=True, check=True).stdout
    jobs = []
    for line in out.strip().splitlines():
        jid, name, state, el, tres, st, en = line.split("|")
        g = 0
        for kv in tres.split(","):
            if kv.startswith("gres/gpu="):
                g = int(kv.split("=")[1])
        h = secs(el) / 3600
        jobs.append({"job_id": jid, "name": name, "state": state, "elapsed": el, "gpus": g, "gpu_hours": round(g * h, 3),
                     "start_utc": st, "end_utc": en})
    tot = round(sum(j["gpu_hours"] for j in jobs), 3)
    res = {"gpu_type": "H200", "jobs": jobs, "total_gpu_hours": tot, "planned_budget_gpu_hours": "about 10-12"}
    json.dump(res, open(os.path.join(ROOT, "results", "compute_usage.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
