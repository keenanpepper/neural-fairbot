"""Round-8 Part C main runs -> configs/mainC.json for launch8.py.
Start populations: round 7's ancestor-kept populations abl/sel-cert-b-anc-s{0,1,2} (seed s), grown game 4x8 new cells,
200 generations. Task steps per generation (--k) and task learning rate (--lr) are the values fixed after the pilot and
are identical in every condition that trains on the task. Conditions:
  cap        capability training only (no selection, no payoff gradient)
  capsel     capability training + selection under whole-game certification (founders kept, old region)
  capsur     capability training + surrogate influence gradient on payoff
  all3       capability training + surrogate gradient + selection (founders kept)
  paysel     payoff only, selection (founders kept)
  payopen    payoff only, open-source gradient (reference)
  capsel-test / capsel-testold   capsel under uniform Sample-check / Sample-check on the old region only
  (--reg) capsel-reg / paysel-reg   per-region certificate fallback
  (--cert) capcert-sel   exploratory, added after the pilot: capsel with the certificate-aware task loss
                         (--task_loss cert: also defect when s_me <= 0 + certified FairBot bound terms on every cell)
--growfb adds a "cmd" entry to task 0: bank8 grow_fb (64 certified FairBot cores trained from scratch on the grown game,
         exploratory reference: does a whole-domain-certified FairBot of this size exist?)
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, required=True)
ap.add_argument("--lr", required=True)
ap.add_argument("--gens", type=int, default=200)
ap.add_argument("--reg", type=int, default=0)
ap.add_argument("--tasks", type=int, default=1)
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--max_minutes", type=float, default=200)
ap.add_argument("--sur_K", type=int, default=8)
ap.add_argument("--cert", type=int, default=0)
ap.add_argument("--growfb", type=int, default=0)
ap.add_argument("--out", default=os.path.join(HERE, "mainC.json"))
a = ap.parse_args()
ART = "$SILICO_EXPERIMENT_ARTIFACTS_DIR"
R7 = "/shared/artifacts/silico/experiments/_flat/exp_01m9jp40mzejsrypyv5jmyn53r"
common = ["--game", "grow", "--gx", "4", "--gy", "8", "--start", "pop", "--trig_pool", "new", "--gens", str(a.gens),
          "--rock_bank", f"{ART}/bank/grow_rocks_4x8.pt", "--max_minutes", str(a.max_minutes), "--probe_every", "50",
          "--sur_K", str(a.sur_K), "--wandb", "1", "--wandb_project", "prisoner-exp-exp_01m9kangnhfh1r3qp45ch021ht",
          "--device", "cuda"]
ANC = ["--anchors", "frozen", "--anc_dom", "old"]
T = ["--task_steps", str(a.k), "--task_lr", a.lr]
G = ["--gchunk", "256"]
conds = {
    "capsur": (["--sel", "0", "--grad", "sur"] + T + G, 3.0),
    "all3": (["--sel", "1", "--grad", "sur"] + T + G + ANC, 3.5),
    "capsel": (["--sel", "1"] + T + ANC, 1.5),
    "capsel-test": (["--sel", "1", "--regime", "test"] + T + ANC, 1.0),
    "capsel-testold": (["--sel", "1", "--regime", "testold"] + T + ANC, 1.0),
    "paysel": (["--sel", "1"] + ANC, 1.4),
    "payopen": (["--sel", "0", "--grad", "open"] + G, 1.2),
    "cap": (["--sel", "0"] + T, 0.8),
}
if a.reg:
    conds["capsel-reg"] = (["--sel", "1", "--regime", "cert_region"] + T + ANC, 1.8)
    conds["paysel-reg"] = (["--sel", "1", "--regime", "cert_region"] + ANC, 1.6)
if a.cert:
    conds["capcert-sel"] = (["--sel", "1", "--task_loss", "cert"] + T + ANC, 2.0)
runs = []
for c, (args, cost) in conds.items():
    for s in [int(x) for x in a.seeds.split(",")]:
        runs.append({"name": f"C-{c}-s{s}", "cost": cost,
                     "args": args + ["--seed", str(s), "--start_pop", f"{R7}/abl/sel-cert-b-anc-s{s}/final.pt"]})
runs[0]["args"] = runs[0]["args"] + ["--wandb_register", "1"]
tasks = [[] for _ in range(a.tasks)]
load = [0.0] * a.tasks
extra = []
if a.growfb:
    extra = [{"name": "grow_fb", "cmd": ["src/bank8.py", "--recipe", "grow_fb", "--out", f"{ART}/bank", "--n", "64",
                                         "--gx", "4", "--gy", "8"]}]
    tasks[0].append("grow_fb")
    load[0] += 0.5
for r in sorted(runs, key=lambda r: -r["cost"]):
    t = min(range(a.tasks), key=lambda j: load[j])
    tasks[t].append(r["name"])
    load[t] += r["cost"]
cfg = {"root": f"{ART}/mainC", "concurrency": max(len(t) for t in tasks), "threads": 2, "pre": [], "common": common,
       "runs": extra + [{"name": r["name"], "args": r["args"]} for r in sorted(runs, key=lambda r: -r["cost"])],
       "tasks": tasks, "post": [], "k": a.k, "lr": a.lr}
json.dump(cfg, open(a.out, "w"), indent=1)
print(f"wrote {a.out}: {len(runs)} runs in {a.tasks} tasks {[len(t) for t in tasks]} cost {[round(x, 1) for x in load]}")
