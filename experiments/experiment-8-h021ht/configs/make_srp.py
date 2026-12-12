"""Round-8 Part S / R / P main runs (base 64-cell game, round 7's selection-under-certification settings unless the
factor under study changes them) -> configs/srp.json for launch8.py (--tasks GPU tasks, balanced by estimated cost).

Round 7 base settings: N 128, R 32, M 64, elite 0.5, 4 fresh + 4 sleepers + 2 forgers per generation, trigger 4 cells,
sigma0 1e-3 with the 1/5 rule, 25% founders (seed s: round 7 bank rows 32s..32s+31), 200 generations, no anchors.
The random 75% of the initial population is drawn exactly as in round 7 (generator 7000 + seed).
Reused round-7 runs (not rerun): base seeds 0-2 (main/sel-cert-b-s*), invaders off (abl/sel-cert-b-noinv-s*),
sampled testing with 8 contexts (main/sel-test-b-s*) and its shifted version (main/sel-testshift-b-s*).

Part R (one factor at a time, seeds 0-2 unless noted):
  base-s4 / base-s5   extra base seeds: s4 = round 7 bank rows 128-159; s5 = fresh b64x bank rows 0-31 (same recipe)
  sig5e-4, sig1.5e-3, sig3e-3   fixed mutation size (no 1/5 rule)
  N64, N256           population size (N64: the seed's first 16 founders; N256: its 32 founders twice; invader counts
                      per generation unchanged)
  el0.25, el0.75      elite fraction
  inv4x               4x invaders per generation (16 sleepers, 8 forgers, 16 fresh)
  test-n4, test-n16   sampled testing (W-test) with 4 / 16 test contexts
  w48, w96            core width (Part S banks w48 / w96, same recipe; own rocks)
Part S: d3 (depth 3, 64x64x64), hp (width 64, different certified-training hyperparameters); with w48, w96 above and
  round 7's base these are the 5 recipes.
Part P (secondary): 16 FairBot (round 7 bank rows 16s..) + 16 PrudentBot founders (pb bank rows 16s..), founders kept as
  frozen opponents (anchors, whole game), CooperateRock + netC weight 1 (pP-cr1) or 11 (pP-cr11, ~25% of fitness).
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--tasks", type=int, default=2)
ap.add_argument("--max_minutes", type=float, default=150)
ap.add_argument("--only", default="", help="comma list of run-name prefixes to include")
ap.add_argument("--fix", type=int, default=1, help="task 0 also runs src/bankfix8.py (hp2 + w48b banks, merge, gen-0 "
                "cross-recipe check); S-w48 / S-hp runs are forced into the last task, submitted after task 0")
ap.add_argument("--out", default=os.path.join(HERE, "srp.json"))
a = ap.parse_args()

ART = "$SILICO_EXPERIMENT_ARTIFACTS_DIR"
R7 = "/shared/artifacts/silico/experiments/_flat/exp_01m9jp40mzejsrypyv5jmyn53r"
FB7, RK7 = f"{R7}/bank/fb_bank.pt", f"{R7}/bank/code_rocks.pt"
common = ["--game", "base", "--start", "b", "--gens", "200", "--regime", "cert", "--refs_json",
          "results/r6_nets/slide33_refs.json", "--compat_every", "10", "--probe_every", "50", "--wandb", "1",
          "--wandb_project", "prisoner-exp-exp_01m9kangnhfh1r3qp45ch021ht", "--device", "cuda",
          "--max_minutes", str(a.max_minutes), "--init_seed_base", "7000"]
runs = []


def add(name, args, cost):
    runs.append({"name": name, "args": args, "cost": cost})


def fb(path=FB7, rocks=RK7):
    return ["--fb_bank", path, "--rock_bank", rocks]


add("R-base-s4", ["--seed", "4", "--fb_row0", "128"] + fb(), 1.0)
add("R-base-s5", ["--seed", "5", "--fb_row0", "0"] + fb(f"{ART}/bank/b64x_bank.pt"), 1.0)
for s in (0, 1, 2):
    S = ["--seed", str(s)]
    for sg in ("5e-4", "1.5e-3", "3e-3"):
        add(f"R-sig{sg}-s{s}", S + fb() + ["--sigma_mode", "fixed", "--sigma0", sg], 1.0)
    add(f"R-N64-s{s}", S + fb() + ["--N", "64", "--fb_unique", "16", "--fb_row0", str(32 * s)], 0.35)
    add(f"R-N256-s{s}", S + fb() + ["--N", "256"], 3.6)
    add(f"R-el0.25-s{s}", S + fb() + ["--elite", "0.25"], 1.0)
    add(f"R-el0.75-s{s}", S + fb() + ["--elite", "0.75"], 1.0)
    add(f"R-inv4x-s{s}", S + fb() + ["--n_sleeper", "16", "--n_forger", "8", "--n_fresh", "16"], 1.6)
    add(f"R-test-n4-s{s}", S + fb() + ["--regime", "test", "--n_sample", "4"], 0.6)
    add(f"R-test-n16-s{s}", S + fb() + ["--regime", "test", "--n_sample", "16"], 0.6)
    add(f"S-w48-s{s}", S + ["--arch", "48"] + fb(f"{ART}/bank/w48all_bank.pt", f"{ART}/bank/rocks_w48.pt"), 0.9)
    add(f"S-w96-s{s}", S + ["--arch", "96"] + fb(f"{ART}/bank/w96_bank.pt", f"{ART}/bank/rocks_w96.pt"), 1.6)
    add(f"S-d3-s{s}", S + ["--arch", "64x64x64"] + fb(f"{ART}/bank/d3_bank.pt", f"{ART}/bank/rocks_d3.pt"), 2.0)
    add(f"S-hp-s{s}", S + fb(f"{ART}/bank/hp2_bank.pt") + [], 1.0)
    for w in ("1", "11"):
        add(f"P-cr{w}-s{s}", S + fb() + ["--pb_bank", f"{ART}/bank/pb_bank.pt", "--pb_frac", "0.5", "--anchors", "frozen",
                                       "--anc_dom", "all", "--cr_weight", w], 1.6)
if a.only:
    pre = tuple(a.only.split(","))
    runs = [r for r in runs if r["name"].startswith(pre)]
tasks = [[] for _ in range(a.tasks)]
load = [0.0] * a.tasks
late = (lambda n: a.fix and n.startswith(("S-w48", "S-hp")))
if a.fix:
    runs.append({"name": "bankfix", "cmd": ["src/bankfix8.py", f"{ART}/bank", f"{ART}/xrec", R7], "cost": 1.5})
for r in sorted(runs, key=lambda r: (not late(r["name"]) and r["name"] != "bankfix", -r["cost"])):
    if r["name"] == "bankfix":
        t = 0
    elif late(r["name"]):
        t = a.tasks - 1
    else:
        t = min(range(a.tasks), key=lambda j: load[j])
    tasks[t].append(r["name"])
    load[t] += r["cost"]
cfg = {"root": f"{ART}/srp", "concurrency": max(len(t) for t in tasks), "threads": 2, "pre": [], "common": common,
       "runs": [({"name": r["name"], "cmd": r["cmd"]} if "cmd" in r else
                 {"name": r["name"], "args": r["args"] + (["--wandb_register", "0"])}) for r in
                sorted(runs, key=lambda r: (r["name"] != "bankfix", -r["cost"]))], "tasks": tasks, "post": [],
       "est_cost_units_per_task": [round(x, 1) for x in load]}
json.dump(cfg, open(a.out, "w"), indent=1)
print(f"wrote {a.out}: {len(runs)} runs, tasks {[len(t) for t in tasks]}, cost units {[round(x, 1) for x in load]}")
