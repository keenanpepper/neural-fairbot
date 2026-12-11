"""Config diff: round-5 Stage 2 FP-cert training arguments vs round-4 Stage 2 V-cert (from the round-4 eval.json
train_args, which are the arguments saved in the round-4 final.pt). Writes results/config_diff_stage2.json.
Usage: python src/config_diff.py"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "r3"))
import train5  # noqa: E402

R4 = "/srv/silico-state/_shared/silico/experiments/exp_01m9hhap0mety85j5g2ybk0r2r/worktree/experiments/experiment-4-bk0r2r/results/stage2/raw/parts"
IGNORE = {"out", "tag", "seeds"}            # run bookkeeping (seeds split 0-2 / 3-4 exactly as round 4)
out = {}
for part, seeds, name in [("s012", "0,1,2", "stage2"), ("s34", "3,4", "stage2_top")]:
    r4 = json.load(open(f"{R4}/eval_Vcert_{part}.json"))["train_args"]
    r5 = vars(train5.get_args(["--mode", "cert", "--ground", "fp", "--seeds", seeds, "--steps", "10000", "--keep_every",
                               "2500", "--out", f"$SILICO_EXPERIMENT_ARTIFACTS_DIR/{name}/FPcert", f"--tag=-{name}"]))
    keys = sorted(set(r4) | set(r5))
    diff = {k: {"round4": r4.get(k, "<absent>"), "round5": r5.get(k, "<absent>")} for k in keys
            if k not in IGNORE and r4.get(k, "<absent>") != r5.get(k, "<absent>")}
    same = sorted(k for k in keys if k not in IGNORE and r4.get(k) == r5.get(k))
    out[part] = {"differences": diff, "identical": same, "seeds_round4": r4["seeds"], "seeds_round5": r5["seeds"]}
out["not_in_args"] = {
    "grounding": "round 4: optimistic g = [+8, -8]; round 5: greatest fixed point (agent5.World5, eps 1e-4, K_max 30)",
    "a_me_constraint": "round 4: none (all trained agents ended with a_me in [1.148, 2.168]); round 5: forward pass uses "
                       "max(a_me, 0) for every code, learners projected to a_me >= 0 after each Adam step",
    "init": "identical: learners init with generator seed 4000 + s (paired per seed); training generator seed "
            "77000 + 100*mode + first seed, same as round 4",
    "code": "train5.py is train4.py with the marked R5 edits only (diff: src/train4.py vs src/train5.py)"}
json.dump(out, open(os.path.join(HERE, "..", "results", "config_diff_stage2.json"), "w"), indent=1)
for p in ("s012", "s34"):
    print(p, "differences:", json.dumps(out[p]["differences"]))
    print(p, "identical:", ", ".join(out[p]["identical"]))
