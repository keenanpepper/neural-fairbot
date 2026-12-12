"""Pilot training curves, round 5 (fixed-point grounding) vs round 4 (optimistic / random grounding).
Usage: python src/pilot_compare.py OUT.csv name=path/history.jsonl [name=path ...]
Writes long-format rows (run, step, metric, value) for cross-learner cooperation, mutual cooperation, a_me, Omax and
opaque share, logged every 50 steps by train4/train5 (2 seeds x 8 learners, seed-averaged)."""
import csv
import json
import sys

KEYS = ["train/cross_coop", "train/cross_mutual", "train/a_me", "train/Omax", "train/opaque_share",
        "train/learner_payoff", "train/forger_success"]
out = sys.argv[1]
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["run", "step", "metric", "value"])
    for spec in sys.argv[2:]:
        name, path = spec.split("=", 1)
        for line in open(path):
            r = json.loads(line)
            for k in KEYS:
                if k in r:
                    w.writerow([name, r["step"], k.split("/")[-1], f"{r[k]:.6g}"])
print("wrote", out)
