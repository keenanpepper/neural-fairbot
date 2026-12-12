#!/usr/bin/env python3
"""Generate configs/market.json (Stage 2: 3 regimes x 3 seeds, 200 generations) and configs/pilot.json (seed-0 market,
50 generations, W-cert and W-test-old, different evolution RNG via the run name). Run: python3 configs/make_market.py"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
EID = "exp_01m9kv5z4xfc28ssxkdpcnc8tt"
COMMON = ["--game", "grow", "--gx", "4", "--gy", "8", "--arch", "96", "--start", "market",
          "--market", "$SILICO_EXPERIMENT_ARTIFACTS_DIR/stage1/market_s{seed}.pt",
          "--sel", "1", "--N", "128", "--R", "32", "--M", "64", "--elite", "0.5",
          "--n_fresh", "4", "--n_sleeper", "4", "--n_forger", "2", "--trig", "4", "--trig_pool", "new",
          "--anchors", "frozen", "--anc_dom", "old", "--anc_n", "32", "--n_sample", "8",
          "--compat_every", "10", "--probe_every", "50", "--snap_every", "50",
          "--wandb", "1", "--wandb_project", f"prisoner-exp-{EID}", "--device", "cuda"]
REG = ("cert", "testold", "test")


def spec(root, runs, tasks, gens, maxmin, conc):
    return dict(root=root, concurrency=conc, threads=2, pre=[], common=COMMON + ["--gens", str(gens), "--max_minutes", str(maxmin)],
                runs=runs, tasks=tasks, post=[])


runs = []
for r in REG:
    for s in (0, 1, 2):
        args = ["--regime", r, "--seed", str(s)]
        if r == "cert" and s == 0:
            args += ["--wandb_register", "1"]
        runs.append(dict(name=f"M-{r}-s{s}", args=args))
tasks = [["M-cert-s0", "M-cert-s1", "M-testold-s0", "M-test-s0", "M-testold-s2"],
         ["M-cert-s2", "M-testold-s1", "M-test-s1", "M-test-s2"]]
json.dump(spec("$SILICO_EXPERIMENT_ARTIFACTS_DIR/market", runs, tasks, 200, 200.0, 5),
          open(os.path.join(HERE, "market.json"), "w"), indent=1)
pruns = [dict(name=f"P-{r}-s0", args=["--regime", r, "--seed", "0", "--wandb", "0"]) for r in ("cert", "testold")]
json.dump(spec("$SILICO_EXPERIMENT_ARTIFACTS_DIR/pilot", pruns, [[p["name"] for p in pruns]], 50, 40.0, 2),
          open(os.path.join(HERE, "pilot.json"), "w"), indent=1)
print("wrote market.json (9 runs, 2 tasks) and pilot.json (2 runs)")
