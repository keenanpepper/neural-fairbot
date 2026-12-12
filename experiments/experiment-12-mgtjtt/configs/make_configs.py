#!/usr/bin/env python3
"""Write configs/pilot.json and configs/main.json for src/launch11.py (round 11)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R9 = "/shared/artifacts/silico/experiments/_flat/exp_01m9kv5z4xfc28ssxkdpcnc8tt"
EID = "exp_01m9mtq09tfzprzaxg4ymgtjtt"

COMMON = ["--game", "grow", "--gx", "4", "--gy", "8", "--arch", "96", "--start", "market",
          "--market", f"{R9}/stage1/market_s{{seed}}.pt", "--r9_final", f"{R9}/market/M-cert-s{{seed}}/final.pt",
          "--sel", "1", "--N", "128", "--R", "32", "--M", "64", "--elite", "0.5", "--n_fresh", "4", "--n_sleeper", "4",
          "--n_forger", "2", "--n_flip", "4", "--flip_p", "0.05", "--trig", "4", "--trig_pool", "new",
          "--anchors", "frozen", "--anc_dom", "old", "--anc_n", "32", "--n_sample", "8", "--compat_every", "5",
          "--probe_every", "50", "--snap_every", "0", "--cf_every", "10", "--pop_every", "10",
          "--wandb_project", f"prisoner-exp-{EID}", "--device", "cuda"]

COND = {
    "C1": ["--regime", "test", "--gene", "choice", "--fade", "50,100", "--test_pool", "all", "--sleeper_on", "0"],
    "C2": ["--regime", "test", "--gene", "choice", "--fade", "none", "--test_pool", "all", "--sleeper_on", "0"],
    "C3": ["--regime", "cert", "--gene", "proof", "--fade", "50,100", "--test_pool", "all", "--sleeper_on", "0"],
    "C1sd": ["--regime", "test", "--gene", "choice", "--fade", "50,100", "--test_pool", "all", "--sleeper_on", "0",
             "--dr_mode", "proof"],
    "C4": ["--regime", "testold", "--gene", "choice", "--fade", "50,100", "--test_pool", "old"],
}


def run(name, cond, seed, gens, extra=(), after=None):
    r = {"name": name, "args": COND[cond] + ["--seed", str(seed), "--gens", str(gens)] + list(extra)}
    if after:
        r["after"] = after
    return r


def main():
    # pilot (seed 0): timing at concurrency 4, branch + exact-resume + lambda-override smoke tests
    P = "$SILICO_EXPERIMENT_ARTIFACTS_DIR/pilot11"
    pilot = {"root": P, "concurrency": 4, "threads": 2, "common": COMMON + ["--wandb", "0"], "runs": [
        run("P-C1-s0", "C1", 0, 30),
        run("P-C2-s0", "C2", 0, 30),
        run("P-C3-s0", "C3", 0, 30),
        run("P-C4pre-s0", "C4", 0, 20, ["--sleeper_on", "20"]),
        run("P-C1sd-s0", "C1sd", 0, 10),
        run("P-C4a-s0", "C4", 0, 26, ["--sleeper_on", "20", "--resume_pop", f"{P}/P-C4pre-s0/pop_g020.pt"],
            after="P-C4pre-s0"),
        run("P-C4b-s0", "C4", 0, 26, ["--sleeper_on", "100000", "--resume_pop", f"{P}/P-C4pre-s0/pop_g020.pt"],
            after="P-C4pre-s0"),
        run("P-C1r-s0", "C1", 0, 20, ["--resume_pop", f"{P}/P-C1-s0/pop_g010.pt"], after="P-C1-s0"),
        run("P-lam-s0", "C1", 0, 32, ["--lam_const", "1.0", "--resume_pop", f"{P}/P-C1-s0/pop_g030.pt"],
            after="P-C1-s0"),
    ]}
    # determinism re-check after enabling deterministic algorithms: continuous vs resumed from gen 2
    det = {"root": P, "concurrency": 2, "threads": 2, "common": COMMON + ["--wandb", "0"], "runs": [
        run("D-C1-s0", "C1", 0, 6, ["--pop_every", "2"]),
        run("D-C1r-s0", "C1", 0, 6, ["--pop_every", "2", "--resume_pop", f"{P}/D-C1-s0/pop_g002.pt"], after="D-C1-s0"),
    ]}
    json.dump(det, open(os.path.join(HERE, "det.json"), "w"), indent=1)
    json.dump(pilot, open(os.path.join(HERE, "pilot.json"), "w"), indent=1)

    M = "$SILICO_EXPERIMENT_ARTIFACTS_DIR/market11"
    runs, tasks = [], [[], [], [], [], [], []]
    for s in range(3):
        for j, c in enumerate(("C1", "C2", "C3")):
            reg = ["--wandb_register", "1"] if (c == "C1" and s == 0) else []
            runs.append(run(f"{c}-s{s}", c, s, 250, reg))
            tasks[j].append(f"{c}-s{s}")
        runs.append(run(f"C4pre-s{s}", "C4", s, 150, ["--sleeper_on", "150"]))
        runs.append(run(f"C4a-s{s}", "C4", s, 250, ["--sleeper_on", "150", "--resume_pop", f"{M}/C4pre-s{s}/pop_g150.pt"],
                        after=f"C4pre-s{s}"))
        runs.append(run(f"C4b-s{s}", "C4", s, 250, ["--sleeper_on", "100000", "--resume_pop",
                                                     f"{M}/C4pre-s{s}/pop_g150.pt"], after=f"C4pre-s{s}"))
        tasks[4 if s < 2 else 5] += [f"C4pre-s{s}", f"C4a-s{s}", f"C4b-s{s}"]
        runs.append(run(f"C1sd-s{s}", "C1sd", s, 250))
        tasks[3].append(f"C1sd-s{s}")
    main_ = {"root": M, "concurrency": 6, "threads": 2, "common": COMMON + ["--wandb", "1"], "runs": runs,
             "tasks": tasks}
    json.dump(main_, open(os.path.join(HERE, "main.json"), "w"), indent=1)
    print("wrote pilot.json, main.json")


if __name__ == "__main__":
    main()
