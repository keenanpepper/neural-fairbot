"""(round 8, exploratory) CPU feasibility probe src/feas9.py -> configs/feas9.json (launch8.py "cmd" entries, CPU job).

(a) certificate-filtered task steps: loss two / cert on round 7 anc-s0 residents, loss two on round 7 bank FairBots.
(b) grow by 32 first-layer units with zero outgoing weights: init rand / gated x train new / all (loss two), plus
    gated-new with the certified loss.
(c) diagnosis of the first certificate-breaking plain step, Adam and SGD (lr 1e-3), residents and bank FairBots.
Outputs: $SILICO_EXPERIMENT_ARTIFACTS_DIR/feas9/<name>.json, logs in $SILICO_EXPERIMENT_ARTIFACTS_DIR/feas9_logs/.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ART = "$SILICO_EXPERIMENT_ARTIFACTS_DIR"
R7 = "/shared/artifacts/silico/experiments/_flat/exp_01m9jp40mzejsrypyv5jmyn53r"
COMMON = ["--r7_res", f"{R7}/abl/sel-cert-b-anc-s0/final.pt", "--r7_bank", f"{R7}/bank/fb_bank.pt",
          "--out_dir", f"{ART}/feas9", "--threads", "2"]
STEPS = ["--steps", "2000"]
runs = {
    "a_two_res": ["filt", "--loss", "two", "--src", "res"] + STEPS,
    "a_cert_res": ["filt", "--loss", "cert", "--src", "res"] + STEPS,
    "a_two_bank": ["filt", "--loss", "two", "--src", "bank"] + STEPS,
    "b_rand_new": ["grow", "--init", "rand", "--train", "new"] + STEPS,
    "b_rand_all": ["grow", "--init", "rand", "--train", "all"] + STEPS,
    "b_gated_new": ["grow", "--init", "gated", "--train", "new"] + STEPS,
    "b_gated_all": ["grow", "--init", "gated", "--train", "all"] + STEPS,
    "b_gated_new_cert": ["grow", "--init", "gated", "--train", "new", "--loss", "cert"] + STEPS,
    "c_diag_adam": ["diag", "--opt", "adam"],
    "c_diag_sgd": ["diag", "--opt", "sgd"],
}
spec = {"root": f"{ART}/feas9_logs", "concurrency": len(runs), "threads": 2, "pre": [], "common": [],
        "runs": [{"name": k, "cmd": ["src/feas9.py", v[0], k] + v[1:] + COMMON} for k, v in runs.items()], "post": []}
json.dump(spec, open(os.path.join(HERE, "feas9.json"), "w"), indent=1)
print(f"wrote feas9.json: {len(runs)} processes")
