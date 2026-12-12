"""Round-8 pilot configs for launch8.py.
pilotC.json  Part C pilot: 15 runs x 100 generations, seed 3 (start = round 7's pilot population sel-cert-b-s3, which is
             not used in any main run), grid over task steps x task lr per generation, the sampled-testing and
             per-region-certificate variants. Pre-step: grow-game rocks.
banks.json   Part S / R / P banks (bank8.py, one process per recipe) and the generation-0 cross-recipe check (xrec8.py)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ART = "$SILICO_EXPERIMENT_ARTIFACTS_DIR"
R7 = "/shared/artifacts/silico/experiments/_flat/exp_01m9jp40mzejsrypyv5jmyn53r"
WB = ["--wandb", "1", "--wandb_project", "prisoner-exp-exp_01m9kangnhfh1r3qp45ch021ht", "--device", "cuda"]
C = ["--game", "grow", "--gx", "4", "--gy", "8", "--start", "pop", "--start_pop", f"{R7}/pilot/sel-cert-b-s3/final.pt",
     "--trig_pool", "new", "--seed", "3", "--gens", "100", "--rock_bank", f"{ART}/bank/grow_rocks_4x8.pt",
     "--max_minutes", "80", "--probe_every", "50"] + WB
ANC = ["--anchors", "frozen", "--anc_dom", "old"]


def task(k, lr):
    return ["--task_steps", str(k), "--task_lr", lr]


runs = {
    "cap-k10": ["--sel", "0"] + task(10, "1e-3"),
    "cap-k1": ["--sel", "0"] + task(1, "1e-4"),
    "capsel-k10": ["--sel", "1"] + task(10, "1e-3") + ANC,
    "capsel-k2": ["--sel", "1"] + task(2, "3e-4") + ANC,
    "capsel-k1": ["--sel", "1"] + task(1, "1e-4") + ANC,
    "capsur-k10": ["--sel", "0", "--grad", "sur", "--gchunk", "256"] + task(10, "1e-3"),
    "capsur-k1": ["--sel", "0", "--grad", "sur", "--gchunk", "256"] + task(1, "1e-4"),
    "all3-k10": ["--sel", "1", "--grad", "sur", "--gchunk", "256"] + task(10, "1e-3") + ANC,
    "all3-k1": ["--sel", "1", "--grad", "sur", "--gchunk", "256"] + task(1, "1e-4") + ANC,
    "paysel": ["--sel", "1"] + ANC,
    "payopen": ["--sel", "0", "--grad", "open", "--gchunk", "256"],
    "capsel-k10-testold": ["--sel", "1", "--regime", "testold"] + task(10, "1e-3") + ANC,
    "capsel-k10-test": ["--sel", "1", "--regime", "test"] + task(10, "1e-3") + ANC,
    "capsel-k10-reg": ["--sel", "1", "--regime", "cert_region"] + task(10, "1e-3") + ANC,
    "paysel-reg": ["--sel", "1", "--regime", "cert_region"] + ANC,
}
order = ["all3-k10", "all3-k1", "capsur-k10", "capsur-k1"] + [k for k in runs if not k.startswith(("all3", "capsur"))]
spec = {"root": f"{ART}/pilot", "concurrency": len(runs), "threads": 2,
        "pre": [["src/bank8.py", "--recipe", "grow_rocks", "--out", f"{ART}/bank", "--gx", "4", "--gy", "8"]],
        "common": C, "runs": [{"name": n, "args": runs[n] + (["--wandb_register", "1"] if i == 0 else [])}
                               for i, n in enumerate(order)], "post": []}
json.dump(spec, open(os.path.join(HERE, "pilotC.json"), "w"), indent=1)

recipes = ["pb", "d3", "w96", "w48", "hp", "b64x"]
sets = [f"base-r7a=64:{R7}/bank/fb_bank.pt:0-32", f"base-r7b=64:{R7}/bank/fb_bank.pt:32-64"]
for r, arch in (("w48", "48"), ("w96", "96"), ("d3", "64x64x64"), ("hp", "64"), ("b64x", "64")):
    sets += [f"{r}-a={arch}:{ART}/bank/{r}_bank.pt:0-32", f"{r}-b={arch}:{ART}/bank/{r}_bank.pt:32-64"]
sets += [f"pb-a=64:{ART}/bank/pb_bank.pt:0-16"]
xr = ["src/xrec8.py", "--out", f"{ART}/xrec", "--name", "gen0_banks", "--max_n", "32", "--M", "32"]
for s in sets:
    xr += ["--set", s]
banks = {"root": f"{ART}/bank_logs", "concurrency": len(recipes), "threads": 2, "pre": [], "common": [],
         "runs": [{"name": r, "cmd": ["src/bank8.py", "--recipe", r, "--out", f"{ART}/bank", "--n",
                                       "192" if r == "pb" else ("96" if r == "b64x" else "160")]} for r in recipes],
         "post": [xr]}
json.dump(banks, open(os.path.join(HERE, "banks.json"), "w"), indent=1)
print("wrote pilotC.json (%d runs) and banks.json (%d recipes)" % (len(runs), len(recipes)))
