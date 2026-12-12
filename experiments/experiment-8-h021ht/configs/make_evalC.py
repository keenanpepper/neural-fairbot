"""Round-8 evaluation of the Part C main populations -> configs/evalC.json (launch8.py "cmd" entries, one GPU).

eval8c per condition (3 seeds; residents = top half by fitness for selection runs, all agents otherwise, up to 48):
copy certification (whole / old), capability old / new, cross-seed certified cooperation (whole and old region),
founders compatibility (old region, which side fails, s_DR zeroed, round 7 bank founders), d and F(8)(d), clamp
distance of up to 12 certified residents per run. summarize8: compact history summaries of mainC and pilot runs.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ART = "$SILICO_EXPERIMENT_ARTIFACTS_DIR"
R7 = "/shared/artifacts/silico/experiments/_flat/exp_01m9jp40mzejsrypyv5jmyn53r"
conds = ["cap", "capsel", "capsur", "all3", "paysel", "payopen", "capsel-test", "capsel-testold", "capsel-reg",
         "paysel-reg", "capcert-sel"]
bins = [["all3", "capsur", "cap"], ["capsel", "capsel-test", "capsel-testold"], ["paysel", "paysel-reg", "payopen"],
        ["capsel-reg", "capcert-sel"]]
assert sorted(sum(bins, [])) == sorted(conds)
runs = []
for i, b in enumerate(bins):
    cmd = ["src/eval8c.py", "--out", f"{ART}/eval_c", "--name", f"eval_c_{i}", "--clamp_n", "12",
           "--r7_bank", f"{R7}/bank/fb_bank.pt"]
    for c in b:
        cmd += ["--group", f"{c}={ART}/mainC:" + ",".join(f"C-{c}-s{s}" for s in (0, 1, 2))]
    runs.append({"name": f"eval_c_{i}", "cmd": cmd})
runs.append({"name": "summ_c", "cmd": ["src/summarize8.py", f"{ART}/summary/summary_C.json", f"{ART}/mainC",
                                       f"{ART}/pilot"]})
spec = {"root": f"{ART}/eval_c_logs", "concurrency": len(runs), "threads": 2, "pre": [], "common": [], "runs": runs,
        "post": []}
json.dump(spec, open(os.path.join(HERE, "evalC.json"), "w"), indent=1)
print(f"wrote evalC.json: {len(runs)} processes")
