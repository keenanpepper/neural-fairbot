"""Dry run of summarize8 + analyze8 part C on pilot histories (seed 3 copied as fake s0/s1/s2) to test the code path."""
import json
import os
import shutil
import subprocess
import sys

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAKE = os.path.join(EXP, "scratch", "fake")
shutil.rmtree(FAKE, ignore_errors=True)
mp = {"cap": "cap-k10", "capsel": "capsel-k10", "capsur": "capsur-k10", "all3": "all3-k10", "paysel": "paysel",
      "payopen": "payopen", "capsel-test": "capsel-k10-test", "capsel-testold": "capsel-k10-testold",
      "capsel-reg": "capsel-k10-reg", "paysel-reg": "paysel-reg"}
for c, p in mp.items():
    for s in (0, 1, 2):
        d = os.path.join(FAKE, "mainC", f"C-{c}-s{s}")
        os.makedirs(d)
        shutil.copy(os.path.join(EXP, "results/pilot/hist", p + ".jsonl"), os.path.join(d, "history.jsonl"))
res = os.path.join(FAKE, "results")
os.makedirs(os.path.join(res, "summary"))
subprocess.run([sys.executable, os.path.join(EXP, "src/summarize8.py"), os.path.join(res, "summary/summary_C.json"),
                os.path.join(FAKE, "mainC")], check=True)
sys.path.insert(0, os.path.join(EXP, "src"))
import analyze8  # noqa: E402

analyze8.RES = res
analyze8.OUT = os.path.join(res, "analysis")
analyze8.main()
a = json.load(open(os.path.join(res, "analysis/analysis8.json")))
print(json.dumps(a["part_C"]["C1"], indent=1)[:3000])
print(json.dumps(a["part_C"]["C2"], indent=1)[:1500])
print(a["part_C"]["C3"])
for c, m in a["part_C"]["conditions"].items():
    print(c, m["gen_old_cert_residents_zero"], m["cap_new_gain"]["mean"])
