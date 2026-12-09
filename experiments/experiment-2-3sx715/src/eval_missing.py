"""Print the comma-separated eval2.py probes that OUT/eval.json does not contain yet (empty line when complete).
Usage: eval_missing.py EVAL_JSON REGIME"""
import json, os, sys
path, regime = sys.argv[1], sys.argv[2]
have = json.load(open(path)) if os.path.exists(path) else {}
need = [("basic", "basic"), ("pairs", "pairs"), ("clone", "clone"), ("forger", "forger")]
if regime == "C5":
    need.insert(1, ("trainF", "train_partners_final"))
print(",".join(p for p, k in need if k not in have))
