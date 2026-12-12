"""Print the comma-separated eval3.py probes that EVAL_JSON does not contain yet (empty line when complete)."""
import json, os, sys
path = sys.argv[1]
have = json.load(open(path)) if os.path.exists(path) else {}
need = [("basic", "basic"), ("trainP", "train_partners_final"), ("walks", "walks"), ("hclone", "hclone"), ("forger", "forger")]
print(",".join(p for p, k in need if k not in have))
