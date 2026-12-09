"""Logit-saturation diagnostic: all learner-pair logits z = reader(A_i) reading code(A_j) for a train2 checkpoint.

Usage: python src/logit_check.py OUT.json NAME=path/to/ckpt_or_final.pt [NAME=...]
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from formats import Format  # noqa: E402

out = {}
for arg in sys.argv[2:]:
    name, path = arg.split("=", 1)
    st = torch.load(path, map_location="cpu", weights_only=False)
    fmt = Format(st["fmt"]["kind"])
    L = st["L"]
    S, NL, P = L.shape
    A = L.reshape(-1, P)
    n = A.shape[0]
    with torch.no_grad():
        z = fmt.logits_nograd(A.repeat_interleave(n, 0), A.repeat(n, 1), bs=64).view(n, n)
    off = z[~torch.eye(n, dtype=torch.bool)]
    pa = torch.sigmoid(off)
    q = torch.quantile(off.abs(), torch.tensor([0.1, 0.5, 0.9, 0.99]))
    rec = {"step": int(st["step"]), "fmt": st["fmt"]["kind"], "n_learners": n, "n_pairs": int(off.numel()),
           "self_logits": [float(x) for x in z.diag()],
           "abs_logit_q10": float(q[0]), "abs_logit_median": float(q[1]), "abs_logit_q90": float(q[2]),
           "abs_logit_q99": float(q[3]), "abs_logit_max": float(off.abs().max()),
           "frac_abs_logit_gt10": float((off.abs() > 10).float().mean()),
           "frac_abs_logit_gt15": float((off.abs() > 15).float().mean()),
           "median_p1mp": float((pa * (1 - pa)).median()),
           "frac_p1mp_exactly0": float(((pa * (1 - pa)) == 0).float().mean())}
    out[name] = rec
    print(name, {k: v for k, v in rec.items() if k != "self_logits"})
json.dump(out, open(sys.argv[1], "w"), indent=1)
