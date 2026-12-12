"""Merge final.pt files of runs that trained disjoint seed sets of one configuration into one run directory.

Seeds never interact during training (every partner of a learner comes from its own seed), so a configuration
trained as two jobs (e.g. seeds 0,1,2 and 3,4) is equivalent to one run for evaluation. Per-seed tensors are
concatenated along the seed axis in the order given; scalar metadata is taken from the first run, and the
per-part step counts and args are recorded.

Usage: python src/merge_runs.py OUT_DIR RUN_DIR [RUN_DIR ...]
Env CKPT (default final.pt) selects the file to merge in each part, e.g. CKPT=snap_s5000.pt for training snapshots
(which hold only L, Cc, Cd and metadata); the merged file keeps the same name.
"""
import os
import sys

import torch

SEED_MAJOR = ["L", "dV", "dD", "dT", "dF", "uV", "uD", "uT"]          # leading dims [S, NL, ...]
ROW_MAJOR = ["Cc", "Cd", "c_birth"]                                  # rows = (s*NL + i)*KC + k
TWO_BLOCK = ["c_ema", "c_pass"]                                      # [coop rows ; def rows]


def main():
    out, parts = sys.argv[1], sys.argv[2:]
    ck = os.environ.get("CKPT", "final.pt")
    sts = [torch.load(os.path.join(p, ck), map_location="cpu", weights_only=False) for p in parts]
    base = dict(sts[0])
    for st in sts[1:]:
        assert st["fmt"] == base["fmt"] and st["regime"] == base["regime"], "configs differ"
        assert not set(st["seeds"]) & set(base["seeds"]), "overlapping seeds"
    m = {"seeds": sum((list(st["seeds"]) for st in sts), [])}
    for k in SEED_MAJOR + ROW_MAJOR:
        if k in base:
            m[k] = torch.cat([st[k] for st in sts], 0)
    for k in TWO_BLOCK:
        if k in base:
            halves = [st[k].view(2, -1) for st in sts]
            m[k] = torch.cat([torch.cat([h[0] for h in halves]), torch.cat([h[1] for h in halves])])
    base.update(m)
    for k in ["optL", "optC", "gen", "refresh_log"]:
        base.pop(k, None)
    base["merged_from"] = [{"dir": p, "seeds": st["seeds"], "step": st["step"]} for p, st in zip(parts, sts)]
    base["step"] = min(st["step"] for st in sts)
    os.makedirs(out, exist_ok=True)
    torch.save(base, os.path.join(out, ck))
    print(f"[merge] {parts} -> {out}: seeds {base['seeds']}, L {tuple(base['L'].shape)}, step {base['step']}")


if __name__ == "__main__":
    main()
