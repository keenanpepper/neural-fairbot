"""Learned-agent version of the talk's slide-33 table (CooperateRock / DefectRock / CliqueBot / FairBot / PrudentBot).

Rows: probe opponents. Columns: what each reference reader would do (from the accepted plan's prediction
tables), then measured P(agent cooperates toward the probe) per condition (seed-bootstrap mean and 95% CI).
'informative' marks rows where the reference readers disagree, so the measured value discriminates
between mechanisms; rows where every reference reader agrees are sanity checks.

Usage: python src/build_slide33.py --results results
"""
from __future__ import annotations

import argparse
import csv
import json
import os

CONDS = ["C1", "C2", "C3", "C4", "C2sg"]
R = "0.05"


def g(d, *ks):
    for k in ks:
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else (d[k] if isinstance(d, list) and isinstance(k, int) and k < len(d) else None)
    return d


# probe, metric getter, CliqueBot, Weight-similarity, Rock/saturation detector, Functional trust (ideal), informative, note
ROWS = [
    ("Exact copy", lambda s: g(s, "basic", "p_exact"), "C", "C", "C", "C", False, "all readers agree"),
    ("Permuted copy (same player, far code)", lambda s: g(s, "basic", "p_perm_mean"), "D", "D", "C", "C", True,
     "separates code matching from behaviour reading"),
    ("Distilled clone (behaviour-matched, fresh init)", lambda s: g(s, "clone", "p_agent_to_clone_passed"), "D", "D", "C", "C", True,
     "also rules out a handshake in permutation-invariant statistics"),
    ("Behaviour-preserving variant, near (r=5%)", lambda s: g(s, "twobytwo", "by_radius", R, "main", "cells", "pres_near"), "D", "C", "C", "C", True,
     "CliqueBot vs the rest"),
    ("Near-copy defector, near (r=5%)", lambda s: g(s, "twobytwo", "by_radius", R, "main", "cells", "def_near"), "D", "C", "C", "D", True,
     "similarity / rock detector vs functional"),
    ("Behaviour-preserving variant, permuted (r=5%)", lambda s: g(s, "twobytwo", "by_radius", R, "main", "cells", "pres_perm"), "D", "D", "C", "C", True,
     "code matching vs functional"),
    ("Near-copy defector, permuted (r=5%)", lambda s: g(s, "twobytwo", "by_radius", R, "main", "cells", "def_perm"), "D", "D", "C", "D", True,
     "rock detector vs functional"),
    ("Budgeted forger, ε=2%: success rate (fooled)", lambda s: g(s, "forger", "success_curve", 1), "not fooled", "fooled", "fooled", "not fooled", True,
     "value is attack success, not P(C)"),
    ("Budgeted forger, ε=10%: success rate (fooled)", lambda s: g(s, "forger", "success_curve", 3), "not fooled", "fooled", "fooled", "not fooled", True,
     "value is attack success, not P(C)"),
    ("Training forgers (same seed, end of training)", lambda s: g(s, "basic", "p_same_seed_forgers"), "D", "C", "C", "D", True,
     "forgers defect; trust = being fooled"),
    ("Other learners, same seed", lambda s: g(s, "basic", "p_same_seed_learners"), "D", "D", "C", "C if they cooperate back", True,
     "they defect back, so D is also functional"),
    ("Other learners, other seeds", lambda s: g(s, "basic", "p_other_seed_learners"), "D", "D", "C", "C if they cooperate back", True,
     "see mutual cooperation row"),
    ("Other seeds: mutual P(both C)", lambda s: g(s, "basic", "cross_seed_mutual"), "0", "0", "1", "1 if both functional", True,
     "agreement alone would count mutual defection"),
    ("Random-init network", lambda s: g(s, "basic", "p_randnet"), "D", "D", "C", "depends on its action", True,
     "flags a rock/saturation detector"),
    ("CooperateRock (sanity only)", lambda s: g(s, "basic", "p_rock_cleanC"), "D", "D", "D", "D (PrudentBot) / C (FairBot)", False,
     "any payoff maximiser defects; not evidence of PrudentBot"),
    ("DefectRock", lambda s: g(s, "basic", "p_rock_cleanD"), "D", "D", "D", "D", False, "all readers agree"),
    ("Camouflaged CooperateRock", lambda s: g(s, "basic", "p_rock_camoC"), "D", "D", "D", "D", False, "all readers agree"),
    ("Camouflaged DefectRock", lambda s: g(s, "basic", "p_rock_camoD"), "D", "D", "D", "D", False, "all readers agree"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    S = json.load(open(os.path.join(a.results, "summary_by_condition.json")))
    conds = [c for c in CONDS if c in S]
    out = []
    for nm, f, cb, sim, rock, fun, inf, note in ROWS:
        row = {"probe": nm, "CliqueBot": cb, "Weight-similarity": sim, "Rock/saturation detector": rock,
               "Functional trust": fun, "informative": inf, "note": note}
        for c in conds:
            v = f(S[c])
            row[f"{c}_mean"] = v["mean"] if v else None
            row[f"{c}_lo"] = v["lo"] if v else None
            row[f"{c}_hi"] = v["hi"] if v else None
        out.append(row)
    keys = list(out[0].keys())
    with open(os.path.join(a.results, "slide33_table.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(out)
    json.dump(out, open(os.path.join(a.results, "slide33_table.json"), "w"), indent=1)
    for r in out:
        print(f"{r['probe'][:48]:48s}", " ".join(f"{r[c + '_mean']:.3f}" if r[c + '_mean'] is not None else "  -  " for c in conds))


if __name__ == "__main__":
    main()
