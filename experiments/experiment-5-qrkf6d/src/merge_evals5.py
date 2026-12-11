"""Merge seed-disjoint round-5 evaluations of one condition (round-4 merge_evals.merge for per-agent lists) and
aggregate the non-per-agent round-5 records across parts: soundness tallies (counts summed, maxima maxed) and fpconv
family statistics (pairs/fallbacks/violations summed, maxima maxed, means pair-weighted).
Usage: python src/merge_evals5.py OUT.json A.json B.json [...]"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from merge_evals import merge  # noqa: E402

SUM = {"pairs", "directed_checks", "viol_sq", "viol_plan", "fallback", "iters_sum", "pos_bound_checks", "seconds"}
MAX = {"max_excess_sq", "iters_max", "res_max_converged", "iters_p99"}


def agg_tally(ts):
    out = {}
    for k in ts[0]:
        vals = [t.get(k) for t in ts if t.get(k) is not None]
        if k in SUM:
            out[k] = sum(vals)
        elif k in MAX:
            out[k] = max(vals) if vals else None
        elif k in ("iters_mean", "frac_bound_pos"):
            w = [t["pairs"] for t in ts if t.get(k) is not None]
            out[k] = sum(v * x for v, x in zip(vals, w)) / max(sum(w), 1)
        else:
            out[k] = vals[0] if vals else None
    return out


def main():
    out, files = sys.argv[1], sys.argv[2:]
    E = [json.load(open(f)) for f in files]
    ns = [e["n_agents"] for e in E]
    m = merge(E, ns, ())
    m["seeds"] = [s for e in E for s in e["seeds"]]
    m["n_agents"] = sum(ns)
    m["merged_from"] = [{"file": os.path.basename(f), "seeds": e["seeds"], "n_agents": e["n_agents"]}
                        for f, e in zip(files, E)]
    if all(e.get("soundness") for e in E):
        m["soundness"] = {p: agg_tally([e["soundness"][p] for e in E if p in e["soundness"]]) for p in E[0]["soundness"]}
    if all(isinstance(e.get("fpconv"), dict) and "learners" in e["fpconv"] for e in E):
        fc = {fam: agg_tally([e["fpconv"][fam] for e in E]) for fam in E[0]["fpconv"] if fam != "self"}
        fc["self"] = {k: [v for e in E for v in e["fpconv"]["self"][k]] for k in E[0]["fpconv"]["self"]}
        m["fpconv"] = fc
    assert len(m["basic"]["p_exact"]) == m["n_agents"]
    json.dump(m, open(out, "w"))
    print("merged", [os.path.basename(f) for f in files], "->", out, "seeds", m["seeds"], "n", m["n_agents"])


if __name__ == "__main__":
    main()
