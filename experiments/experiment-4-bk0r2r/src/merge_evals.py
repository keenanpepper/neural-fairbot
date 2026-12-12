"""Merge held-out evaluations of seed-disjoint populations of one condition (Stage 2 seeds 0-2 + top-up seeds 3-4).

Per-agent lists (length n_agents, in seed order) are concatenated; lists of other lengths (radii, eps, bot names, the
4x4 bot table) are kept from the first file after checking that they agree. Population-internal n x n matrices
(basic.cross_matrix, hclone.others) are dropped because cross-part pairs were never played; per-agent summaries of
them (p_same_seed_learners, p_other_seed_learners, cross_seed_mutual) are kept, so 'other seed' means another seed
of the same part (for the top-up part: the other top-up seed).
Usage: python src/merge_evals.py OUT.json A.json B.json [...]
"""
import json
import sys

DROP = {("basic", "cross_matrix"), ("hclone", "others")}


def merge(xs, ns, path):
    x0 = xs[0]
    if isinstance(x0, dict):
        out = {}
        for k in x0:
            if path and (path[-1], k) in DROP:
                continue
            if all(isinstance(x, dict) and k in x for x in xs):
                out[k] = merge([x[k] for x in xs], ns, path + (k,))
            else:
                out[k] = x0[k]
        return out
    if isinstance(x0, list) and all(isinstance(x, list) and len(x) == n for x, n in zip(xs, ns)) \
            and not (len(x0) and isinstance(x0[0], list) and len(x0[0]) == ns[0]):
        return [v for x in xs for v in x]
    if isinstance(x0, list) and len(x0) == ns[0] and len(x0) and isinstance(x0[0], list) and len(x0[0]) == ns[0]:
        return None  # n x n population-internal matrix
    for x in xs[1:]:
        if path[-1:] not in [("seeds",), ("n_agents",), ("eval_seconds",), ("probe_args",), ("loss_end",),
                             ("eval_seconds_merged",), ("probe_args_merged",), ("train_args",), ("ckpt",)] and x != x0:
            if not isinstance(x0, (int, float)) or abs(x - x0) > 1e-9:
                print("note: differing non-agent field", ".".join(path), str(x0)[:60], "vs", str(x)[:60])
    return x0


def main():
    out, files = sys.argv[1], sys.argv[2:]
    E = [json.load(open(f)) for f in files]
    ns = [e["n_agents"] for e in E]
    m = merge(E, ns, ())
    m["seeds"] = [s for e in E for s in e["seeds"]]
    m["n_agents"] = sum(ns)
    m["merged_from"] = [{"file": f, "seeds": e["seeds"], "n_agents": e["n_agents"]} for f, e in zip(files, E)]
    assert len(m["basic"]["p_exact"]) == m["n_agents"]
    json.dump(m, open(out, "w"))
    print("merged", files, "->", out, "seeds", m["seeds"], "n", m["n_agents"])


if __name__ == "__main__":
    main()
