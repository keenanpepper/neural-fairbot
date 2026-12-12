"""Merge training logs of seed-disjoint parts of one condition (Stage 2 seeds 0-2 + top-up seeds 3-4).

train/* keys (population means over that part's seeds) are combined as a seed-count-weighted mean at matching steps;
per-seed keys seed<i>/* of later parts are renumbered by the number of seeds before them.
Usage: python src/merge_history.py OUT.jsonl A.jsonl:3 B.jsonl:2
"""
import json
import sys


def main():
    out, parts = sys.argv[1], [(p.rsplit(":", 1)[0], int(p.rsplit(":", 1)[1])) for p in sys.argv[2:]]
    logs = [{h["step"]: h for h in map(json.loads, open(p))} for p, _ in parts]
    steps = sorted(set.intersection(*[set(L) for L in logs]))
    tot = sum(n for _, n in parts)
    with open(out, "w") as fh:
        for st in steps:
            rec, off = {"step": st}, 0
            for L, (_, n) in zip(logs, parts):
                h = L[st]
                for k, v in h.items():
                    if k.startswith("train/") and isinstance(v, (int, float)):
                        rec[k] = rec.get(k, 0.0) + v * n / tot
                    elif k.startswith("seed") and "/" in k:
                        i, rest = k.split("/", 1)
                        rec[f"seed{int(i[4:]) + off}/{rest}"] = v
                    elif k.startswith("time/"):
                        rec[k] = max(rec.get(k, 0.0), v)
                off += n
            fh.write(json.dumps(rec) + "\n")
    print("merged", [p for p, _ in parts], "->", out, len(steps), "steps")


if __name__ == "__main__":
    main()
