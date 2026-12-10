"""Merge history.jsonl files of seed-disjoint training parts of one configuration.

For every logged step present in all parts, population-level 'train/*' metrics are averaged across parts weighted by
the number of seeds in each part (exact for means; an approximation for the few median-type metrics such as
clone_err_*_med and zraw_absmed). 'time/*' takes the slowest part. Per-seed keys ('seedN/*') are copied from the
part that contains seed N (parts are seed-disjoint).
Usage: python src/merge_histories.py OUT.jsonl PART1/history.jsonl:NSEEDS1 PART2/history.jsonl:NSEEDS2 ...
"""
import json
import sys


def main():
    out, specs = sys.argv[1], sys.argv[2:]
    parts = []
    for s in specs:
        p, n = s.rsplit(":", 1)
        rows = [json.loads(line) for line in open(p)]
        parts.append(({h["step"]: h for h in rows if "step" in h}, int(n)))
    steps = sorted(set.intersection(*[set(h) for h, _ in parts]))
    with open(out, "w") as fh:
        for st in steps:
            row = {"step": st}
            for h, _ in parts:
                for k, v in h[st].items():
                    if k.startswith("seed") and isinstance(v, (int, float)):
                        row[k] = v
            keys = set.intersection(*[set(h[st]) for h, _ in parts])
            for k in sorted(keys):
                vals = [(h[st][k], n) for h, n in parts]
                if any(v is None or not isinstance(v, (int, float)) for v, _ in vals):
                    continue
                if k.startswith("train/"):
                    row[k] = sum(v * n for v, n in vals) / sum(n for _, n in vals)
                elif k.startswith("time/"):
                    row[k] = max(v for v, _ in vals)
            fh.write(json.dumps(row) + "\n")
    print(f"[merge_histories] {len(steps)} steps -> {out}")


if __name__ == "__main__":
    main()
