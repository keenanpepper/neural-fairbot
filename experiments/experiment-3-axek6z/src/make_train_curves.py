"""Plot-ready training curves for Stage 2: in-training FTI metrics per seed, from merged history files.

Reads results/stage2/raw/history_<cfg>.jsonl (merged with src/merge_histories.py, per-seed keys retained) and writes
figures/train_curves/data.json. In-training metrics are measured on the training distribution (training-time walks,
co-trained forgers, training clones), so they are not held-out numbers.
Usage: python src/make_train_curves.py [--raw results/stage2/raw] [--out figures/train_curves/data.json] [--every 250]
"""
import argparse
import glob
import json
import os
import re

METRICS = [
    ("train_fti", "Blind near-copy defector vs preserving variant"),
    ("train_fti_tdef", "Targeted near-copy defector vs preserving variant"),
    ("train_fti_forger", "Co-trained forger vs preserving variant"),
    ("train_clone_fti", "Training clones: cooperative vs defector clone"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/stage2/raw")
    ap.add_argument("--out", default="figures/train_curves/data.json")
    ap.add_argument("--every", type=int, default=250)
    a = ap.parse_args()
    series = []
    for p in sorted(glob.glob(os.path.join(a.raw, "history_*.jsonl"))):
        cfg = os.path.basename(p)[len("history_"):-len(".jsonl")]
        if cfg.startswith("r2-"):
            continue
        rows = [json.loads(line) for line in open(p)]
        rows = [r for r in rows if r.get("step", 0) % a.every == 0]
        seeds = sorted({int(m.group(1)) for r in rows for k in r for m in [re.match(r"seed(\d+)/", k)] if m})
        for key, label in METRICS:
            if not any(f"train/{key}" in r for r in rows):
                continue
            series.append({
                "config": cfg, "metric": key, "metric_label": label,
                "step": [r["step"] for r in rows],
                "mean": [r.get(f"train/{key}") for r in rows],
                "per_seed": {str(s): [r.get(f"seed{s}/{key}") for r in rows] for s in seeds},
            })
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"source": a.raw, "every": a.every, "metrics": METRICS, "series": series}, open(a.out, "w"))
    print(f"[make_train_curves] {len(series)} series -> {a.out}")


if __name__ == "__main__":
    main()
