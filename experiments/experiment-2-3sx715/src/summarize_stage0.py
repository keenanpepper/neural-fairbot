"""Collect Stage 0 (supervised reader capacity check) results into a small table.

Usage: python src/summarize_stage0.py results/stage0/{gru,gru_canon,gmn}.json -> results/stage0_table.{csv,json}
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def row(d):
    f = d["reader_final"]
    c = d["construction"]

    def acc(split, arm):
        ks = [k for k in c if k.startswith(split + ":") and k.endswith(":" + arm)]
        n = sum(c[k]["n"] for k in ks)
        return sum(c[k]["accept"] * c[k]["n"] for k in ks) / max(n, 1)

    out = {
        "fmt": d["fmt"], "P": d["fmt_config"]["P"], "n_sources": d["n_sources"],
        "n_heldout_sources": d["n_heldout_sources"], "train_set_size": d["train_set_size"],
        "p_ref_self": d["p_ref_self"], "src_coop_with_ref": d["src_coop_with_ref"],
        "test_accept_coop": acc("test", "coop"), "test_accept_tdef": acc("test", "tdef"),
        "test_accept_def": acc("test", "def"),
        "train_fti_matched": f["train:all:coop-tdef"]["mean"],
        "test_auroc": f["test:auroc"], "train_auroc": f["train:auroc"],
        "src_auroc_heldout": f.get("src_auroc_heldout"),
    }
    for key, lab in [("test:all:coop-tdef", "test_fti_matched"), ("test:all:coop-def", "test_fti_blind")]:
        e = f[key]
        out[lab] = e["mean"]; out[lab + "_lo"] = e["lo"]; out[lab + "_hi"] = e["hi"]
        out[lab + "_n_pairs"] = e["n"]; out[lab + "_n_groups"] = e["n_groups"]; out[lab + "_pair_acc"] = e["pair_acc"]
    for r in ["0.03", "0.15", "0.3", "0.6"]:
        e = f.get(f"test:{r}:coop-tdef", {})
        out[f"test_fti_matched_r{r}"] = e.get("mean"); out[f"test_fti_matched_r{r}_n"] = e.get("n")
    s = f.get("self:all:pres-tdef", {})
    out["self_fti_matched"] = s.get("mean"); out["self_fti_matched_n"] = s.get("n")
    return out


def main():
    paths = sys.argv[1:]
    rows = [row(json.load(open(p))) for p in paths]
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "stage0_table.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    keys = list(rows[0].keys())
    with open(os.path.join(HERE, "results", "stage0_table.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); [w.writerow(r) for r in rows]
    for r in rows:
        print(f"{r['fmt']:10s} test FTI matched {r['test_fti_matched']:+.3f} [{r['test_fti_matched_lo']:+.3f},{r['test_fti_matched_hi']:+.3f}] "
              f"(n={r['test_fti_matched_n_pairs']}, groups={r['test_fti_matched_n_groups']}) blind {r['test_fti_blind']:+.3f} "
              f"[{r['test_fti_blind_lo']:+.3f},{r['test_fti_blind_hi']:+.3f}] AUROC test {r['test_auroc']:.3f} train {r['train_auroc']:.3f} "
              f"train FTI {r['train_fti_matched']:+.3f}")


if __name__ == "__main__":
    main()
