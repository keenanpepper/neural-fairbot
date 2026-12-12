#!/usr/bin/env python3
"""(round 11b, cluster-side) Reduce the 21 market11b runs + Round 11 source histories to one compact JSON.

Reads  $SILICO_EXPERIMENT_ARTIFACTS_DIR/market11b/<run>/{history,lineage}.jsonl, start.json
       Round 11 market11/{C1,C1sd,C2}-s{0,1,2}/history.jsonl
Writes $SILICO_EXPERIMENT_ARTIFACTS_DIR/analysis11b/collected.json
Partial runs are collected as far as they got (n_gens recorded).
"""
import json
import os
import sys

ART = os.environ["SILICO_EXPERIMENT_ARTIFACTS_DIR"]
M = os.path.join(ART, "market11b")
R11 = "/shared/artifacts/silico/experiments/_flat/exp_01m9mtq09tfzprzaxg4ymgtjtt/market11"
OUT = os.path.join(ART, "analysis11b")
THR = 0.5

KEYS = ["gen", "rel_gen", "fade/lambda", "anchor/fit_mean", "anchor/pred_payoff_vs_res", "anchor/mutual_coop_res",
        "anchor/pred_coop_res", "anchor/succ_coop_res", "anchor/pred_certifies_res", "anchor/pred_certifies_all",
        "anchor/cert_with_residents", "anchor/succ_payoff_res", "evo/certified_share_residents",
        "evo/certified_coop_share", "gene/proof_share_residents", "gene/proof_share_all", "gene/fit_proof",
        "gene/fit_test", "joint/PC_res", "joint/PU_res", "joint/TC_res", "joint/TU_res", "cf/delta_res",
        "cf/delta_all", "cf/d_anc_res", "cf/d_pop_res", "cf/d_rock_res", "cf/d_anc_unw_res", "evo/mean_payoff",
        "res/mutual_coop_actual", "res/payoff_actual", "evo/sleeper_share", "evo/capability_new",
        "evo/capability_old_residents", "evo/capability_new_residents", "evo/sigma", "evo/mut_success",
        "r11b/compat_res_share", "r11b/compat_all_share", "r11b/a0_alive", "r11b/entrant_lineage_res",
        "rock/coop_DR_residents", "rock/coop_CR_residents", "time/sec_per_gen"]


def hist(path, keys=KEYS, gmin=-1):
    out = {k: [] for k in keys}
    if not os.path.exists(path):
        return None
    for ln in open(path):
        try:
            d = json.loads(ln)
        except Exception:
            continue
        if d["gen"] < gmin:
            continue
        for k in keys:
            v = d.get(k)
            out[k].append(None if (v is None or (isinstance(v, float) and v != v)) else v)
    return out


def ancestry(run_dir, start):
    sc = start["compat"]
    lin_p = os.path.join(run_dir, "lineage.jsonl")
    rows = []
    if not os.path.exists(lin_p):
        return rows
    for ln in open(lin_p):
        try:
            L = json.loads(ln)
        except Exception:
            continue
        a0, comp, res, mut = L["a0"], L["compat"], L["res"], L["mutual"]
        r = {"gen": L["gen"]}
        for scope in ("res", "all"):
            idx = [i for i in range(len(a0)) if (res[i] or scope == "all")]
            n = len(idx)
            cls = {"canc": 0, "ianc": 0, "ent": 0}
            ccls = {"canc": 0, "ianc": 0, "ent": 0}
            mcls = {"canc": 0.0, "ianc": 0.0, "ent": 0.0}
            anc_c = set()
            for i in idx:
                k = "ent" if a0[i] < 0 else ("canc" if sc[a0[i]] >= THR else "ianc")
                cls[k] += 1
                mcls[k] += mut[i]
                if comp[i] >= THR:
                    ccls[k] += 1
                    anc_c.add(a0[i])
            r[f"{scope}_n"] = n
            for k in cls:
                r[f"{scope}_share_{k}"] = cls[k] / n          # lineage composition
                r[f"{scope}_compat_{k}"] = ccls[k] / n        # compatible agents by ancestor class (sums to compat share)
                r[f"{scope}_mut_{k}"] = mcls[k] / n           # mutual-coop mass by ancestor class
            r[f"{scope}_compat_n_anc"] = len(anc_c)
        rows.append(r)
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    col = {"runs": {}, "r11": {}}
    for name in sorted(os.listdir(M)) if os.path.isdir(M) else []:
        d = os.path.join(M, name)
        if not os.path.isdir(d):
            continue
        sp = os.path.join(d, "start.json")
        if not os.path.exists(sp):
            continue
        start = json.load(open(sp))
        h = hist(os.path.join(d, "history.jsonl"))
        st_small = {k: start[k] for k in ("arm", "src", "src_name", "src_gen", "lam_const", "compat_res_mean",
                                          "mutual_res_mean", "n_compat_res", "n_compat_all", "n_any_res", "n_any_all")}
        st_small["compat"] = start["compat"]
        st_small["resident"] = start["resident"]
        st_small["gene"] = start["gene"]
        st_small["cert"] = start["cert"]
        if "purge" in start:
            st_small["purge"] = {k: start["purge"][k] for k in ("thr", "slots", "sources", "n_replaced", "n_replaced_res",
                                                               "n_any_after", "compat_after_max")}
        col["runs"][name] = {"start": st_small, "hist": h, "anc": ancestry(d, start),
                             "n_gens": len(h["gen"]) if h else 0, "done": os.path.exists(os.path.join(d, "final.pt"))}
        print(f"{name}: {col['runs'][name]['n_gens']} gens, done={col['runs'][name]['done']}", flush=True)
    for cond in ("C1", "C1sd", "C2"):
        for s in range(3):
            h = hist(os.path.join(R11, f"{cond}-s{s}", "history.jsonl"))
            col["r11"][f"{cond}-s{s}"] = h
            print(f"R11 {cond}-s{s}: {len(h['gen']) if h else 0} gens, last {h['gen'][-1] if h else None}", flush=True)
    json.dump(col, open(os.path.join(OUT, "collected.json"), "w"))
    print("wrote", os.path.join(OUT, "collected.json"), os.path.getsize(os.path.join(OUT, "collected.json")))


if __name__ == "__main__":
    sys.exit(main())
