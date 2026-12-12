#!/usr/bin/env python3
"""(round 8) Build the report evidence files from results/:

  report_summary.json   headline, assessment, decision rules, methods, results, limitations, artifact paths
                        (narrative text lives in results/report_text.json, written by hand after reading the results;
                        every number quoted there is listed in its "claims" block and checked here)
  claims_manifest.json  every quantitative / categorical claim -> source file + key path + value

Claims come from two places:
  1. auto: numeric leaves of selected blocks of results/analysis/analysis8.json, results/feas9/feas9_summary.json and
     results/bank/*_bank.json (one claim per leaf, key path with '/' separators, list indices as integers);
  2. text: results/report_text.json "claims" entries {id, text, file, key, value}; the value is re-read from the file
     and must match to 4 significant figures, otherwise the script fails.
"""
from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
RES = os.path.join(EXP, "results")


def rel(p):
    return os.path.relpath(p, EXP)


def get(obj, key):
    for part in key.split("/"):
        if isinstance(obj, list):
            obj = obj[int(part)]
        else:
            obj = obj[part]
    return obj


def leaves(obj, prefix="", skip=("values", "cert", "cert_zero_sdr", "labels", "traj", "pb_traj", "points", "dist",
                                  "capN_per_core_final", "info")):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in skip:
                continue
            yield from leaves(v, f"{prefix}/{k}" if prefix else str(k), skip)
    elif isinstance(obj, list):
        if len(obj) <= 8:
            for i, v in enumerate(obj):
                yield from leaves(v, f"{prefix}/{i}", skip)
    elif isinstance(obj, bool) or isinstance(obj, (int, float)):
        if isinstance(obj, float) and not math.isfinite(obj):
            return
        yield prefix, obj


def sig4(x):
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    if x == 0:
        return 0.0
    return float(f"{x:.4g}")


def main():
    claims = []
    a_path = os.path.join(RES, "analysis", "analysis8.json")
    a = json.load(open(a_path))
    blocks = [("part_C/C1", "C1"), ("part_C/C2", "C2"), ("part_C/C3", "C3"), ("part_C/conditions", "C"),
              ("part_S/gen0", "S0"), ("part_S/after", "S"), ("part_RP", "RP"), ("pilot", "pilot")]
    for key, tag in blocks:
        try:
            obj = get(a, key)
        except (KeyError, IndexError):
            continue
        for k, v in leaves(obj):
            claims.append({"id": f"{tag}:{k}", "kind": "auto", "file": rel(a_path), "key": f"{key}/{k}", "value": v})
    for fn, tag, key in (("feas9/feas9_summary.json", "feas9", "rows"),):
        p = os.path.join(RES, fn)
        if os.path.exists(p):
            obj = get(json.load(open(p)), key)
            for k, v in leaves(obj):
                claims.append({"id": f"{tag}:{k}", "kind": "auto", "file": rel(p), "key": f"{key}/{k}", "value": v})
    bd = os.path.join(RES, "bank")
    for fn in sorted(os.listdir(bd)):
        if fn.endswith("_bank.json"):
            p = os.path.join(bd, fn)
            j = json.load(open(p))
            for k in ("n_trained", "n_copy_certified", "n_kept", "copy_cert_whole", "copy_cert_old", "copy_cert_new",
                      "cap_old", "cap_new"):
                if isinstance(j.get(k), (int, float)):
                    claims.append({"id": f"bank:{fn[:-10]}/{k}", "kind": "auto", "file": rel(p), "key": k, "value": j[k]})
    # hand-written text claims, verified against their sources
    tpath = os.path.join(RES, "report_text.json")
    text = json.load(open(tpath)) if os.path.exists(tpath) else {}
    bad = []
    for c in text.get("claims", []):
        p = os.path.join(EXP, c["file"])
        v = get(json.load(open(p)), c["key"])
        if "transform" in c:
            v = eval(c["transform"], {"math": math, "v": v})       # e.g. "len(v)", "max(v)"; v global so nested scopes see it
        if sig4(v) != sig4(c["value"]):
            bad.append((c["id"], c["value"], v))
        claims.append({"id": c["id"], "kind": "text", "text": c["text"], "file": c["file"], "key": c["key"],
                       "value": v, **({"transform": c["transform"]} if "transform" in c else {})})
    if bad:
        for b in bad:
            print("MISMATCH", b)
        sys.exit(1)
    json.dump({"experiment": "exp_01m9kangnhfh1r3qp45ch021ht", "n_claims": len(claims), "claims": claims},
              open(os.path.join(EXP, "claims_manifest.json"), "w"), indent=1)
    summ = {k: text[k] for k in ("headline", "assessment", "decision_rules", "methods", "results", "limitations",
                                 "deviations", "not_run", "artifacts") if k in text}
    summ["claims_manifest"] = "claims_manifest.json"
    summ["n_claims"] = len(claims)
    json.dump(summ, open(os.path.join(EXP, "report_summary.json"), "w"), indent=1)
    print(f"wrote claims_manifest.json ({len(claims)} claims, {len(text.get('claims', []))} text) and report_summary.json")


if __name__ == "__main__":
    main()
