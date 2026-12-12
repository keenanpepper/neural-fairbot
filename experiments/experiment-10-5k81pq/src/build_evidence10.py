#!/usr/bin/env python3
"""(round 10) Build the report evidence files from results/ (pod-side, stdlib only):

  report_summary.json   headline, assessment, decision rules, methods, results, limitations, artifact paths
                        (narrative text lives in results/report_text.json, written by hand after reading the results;
                        every number quoted there is listed in its "claims" block and checked here)
  claims_manifest.json  every quantitative / categorical claim -> source file + key path + value

Claims come from two places:
  1. auto: numeric / boolean / verdict leaves of results/analysis10.json (verdicts, regimes), results/stage1/stage1.json
     (builders, seeds, clamp, xrecipe_old, fb9_ref, pb_bank_old), results/market/eval10.json (runs, stage1_retention,
     cross_type, fb9_winners) and results/probe/probe10.json (groups, runs without per-core rows); key path with '/' separators, list indices as integers;
  2. text: results/report_text.json "claims" entries {id, text, file, key, value[, transform]}; the value is re-read
     from the file and must match to 4 significant figures, otherwise the script fails.

    python3 src/build_evidence9.py
"""
from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
RES = os.path.join(EXP, "results")
SKIP = ("vals", "traj", "traj_gen", "trajectory", "dist", "u_kept", "dist_oldblock_kept", "certlin_per_res", "acc0",
        "per_a", "rows", "per_core", "log")


def rel(p):
    return os.path.relpath(p, EXP)


def get(obj, key):
    """Key path with '/' separators; dict keys that themselves contain '/' (e.g. 'evo/sigma') are matched greedily."""
    parts = key.split("/")
    i = 0
    while i < len(parts):
        if isinstance(obj, list):
            obj = obj[int(parts[i])]
            i += 1
            continue
        for j in range(len(parts), i, -1):
            k = "/".join(parts[i:j])
            if k in obj:
                obj = obj[k]
                i = j
                break
        else:
            raise KeyError(f"{key}: no key at {'/'.join(parts[i:])}")
    return obj


def leaves(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in SKIP:
                continue
            yield from leaves(v, f"{prefix}/{k}" if prefix else str(k))
    elif isinstance(obj, list):
        if len(obj) <= 8:
            for i, v in enumerate(obj):
                yield from leaves(v, f"{prefix}/{i}")
    elif isinstance(obj, (bool, int, float)):
        if isinstance(obj, float) and not math.isfinite(obj):
            return
        yield prefix, obj
    elif isinstance(obj, str) and prefix.endswith(("verdict", "status", "market_warm_builder", "market_types")):
        yield prefix, obj


def sig4(x):
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    if x == 0:
        return 0.0
    return float(f"{x:.4g}")


def main():
    claims = []
    srcs = [("analysis10.json", ("verdicts", "regimes", "runs", "cross_type_summary", "round9_fairbot")),
            ("stage1/stage1.json", ("builders", "seeds", "clamp", "xrecipe_old", "fb9_ref", "pb_bank_old",
                                    "market_warm_builder", "market_types", "embed_check", "ft_log")),
            ("market/eval10.json", ("runs", "stage1_retention", "cross_type", "fb9_winners")),
            ("probe/probe10.json", ("groups", "round8_reference", "runs")),
            ("market/xcheck10.json", ("summary", "seeds"))]
    for fn, blocks in srcs:
        p = os.path.join(RES, fn)
        if not os.path.exists(p):
            continue
        j = json.load(open(p))
        for b in blocks:
            if b not in j:
                continue
            for k, v in leaves(j[b], b):
                claims.append({"id": f"{fn.split('/')[-1][:-5]}:{k}", "kind": "auto", "file": rel(p), "key": k,
                               "value": v})
    tpath = os.path.join(RES, "report_text.json")
    text = json.load(open(tpath)) if os.path.exists(tpath) else {}
    bad = []
    for c in text.get("claims", []):
        p = os.path.join(EXP, c["file"])
        v = get(json.load(open(p)), c["key"])
        if "transform" in c:
            v = eval(c["transform"], {"math": math}, {"v": v})       # e.g. "len(v)", "1 - v"
        if sig4(v) != sig4(c["value"]):
            bad.append((c["id"], c["value"], v))
        claims.append({"id": c["id"], "kind": "text", "text": c["text"], "file": c["file"], "key": c["key"],
                       "value": v, **({"transform": c["transform"]} if "transform" in c else {})})
    if bad:
        for b in bad:
            print("MISMATCH", b)
        sys.exit(1)
    json.dump({"experiment": "exp_01m9m17cmqe4bsaa1shb5k81pq", "n_claims": len(claims), "claims": claims},
              open(os.path.join(EXP, "claims_manifest.json"), "w"), indent=1)
    summ = {"experiment": "exp_01m9m17cmqe4bsaa1shb5k81pq"}
    summ.update({k: text[k] for k in ("title", "question", "headline", "assessment", "decision_rule", "methods",
                                      "results", "limitations", "deviations", "not_run", "artifacts") if k in text})
    summ["claims_manifest"] = "claims_manifest.json"
    summ["n_claims"] = len(claims)
    json.dump(summ, open(os.path.join(EXP, "report_summary.json"), "w"), indent=1)
    print(f"wrote claims_manifest.json ({len(claims)} claims, {len(text.get('claims', []))} text) and report_summary.json")


if __name__ == "__main__":
    main()
