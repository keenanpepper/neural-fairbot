#!/usr/bin/env python3
"""(round 11b) Build the report evidence files from results/ (pod-side, stdlib only).

  report_summary.json   headline, assessment, decision rule, methods, results, limitations, artifact paths
                        (narrative text lives in results/report_text11b.json, written by hand after reading the results;
                        every number quoted there is listed in its "claims" block and checked here)
  claims_manifest.json  every quantitative / categorical claim -> source file + key path + value

Claims: (1) auto: numeric / verdict leaves of results/analysis11b.json (baseline, collapsed, verdicts, runs, paired,
ancestry, secondary, e_vs_r, start, status), results/posthoc11b.json (summary) and results/posthoc_mut11b.json (summary);
(2) text: results/report_text11b.json "claims" entries {id, text, file, key, value[, transform]}, re-read from the file
and required to match to 4 significant figures (the script fails otherwise).
Pattern adapted from round 10's build_evidence10.py.

    uv run python src/build_evidence11b.py
"""
from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
RES = os.path.join(EXP, "results")
EID = "exp_01m9n042wkfk6bvh4hf8aj4zba"
SKIP = ("per_seed_rows", "parents", "will_per_res", "leg_per_res", "u_med", "dA_med", "per_run", "order", "definitions")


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
        if len(obj) <= 8:  # longer lists (trajectories) are not claims
            for i, v in enumerate(obj):
                yield from leaves(v, f"{prefix}/{i}")
    elif isinstance(obj, (bool, int, float)):
        if isinstance(obj, float) and not math.isfinite(obj):
            return
        yield prefix, obj
    elif isinstance(obj, str) and prefix.endswith(("verdict", "overall", "arm", "src_name")):
        yield prefix, obj


def sig4(x):
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    if x == 0:
        return 0.0
    return float(f"{x:.4g}")


def main():
    claims = []
    srcs = [("analysis11b.json", ("baseline", "collapsed", "verdicts", "runs", "paired", "ancestry", "secondary",
                                  "e_vs_r", "start", "status", "sigma_lag", "sigma_r11")),
            ("posthoc11b.json", ("summary",)),
            ("posthoc_mut11b.json", ("summary",))]
    for fn, blocks in srcs:
        p = os.path.join(RES, fn)
        if not os.path.exists(p):
            continue
        j = json.load(open(p))
        for b in blocks:
            if b not in j:
                continue
            for k, v in leaves(j[b], b):
                claims.append({"id": f"{fn[:-5]}:{k}", "kind": "auto", "file": rel(p), "key": k, "value": v})
    tpath = os.path.join(RES, "report_text11b.json")
    text = json.load(open(tpath)) if os.path.exists(tpath) else {}
    bad = []
    for c in text.get("claims", []):
        p = os.path.join(EXP, c["file"])
        v = get(json.load(open(p)), c["key"])
        if "transform" in c:
            v = eval(c["transform"], {"math": math}, {"v": v})
        if sig4(v) != sig4(c["value"]):
            bad.append((c["id"], c["value"], v))
        claims.append({"id": c["id"], "kind": "text", "text": c["text"], "file": c["file"], "key": c["key"],
                       "value": v, **({"transform": c["transform"]} if "transform" in c else {})})
    if bad:
        for b in bad:
            print("MISMATCH", b)
        sys.exit(1)
    json.dump({"experiment": EID, "n_claims": len(claims), "claims": claims},
              open(os.path.join(EXP, "claims_manifest.json"), "w"), indent=1)
    summ = {"experiment": EID}
    summ.update({k: text[k] for k in ("title", "question", "headline", "assessment", "decision_rule", "methods",
                                      "results", "limitations", "deviations", "not_run", "artifacts") if k in text})
    summ["claims_manifest"] = "claims_manifest.json"
    summ["n_claims"] = len(claims)
    json.dump(summ, open(os.path.join(EXP, "report_summary.json"), "w"), indent=1)
    print(f"wrote claims_manifest.json ({len(claims)} claims, {len(text.get('claims', []))} text) and report_summary.json")


if __name__ == "__main__":
    main()
