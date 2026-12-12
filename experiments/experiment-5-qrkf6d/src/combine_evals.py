"""Copy probe results from a companion evaluation of the SAME population (same seeds and agent order) into a main
eval.json, including their soundness tallies (stored under '<probe>@<companion name>').
Usage: python src/combine_evals.py MAIN.json COMPANION.json key1,key2 [OUT.json]"""
import json
import sys


def main():
    main_p, comp_p, keys = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    out_p = sys.argv[4] if len(sys.argv) > 4 else main_p
    m, c = json.load(open(main_p)), json.load(open(comp_p))
    assert m["seeds"] == c["seeds"] and m["n_agents"] == c["n_agents"], (m["seeds"], c["seeds"])
    assert m["basic"]["p_exact"] == c["basic"]["p_exact"], "companion evaluated a different population"
    for k in keys:
        m[k] = c[k]
        if k in c.get("soundness", {}):
            m.setdefault("soundness", {})[f"{k}@{c['name']}"] = c["soundness"][k]
    m.setdefault("combined_from", []).append({"file": comp_p, "keys": keys})
    json.dump(m, open(out_p, "w"))
    print("combined", keys, "from", comp_p, "->", out_p)


if __name__ == "__main__":
    main()
