"""Check that every number quoted in the narrative fields of results/report_text.json matches some claim value (4 s.f.)."""
import json, re, math
t = json.load(open("results/report_text.json"))
vals = set()
def s4(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)): return None
    if v == 0: return "0"
    return f"{v:.4g}"
for c in t["claims"]:
    x = s4(c["value"])
    if x: vals.add(x); vals.add(s4(-c["value"]) if isinstance(c["value"], (int, float)) else x)
fields = {"headline": t["headline"], "assessment": t["assessment"], **{f"results.{k}": v for k, v in t["results"].items()}}
num = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:e-?\d+)?")
for f, txt in fields.items():
    miss = []
    for m in num.findall(txt):
        v = float(m)
        if s4(v) in vals or s4(abs(v)) in vals: continue
        miss.append(m)
    print(f, "UNMATCHED:", miss)
