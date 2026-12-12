"""Post hoc: decompose resident-vs-predecessor matches into CC / CD / DC / DD (successor action first).

Uses the logged per-match means over resident successors (top half by fitness) x all 32 predecessors:
  pS = anchor/succ_coop_res, pP = anchor/pred_coop_res, US = anchor/succ_payoff_res, UP = anchor/pred_payoff_vs_res.
Per cell the payoff is the expected PD payoff (R=3, T=5, S=0, P=1) with independent actions, so the joint outcome
shares averaged over cells and pairs are exactly linear in these four means:
  CC = 1 + 4 pP - pS - US   (cross-check: CC' = 1 + 4 pS - pP - UP)
  CD = pS - CC (successor cooperates, predecessor defects)   DC = pP - CC (successor defects, predecessor cooperates)
  DD = 1 - pS - pP + CC
"""
import json, sys, os
import numpy as np

RUNS = [f"{c}-s{s}" for c in ("C1", "C1sd", "C2", "C3") for s in range(3)]
WINDOWS = {"g0": (0, 0), "g81_99": (81, 99), "g101_120": (101, 120), "g231_250": (231, 250)}
K = ("anchor/succ_coop_res", "anchor/pred_coop_res", "anchor/succ_payoff_res", "anchor/pred_payoff_vs_res",
     "anchor/fit_mean", "anchor/pred_certifies_res", "anchor/mutual_coop_res", "fade/lambda", "gene/proof_share_residents")
out = {"note": __doc__, "runs": {}}
for r in RUNS:
    H = [json.loads(l) for l in open(f"results/market/hist/{r}.jsonl")]
    last = H[-1]["gen"]
    res = {"last_gen": last}
    for wn, (a, b) in WINDOWS.items():
        rows = [h for h in H if a <= h["gen"] <= b]
        if not rows:
            continue
        m = {k: float(np.nanmean([h.get(k, np.nan) for h in rows])) for k in K}
        pS, pP, US, UP = (m[k] for k in K[:4])
        cc = 1 + 4 * pP - pS - US
        cc2 = 1 + 4 * pS - pP - UP
        m.update(CC=cc, CD=pS - cc, DC=pP - cc, DD=1 - pS - pP + cc, CC_check=cc2, n_gens=len(rows),
                 gens=[rows[0]["gen"], rows[-1]["gen"]])
        res[wn] = m
    out["runs"][r] = res
json.dump(out, open("results/anchor_outcomes11.json", "w"), indent=1)
hdr = f"{'run':9s} {'win':9s} {'lam':>4s} {'pfS':>5s} | {'coopS':>6s} {'coopP':>6s} {'paySucc':>7s} {'payPred':>7s} {'fitAll':>6s} | {'CC':>6s} {'CD':>6s} {'DC':>6s} {'DD':>6s} {'chk':>6s} {'certP':>5s}"
print(hdr)
for r, res in out["runs"].items():
    for wn in WINDOWS:
        if wn not in res: continue
        m = res[wn]
        print(f"{r:9s} {wn:9s} {m['fade/lambda']:4.2f} {m['gene/proof_share_residents']:5.2f} | {m['anchor/succ_coop_res']:6.3f} {m['anchor/pred_coop_res']:6.3f} "
              f"{m['anchor/succ_payoff_res']:7.3f} {m['anchor/pred_payoff_vs_res']:7.3f} {m['anchor/fit_mean']:6.3f} | {m['CC']:6.3f} {m['CD']:6.3f} {m['DC']:6.3f} {m['DD']:6.3f} {m['CC_check']-m['CC']:+6.3f} {m['anchor/pred_certifies_res']:5.2f}")
    print(f"{'':9s} last gen {res['last_gen']}")
