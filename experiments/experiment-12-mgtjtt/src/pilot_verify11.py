"""Pilot verification (round 11): exact resume from a population checkpoint (P-C1r vs P-C1 at gen 20), constant-lambda
override (P-lam), C4 branch pairing (P-C4a vs P-C4b), population-checkpoint contents. Writes $ART/pilot11/pilot_verify11.json."""
import json
import os

import torch

P = os.path.join(os.environ["SILICO_EXPERIMENT_ARTIFACTS_DIR"], "pilot11")


def L(p):
    return torch.load(os.path.join(P, p), map_location="cpu", weights_only=False)


def H(p):
    return [json.loads(x) for x in open(os.path.join(P, p))]


out = {}
a, b = L("P-C1-s0/pop_g020.pt"), L("P-C1r-s0/pop_g020.pt")
out["resume_TH_maxdiff"] = float((a["TH"] - b["TH"]).abs().max())
out["resume_gene_equal"] = bool(torch.equal(a["gene"], b["gene"]))
out["resume_fit_maxdiff"] = float((a["fit"] - b["fit"]).abs().max())
out["resume_rng_gen_equal"] = bool(torch.equal(a["rng"]["gen"], b["rng"]["gen"]))
h1 = {m["gen"]: m for m in H("P-C1-s0/history.jsonl")}
h2 = {m["gen"]: m for m in H("P-C1r-s0/history.jsonl")}
out["resume_hist_gens"] = [min(h2), max(h2)]
out["resume_hist_maxdiff_payoff"] = max(abs(h1[g]["evo/mean_payoff"] - h2[g]["evo/mean_payoff"]) for g in h2)
out["resume_hist_maxdiff_proof"] = max(abs(h1[g]["gene/proof_share_all"] - h2[g]["gene/proof_share_all"]) for g in h2)
out["lam_override"] = [(m["gen"], m["fade/lambda"]) for m in H("P-lam-s0/history.jsonl")]
c = L("P-C1-s0/pop_g030.pt")
out["pop_ckpt_keys"] = sorted(c.keys())
out["pop_ckpt_lam_g30"] = c["lam"]
out["pop_ckpt_rng_keys"] = sorted(c["rng"].keys())
out["pop_ckpt_size_MB"] = os.path.getsize(os.path.join(P, "P-C1-s0/pop_g030.pt")) / 2 ** 20
ha, hb = H("P-C4a-s0/history.jsonl"), H("P-C4b-s0/history.jsonl")
out["branch_first_gen"] = [ha[0]["gen"], hb[0]["gen"]]
out["branch_g21_sleeper_lineage_all"] = [ha[0]["lineage/sleeper_share"], hb[0]["lineage/sleeper_share"]]
ea, eb = L("P-C4a-s0/final.pt"), L("P-C4b-s0/final.pt")
out["branch_final_g"] = [ea["g"], eb["g"]]
out["C4pre_g20_sleepers"] = int(torch.isin(L("P-C4pre-s0/pop_g020.pt")["tag"], torch.tensor([2, 9])).sum())
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(P, "pilot_verify11.json"), "w"), indent=1)
