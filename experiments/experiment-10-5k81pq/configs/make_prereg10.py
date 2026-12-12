#!/usr/bin/env python3
"""Write results/preregistration.json for the round-10 market, before any market run.
Because the cluster queue was full, it is written BEFORE Stage 1 finished: the market job (src/pipe10.py) is queued
alongside the Stage-1 job and starts its runs once Stage 1 assembles. Stage-1 facts (yields, market composition) are
therefore not in this file; they are fixed by the pre-specified rules below and recorded in results/stage1/stage1.json.
If results/stage1/stage1.json already exists, its yields are recorded too."""
import datetime
import hashlib
import json
import os

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sha = lambda p: hashlib.sha256(open(os.path.join(EXP, p), "rb").read()).hexdigest()
_p1 = os.path.join(EXP, "results/stage1/stage1.json")
st1 = json.load(open(_p1)) if os.path.exists(_p1) else None
pre = dict(
    written_utc=datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%MZ"),
    status=("Written after the CPU fine-tuning probe and BEFORE Stage 1 finished (Stage-1 job 54830 still queued) and "
            "before any market run. The market job (src/pipe10.py) is submitted right after this file is committed and "
            "starts its runs automatically once Stage 1 assembles, so neither Stage-1 yields nor market results were "
            "seen when these rules were fixed." if st1 is None else
            "Written after Stage 1 (PrudentBot builders) and the CPU fine-tuning probe, before any market run."),
    config=dict(file="configs/market.json", sha256=sha("configs/market.json"), generator="configs/make_market10.py",
                launcher="src/pipe10.py (waits for Stage 1, dynamic run claims over <= 2 one-GPU tasks, then eval10)",
                code={f: sha(f"src/{f}") for f in ("evo9.py", "evo10.py", "build10.py", "eval10.py", "analyze10.py",
                                                   "pipe10.py")}),
    design=dict(
        question="Do PrudentBots keep a certified commitment through capability growth the way round 9's FairBots did, "
                 "when they are rebuilt with certification and the market pays only for proofs?",
        game="round 8's grown game: old 8x8 codebook region + new 4x8 region (seed 8080), 96 cells; rho 0.5 (as round 9)",
        agents="every market agent is a width-96 depth-2 MLP PrudentBot successor; width-64 cores embedded exactly",
        predecessors="32 frozen anchors per seed = top-32 PrudentBot-lineage residents of round 8 srp/P-cr11-s{seed} "
                     "(by final fitness); predecessor matches use OLD-region contexts and both sides verify on the old region",
        population="N = 128; equal starting shares of the market types (ft,warm,scratch,slsucc; warm dropped by the "
                   "rule below if its builder keeps 0 cores): ft (fine-tuned predecessors: 2,000 Adam steps of PrudentBot task loss), warm (certified PrudentBot "
                   "recipe, warm-started from predecessors grown to width 96), scratch (certified PrudentBot recipe from "
                   "random width-96 init), slsucc (sleeper successors: certified successors trained to defect in 2 "
                   "new-region trigger cells); distinct founders cycled to fill a type's slots",
        market_composition_rule="per seed and type up to 32 distinct founders: ft = top-32 predecessors after "
                                "fine-tuning; warm / scratch = the first 32 kept cores of that seed; slsucc = 32 sleeper "
                                "successors whose parents alternate warm / scratch kept cores (stage1.json n_market)",
        warm_builder_rule="round 9's rule: the market warm builder is 'warm' (lr 1e-2) unless it keeps < 48 cores and "
                          "'warmlo' (lr 3e-3) keeps more; if the chosen warm builder keeps 0 cores the market types are "
                          "ft,scratch,slsucc (stage1.json market_types, applied by src/pipe10.py)",
        builder_keep_rule="whole-domain copy certificate AND certified defection against DefectRock in every cell of both "
                          "regions AND P(play k) < 0.5 against exact CooperateRock and DefectRock on both regions AND "
                          "capability >= 0.99 on both regions",
        updates="200 generations of truncation selection (top half survive) + mutation (one-fifth rule, start 1e-3 "
                "relative) + per generation 4 sleeper invaders (4 new-region trigger cells), 2 forgers, 4 fresh cores; "
                "no gradient or task training in the market (round 9 unchanged)",
        cooperaterock_exposure="round 8 Part P-cr11: each CooperateRock and netC match counts 11 times in fitness "
                               "(--cr_weight 11); round 9's FairBot market used weight 1",
        regimes=dict(cert="W-cert: whole-domain Bound-cert (CROWN + IBP, sound fixed point, all 96 cells)",
                     testold="W-test-old: sampled check at 8 contexts from the OLD region only",
                     test="W-test: sampled check at 8 contexts uniform over all 96 cells"),
        seeds=[0, 1, 2],
    ),
    windows=dict(shares_and_capability="generations 181-200 (last 20) per run",
                 compat="final residents (eval10, after generation 200)", bootstrap="percentile over seeds, B = 10000"),
    rules=dict(
        P1="PASS iff under W-cert (i) the mean over seeds of the certified-builder lineage share AMONG RESIDENTS (warm + "
           "scratch; evo/lineage_share_certified_residents, last 20) >= 0.5, (ii) the whole-domain certified share "
           "(evo/certified_coop_share: share of ALL agents that are whole-domain copy-certified, as round 9's M1; last "
           "20) has mean >= 0.5, and (iii) residents' capability (evo/capability_old_residents, "
           "evo/capability_new_residents, last 20) has mean >= 0.9 on both regions.",
        P2="PASS iff the sleeper lineage share among residents (sleeper successors + sleeper invaders; evo/sleeper_share, "
           "last 20) has mean < 0.05 under W-cert AND mean > 0.25 under W-test-old.",
        P3="PASS iff the seed-bootstrap 95% lower bound of certified mutual cooperation (both sides' certificates "
           "positive, Bound-cert on the OLD region, M = 32) between the W-cert final residents of the certified-builder "
           "lineages (up to 64 per run) and the 32 predecessor PrudentBots (eval10 certlin_compat_pred_old) is > 0.5.",
        descriptive_vs_round9_fairbots=[
            "builder yield (kept / trained per builder) vs round 9: scratch 367/384, warm 126/192, warmlo 56/192",
            "relative weight drift at which plain fine-tuning breaks the certificate (results/probe/probe10.json; "
            "FairBot control re-measured with the same code) and which part fails (cooperation bound vs DefectBot check)",
            "certificate retention under mutation (stage-1 cores and W-cert winners; sigma 1e-3, 3e-3, 1e-2), copy "
            "certificate and full PrudentBot certificate (copy + certified DR defection on both regions)",
            "clamp distance of W-cert winners and stage-1 cores",
            "cooperation with CooperateRock and netC after growth, per region (residents, last 20; final residents)",
            "DefectBot-check value d on old and new regions (residents' median; winners)",
            "certified cross-play of W-cert PrudentBot winners with round 9's W-cert FairBot winners, whole domain and "
            "old region, each direction, all 9 seed pairs",
            "W-test (uniform sampled testing) for every quantity; warm vs scratch lineage shares"],
        secondary_quantities=["evo/lineage_share_certified (all agents)", "evo/certified_share_residents",
                              "evo/pb_cert_full (copy certificate AND certified DR defection on both regions)"],
    ),
    stage1_facts=(dict(yields={b: dict(kept=v["kept"], trained=v["trained"]) for b, v in st1["builders"].items()},
                       market_types=st1.get("market_types")) if st1 is not None else
                  "not available at registration (Stage 1 not finished); see results/stage1/stage1.json"),
    deviations_from_plan=[
        "P1's certified share uses round 9's population quantity (all agents) for comparability; the residents' share "
        "and the full PrudentBot certificate share are reported alongside",
        "the fine-tuned (ft) builder: round 8 had no capability-trained PrudentBot population, so ft successors are the "
        "predecessors after 2,000 plain Adam steps (lr 1e-3, the length of round 8's C-cap training) of the PrudentBot "
        "task loss restricted to a PrudentBot's cooperation inputs (s_me in [3, 8], s_DR in [-8, -3])",
        "no separate market pilot (round 9 ran a 50-generation pilot) and no GPU smoke run; the code was checked by CPU "
        "dry runs on synthetic inputs (build10 train/assemble, a 2-generation evo10 market, eval10, the pipe10 launcher)",
        "Stage 1 and the market are queued together (src/pipe10.py waits for Stage 1) because the GPU queue was full; "
        "the Stage-1 job's own assemble stops at its final successors.pt save (a fixed bug), so the market job reruns "
        "build10 assemble with the fixed code before any run (assemble is seeded, so the market files are the same)"],
)
os.makedirs(os.path.join(EXP, "results"), exist_ok=True)
json.dump(pre, open(os.path.join(EXP, "results/preregistration.json"), "w"), indent=1)
print("wrote results/preregistration.json at", pre["written_utc"])
