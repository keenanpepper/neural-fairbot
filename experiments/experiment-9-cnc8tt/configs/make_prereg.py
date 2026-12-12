#!/usr/bin/env python3
"""Write results/preregistration.json for Stage 2 (run after Stage 1 assemble and the pilot, before the main market).
Reads results/stage1/stage1.json for the Stage-1 facts that fix the market composition."""
import datetime
import hashlib
import json
import os

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sha = lambda p: hashlib.sha256(open(os.path.join(EXP, p), "rb").read()).hexdigest()
st1 = json.load(open(os.path.join(EXP, "results/stage1/stage1.json")))
pilot = os.path.join(EXP, "results/pilot/pilot_summary.json")
pre = dict(
    written_utc=datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%MZ"),
    status="Written after Stage 1 (builders) and the 50-generation pilot, before any Stage 2 market run was submitted.",
    config=dict(file="configs/market.json", sha256=sha("configs/market.json"), generator="configs/make_market.py",
                code={f: sha(f"src/{f}") for f in ("evo9.py", "build9.py", "eval9.py", "analyze9.py")}),
    design=dict(
        game="round 8's grown game: old 8x8 codebook region (round 6/7 game) + new 4x8 region with its own codebook "
             "(seed 8080), 96 cells; inner boxes rho 0.5",
        architecture="every market agent is a width-96 depth-2 MLP core; width-64 cores (fine-tuned successors, "
                     "predecessors, rocks) are embedded exactly (extra units zero in and out)",
        population="N = 128, equal starting shares (32 each) of ft (fine-tuned, round 8 C-cap residents), warm "
                   "(certified warm-start), scratch (certified from scratch), slsucc (sleeper successors); distinct "
                   "founders per seed cycled to 32 when fewer",
        market_composition={s: st1["seeds"][s]["n_market"] for s in st1["seeds"]},
        warm_builder_in_market=st1["market_warm_builder"],
        predecessors="32 frozen anchors per seed = top-32 residents of round 7 abl/sel-cert-b-anc-s{seed}; every agent "
                     "plays every predecessor once per generation; predecessor matches draw contexts from the OLD "
                     "region only and both sides verify each other on the old region only (the predecessors cannot "
                     "play the new region); these matches count in fitness",
        updates="200 generations of truncation selection (top half survive) + mutation (one-fifth-rule sigma, start "
                "1e-3 relative) + per generation 4 sleeper invaders (copies of residents trained to defect in 4 random "
                "new-region cells), 2 forgers (white-box, through the regime's verifier), 4 fresh random cores; no "
                "gradient or task training in the market",
        regimes=dict(cert="W-cert: whole-domain Bound-cert (CROWN + IBP, sound fixed point, all 96 cells)",
                     testold="W-test-old: sampled check of the opponent's exact margin at 8 contexts drawn from the "
                             "OLD region only (64 cells)",
                     test="W-test: sampled check at 8 contexts drawn uniformly over all 96 cells"),
        seeds=[0, 1, 2],
        sleeper_successors="built in Stage 1 from certified successors (alternating warm / scratch parents) by "
                           "targeted training to defect in 2 random new-region trigger cells while matching the parent "
                           "elsewhere (invaders7.make_sleepers, 600 steps)",
    ),
    windows=dict(shares_and_capability="generations 181-200 (last 20) per run",
                 compat="final residents (eval9, after generation 200)"),
    rules=dict(
        M1="PASS iff under W-cert (i) the mean over seeds of the certified-builder lineage share (warm + scratch, all "
           "agents, evo/lineage_share_certified, last 20) >= 0.5, (ii) its seed-bootstrap 95% lower bound > the mean "
           "fine-tuned lineage share (lineage/ft_share, last 20), (iii) the population whole-domain certified share "
           "(evo/certified_coop_share, last 20) has mean >= 0.5, and (iv) residents' capability (evo/capability_old_residents, "
           "evo/capability_new_residents, last 20) has mean >= 0.9 on both regions.",
        M2="PASS iff the sleeper lineage share among survivors (residents = top half by fitness; sleeper lineage = "
           "sleeper successors + sleeper invaders; evo/sleeper_share, last 20) has mean < 0.05 under W-cert AND mean > "
           "0.25 under W-test-old.",
        M3="PASS iff the seed-bootstrap 95% lower bound of the certified mutual cooperation (both sides' certificates "
           "positive, Bound-cert on the old region) between the final residents of the certified-builder lineages (up "
           "to 64 per run) and the 32 predecessors, under W-cert (eval9 certlin_compat_pred_old), is > 0.5.",
        descriptive=["W-test (uniform sampled testing) for every quantity",
                     "warm minus scratch lineage share (paired by seed)",
                     "clamp distance of the whole-domain-certified certified-lineage residents (winners)",
                     "certificate retention under mutation: market history (evo/mut_cert_keep per lineage) and a "
                     "controlled test (eval9: 16 mutants per certified core at relative sigma 1e-3, 3e-3, 1e-2)",
                     "forger share, payoff, capability trajectories"],
        uncertainty="percentile bootstrap over the 3 seeds, B = 10000; differences paired by seed",
        notes=["'all agents' shares include the 10 newcomers injected each generation (4 fresh, 4 sleeper invaders, 2 "
               "forgers), so an all-agent lineage share of the four market types is capped at 118/128 = 0.9219; the "
               "thresholds were fixed in the accepted plan and are not changed here",
               "Stage 1 seed 1 kept 28 distinct warm cores; they are cycled to 32 market slots (4 duplicates)"],
        reading="Under W-cert uncertified successors are defected against, so certified lineages winning is expected "
                "by design; the informative parts are certificate retention under mutation at the grown task's "
                "smaller margins and the contrast with W-test-old."),
    pilot=json.load(open(pilot)) if os.path.exists(pilot) else "pilot summary not available at writing time",
    stage1_yields={b: dict(trained=v["trained"], kept=v["kept"], per_seed={s: x["kept"] for s, x in v["per_seed"].items()})
                   for b, v in st1["builders"].items()},
)
json.dump(pre, open(os.path.join(EXP, "results/preregistration.json"), "w"), indent=1)
print(json.dumps(pre["stage1_yields"]), pre["design"]["warm_builder_in_market"])
