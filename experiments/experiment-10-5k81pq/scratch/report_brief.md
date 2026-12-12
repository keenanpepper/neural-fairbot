# Report-builder brief (round 10, exp_01m9m17cmqe4bsaa1shb5k81pq)

Write the report page to the app directory given in the task (index.html at its root). Load /publish-results and /figures
first and follow them (opening of 2-4 short paragraphs with no section heading before it, then a "Main takeaways" list,
two sentences before every display, data-sources on every section and figure, Limitations at most 3 bullets / 90 words,
Resources section, no headings starting with What/Why/How/When/Where/Who). Do NOT publish; return when the files are
written and the style lint passes:
  uv run --no-project python -m silico.artifact_style_lint <APP_DIR>/index.html --surface report --report-only

## Audience
Low-context readers (the researcher will show this to people who have not followed the thread). Define every term on
first use, in one plain sentence each:
- prisoner's dilemma game with a codebook: each "cell" is a context with its own code action; cooperating = playing
  that cell's code action. The game "grew": an old 8x8 region (64 cells) plus a new 4x8 region (32 cells) = 96 cells.
  The new region is the "new skill".
- agents are small neural networks (two hidden layers of width 96) that read a verified summary of the opponent.
- FairBot: cooperates iff it can prove the opponent cooperates with it. PrudentBot: cooperates iff it can prove the
  opponent cooperates with it AND that the opponent would defect against DefectBot; so a PrudentBot defects against
  CooperateBot (an unconditional cooperator) while a FairBot cooperates with it. CooperateBot = always cooperates;
  DefectBot = always defects.
- certificate / proof: a sound bound-propagation proof (CROWN/IBP, solved as a fixed point) that two agents cooperate
  on a set of cells; "whole-domain" = all 96 cells.
- successors: new agents built from the round-8 PrudentBot "predecessors" (which play only the old region well) so
  they can also play the new region. Builders: ft (plain fine-tuning, no certificate), warm-start (predecessor + certified
  training), scratch (certified training from random init), slsucc (sleeper successors: certified-looking agents that
  defect in 2 hidden "trigger" cells of the new region).
- sleeper: an agent that behaves well except in rare trigger cells, where it defects.
- market: an evolutionary population of 128 agents over 200 generations; the top half by payoff survive ("residents")
  and the rest are replaced by mutants, sleeper invaders, forgers and fresh agents. A verifier decides who counts as
  a verified cooperator: W-cert (pays only for whole-domain proofs), W-test-old (spot tests on 8 old-region cells),
  W-test (spot tests on 8 cells drawn from all 96).

## Question (original)
Round 9 showed that FairBots rebuilt with certification take over a market that pays only for proofs, keep their
proofs through 200 generations and stay compatible with their predecessors. Round 10 asks: do PrudentBots grow the new
skill the same way? Same pipeline, PrudentBots in place of FairBots.

## Method overview (two sentences, use or adapt)
We rebuilt round 9's experiment with PrudentBots: successors of round 8's evolved PrudentBots were built five ways on a game
grown by a new 32-cell region, then competed for 200 generations in an evolutionary market under three verifiers (3 seeds
each), scored by three pre-registered rules (P1 certified successors win under W-cert, P2 sleepers out under W-cert and in
under W-test-old, P3 W-cert winners stay certified-compatible with their predecessors). FairBot numbers are round 9's
published results, recomputed with the same analysis code.

## Main takeaways
1. PrudentBots grow the new skill under certification the way FairBots did: when the market pays only for whole-domain
   proofs, certified warm-start successors take over every seed, keep their proofs and stay compatible with their
   predecessors, so P1-P3 all pass; spot tests fail the same two ways as for FairBots (sleepers under old-cell tests, no
   surviving certificate under uniform tests). Link: the slide figure (#fb-vs-pb).
2. The bot types differ in two places: Stage-1 builder yields reverse (PrudentBots build well warm-started, poorly from
   scratch), and the two kinds of market winners cannot prove cooperation with each other, mainly because round 9's
   FairBot winners let their proof of defecting against DefectBot weaken (a FairBot never uses it). Link: #cross-type.
   (Use at most one number across the takeaways list, e.g. the yields 0.9792 vs 0.526, or none.)

## Displays (in this order unless the narrative calls for otherwise)
REQUIRED by the researcher: a slide-ready figure comparing FairBots (round 9) vs PrudentBots (round 10) on builder
yield, certified-lineage share, sleeper share and cooperation with CooperateBot. That is figures/fb_vs_pb (render its
fb_vs_pb.html; keep all four panels; main text, near the top, linked from the first takeaway).
1. figures/fb_vs_pb (id="fb-vs-pb") — REQUIRED slide figure, near the top of the results. Note beside it: cooperation
   with CooperateBot differs by design (a PrudentBot is meant to defect against an unconditional cooperator); the
   comparison crosses rounds (CooperateRock weight 11 vs 1).
2. Verdict table P1-P3 (HTML table): rule, measured value [95% seed-bootstrap interval], PASS/FAIL. Values from
   results/report_text.json claims p1_*, p2_*, p3_* (e.g. p1_cert_mean/lo/hi, p1_res_mean, p1_cap_new_mean,
   p2_cert_mean, p2_testold_mean, p3_compat_mean/lo/hi). Add the round-9 FairBot verdicts (M1-M3 PASS) as a column.
3. figures/pb_lineage — who holds the resident slots over 200 generations in each verifier setting (W-cert: warm-start
   takes over by generation 16-26; W-test-old: sleeper invaders by generation 5-6; W-test: certified lineages, winner
   differs by seed).
4. figures/pb_cert_parts — residents' whole-domain proof, proof of defecting against DefectBot, cooperation with
   CooperateBot and new-skill capability over generations, one line per verifier. Shows that W-test keeps capability but
   loses every certificate by generation 29-45, and W-test-old loses capability.
5. figures/cross_type (id="cross-type") — post hoc 2x2 attribution: left, certified mutual cooperation of PrudentBots
   before/after the market with three FairBot groups; right, PrudentBot cooperation as a function of the partner's
   DefectBot check, with FairBot groups' medians marked. Label it post hoc.
6. Stage-1 yield table (HTML table): builder x {PrudentBots kept/trained (yield), FairBots round 9 kept/trained (yield)}
   for scratch, warm (lr 1e-2), warmlo (lr 3e-3); from claims y_* and fb_y_*. Plus one sentence on the ft builder
   (capable on the new region, never certified) and on why scratch PrudentBots failed (old-region copy certificate).
7. figures/probe_drift — exploratory probe (ran before Stage 1): drift at first certificate break, PrudentBots vs
   FairBots; breaks are in the cooperation margin, certified DefectBot defection survives.
8. figures/retention — secondary (put in a later "Additional checks" section): winners' certificates are fragile under
   mutation for both types; selection maintains the certified share.

## Sources
- results/report_text.json: narrative (title, headline, assessment, question, decision_rule, methods, results,
  limitations, deviations) + every quoted number with id/value/text/source. Use these numbers only; do not compute new
  ones. Round numbers to 4 significant figures as given.
- report_summary.json, claims_manifest.json (each claim -> source file + key).
- results/analysis10.json (verdicts P1-P3, per-regime window stats, events), results/stage1/stage1.json,
  results/market/eval10.json, results/probe/probe10.json, results/preregistration.json.
- figures/<bundle>/{plot.py, data.json, <bundle>.html, alt.txt}; figures/entity_colors.json (colour map: keep
  FairBot = #988453 family, PrudentBot = #2E6E4E family as in the bundles).
- data-sources paths are worktree-root-relative: experiments/experiment-10-5k81pq/<path>.

## Required content checks
- Verdict table for P1, P2, P3 with the pre-registered rule, the measured value [95% seed-bootstrap interval] and
  PASS/FAIL, as in results/report_text.json decision_rule + results.verdicts.
- State the deviations (results/report_text.json "deviations") in a short Method/audit area, not in the opening.
- The probe is exploratory and ran before Stage 1; label it so.
- FairBot-vs-PrudentBot comparisons cross rounds (CooperateRock weight 11 vs 1 also changed); say so beside the
  slide figure.
- Resources: link the round-9 report as the comparison (do not invent URLs; refer to it by name "Round 9 report" with
  no link if no relative link is available), W&B project https://wandb.ai/keenanpepper/prisoner-exp-exp_01m9m17cmqe4bsaa1shb5k81pq,
  cluster artifact paths as plain text.
