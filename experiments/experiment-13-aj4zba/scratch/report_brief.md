# Report brief: Round 11b (Neural FairBot), experiment exp_01m9n042wkfk6bvh4hf8aj4zba

HARD DEADLINE: return a validated app tree within ~20 minutes. Keep the page focused; no extras.

## Paths
- EXP (experiment dir): /srv/silico-state/_shared/silico/experiments/exp_01m9n042wkfk6bvh4hf8aj4zba/worktree/experiments/experiment-13-aj4zba
- Output app dir: /srv/silico-state/_shared/silico/experiments/exp_01m9n042wkfk6bvh4hf8aj4zba/apps (write index.html and any assets here; do NOT write manifest.json; do NOT publish)
- Evidence: EXP/report_summary.json (headline, assessment, decision rule, methods, results with findings + evidence text, limitations, deviations, not_run), EXP/claims_manifest.json (every number -> source file + key), EXP/results/report_text11b.json (same text + claims).
- Sources: EXP/results/analysis11b.json (keys: verdicts, runs[<arm>-<cond>-s<seed>][payoff|mutual|certifies] -> final_raw, final_nr, cross{0.5,0.9}, control{...}; secondary[<arm>-<cond>][wd_cert|proof_demand|capability_new|...][per_seed|mean]; ancestry; e_vs_r; sigma_lag; sigma_r11; baseline), EXP/results/posthoc11b.json (willing/legible), EXP/results/posthoc_mut11b.json (mutant retention).
- Figure bundles (each has plot.py, data.json, alt.txt and a themed Plotly <name>.html): EXP/figures/{trajectory, final_recovery, early_purged, ancestry, sigma_compat, willing_legible, mutants}. Entity colors: EXP/figures/entity_colors.json.
- Please author the page with a build script at EXP/src/build_report11b.py that reads these JSON files and figure HTML files at build time and writes the app tree, so the parent can rerun it after refreshing the mutants bundle and report_summary.json. Do not hard-code numbers that come from files.

## Question
Round 11 (exp_01m9mtq09tfzprzaxg4ymgtjtt) faded the predecessors' fitness weight λ from 1 to 0 by gen 100. In conditions C1 and C1sd, predecessor-facing trust collapsed: successors stopped being certified by, and stopped cooperating with, their predecessor FairBots. In C2, where the weight stayed, trust held. Round 11b asks: if λ is set back to 1, does predecessor-facing trust recover?

## Method (two sentences)
From saved Round 11 populations we ran 21 evolutionary market runs of 150 generations each, n = 3 seeds per arm: restore λ = 1 from gen 250 (R) and paired λ = 0 controls (K) for C1 and C1sd; restore-early λ = 1 from gen 150 (E) for C1 and C1sd; and a purged restore (P-C1) from gen 250 after removing every predecessor-compatible resident. Recovery on each primary measure (predecessor payoff, behavioural mutual cooperation, predecessor-certified share of residents) is normalized recovery nr = (x - collapsed)/(C2 baseline - collapsed). The pre-registered rule is: reversible if all restore seeds reach nr 0.9 and the controls stay low; hysteresis if they stay below 0.5; partial otherwise. Ancestry tracing splits recovery into expansion of surviving compatible lineages vs reacquisition by incompatible lineages vs entrants.

IMPORTANT: there are 21 runs (not 24). An earlier progress note said 24; it was wrong.

## Main takeaways (all numbers are in report_summary.json / claims_manifest.json; cite from there)
1. Verdicts (identical on all three primary measures): R-C1 partial, R-C1sd hysteresis, E-C1 partial, E-C1sd reversible, P-C1 hysteresis. Outcomes are all-or-none per seed: a seed either reaches nr ≈ 1 or stays ≈ 0. Recovered R-C1 seeds crossed nr 0.5 at relative gens 80 and 61. All 6 controls stayed collapsed (largest control final nr 0.032).
2. Recovery = expansion of surviving compatible lineages. In all 7 recovered runs, the share of final compatible residents descended from a compatible restoration-time ancestor is 1; reacquisition 0, entrant-derived 0. The purge (0 compatible survivors) blocked recovery in all 3 seeds.
3. Survivors are necessary but not sufficient: 3 of the 10 restore-type runs that had survivors failed. In those, the survivor lineage spread through the population (e.g. R-C1-s0 lineage share 0.827) while its descendants were incompatible (compatible share 0.016).
4. Time away matters in C1sd: restoring at gen 150 recovered 3/3 seeds, restoring at gen 250 recovered 0/3. This is confounded with survivor count (compatible residents at restoration E-C1sd 2/3/4 vs R-C1sd 0/0/1), so it does not separate "time away" from "fewer survivors".
5. Recovered populations are as capable as C2 on the new region (0.961 vs 0.9614). Measures 4–5 (whole-domain certificates, proof demand) stay lost in every arm, as in C2; report them separately and NOT as recovery failures (small table from analysis11b.json secondary wd_cert / proof_demand means, plus C2-baseline).
6. Post hoc (label clearly as post hoc, exploratory):
   a. Legibility, not willingness: collapsed residents are still willing to cooperate if given the verification inputs that certified pre-fade matches (willing share 1 everywhere), but predecessors can no longer prove it (legible share C1 gen 250 0.026). Recovered finals are legible again.
   b. Mutation scale σ (one-fifth-rule self-adaptation) rose 6- to 9-fold right after λ reached 0 in Round 11 (C1 0.00128 -> 0.0111) and stayed flat in C2. In restore runs it fell back only in recovered runs and only after compatibility had already spread (compat share reached 0.5 7–12 generations before σ fell below 0.004). So σ's fall follows recovery; it cannot be the trigger. Caveat: correlational.
   c. Mutant test: at the collapsed populations' own σ (~0.01), 0 of 128 one-step mutants of a compatible resident stay compatible; at 0.001, ~0.96 do; mutants of incompatible residents never become compatible. This suggests that at the post-fade mutation scale, compatibility is barely heritable, which explains why surviving lineages can spread while their offspring lose compatibility. Caveat: post hoc; pre-fade (gen 40) and final-population mutant tests were not completed in time and are pending (list them under "Not run / pending").
7. Framing note (use in discussion, one or two sentences): the contrast between gradient training and selection in this research thread is about whether the training signal can see the verification cliff, not "evolution beats gradient descent". Do not attribute the smoothing surrogate to the researcher (Keenan); it was planner/worker work. Better not to mention the surrogate at all.

## Required displays (in this order)
1. Verdict table: arm, verdict, final certified-share nr per seed, compatible residents at restoration per seed, first crossing of nr 0.5 per seed (censored = "not reached by 150"). This is the plan's required recovery-time table; also give 0.9 crossing times. Source: analysis11b.json.
2. figures/trajectory (required by plan: trajectories per measure, restore vs control vs C2 baseline, per-seed lines) — main text.
3. figures/final_recovery — main text.
4. figures/early_purged — main text (E vs R, purge).
5. figures/ancestry — main text.
6. Secondary measures 4–5 small table (separate, not counted as failures) + capability.
7. Post hoc section: figures/willing_legible, figures/sigma_compat, figures/mutants, each with caveat.
8. Limitations: n = 3 seeds per arm; post hoc mechanism analyses; C1 restore/control runs were not logged to W&B (only some batch runs were); 150-generation censoring (a "hysteresis" seed might recover later); E vs R confounded with survivor count; mutant tests partial.
9. Pending (not run before the deadline): mutant test on Round 11 gen-40 states (timed out) and on restore / restore-early finals (job 55781 still running).
10. Links: W&B example run https://wandb.ai/keenanpepper/prisoner-exp-exp_01m9n042wkfk6bvh4hf8aj4zba/runs/R-C1sd-s0-f8aj4zba-b551ed ; cluster artifacts /shared/artifacts/silico/experiments/_flat/exp_01m9n042wkfk6bvh4hf8aj4zba (market11b/ runs, analysis11b/ collected and post hoc JSON). Prior round: Round 11 report (exp_01m9mtq09tfzprzaxg4ymgtjtt).

## Headline / assessment
Use report_summary.json headline and assessment (partial_signal). In one sentence: restoring λ recovers predecessor-facing trust only where predecessor-compatible residents survived, by expansion of their lineages; in C1sd after 150 generations at λ = 0, and after a purge, it does not recover within 150 generations.

## Checks before returning
- Every number on the page must match report_summary.json / claims_manifest.json / analysis11b.json (4 significant figures max).
- Run the style linter that publish-results specifies on the app tree; fix issues.
- Use \( \) for inline math if any; no em dashes; plain headings.
- Report back: list of files written, build command, and any number you could not trace.
