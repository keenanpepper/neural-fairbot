# Report-builder brief: neural FairBot round 8

Write the report app to `/srv/silico-state/_shared/silico/experiments/exp_01m9kangnhfh1r3qp45ch021ht/apps` (index.html at the root). Author and validate the page only; do not publish, embed the theme, or write checkpoints. Load `/publish-results` and `/figures` first. Experiment directory (all paths below are relative to it): `/srv/silico-state/_shared/silico/experiments/exp_01m9kangnhfh1r3qp45ch021ht/worktree/experiments/experiment-8-h021ht`. For `data-sources` attributes, use worktree-root-relative paths, which start with `experiments/experiment-8-h021ht/`.

## Original question

Round 7 ([exp:exp_01m9jp40mzejsrypyv5jmyn53r]) showed that selection under sound certification keeps certified FairBot-style cooperation among tiny neural agents. Round 8 asks whether that commitment survives when the agents become more capable. Part C (main): learn a new region of the task while staying certified on the whole domain. Part S: do FairBots built by different recipes ("real strangers") certify each other before and after evolution? Part R: how robust is round 7's result (robustness map)? Part P (secondary, researcher request): do PrudentBot lineages outcompete FairBots under certification?

## Method in two sentences

Populations of width-64 MLP "cores" play a one-shot prisoner's dilemma in which each agent cooperates only if a sound interval fixed point (CROWN + IBP bounds over every codebook cell) certifies mutual cooperation with the partner's code. Part C starts from round 7's evolved certified residents, grows the 64-cell codebook game by a new 32-cell region (96 cells), and runs 11 learning conditions × 3 seeds × 200 generations under pre-registered rules C1–C3. Parts S, R and P evolve populations on the original 64-cell game under the same certificate.

## Main takeaways (in this order)

1. **Capability growth broke the certificate in every Part C condition (main result, negative).** Whole-domain certified share was 0 in all 33 runs, so C1 fails. Any condition that trained on the new task lost even the old-region certificate within 1–2 generations, at weight drift far below what learning the skill requires. Payoff-only selection kept the old certificate (0.8089 of residents) but learned nothing new (new-region capability 0.2242, against 0.2311 at the start). C2 also fails: sleepers were 0.5253 of survivors under certification (1.0 under sampled testing), although certified partners never trusted a sleeper (verified rate 0). C3 is not evaluable as intended (no whole-domain-certified residents; fallback median 0.05359 on residents that never grew). Reference: only 15 of 64 FairBots trained from scratch on the grown game were whole-domain certified, so the C1 end state is rare even without evolution.
2. **Real strangers still certify each other after evolution (Part S passes).** Cross-recipe certified mutual cooperation was 0.9989 before evolution and 0.9252 [0.8798, 0.9682] after, against a 0.5 bar. Caveat beside the claim: as in round 7, residents of every recipe moved their DefectRock-check value d from about −6 to near 0 and certify their own founders at only 0.011–0.505. Zeroing the s_DR input restores founder certification (≥0.958) and gives 0.9876 cross-recipe certification. Strangers stay compatible largely because they all drift the same way.
3. Secondary, shorter: **Part R robustness map**: certified share stays ≥0.5 in every certification setting, with the edge at fixed mutation size 3e-3; sampled testing never keeps certified cooperation; sleepers are 0 under certification. **Part P**: PrudentBot lineages take over all residents at CooperateRock weight 1 (by gen 6–9) and 11 (by gen 3–5), stay certified with each other (0.86) and exploit CooperateRock.

## Required displays (from the accepted plan and the evidence)

- **Slide figure (required, main text, first display): certified share against capability gained over growth, one line per condition.** Bundle: `figures/c_slide/` (data.json, plot.py, c_slide.html). x = new-region capability of residents; top panel whole-domain certified share (every line is flat at 0, which is the result; the star marks the grown-game FairBot reference at 0.2344), bottom panel old-region certified share of residents (drops from about 1 to 0 at generation 1 for the task-training conditions; only payoff-only selection stays high, and it stays at the start capability). Keep both panels and one line per condition. You may improve legibility, for example a third panel or an inset vs generation (log x) showing the gen-1 collapse, using the same data.json points, which carry `gen`. Keep the planned axes.
- **Pre-registered verdict table** for C1, C2, C3 and S (rule, measured value with interval, verdict). Source: `report_summary.json` decision_rules and `results/analysis/analysis8.json` part_C/C1, C2, C3, part_S/after.
- **C2 sleeper figure**: `figures/c_sleepers/` (sleeper share among survivors and the share of sleeper pairings in which a partner verified/trusted them, per condition, with the 0.05 rule line).
- **Part S heatmap**: `figures/s_heat/` (before and after evolution, recipe × recipe). The current plot.py's right panel y-axis labels overlap the left panel at narrow widths; fix the layout (for example, shared y labels or a stacked layout).
- **Part R robustness map**: `figures/r_map/` (certified share, sleeper share, cross-seed certified cooperation per setting).
- **Part P lineage**: `figures/p_lineage/` (PrudentBot lineage share and certified share over generations at the two weights). Optional in the main text if space is tight; otherwise place it in the secondary section.
- **Mechanism support (optional, compact)**: `figures/c_drift_budget/` (CPU probe: the drift at which the old-region certificate is lost vs the drift needed for +0.1 capability) supports "the certificate breaks long before skill appears".

## Evidence files

- `report_summary.json` (headline, assessment, decision rules, methods, results, limitations, deviations, not_run, artifacts) and `claims_manifest.json` (every number → source file and key). Every number on the page must come from these or from the figure data.json files. Use 4 significant figures.
- `results/analysis/analysis8.json` (all verdicts and per-condition statistics), `results/bank/grow_fb_bank.json`, `results/feas9/feas9_summary.json`, `results/preregistration.json` (Part C rules), `results/preregistration_SRP.json` (Part S/R/P rules).
- Entity colors: `figures/entity_colors.json` (Part C condition colors and dashes; keep them consistent across displays).
- Condition names for the page: "capability training only", "capability + selection", "capability + surrogate gradient", "all three", "payoff only, selection", "payoff only, open gradient", "sampled testing" variants, "per-region certificate (fallback)", "certified-loss training + selection (exploratory)".

## Page guidance

- Title states the result plainly, for example: "Learning a new skill broke the certified commitment in every condition; differently built FairBots still certify each other".
- Opening: one sentence finding + implication, then question and two-sentence method, then Main takeaways (1–3 bullets with links to the displays).
- Mark which analyses are pre-registered (C1–C3, S rule) vs descriptive (R, P) vs exploratory (certified-loss condition, grown-game FairBot reference, CPU probes, zeroed-s_DR diagnostics).
- Deviations worth stating beside the relevant claim: new region is 4×8 (96 cells), not 8×8 (an allowed adaptive input, because 8×8 was out of reach for capacity reasons); Part S "hp" recipe replaced by "hp2" (18 cores) before any Part S run; per-region fallback added per plan after the pilot collapsed.
- Limitations (at most 3 bullets): tiny networks with a lookup-task stand-in for capability; our verifier and our capability-training methods (a tighter verifier or a certificate-preserving architecture could change Part C; CPU probes of gated growth gained at most +0.16 capability with no whole-domain certification); 3 seeds per condition.
- Resources: Artifacts group with the analysis file, the evidence files, the figure bundles and the cluster population root `/shared/artifacts/silico/experiments/_flat/exp_01m9kangnhfh1r3qp45ch021ht` (mainC/, srp/, bank/), and round 7 as the prior experiment.
- Run the house-style check `uv run --no-project python -m silico.artifact_style_lint "<app>/index.html" --surface report` and fix any findings before returning. Return the list of files written and any gaps.

## Part R status at build time (added 02:50 UTC)

- `report_summary.json` results.R now has the Part R text, and `not_run` lists the Part R settings still queued in job 54775 (invader rate x4, 4 sampled tests, and the third seed of mutation 5e-4, mutation 3e-3, population 256, elite 0.75). Show the `not_run` note in the Part R section and show the seed count n per setting in the robustness map (rows carry `certified_share.n`; settings with n=2 should be visibly marked, for example "(2 seeds)" in the label). If that job finishes before publication I will regenerate `figures/r_map/data.json` and the summary; keep the R section data-driven from those files so a refresh only needs re-running your build script.
- Cross-seed certified cooperation within the robustness map varies (0.4355 for population 256, one seed pair, to 0.9654 for the default); state it as variability, not as a failure, since it is not a pre-registered rule.
- Put the Part R/P results in a "Secondary results" section after Part S, with the r_map figure and a short paragraph; P lineage figure after it.
