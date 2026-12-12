# Report numeric audit

All displayed scientific measurements trace to the supplied report contract or results. No untraced numerical claim remains. Counts in figure/table numbering and display-axis tick positions are presentation, not experimental measurements.

## Opening, conditions and method

- Five conditions, five seeds, eight learners per seed, 20,000 steps, four forgers per seed: report_summary.json methods and src/train.py configuration.
- Slides 33 and 46: accepted brief and checkpoint-001.json comparison; no talk URL was supplied or invented.
- GRU dimensions 32 and 16; parameter counts 4833 and 6369; Adam learning rate 0.001; payoffs 5/3/1/0; forger penalty 10 and reseeding every 2000 steps: report_summary.json methods and src/train.py.
- Sphere walk 600 steps, frozen bias, three radii 2/5/10%, eight permutations per variant, 100 permutations for the basic gap: report_summary.json methods; summary_by_condition.json twobytwo configuration; src/evaluate.py.
- Attack 300 steps, three restarts, six budgets 1/2/5/10/20/50%, success cutoffs 0.5 and 0.05: src/evaluate.py budget_forger, supported by results/forgery_curve.csv.
- H200 training 90 + 30 minutes, evaluation two GPUs approximately 44 minutes each: report_summary.json methods.compute. The brief rounded evaluation to approximately 40 minutes; the page follows the source summary.

## Headline and matched-distance figure

- FTI range −0.01538 to +0.01566 and maximum upper 95% bound 0.04506: claims_manifest.json fti_range / fti_max_upper, reproduced from summary_by_condition.json.
- Eligibility >0.5, 39–40 of 40 agents; paired counts 19/21/17/20/12 at 5%: summary_by_condition.json twobytwo; claims_manifest.json elig_* and fti_*_0.05.
- FTI reference values 0/0/0/1: summary_by_condition.json reference_readers on each matched set.
- Every accepted defector has P(defector → agent) <0.05: src/evaluate.py twobytwo acceptance predicate; construction cannot use the agent response.
- Five-seed averaging, 10,000 bootstrap resamples and 95% percentile intervals: src/analyze.py boot/seed_means and report_summary.json methods.statistics.
- Main figure: all 20 means and error intervals retained from the parent bundle and matched to summary_by_condition.json. FTI annotations use four significant figures; n is exact.
- Non-C3 held-out gap range 0.9365–0.9795 and C3 0.001195: summary_by_condition.json basic.perm_gap.

## Partial permutations and forgery

- Partial-permutation 35 means and intervals: parent bundle and results/partial_perm.csv, reconciled with summary_by_condition.json.
- Two-unit non-C3 range 0.8321–0.9093: basic.partial_perm.2.mean.
- C2 distance 0.4252 at two moved units and 1.396 at 32 moved units: post_stats.json partial_perm_distance.C2; C2 cooperation 0.03564 at 32 units: basic.partial_perm.32.mean. This explicitly uses the plotted 32-unit cycle, not the separately sampled full_random statistic.
- Forgery: all 30 means and intervals unchanged from the parent bundle and summary_by_condition.json forger.success_curve.
- ε50 C2 1.852%, C1 3.327%; ratio 0.5565 [0.3031, 1.762]; across-condition range 1.852–4.211%: post_stats.json eps50_bootstrap and eps50_ratio_C2_over_C1. Percentages multiply fractional radii by 100. The comparison was pre-registered; bootstrap uncertainty and ratio calculations are labelled post-hoc and descriptive.

## Table and diagnostic context

- 18 probe opponents: results/slide33_table.csv. All 89 measured means and 178 CI endpoints are rendered directly at four significant figures, with the single missing C1 training-forger cell labelled N/A. Predictions, informative flags and notes are preserved. Attack rows are labelled success rates, not cooperation probabilities.
- All clones pass: summary_by_condition.json clone.pass_rate. The error range 0.001688–0.009223 is the range of condition medians of per-agent held-out mean absolute probability difference, not pooled means. C3 clone trust is 0.05767.
- Cross-seed mutual cooperation values: summary_by_condition.json basic.cross_seed_mutual, also in the table. Action agreement range 0.7863–0.9917: basic.cross_seed_agree.
- Defector readout share 13–79%: results/construction_rates.csv arm=def share_w_out, rounded from 0.13396–0.78780. src/evaluate.py delta_structure defines this as a fraction of squared L2 change norm; the report uses that exact meaning.
- Preserving effective rank about 15 of 16 in W_ih (C1/C2/C3/C2sg), about 30 of 32 in W_hh and C4 W_ih; defector effective rank about 3–7: construction_rates.csv and summary_by_condition.json diagnostics (rounded descriptive ranges).
- Targeted-defector FTI near zero: summary_by_condition.json twobytwo.by_radius.*.targeted.fti.
- At 2%, defector acceptance range 0.1750–0.5250 and paired eligible counts 7–17: construction_rates.csv and summary_by_condition.json; counts are not raw acceptance counts.
- Radius figure: all 15 FTI means and intervals retained from parent bundle and summary_by_condition.json.
- Final in-training gaps 0.9768/0.9418/0.001861/0.9748/0.9877 at step 20000: training_final.json. The report distinguishes these from frozen held-out estimates.

## Validation and presentation

check_report.py checks all 100 plotted y-values, unchanged error bars and colours, source paths, resource-copy identity, table values and key narrative measurements. Four report-only Plotly layouts repair clipped legends without changing observations. All four 640-wide raster previews were visually inspected after repair; legends, labels and axes fit. Full themed report/table rendering in the Lab iframe remains parent/platform verification. No experiment sources or reusable bundles were changed.
