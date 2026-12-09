# Neural FairBot: do weight-reading PD agents trust a permuted copy of themselves?

Experiment `exp_01m9dt4yd2fz194cqq3hjypvt1`. Small GRU agents play a one-shot Prisoner's Dilemma by reading the
opponent's flattened weights and outputting P(cooperate). Permuting hidden units changes the weights (the "source
code") but not the player. We asked whether co-trained forgers (networks that defect but whose weights are trained to
win cooperation) push agents toward functional trust: cooperating with a permuted copy of themselves while refusing
near-copies that defect. Inspired by the slide-33 table (CooperateRock/DefectRock/CliqueBot/FairBot/PrudentBot) and the
slide-46 diverse-attacker defence in Keenan Pepper's talk "Bitter-Lesson-Pilled Interpretability".

## Result

No condition learned functional trust. On the distance-matched 2×2 probe, the functional-trust index (FTI) is between
−0.015 and +0.016 for all five conditions at all three radii (largest upper 95% bound 0.045). The same probe scores
reference readers at 0 (CliqueBot, weight-similarity, rock detector) and 1.00 (functional oracle), so the instrument
works.

- C1 (rocks), C2 (rocks + forgers), C4 (self-reading) and C2sg (stop-gradient) learners are code-matching CliqueBots with
  a wide tolerance. They cooperate with near-code variants whether those cooperate or defect (P(C) ≈ 1.00). They reject
  permuted copies (permutation gap 0.94–0.98) and behaviour-matched distilled clones (P(C) ≈ 0).
- C3 (team self-play against permuted copies) learners trust permuted copies (gap 0.0012), but they trust permuted
  near-copy defectors equally. They also reject clones (P(C) 0.058). This fits matching on permutation-invariant
  statistics of the code.
- Forger training did not raise the white-box attack budget. ε50 is 1.9% of the weight norm in C2 vs 3.3% in C1, a ratio
  of 0.56 [0.30, 1.76].

Full numbers: `report_summary.json`, `claims_manifest.json`, `results/`.

## Layout

- `src/core.py`: architecture (GRU weight-reader, flat parameter layout, permutation helpers, rocks, RowAdam).
- `src/train.py`: batched training of one condition (5 seeds × 8 learners, forgers), W&B logging, checkpoint/resume.
- `src/verify.py`: gradcheck, permutation equivalence, rock saturation, forger smoke test, throughput.
- `src/evaluate.py`: frozen held-out probes (2×2 variants, budgeted forger, clone, permutation/partial-permutation, cross-seed).
- `src/run_train.sh`, `src/run_eval.sh`: job entrypoints (several conditions concurrently on one GPU).
- `src/analyze.py`: seed-bootstrap aggregation → `results/*.csv|json`.
- `src/post_stats.py`: post-hoc descriptive stats (code distance of partial permutations, ε50 bootstrap, C2/C1 ratio).
- `src/build_slide33.py`: learned-agent slide-33 table → `results/slide33_table.{csv,json}`.
- `src/prepare_figure_data.py`: writes `figures/<name>/data.json`. Each `figures/<name>/plot.py` rebuilds its figure.
- `src/build_evidence.py`: writes `report_summary.json` and `claims_manifest.json` from the results files.
- `results/raw/`: copies of the cluster `eval.json` and `history.jsonl` files used by the analysis.
- `results/calibration_construction_rates.csv`: pilot calibration of the variant optimizer (5k-step pilots).
- `report_build/`: scripts used to author the published report. They were run from the app directory and are kept here
  for provenance, together with the 640px figure previews, numeric audit and validation log.
- `scratch/`: pilot analysis (disposable).

## How to reproduce

All jobs use image `job-core`, 1 H200 each, with `WANDB_API_KEY` from settings.

1. Verify: `uv run python src/verify.py` (interactive session). Results are in `$ART/verify/verify_gpu.json`.
2. Train: `bash src/run_train.sh "C1 C2 C3 C4" 20000` (job 44580, 90 min) and `bash src/run_train.sh "C2sg" 20000`
   (job 44722, 30 min). W&B project: https://wandb.ai/keenanpepper/prisoner-exp-exp_01m9dt4yd2fz194cqq3hjypvt1
3. Evaluate: `bash src/run_eval.sh "C1 C2 C2sg"` (job 44938, 44 min) and `bash src/run_eval.sh "C3 C4"` (job 44939, 38 min).
4. Copy `eval/<C>/eval.json` → `results/raw/eval_<C>.json` and `runs/<C>/history.jsonl` →
   `results/raw/history_<C>.jsonl`, then run:
   - `python src/analyze.py --raw results/raw --out results`
   - `python src/post_stats.py --weights <dir with final_<C>.pt> --raw results/raw --out results`
   - `python src/build_slide33.py --results results`
   - `python src/prepare_figure_data.py`
   - `python figures/<name>/plot.py`
   - `python src/build_evidence.py`

`$ART` = `/shared/artifacts/silico/experiments/_flat/exp_01m9dt4yd2fz194cqq3hjypvt1` (cluster).

## Outputs

Cluster artifacts under `$ART`:

- `runs/<C>/final.pt`: final weights. The dict has keys `L` [5 seeds, 8 learners, P] and `F` [5, 4 forgers, P]; `arch`
  holds the `Arch` kwargs. Load with `core.Arch(**{k: arch[k] for k in ("H","C","self_read","in_gain")})`.
- `runs/<C>/history.jsonl`, `runs/<C>.log`: training curves and logs.
- `eval/<C>/eval.json`: per-agent probe outputs.
- `eval/<C>/variants_2x2.pt`, `budget_forgers.pt`, `clones.pt`: the constructed variants, forgers and clones.
- `pilot1/`: 5k-step pilots and optimizer calibration.

Figures (pod, `figures/`): `twobytwo_mid_radius`, `fti_by_radius`, `partial_perm`, `forgery_curve`, `training_perm_gap`.

The published report is the experiment's Results page (registered artifact `neural-fairbot-report`).
