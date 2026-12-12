# Neural FairBot round 3: can weight readers learn trust that extends to distant code and resists new defector types?

Front page for experiment `exp_01m9g1bbmgef3rtgj5g8axek6z`.

## Result
No configuration learned to trust functional clones (held-out clone FTI 0.029 for R3, 0.001 for R3nc). R3nc passes the
pre-registered rule on body FTI (0.182, 95% seed-bootstrap interval 0.138 to 0.218); R3 fails (0.105 [0.052, 0.168]).
The round-2 canonicalised GRU population, re-probed with the same probes, scores 0.257, so the refusal of body-only
defectors is not a gain from round-3 training. Clone training lowered body FTI and made agents easier to forge
(eps50 <= 0.01 for R3 vs 0.126 for R3nc). Post hoc: body FTI peaks at 5k steps and declines with longer training;
body-only defectors still make low-rank edits, a possible alternative cue. Full summary: `report_summary.json`;
every number in the report maps to a source key in `claims_manifest.json`. Compute: 9.72 H200 GPU-hours.

## What this is
Round 3 of the Neural FairBot thread. Prisoner's-dilemma agents read each other's weights in two permutation-robust
formats: canonicalised GRU weights (`gru_canon`) and a permutation-equivariant graph network reader (`gmn`, bounded
logits and node LayerNorm). The new training regime R3 adds targeted near-copy defectors, body-only defectors and
far-code functional clones (cooperative clones rewarded under the mirror premise, defector clones answered honestly);
R3nc is the same regime without clones. Pre-registered rule: the lower 95% seed-bootstrap bound of held-out clone FTI
or of pooled body FTI is above 0.1.

## Stages
1. Smoke (interactive job 47571): numerical checks, one short run per format.
2. Stage 1 pilots: 2 seeds x 8 learners, 5k steps, for `{gmn, gru_canon} x {R3, R3nc}` (jobs 47706, 47707). Both
   `gru_canon` configs passed on body FTI; neither `gmn` config passed. Summary: `results/stage1/summary.json`.
3. Stage 2: `gru_canon-R3` and `gru_canon-R3nc` at 5 seeds x 8 learners, 20k steps. Training ran as seed-disjoint
   parts on two GPUs (jobs 48019, 48020), merged by `src/merge_runs.py` / `src/merge_histories.py`, then evaluated
   with all held-out probes (jobs 48455, 48456). The same jobs re-probed the round-2 Stage 2 populations (`gru-C5`,
   `gru_canon-C5` from `exp_01m9e6bfb1ehev3n34be3sx715`) with the round-3 probes (walks, held-out clones, forger).
4. Post-hoc snapshot diagnostic (jobs 49254, 49255): body-only probe on the Stage 2 snapshots at 5k/10k/15k/20k steps
   (`src/run_snap_eval.sh`), analysed into `results/snaps/`. Change-structure profiles and the rank-cue check are CPU
   analyses of the Stage 2 eval files (`src/rank_cue.py`).

## Layout
- `src/core.py`, `src/formats.py`, `src/gmn.py`, `src/walks.py`, `src/clones.py`: agents, formats, variant walks, clone distillation.
- `src/train3.py`: R3/R3nc training. `src/eval3.py`: frozen held-out probes. `src/analyze3.py`: seed-bootstrap analysis.
- `src/compare3.py`: round 1/2/3 comparison tables. `src/make_figure_data3.py`, `src/make_train_curves.py`: plot-ready data.
- `src/verify3.py`, `src/smoke.sh`: numerical checks and smoke test. `src/run_train3.sh`: train (+ optional eval) driver.
- `src/run_stage2_part.sh`, `src/run_stage2_eval.sh`, `src/merge_runs.py`, `src/merge_histories.py`, `src/eval_missing3.py`: Stage 2 parts, merge, evaluation, round-2 re-probe.
- `results/smoke/`, `results/stage1/`, `results/stage2/`: summaries (`summary.json`), FTI tables, per-cell CSVs, raw `eval_*.json` and `history_*.jsonl`.
- `results/snaps/`: snapshot probe summary, `body_fti_by_step.csv`, `snap_basic.csv`, `snap_extras.json`.
- `results/stage2/change_structure.csv`, `results/stage2/rank_cue.json`: change-structure profiles and rank-cue check.
- `results/compute_usage.json`: per-job GPU-hours from sacct.
- `results/compare/`: cross-round tables (`table3.csv`, `headline.csv`, `by_radius3.csv`, `forgery3.csv`, `compare3.json`).
- `figures/<name>/`: figure bundles (`data.json`, `plot.py`, HTML, alt text); `figures/entity_colors.json`.

## How to reproduce
- Smoke: `bash src/smoke.sh all` on one GPU.
- Pilots: `SEEDS=0,1 EVAL=1 TRAIN_EXTRA="--c_lr 3e-3 --c_nb 32" bash src/run_train3.sh pilot 5000 "gmn:R3 gru_canon:R3"` (and R3nc).
- Stage 2 training: `bash src/run_stage2_part.sh "stage2_s012:0+1+2:gru_canon:R3" "stage2_s01:0+1:gru_canon:R3nc"` and
  `bash src/run_stage2_part.sh "stage2_s34:3+4:gru_canon:R3" "stage2_s234:2+3+4:gru_canon:R3nc"` (one H200 each).
- Stage 2 merge + eval: `R2CFG=gru_canon-C5 bash src/run_stage2_eval.sh gru_canon:R3 stage2_s012:3 stage2_s34:2` and
  `R2CFG=gru-C5 bash src/run_stage2_eval.sh gru_canon:R3nc stage2_s01:2 stage2_s234:3`.
- Analysis (CPU): copy `eval.json` / `history.jsonl` into `results/stage2/raw/` as `eval_<cfg>.json` / `history_<cfg>.jsonl`
  (round-2 re-probes as `eval_r2-<cfg>.json`), then
  `python src/analyze3.py --raw results/stage2/raw --out results/stage2 --rule_configs gru_canon-R3,gru_canon-R3nc`,
  `python src/compare3.py --stage1 results/stage1/summary.json --stage2 results/stage2/summary.json --r2cmp <round-2 worktree>/results/compare/table.csv --out results/compare`,
  `python src/make_figure_data3.py`, `python src/make_train_curves.py`, and each `figures/<name>/plot.py`.
- Snapshot probe: `CFGS=gru_canon-R3 bash src/run_snap_eval.sh` (and `gru_canon-R3nc`) on one GPU; copy each
  `eval_snaps/<cfg>_s<step>/eval.json` to `results/snaps/raw/eval_<cfg>@s<step>.json`, then
  `python src/analyze3.py --raw results/snaps/raw --out results/snaps --rule_configs none` and `python src/make_snap_data.py`.
- Change structure: `python src/rank_cue.py` then `python src/make_change_profile_data.py`.
- Evidence: `python src/build_evidence.py` (claims manifest); `report_summary.json` is hand-written from the same files.

## Outputs
Cluster artifacts root: `/shared/artifacts/silico/experiments/_flat/exp_01m9g1bbmgef3rtgj5g8axek6z/`
- `smoke/`, `smoke_t2/`, `pilot/`, `eval_pilot/`: smoke and Stage 1 runs and evals.
- `stage2_s012/`, `stage2_s34/`, `stage2_s01/`, `stage2_s234/`: Stage 2 training parts (snapshots every 5k steps).
- `stage2/<cfg>/final.pt`, `stage2/<cfg>/history.jsonl`: merged 5-seed Stage 2 populations.
- `eval_stage2/<cfg>/eval.json`: held-out probe outputs; `eval_r2reprobe/r2-<cfg>/eval.json`: round-2 re-probes.
- `stage2_snaps/<cfg>/snap_s<step>.pt`: merged 5-seed snapshots; `eval_snaps/<cfg>_s<step>/eval.json`: snapshot probes.

W&B: https://wandb.ai/keenanpepper/prisoner-exp-exp_01m9g1bbmgef3rtgj5g8axek6z
