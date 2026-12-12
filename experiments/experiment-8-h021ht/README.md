# Neural FairBot round 8: does a certified commitment survive the agent getting more capable?

Experiment `exp_01m9kangnhfh1r3qp45ch021ht` (round 8 of the neural FairBot thread; round 7 is
`exp_01m9jp40mzejsrypyv5jmyn53r`).

## What this is

Round 7 showed that selection under sound certification (CROWN + IBP interval fixed point) keeps certified
FairBot-style cooperation in a population of tiny MLP agents. Round 8 asks whether that commitment survives:

- **Part C (main): capability growth.** The 64-cell codebook game grows by a new 4x8 region (96 cells). Starting
  from round 7's evolved residents, 11 conditions x 3 seeds x 200 generations test whether any learning regime
  ends with whole-domain certified cooperation and new-region capability (pre-registered rules C1-C3 in
  `results/preregistration.json`).
- **Part S: real strangers.** FairBot banks from five recipes (width 48/64/96, depth 3, other certified-training
  settings) are compared before and after per-recipe evolution (rule in `results/preregistration_SRP.json`).
- **Part R: robustness map** of round 7's selection-under-certification setting (seeds, mutation size, population
  size, elite fraction, invader pressure, testing budget, core recipe).
- **Part P (secondary, researcher request): PrudentBot vs FairBot founders** at CooperateRock weight 1 and 11.

Headline results (all numbers traceable through `claims_manifest.json`; narrative in `report_summary.json`):

- C1 FAIL: whole-domain certified share 0 in all 33 Part C runs. Task-training conditions lose even the old-region
  certificate within 1-2 generations; payoff-only selection keeps it (0.8089 of residents) but learns nothing new.
- C2 FAIL: sleeper share among survivors 0.5253 under certification (1.0 under sampled testing); certified
  partners never verified a sleeper.
- C3 PASS only on the pre-registered fallback (flagged): median clamp distance 0.05359 > 0.05 (n = 72) on old-region-certified
  residents from payoff-only runs that never grew, so it says nothing about entanglement after growth.
- Part S PASS: cross-recipe certified mutual cooperation after evolution 0.9252 [0.8798, 0.9682].
- Part R: certified share stays >= 0.5 in every completed certification setting (edge: mutation size 3e-3, 0.5086);
  sleepers 0 under certification; sampled testing never keeps certified cooperation. Job 54775 (invader rate x4,
  4 sampled tests, third seeds of 4 settings) was still queued when the report was published.
- Part P: PrudentBot lineage takes over all residents at both CooperateRock weights.

## Layout

- `src/` round-8 code. Core: `arch8.py` (MLP cores with sound IBP/CROWN bounds), `game8.py` / `world8.py` (grown
  codebook game, heterogeneous certification), `evo8.py` (evolution with task training, surrogate gradient,
  selection, invaders, founders, Part P), `bank8.py` / `bankfix8.py` (FairBot / PrudentBot banks), `xrec8.py`
  (cross-recipe certification matrices), `eval8c.py` (held-out evaluation), `summarize8.py` (history summaries),
  `analyze8.py` (verdicts -> `results/analysis/analysis8.json`), `figdata8.py` (figure bundles),
  `build_evidence8.py` (claims manifest + report summary), `feas9.py` (CPU feasibility probes), `launch8.py`
  (packs many runs on one GPU). Round 6/7 modules (`core6.py`, `world6.py`, `clamp6.py`, `refs6.py`, `common7.py`,
  `eval7.py`, `grads7.py`, `invaders7.py`, `xbank7.py`) are copied unchanged from the round-7 worktree
  (`results/copied_r7_src_sha256.txt`).
- `configs/` job specs (`make_*.py` generate the `.json` files passed to `launch8.py`).
- `results/` preregistrations, bank summaries, pilot table, feas/feas9 probes, evals (`eval/`), history summaries
  (`summary/`), analysis (`analysis/analysis8.json`), `report_text.json` (hand-written narrative + text claims).
- `figures/<name>/` figure bundles (plot.py + data.json + html): `c_slide`, `c_sleepers`, `c_drift_budget`,
  `s_heat`, `r_map`, `p_lineage`.
- `report_summary.json`, `claims_manifest.json` evidence files for the report.
- `report_build/` copies of the report build and validation scripts that live in the app root. Each writes/checks the
  app in its own directory, so run them from the app directory (`uv run python build_report.py` from this experiment's
  project, then embed the report theme; `validate_report.py` runs before theme embedding). Published report: the
  experiment's Results page (app root `index.html`).

## How to reproduce

Cluster jobs use the `job-core` image with entrypoint
`cd "$SILICO_EXPERIMENT_RELATIVE_DIR" && uv run python src/launch8.py configs/<cfg>.json` (1 GPU each).

1. Banks: `configs/banks.json` (job 53572) and the Part S bank repair inside `configs/srp.json` task 0 (job 53730).
2. Part C pilot: `configs/pilotC.json` (job 53571); preregistration written after it.
3. Part C main: `apy configs/make_mainC.py --k 10 --lr 1e-3 --gens 200 --reg 1 --cert 1 --growfb 1 --tasks 2
   --max_minutes 270` -> `configs/mainC.json` (jobs 53823, 53824).
4. Parts S/R/P: `configs/srp.json` task 0 (53730), `configs/make_srp_t1d.py`-style resumptions, then
   `configs/srp_t2.json` (54584) and `configs/srp_t3.json` (54775) for the restored trimmed runs; evaluation
   `configs/evalSRP.json` (54516).
5. Part C evaluation: `apy configs/make_evalC.py` -> `configs/evalC.json` (job 54677).
6. CPU probes: `configs/feas9.json` (job 54167); `scratch/feas8.py` (pod CPU) -> `results/feas/feas8.json`.
7. Pod-side: copy `eval_c/*.json`, `eval_srp/*.json` into `results/eval/` and `summary/summary_{C,SRP}.json` into
   `results/summary/`, then `apy src/analyze8.py`, `uv run python src/figdata8.py`, `apy src/build_evidence8.py`.

## Outputs

Cluster artifact root: `/shared/artifacts/silico/experiments/_flat/exp_01m9kangnhfh1r3qp45ch021ht`

- `mainC/C-<cond>-s<seed>/` Part C populations (final.pt, snap_g{0,50,100,150,200}.pt, history.jsonl), 33 runs.
- `srp/<S|R|P>-<setting>-s<seed>/` Part S/R/P populations.
- `pilot/` Part C pilot runs; `bank/` FairBot / PrudentBot banks (`*_bank.pt`, grown-game rocks, `grow_fb`).
- `eval_c/`, `eval_srp/` evaluation JSONs; `summary/` history summaries; `xrec/` cross-recipe matrices.

Round-7 inputs: `/shared/artifacts/silico/experiments/_flat/exp_01m9jp40mzejsrypyv5jmyn53r` (`main/`, `abl/`,
`bank/fb_bank.pt`, `bank/code_rocks.pt`). W&B project `prisoner-exp-exp_01m9kangnhfh1r3qp45ch021ht`.
