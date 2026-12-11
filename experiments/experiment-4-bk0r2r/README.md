# Neural FairBot round 4: can verified trust be learned, and does verification that can't see inside make agents legible?

Experiment `exp_01m9hhap0mety85j5g2ybk0r2r`. Previous rounds: round 1 `exp_01m9dt4yd2fz194cqq3hjypvt1`, round 2 `exp_01m9e6bfb1ehev3n34be3sx715`, round 3 `exp_01m9g1bbmgef3rtgj5g8axek6z`.

## What this is

In this game, agents play a one-shot Prisoner's Dilemma and read each other's weights. Round 4 adds a built-in verification channel, which takes one of three forms:

- **V-sim** simulates the opponent at depth 1 with optimistic grounding.
- **V-cert** uses sound bounds. These see the transparent part of the opponent exactly and its opaque GRU part only through its worst-case size Omax.
- **V0** has no verification.

The experiment asks two questions:

1. Does payoff training alone produce an unforgeable PrudentBot?
2. Under V-cert, do agents learn to keep their decisions legible?

Part 3 is an evaluation-only control. It re-runs round 3's body-only trust index with preserving variants matched in rank to the defectors.

## Results

The full summary with every number and its source is in `report_summary.json`, and `claims_manifest.json` lists each claim with its source file and key. The published report is the experiment's Results page (`/srv/silico-state/_shared/silico/experiments/exp_01m9hhap0mety85j5g2ybk0r2r/apps/index.html`, built by `build_report.py` in the app dir; a copy of the builder and its static checks is in `report_build/`).

Results at the final scale (V-cert 5 seeds x 8 learners, V-sim 3 seeds x 8 learners, 10k steps; seed-bootstrap 95% intervals):

| Measure | V-cert | V-sim |
|---|---|---|
| Final opaque share | 0.2539 [0.2380, 0.2694] | 0.7517 [0.6097, 0.8659] |
| Held-out clone FTI | 0.1486 [0.0491, 0.2588] | 0.8287 [0.6711, 0.9862] (9 self-cooperating agents, 2 seeds) |
| Forger success at eps 0.2 | 0.75 [0.65, 0.85], every win via the grounding gap | 0.375 [0, 1] over all agents; 1.0 among self-cooperating agents |
| Forger success at eps 0.01 / 0.05 | 0 / 0 | 0 / 0.0833 |
| Self-cooperation | 0.9982 | 0.375 (per seed <0.001, 0.9999, 0.1251) |

- **Legibility emerges (pre-registered rule passes):** V-cert minus V-sim opaque share is -0.4978 [-0.6090, -0.3603].
- **Robust functional trust is not supported in either condition (pre-registered rule fails).** V-cert trusts behaviour-matched but opaque clones only weakly; the clone FTI is above zero, but its lower bound stays below 0.1 after the pre-registered top-up from 3 to 5 seeds. Forgers win through the grounding value at eps 0.2. V-sim mostly collapsed to defection.
- V-cert agents cooperate with copies, FairBot and PrudentBot and defect against DefectBot. Against CooperateBot they split between PrudentBot-like and FairBot-like behaviour (PrudentBot-like fraction 0.475).
- Exploratory legible clones (penalty lam * Omax): V-cert cooperates with passing legible cooperative clones (0.9416 at lam 0.1) and rarely with passing legible defector clones (0.0534, 12 of 40 pass).
- Part 3: rank-5 preserving variants retain 0.7615 (R3), 0.5282 (R3nc) and 0.5233 (round-2 canonicalised) of the round-3 body FTI. A residual survives, but no population clears the 0.1 lower-bound rule after rank matching.

Compute: 10.45 GPU-hours on H200 across 8 jobs (`results/compute_usage.json`).

## Layout

- `src/agent4.py`: the round-4 agent and world. It computes the logit \(z = a\cdot v + T + O\), the verification modes (none, sim, cert), grounding, the hand-built bots, and the opaque-share decomposition.
- `src/train4.py`: payoff training. Opponents are cross-play learners, rocks, blind and targeted defectors, and in-ball forgers. Training logs go to W&B.
- `src/eval4.py`: the held-out probes:
  - `basic`;
  - `slide33`;
  - `walks`: pres, def, tdef, bpres and bdef at radii 0.15 and 0.30;
  - `hclone`: held-out clones;
  - `forger`: budgeted forger at eps 0.01–0.8;
  - `hclone_stats`;
  - `lclone`: legible clones, exploratory.
- `src/verify4.py`, `src/smoke4.sh`: numerical smoke checks. They confirm that verification matches direct evaluation, that the bounds are sound, that recursion stops at depth 1, and that slide 33 is reproduced. Output is in `results/smoke/verify4_cpu.json`.
- `src/rank_control.py`, `src/analyze_rank.py`: Part 3. Body-only preserving walks restricted to rank k on round-2 and round-3 populations.
- `src/analyze4.py`: seed-bootstrap aggregation and the pre-registered rules. It writes `summary.json`, `headline.csv` and `forgery_curve.csv`.
- `src/merge_evals.py`, `src/merge_history.py`: merge the Stage 2 seeds 0–2 with the top-up seeds 3–4.
- `src/report_data.py`: writes the plot-ready CSVs in `results/report/`.
- `src/build_summary.py`: writes `report_summary.json` and `claims_manifest.json` from the results.
- `src/compute_usage.py`: totals GPU-hours from sacct and writes `results/compute_usage.json`.
- `src/run4.sh`, `src/run_topup.sh`, `src/run_lclone.sh`, `src/run_rank_control.sh`, `src/run_pilotB_rank.sh`: job entrypoints.
- `src/r3/`: round-3 modules, copied unchanged from `exp_01m9g1bbmgef3rtgj5g8axek6z`. These are the canonicalised GRU format, clones, walks and eval3.
- `results/preregistration.json`: the rules and probe recipes, written before Stage 2 evaluation.
- `results/pilot/`, `results/stage2/`, `results/rank_control/`: raw eval JSONs and training histories (`raw/`), plus the analysed `summary.json` and CSVs. `results/stage2/raw/parts/` holds the per-part V-cert evals (seeds 0–2, seeds 3–4) and the pre-lclone copies.
- `results/report/`: plot-ready CSVs for the report.
- `figures/entity_colors.json`: stable colors for the conditions. `figures/checkpoint-renders/`: figures from the checkpoint cards.

## How to reproduce

All jobs ran on the job-core image with 1 H200 each, using `submit_managed_cluster_job` with entrypoint `cd "$SILICO_EXPERIMENT_RELATIVE_DIR" && bash src/<script>`.

1. Part 3 rank control: `bash src/run_rank_control.sh`. This was job 50481, which timed out. The rerun with the Gram-eigendecomposition projection is folded into `src/run_pilotB_rank.sh`.
2. Pilot A: `SEEDS=0,1 EVAL=1 bash src/run4.sh pilot 5000 'none:opt sim:opt cert:opt'` (job 50525).
3. Pilot B, randomized grounding: `bash src/run_pilotB_rank.sh` (job 50840). This job runs the Part 3 rank control concurrently. Its populations are `pilot/Vsim-rg` and `pilot/Vcert-rg`.
4. Stage 2:
   - `SEEDS=0,1,2 EVAL=1 TRAIN_EXTRA='--keep_every 2500' bash src/run4.sh stage2 10000 'cert:opt'` (job 50887);
   - the same command with `'sim:opt'` (job 50888).
5. Exploratory legible clones:
   - `bash src/run_lclone.sh Vcert 0.02,0.1,0.5` (job 50973);
   - `bash src/run_lclone.sh Vsim 0.02,0.1,0.5` (job 50974).
6. Pre-registered top-up of V-cert to 5 seeds: `bash src/run_topup.sh` (job 51152).
7. Analysis, run pod-side after copying the cluster `eval.json` and `history.jsonl` files into `results/*/raw/`:
   ```
   apy src/merge_evals.py results/stage2/raw/eval_Vcert.json results/stage2/raw/parts/eval_Vcert_s012.json results/stage2/raw/parts/eval_Vcert_s34.json
   apy src/merge_history.py results/stage2/raw/history_Vcert.jsonl results/stage2/raw/parts/history_Vcert_s012.jsonl:3 results/stage2/raw/parts/history_Vcert_s34.jsonl:2
   apy src/analyze4.py --raw results/stage2/raw --out results/stage2 --legibility Vcert,Vsim
   apy src/analyze4.py --raw results/pilot/raw --out results/pilot --legibility Vcert,Vsim
   apy src/analyze_rank.py   # results/rank_control
   apy src/report_data.py && apy src/build_summary.py
   ```

## Outputs

Cluster artifacts are under `/shared/artifacts/silico/experiments/_flat/exp_01m9hhap0mety85j5g2ybk0r2r/`:

- `stage2/{Vcert,Vsim}/final.pt` and `stage2_top/Vcert/final.pt` are the trained populations. Each is a dict with the learner codes `L [seeds, 8, P]` and the world kwargs. Load them with `src/agent4.py World(mode=...)` (see `eval4.Evaluator`). `history.jsonl` and `ckpt_s*.pt` snapshots sit alongside.
- `eval_stage2/{Vcert,Vsim}/` and `eval_stage2_top/Vcert/` hold `eval.json` plus the constructed probe objects: `variants_walks.pt`, `hclones.pt` and `lclone_<lam>s.pt`.
- `pilot/` and `eval_pilot/` hold the pilot populations and evals: V0 (`Vnone`), `Vsim`, `Vcert`, `Vsim-rg` and `Vcert-rg`.
- `rank_control/` holds the Part 3 outputs.

W&B: https://wandb.ai/keenanpepper/prisoner-exp-exp_01m9hhap0mety85j5g2ybk0r2r

Compute is listed in `results/compute_usage.json`, which gives GPU-hours per job from sacct.
