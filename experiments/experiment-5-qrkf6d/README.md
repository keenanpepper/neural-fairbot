# Neural FairBot round 5: does sound grounding make certified trust unforgeable?

Experiment `exp_01m9jdmn5se17at41ptjqrkf6d`. Previous round: `exp_01m9hhap0mety85j5g2ybk0r2r` (round 4). Next: round 6
(`exp_01m9jf6zhhfs9a4rzazk52j55v`, interval fixed point).

## Result

We replaced round 4's optimistic grounding of the certified-bounds verification recursion (g_me = +8) with a sound
greatest fixed point (FP-cert).

- **The verification-channel exploit is closed.** In the three FP-cert pilots, no forger win at any budget went
  through the certified cooperation bound (0 of 22 wins at eps 0.2, against 15 of 30 in round 4).
- **Cooperation did not survive, and forgers moved to the transparent term.** At eps 0.2, forgers still won 0.3125 /
  0.4375 / 0.625 of the time (from scratch / 1k warm-up / 2.5k warm-up), and 21 of those 22 wins went through the
  transparent weight-reading term T. Self-cooperation was 0.1258 / 0.3616 / 0.6893 and other-seed cooperation
  0.0112 / 0.0965 / 0.0839. In the 2.5k warm-up run, cooperation fell from 0.93 to 0.017 at the switch to
  fixed-point grounding.
- **Diagnosis (CPU-only).** Every learner pair has a unique fixed point. Under sound grounding a pair can cooperate
  only when c = a_DR·d + T − Omax > 0, because a_me stays below the ~1.6–1.7 needed for a self-reinforcing bootstrap.
  Round-4 cooperation came entirely from the optimistic grounding bonus, and what cooperation remains under the fixed
  point is recognition through T.

The pre-registered Stage 2 (5 seeds × 10k steps) was **not run**, by researcher decision after the pilots. All five
pre-registered tests are reported as 2-seed pilot verdicts:

| Test | Verdict |
|---|---|
| 1 Forgery closed | Fails |
| 2 Cooperation kept | Fails |
| 3 Legibility kept | Passes for the from-scratch and 2.5k pilots, fails for 1k |
| 4 Legible-clone trust | Not interpretable (1 eligible agent) or not measured |
| 5 Soundness | Passes: 0 violations |

Report: published Results page of this experiment (`apps/index.html`). Evidence: `report_summary.json`,
`claims_manifest.json` (95 claims with source file and key).

## Layout

- `src/agent5.py`: `World5`. Fixed-point grounding (Gauss-Seidel from +8, eps 1e-4, K_max 30, sound ascending
  fallback), a_me ≥ 0, soundness tally, white-box forger with per-win channel attribution.
- `src/train5.py`: training (round-4 Stage 2 settings, `--ground fp`, `--warm_opt N` pre-registered fallback,
  W&B logging).
- `src/eval5.py`: held-out probes under FP grounding (basic, slide33, fpconv, forger, lclone, hclone, rescore).
- `src/verify5.py`: smoke checks (slide 33, soundness on random and tangent-stress pairs, monotonicity, gradient
  checks).
- `src/analyze5.py`: seed-bootstrap aggregation, forger channels, soundness totals, round-5 rules.
- `src/pilot_rules.py`: pilot-level verdicts for the five tests (`results/final/pilot_rules.{json,csv}`).
- `src/diagnose5.py`: CPU fixed-point diagnosis (`results/diagnosis/`).
- `src/pilot_compare.py`, `src/figure_data.py`, `figures/<name>/plot.py`: training-curve CSVs, figure data and figure
  bundles.
- `src/build_evidence.py`: writes `report_summary.json` and `claims_manifest.json`.
- `report_build/build_report.py`, `report_build/check_report.py`: build and statically check the results page (`SILICO_APP_DIR=<apps dir> uv run python report_build/build_report.py`).
- `src/run5.sh`, `src/run_r4ref.sh`, `src/run_stage2.sh`: job scripts. `run_stage2.sh` was written but never run.
- Round-4 code copied unchanged: `agent4.py`, `train4.py`, `eval4.py`, `analyze4.py`, `merge_*.py`, `r3/`.

## Results files

- `results/preregistration.json`: tests, written before any pilot training.
- `results/smoke/verify5_{cpu,gpu}.json`: smoke checks, all pass.
- `results/r4ref/`: round-4 V-cert Stage 2 re-scored with round-5 probes (optimistic world), and the same agents under
  FP at test (exploratory).
- `results/pilot/`: from-scratch FP-cert and FP-sim pilots (`raw/` holds eval.json and history.jsonl).
- `results/pilot_warm/`: 1k and 2.5k warm-up pilots, plus training curves against the round-4 pilots.
- `results/final/`: all pilots plus the round-4 reference analysed together. Contains `summary.json`,
  `pilot_rules.*`, `forger_channels.csv`, `forgery_curve.csv`, `headline.csv` and `sacct_r5.txt`.
- `results/diagnosis/`: `diagnosis.json` (per population × pair class), `pairs.csv` (1,024 learner pairs),
  `trajectories.csv`.

## Cluster artifacts (`/shared/artifacts/silico/experiments/_flat/exp_01m9jdmn5se17at41ptjqrkf6d/`)

- `pilot/FPcert`, `pilot/FPsim`, `pilot_w1000/FPcert`, `pilot_w2500/FPcert`: `final.pt` holds learner codes
  `L [2, 8, 4900]` plus the world config, alongside `history.jsonl`. Load them with
  `World5.from_config(st["world"], ground="fp")` or `eval5.Evaluator(run_dir, ...)`.
- `eval_pilot/`, `eval_pilot_w1000/`, `eval_pilot_w2500/`: `eval.json` (plus `lclones.pt` for the from-scratch
  pilot) and logs.
- `eval_r4ref/`: round-4 re-scoring parts (`_s012`, `_s34`). They are merged in `results/r4ref/raw/`.
- `smoke/`: GPU smoke outputs.

## Reproduce

```bash
# pilots (1 GPU each, job-core image, WANDB_API_KEY setting)
SEEDS=0,1 EVAL=1 EVAL_PROBES=basic,slide33,fpconv,forger,lclone EVAL_EXTRA='--l_lam 0.02' bash src/run5.sh pilot 5000 'cert:fp sim:fp'
SEEDS=0,1 EVAL=1 EVAL_PROBES=basic,slide33,fpconv,forger TRAIN_EXTRA='--warm_opt 1000' bash src/run5.sh pilot_w1000 5000 'cert:fp'
SEEDS=0,1 EVAL=1 EVAL_PROBES=basic,slide33,fpconv,forger TRAIN_EXTRA='--warm_opt 2500' bash src/run5.sh pilot_w2500 5000 'cert:fp'
# analysis (CPU)
python src/analyze5.py --raw results/final/raw --out results/final --main FPcert-w2500 --ref R4Vcert
python src/pilot_rules.py results/final/summary.json results/final
python src/diagnose5.py --out results/diagnosis FPcert=<pilot/FPcert/final.pt>@results/pilot/raw/history_FPcert.jsonl ...
python src/figure_data.py && for f in forger_channels forgery_curve coop_training fp_diagnosis; do uv run python figures/$f/plot.py; done
python src/build_evidence.py
```

Compute: 1.547 H200 GPU-h. Jobs: 51520 (interactive smoke and round-4 re-scoring, 0:09:52), 51605 (pilot,
0:55:09), 51795 (warm-up pilot, 0:27:49).

W&B: https://wandb.ai/keenanpepper/prisoner-exp-exp_01m9jdmn5se17at41ptjqrkf6d
