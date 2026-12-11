# Neural FairBot round 6: certified commitments inside a capable core

Experiment `exp_01m9jf6zhhfs9a4rzazk52j55v`, 2026-12-11. Follows round 4 (`exp_01m9hhap0mety85j5g2ybk0r2r`).

## What this is

Agents are single MLP cores f(s_me, s_DR, c) -> 4 logits (2 hidden layers of 64, 4740 parameters) playing a
prisoner's dilemma in which cooperating means playing a cell-specific codebook action k(c) on a public 8x8 grid, so
cooperation needs a nonlinear computation. Verification is sound bound propagation through the opponent's whole core
(IBP-cert: best of CROWN and IBP per cell, mutual recursion through interval fixed points), compared with an opaque
operator-norm verifier (Norm-cert), sampling at 8 contexts (Sample-check) and no verification (V0).

Main results (details in `report_summary.json`, every number traced in `claims_manifest.json`):

* **Certified cooperation exists in a capable core.** Supervised FairBot MLP cores (31/40 seeds self-certify under
  IBP/CROWN) pass the pre-registered M1 rule under IBP-cert at step 0: copy and other-seed certified cooperation 1.0,
  capability 0.9999. IBP-cert verifies none of the 1-cell sleeper forgers (Sample-check verifies 0.06771 of them), and
  sleepers get essentially no trigger-region cooperation under IBP-cert (<1e-5) but 0.06723 under Sample-check. The clamp distance is 0.07159 (median, 24/24 agents), 13.4x the hand-built gated reference (0.005341).
* **Payoff training neither finds nor keeps it.** Every Stage 2 population fails M1 with zero certified cooperation
  (IBP-cert or Norm-cert, from scratch or from the FairBot bank, and V0). Norm-cert certifies none of the 40 FairBot
  cores, so Norm-cert from the bank never has certified cooperation; its capability falls from 0.9999 to 0.3073. FairBot-initialised learners lose cooperation
  after a median relative weight drift of 0.000471 (lr 1e-4) / 0.000438 (lr 1e-5), about 150x below their clamp
  distance; neither the logit penalty nor the extra opponents drive this (exploratory controls), and learner-only
  cross-play ends in mutual defection.
* No successor learns certified cooperation with any host (M5 = 0 [0, 0] for all three hosts).

## Layout

| Path | Contents |
|---|---|
| `src/core6.py` | Game (codebook PD), MLP core, sound IBP / CROWN / norm bounds |
| `src/world6.py` | Verification modes and the interval fixed point (mutual recursion) |
| `src/train6.py` | Population training (learners, rocks, in-ball forgers, sleepers; W&B logging; snapshots) |
| `src/eval6.py` | Frozen-population probes: M1 basic, M2 sleepers, M3 clamp, M4 tightness, forgers, successor (pop) |
| `src/clamp6.py` | Clamp-distance search (projected Adam over relative L2 balls, fixed linear probe constraint) |
| `src/refs6.py`, `src/build_refs.py` | Supervised FairBot / PrudentBot cores and the gated reference |
| `src/build6.py`, `src/tightness_sweep.py`, `src/map_check.py` | Build checks: width / tightness, FairBot certification, soundness, copy-map at init |
| `src/build_init.py`, `src/make_pop.py` | Certified FairBot bank (learner initialisations) and the frozen FairBot host population |
| `src/launch.py` | Runs several train6 + eval6 jobs on one GPU from a JSON spec in `configs/` |
| `src/erosion_probe.py` | Exploratory erosion probe along a FairBot-initialised trajectory (drift, clamp, tightness per snapshot) |
| `src/analyze6.py` | Per-population table of the pre-registered measures with seed-cluster bootstrap (10k) |
| `src/analyze_erosion.py` | Erosion probe and control summaries |
| `src/plot_pilot.py`, `src/plot_stage2.py` | Figure data + figure bundles under `figures/<name>/` |
| `src/build_evidence.py` | Writes `report_summary.json` and `claims_manifest.json` from the result files |
| `configs/` | Launch specs (`pilot_*.json`, `stage2_*.json`) and erosion job scripts |
| `results/preregistration.json` | Pre-registered Stage 2 measures and M1 rule (written 14:58 UTC, before Stage 2 evaluation) |
| `results/build/` | Build-phase outputs (width, FairBot, soundness, clamp references, bank summary `fb_init24.json`; small `.pt` nets) |
| `results/pilot/`, `results/pilot_raw/` | Pilot table / curves and the fetched raw eval / history files |
| `results/stage2/`, `results/stage2_raw/` | Stage 2 table / curves / erosion steps and the fetched raw files |
| `results/erosion/`, `results/erosion_raw/` | Exploratory erosion probe and controls |
| `results/diag_fbinit_cpu/` | Early CPU diagnostic of FairBot-init erosion (1 seed x 4 learners) |
| `figures/` | Figure bundles (plot.py + data.json + html); `stage2_clamp` is the slide figure |

## How to reproduce

All training / evaluation runs on one GPU per job with the `job-core` image; `$A` is the cluster artifact dir
`/shared/artifacts/silico/experiments/_flat/exp_01m9jf6zhhfs9a4rzazk52j55v`.

1. Build checks (interactive session): `uv run python src/build6.py` (default parts width, fairbot, sound,
   clamp, timing; CROWN bounds, cell gap rho 0.5), `src/tightness_sweep.py`, `src/map_check.py` -> `results/build/`.
2. Pilots: `uv run python src/launch.py configs/pilot_A.json` (from scratch; also builds `$A/bank/refs_H64.pt`),
   `configs/pilot_B.json` (FairBot init; builds `$A/bank/fb_init.pt`), `configs/pilot_A_w2500.json`.
3. FairBot bank for Stage 2: `uv run python src/build_init.py --n 40 --keep 24 --out $A/bank/fb_init24.pt`
   then `uv run python src/make_pop.py --bank $A/bank/fb_init24.pt --out $A/bank/fb_pop24.pt`.
4. Stage 2: `uv run python src/launch.py configs/stage2_A.json` (Bcert, V0, Bcert-fbi, lr/SGD variants,
   successors) and `configs/stage2_B.json` (Ncert, Ncert-fbi); step-0 bank evaluation `configs/stage2_C_bank.json`.
5. Erosion probe and controls: `bash configs/erosion_job.sh`, `configs/erosion_legib_job.sh`,
   `configs/erosion_ctrl_job.sh`.
6. Analysis (pod, after fetching `eval.json`, `history.jsonl`, `map_init.json` per run into `results/*_raw/<run>/`):
   `python src/analyze6.py --src results/stage2_raw --out results/stage2`, `python src/analyze_erosion.py`,
   `uv run python src/plot_stage2.py`, `python src/build_evidence.py`.

Seeds: populations 0, 1, 2 (pilots 0, 1); codebook seed 6060; FairBot bank seeds disjoint from the reference seeds.

## Outputs

* Trained populations, snapshots, eval JSONs: `$A/stage2/<run>/` (`final.pt` holds learner codes `L [S, 8, 4740]`
  + world kwargs; load with `src/eval6.py` / `src/train6.py` `World`), pilots in `$A/pilot/<run>/`.
* FairBot bank and hosts: `$A/bank/fb_init24.pt` (24 certified cores), `$A/bank/fb_pop24.pt` (frozen host),
  `$A/bank/refs_H64.pt` (evaluation references), `$A/bank/code_rocks.pt`.
* Erosion probe: `$A/erosion/<run>/` (snapshots every 5 or 50 steps, `erosion_probe*.json`).
* W&B project `prisoner-exp-exp_01m9jf6zhhfs9a4rzazk52j55v` (training runs with `--wandb 1`).

Slurm jobs: 52218 (pilot A), 52306 (pilot B + warm-up), 52403 (Stage 2 A incl. bank build), 52402 (Stage 2 B),
52477 (bank step-0 eval), 52494 / 52536 / 52545 (erosion probe, tightness, controls). 52125 / 52126 / 52219 failed
at launch and were resubmitted.
