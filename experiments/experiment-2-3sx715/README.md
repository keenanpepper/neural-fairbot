# Neural FairBot round 2: equivariant readers and in-ball forgers

Experiment `exp_01m9e6bfb1ehev3n34be3sx715`, follow-up to round 1 (`exp_01m9dt4yd2fz194cqq3hjypvt1`).
Small agents play a one-shot Prisoner's Dilemma by reading the opponent's weights and outputting P(cooperate).
Round 1 found that GRU readers of flattened weights became similarity readers. Round 2 asks whether a better reader
format plus real forger pressure yields functional trust: cooperating with opponents that will cooperate back, at
any weight distance, and refusing near-copies that defect.

Status: in progress (Stage 2 training). Results are filled in below as stages complete.

## Progress

- Stage 0 (supervised capacity check, `results/stage0_table.*`): held-out matched FTI gru 0.045, gru_canon 0.129,
  gmn 0.322 [0.167, 0.515].
- Stage 1 pilots (2 seeds x 8 learners, 5k steps; `results/stage1/`): `pilot_table.*` (compact), `analysis/` (full
  analyze2 output), `raw/` (eval.json + history.jsonl per run; `-unpen` = first GMN pilots without the logit
  penalty, whose logits saturated). Pre-registered rule: lower 95% bound of clone FTI or pooled near FTI > 0.1.
  gru-C5 (near FTI 0.451 [0.438, 0.464]) and gru_canon-C5 (0.510 [0.365, 0.654]) pass; penalised gmn-C5 (0.147
  [0.065, 0.228]) and gmn-C2 (-0.001) do not. Neither GRU reader trusts its cooperative clone (P = 0.004, 0.044).
  The gmn-C2 clone/forger probes were rerun after the partial pilot eval (`eval_gmn-C2.json` now has all probes):
  its cooperative clones pass but it defects against them (P = 0.000), and its defect clones fail to pass (1/16),
  so clone FTI is undefined; forgers succeed at eps <= 0.01 (trust ball smaller than 0.01). The decision is
  unchanged.
- Stage 2: gru-C5 and gru_canon-C5, 5 seeds x 8 learners, 20k steps (constant LR; snapshots every 2.5k steps),
  chained chunks (`src/run_stage2_chunk.sh`: train for 50 min then pause; once `final.pt` exists, run the missing
  probes, each saved on completion) writing to `$ART/stage2/<config>/` and `$ART/eval_stage2/<config>/`.
  Measured throughput with 5 seeds on one H200: about 0.5 s per step including partner refreshes (GPU utilisation
  mostly 10-80%; the workload is latency-bound). Jobs (60-min chunks, then one 150-min job that finishes training and runs
  eval, then a 60-min safety net): gru-C5 45729 -> 45732 -> 45879 -> 45882; gru_canon-C5 45730 -> 45731 -> 45880
  -> 45881. Chunk 1 paused at steps 6401 (gru-C5) and 5801 (gru_canon-C5).
- `src/compare_rounds.py`: round 1 vs round 2 plot-ready tables (round-1 `fti_near_only` = round-2 near FTI;
  radii and forger budgets are fractions of the agent's weight norm in both rounds).

## Reader formats (`src/formats.py`, `src/gmn.py`)

- `gru`: round-1 GRU (32 hidden units) reading the opponent's flattened weights in chunks of 16 (P = 4833).
- `gru_canon`: same GRU; the opponent's hidden units are first sorted by readout weight, ties broken by the norm of
  the unit's incoming rows (applied to every opponent, including itself).
- `gmn`: graph metanetwork built only from four 2-layer MLPs (node encoder, edge message, node update, readout;
  node width 16, hidden width 24, 3 rounds of message passing, P = 5449). The opponent is presented as its
  parameter graph: neurons are nodes, weights are edge features, biases are node features; input/output neurons
  carry fixed random role tags, hidden neurons are anonymous; fixed identity edges link the input/output neurons
  that carry the same node-state dimension across sub-MLPs. Hidden-neuron permutations of the opponent leave the
  reading unchanged by construction.

## Layout

- `src/core.py`: round-1 GRU architecture (copied unchanged), payoff, rocks, per-row Adam.
- `src/gmn.py`, `src/formats.py`: GMN and the common reader interface (incl. canonicalisation).
- `src/walks.py`: sphere-walk variant construction (never uses the evaluated agent's response) and the in-ball
  white-box forger.
- `src/verify2.py`: permutation, gradient, factorisation and throughput checks.
- `src/stage0.py`, `src/run_stage0.sh`: Stage 0 supervised capacity check.
- `src/train2.py`, `src/run_pilots.sh`: game training (regimes C1, C2, C5).
- `src/eval2.py`, `src/run_eval2.sh`: held-out probes (matched pair at held-out radii, clone pair, forgery curve,
  cross-seed matrix, rocks).
- `src/analyze2.py`: seed-bootstrap aggregation and the pilot go-forward rule (`--rule_configs` restricts the rule
  to the listed configs; results are keyed by eval file name).
- `src/pilot_table.py`: compact per-config table from `analyze2` output.
- `src/run_pilot_finish.sh`, `src/run_train_eval.sh`: Stage 1 resume + eval drivers.
- `src/run_stage2_chunk.sh`, `src/eval_missing.py`, `src/rerun_gmnC2_clone.sh`: Stage 2 chunk driver (train until
  paused, then run whichever probes are missing), probe bookkeeping, and the gmn-C2 pilot clone/forger rerun.
- `src/logit_check.py`: logit saturation statistics for trained populations.

Cluster artifacts: `/shared/artifacts/silico/experiments/_flat/exp_01m9e6bfb1ehev3n34be3sx715` (`$ART`).
