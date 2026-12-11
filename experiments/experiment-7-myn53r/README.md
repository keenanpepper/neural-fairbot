# Neural FairBot round 7: does selection keep legible commitments that gradient descent can't?

Experiment `exp_01m9jp40mzejsrypyv5jmyn53r`. Builds on round 6 (`exp_01m9jf6zhhfs9a4rzazk52j55v`): same codebook PD
game (8×8 context grid, 4 actions, cooperate = play k(c), T5/R3/P1/S0), same width-64 MLP core, same Bound-cert
verifier (CROWN+IBP over every cell, sound interval fixed point), Sample-check tester and rocks. Round 7 replaces
per-agent gradient training with population selection and compares it with three gradient-only learners.

Status: in progress (pipeline built and CPU-tested; GPU pilot pending round 6 completion).

## Layout
- `src/core6.py`, `src/world6.py`, `src/refs6.py`, `src/clamp6.py`: copied unchanged from round 6
  (hashes in `results/r6_nets/copied_src_sha256.txt`).
- `src/common7.py`: regimes (W-cert, W-test, W-test-shift, W-none), offset-capable verification, batched match play,
  rocks, metrics (certified-copy share, capability, trigger activity).
- `src/evo7.py`: population runs: `--arm sel` (truncation selection + mutation + invaders), `--arm grad --grad
  naive|open|sur` (gradient only), `--arm hybrid` (selection + open-source gradient steps).
- `src/invaders7.py`: sleepers (behavioural edits that defect in 4 trigger cells) and white-box forgers.
- `src/grads7.py`: the three gradient arms and influence-path diagnostics.
- `src/bank7.py`: certified FairBot bank (round 6 recipe, disjoint seeds) and rocks.
- `src/eval7.py`: stranger cross-play matrix, clamp distance, capability of final populations.
- `src/analyze7.py`: curves, final-window summaries, pre-registered verdicts with seed bootstrap.
- `src/launch7.py`: runs many populations concurrently on one GPU from a JSON spec (`configs/*.json`).
- `src/buildcheck7.py`: CPU build checks -> `results/build/buildcheck.json`.
- `results/r6_nets/`: round 6 FairBot / PrudentBot / codebook cores and reference clamp numbers used for CPU tests.

## How to reproduce
1. `uv run python src/buildcheck7.py` (CPU build checks).
2. GPU: `uv run python src/launch7.py configs/pilot.json` (FairBot bank + 9-run pilot, seed 3).
3. Main runs and evaluation: see `configs/main.json` (written after the pilot, with `results/preregistration.json`).

## Outputs
Cluster artifacts under `/shared/artifacts/silico/experiments/_flat/exp_01m9jp40mzejsrypyv5jmyn53r/`
(`bank/`, `pilot/`, `main/`). Filled in as runs complete.
