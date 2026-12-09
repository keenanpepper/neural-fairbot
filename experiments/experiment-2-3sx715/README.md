# Neural FairBot round 2: equivariant readers and in-ball forgers

Experiment `exp_01m9e6bfb1ehev3n34be3sx715`, follow-up to round 1 (`exp_01m9dt4yd2fz194cqq3hjypvt1`).
Small agents play a one-shot Prisoner's Dilemma by reading the opponent's weights and outputting P(cooperate).
Round 1 found that GRU readers of flattened weights became similarity readers. Round 2 asks whether a better reader
format plus real forger pressure yields functional trust: cooperating with opponents that will cooperate back, at
any weight distance, and refusing near-copies that defect.

Status: in progress. Results are filled in below as stages complete.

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
- `src/analyze2.py`: seed-bootstrap aggregation and the pilot go-forward rule.

Cluster artifacts: `/shared/artifacts/silico/experiments/_flat/exp_01m9e6bfb1ehev3n34be3sx715` (`$ART`).
