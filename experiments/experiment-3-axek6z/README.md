# Neural FairBot round 3: can weight readers learn trust that extends to distant code and resists new defector types?

Draft front page (updated as stages finish).

## What this is
Round 3 of the Neural FairBot thread. Prisoner's-dilemma agents read each other's weights (flat-free formats:
canonicalised GRU `gru_canon`, and a permutation-equivariant graph network reader `gmn` with bounded logits and
node LayerNorm). New training regime R3 adds targeted near-copy defectors, body-only defectors and far-code
functional clones (cooperative clones rewarded under the mirror premise, defector clones honest); R3nc is the same
without clones. The pre-registered rule: lower 95% seed-bootstrap bound of held-out clone FTI or pooled body FTI > 0.1.

## Layout
- `src/core.py`, `src/formats.py`, `src/gmn.py`, `src/walks.py`, `src/clones.py`: agents, formats, variant walks, clone distillation.
- `src/train3.py`: R3/R3nc training. `src/eval3.py`: frozen held-out probes. `src/analyze3.py`: seed-bootstrap analysis.
- `src/verify3.py`, `src/smoke.sh`: numerical checks and smoke test. `src/run_train3.sh`: concurrent train + eval driver.
- `results/smoke/`: smoke summary and GPU numerical checks.

## How to reproduce
- Smoke: `bash src/smoke.sh all` on one GPU (interactive job 47571).
- Pilots: `SEEDS=0,1 EVAL=1 TRAIN_EXTRA="--c_lr 3e-3 --c_nb 32" bash src/run_train3.sh pilot 5000 "gmn:R3 gru_canon:R3"` (and R3nc).

## Outputs
Cluster artifacts: `/shared/artifacts/silico/experiments/_flat/exp_01m9g1bbmgef3rtgj5g8axek6z/` (smoke, smoke_t2, pilot, eval_pilot).
W&B: https://wandb.ai/keenanpepper/prisoner-exp-exp_01m9g1bbmgef3rtgj5g8axek6z
