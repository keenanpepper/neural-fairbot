#!/bin/bash
# One GPU: Part 3 rank control (3 configs, background) concurrently with the randomised-grounding pilots
# (V-sim-rg, V-cert-rg; 2 seeds x 8 learners x 5k steps) and their reduced evaluation (basic, slide33, forger).
set -uo pipefail
cd "$SILICO_EXPERIMENT_RELATIVE_DIR" 2>/dev/null || true
echo "[pilotB+rank] $(date -u) job=${SLURM_JOB_ID:-local}"
bash src/run_rank_control.sh > "$SILICO_EXPERIMENT_ARTIFACTS_DIR/rank_control_driver_${SLURM_JOB_ID:-local}.log" 2>&1 &
RK=$!
sleep 20
SEEDS=0,1 EVAL=1 EVAL_EXTRA="--probes basic,slide33,forger" bash src/run4.sh pilot 5000 "sim:rand cert:rand"
wait $RK
cat "$SILICO_EXPERIMENT_ARTIFACTS_DIR/rank_control_driver_${SLURM_JOB_ID:-local}.log"
echo "[pilotB+rank] end $(date -u)"
