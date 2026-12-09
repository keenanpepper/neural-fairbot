#!/bin/bash
# Finish Stage 1 in one GPU allocation per format family. Everything is resumable / idempotent at the file level.
#   PART=gru : resume the GRU pilots (pilot/gru-C5, pilot/gru_canon-C5) and evaluate them
#   PART=gmn : evaluate the first (unpenalised, saturated) GMN pilots for the record, while resuming and evaluating
#              the logit-penalised GMN pilots (pilotz/gmn-C5, pilotz/gmn-C2)
set -uo pipefail
PART=${PART:-gru}
echo "[pilot_finish] part=$PART start $(date -u) rel=$SILICO_EXPERIMENT_RELATIVE_DIR art=$SILICO_EXPERIMENT_ARTIFACTS_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ "$PART" = "gru" ]; then
  SEEDS=0,1 EVAL=1 bash "$SILICO_EXPERIMENT_RELATIVE_DIR/src/run_train_eval.sh" pilot 5000 gru:C5 gru_canon:C5
else
  mkdir -p "$SILICO_EXPERIMENT_ARTIFACTS_DIR/eval_pilot"
  ( WAIT_MIN=0 bash "$SILICO_EXPERIMENT_RELATIVE_DIR/src/run_eval2.sh" pilot "gmn-C5 gmn-C2" \
      > "$SILICO_EXPERIMENT_ARTIFACTS_DIR/eval_pilot/gmn_eval_driver.out" 2>&1; echo "[pilot_finish] unpenalised gmn eval done $(date -u)" ) &
  SEEDS=0,1 EVAL=1 bash "$SILICO_EXPERIMENT_RELATIVE_DIR/src/run_train_eval.sh" pilotz 5000 gmn:C5 gmn:C2
  wait
fi
echo "[pilot_finish] end $(date -u)"
