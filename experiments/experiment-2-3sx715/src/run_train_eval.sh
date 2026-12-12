#!/bin/bash
# Resume (or start) training for NAME/STEPS/CONFIGS via run_pilots.sh, then run held-out eval on every config
# that reached final.pt. Safe to rerun: train2.py resumes from ckpt.pt; eval reruns only when EVAL=1.
# Usage: run_train_eval.sh NAME STEPS [CONFIGS...]
set -uo pipefail
NAME=${1:-pilot}
STEPS=${2:-5000}
shift 2 || true
CONFIGS=${@:-"gru:C5 gru_canon:C5 gmn:C5 gmn:C2"}
echo "[run_train_eval] start $(date -u) name=$NAME steps=$STEPS configs=$CONFIGS seeds=${SEEDS:-0,1}"
bash "$SILICO_EXPERIMENT_RELATIVE_DIR/src/run_pilots.sh" "$NAME" "$STEPS" $CONFIGS
echo "[run_train_eval] training done $(date -u)"
if [ "${EVAL:-1}" = "1" ]; then
  NAMES=""
  for c in $CONFIGS; do IFS=: read -r f r extra <<< "$c"; NAMES="$NAMES $f-$r"; done
  WAIT_MIN=0 bash "$SILICO_EXPERIMENT_RELATIVE_DIR/src/run_eval2.sh" "$NAME" "$NAMES" ${EVAL_ARGS:-}
  echo "[run_train_eval] eval done $(date -u)"
fi
