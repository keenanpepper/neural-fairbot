#!/bin/bash
# Stage 2 training part: runs two seed-disjoint training groups concurrently on one GPU (training only).
# Usage: run_stage2_part.sh "NAME1:SEEDS1:fmt:regime" "NAME2:SEEDS2:fmt:regime"   (SEEDS use '+' as separator, e.g. 0+1+2)
# Outputs $SILICO_EXPERIMENT_ARTIFACTS_DIR/<NAME>/<fmt>-<regime>/final.pt; merge afterwards with src/merge_runs.py.
set -uo pipefail
cd "$SILICO_EXPERIMENT_RELATIVE_DIR"
export TRAIN_EXTRA="--c_lr 3e-3 --c_nb 32 --keep_every 5000"
export MAX_MIN=${MAX_MIN:-285}
export EVAL=0
pids=()
for spec in "$@"; do
  IFS=: read -r name seeds f r <<< "$spec"
  SEEDS=${seeds//+/,} bash src/run_train3.sh "$name" "${STEPS:-20000}" "$f:$r" > "$SILICO_EXPERIMENT_ARTIFACTS_DIR/run_${name}.out" 2>&1 &
  pids+=($!)
  sleep 5
done
for p in "${pids[@]}"; do wait "$p"; done
for spec in "$@"; do IFS=: read -r name seeds f r <<< "$spec"; tail -5 "$SILICO_EXPERIMENT_ARTIFACTS_DIR/run_${name}.out"; done
