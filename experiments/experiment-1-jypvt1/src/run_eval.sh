#!/bin/bash
# Held-out evaluation of trained populations; listed conditions run concurrently on one GPU.
# Usage: run_eval.sh "C1 C2"
set -uo pipefail
CONDS=${1:-"C1 C2 C3 C4"}
cd "$SILICO_EXPERIMENT_RELATIVE_DIR"
R="$SILICO_EXPERIMENT_ARTIFACTS_DIR/runs"
O="$SILICO_EXPERIMENT_ARTIFACTS_DIR/eval"
mkdir -p "$O"
echo "[run_eval] runs=$R outputs=$O conds=$CONDS"
nvidia-smi --query-gpu=name,memory.total --format=csv
pids=()
for c in $CONDS; do
  uv run python src/evaluate.py --cond "$c" --run_dir "$R/$c" --out "$O/$c" > "$O/$c.log" 2>&1 &
  pids+=($!)
  sleep 2
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
for c in $CONDS; do echo "== $c"; grep -E "^\[" "$O/$c.log" | grep -v "clone .*step"; done
exit $rc
