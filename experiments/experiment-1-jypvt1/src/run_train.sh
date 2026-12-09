#!/bin/bash
# Production training: all listed conditions run concurrently on one GPU,
# each process batching 5 seeds. Usage: run_train.sh "C1 C2 C3 C4" [steps]
set -uo pipefail
CONDS=${1:-"C1 C2 C3 C4"}
STEPS=${2:-20000}
cd "$SILICO_EXPERIMENT_RELATIVE_DIR"
O="$SILICO_EXPERIMENT_ARTIFACTS_DIR/runs"
mkdir -p "$O"
echo "[run_train] outputs -> $O ; conds=$CONDS steps=$STEPS"
nvidia-smi --query-gpu=name,memory.total --format=csv
pids=()
for c in $CONDS; do
  uv run python src/train.py --cond "$c" --seeds 0,1,2,3,4 --steps "$STEPS" --out "$O/$c" >> "$O/$c.log" 2>&1 &
  pids+=($!)
  sleep 2
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
for c in $CONDS; do echo "== $c"; grep -E "^\[(wandb|done)" "$O/$c.log"; tail -2 "$O/$c.log"; done
exit $rc
