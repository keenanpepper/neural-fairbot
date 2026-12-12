#!/bin/bash
# Evaluate trained configurations concurrently on one GPU. Waits (up to WAIT_MIN) for each final.pt.
# Usage: run_eval2.sh RUNS_SUBDIR "name1 name2 ..." [extra eval2.py args...]
set -uo pipefail
SUB=${1:-pilot}
NAMES=${2:-"gru-C5 gru_canon-C5 gmn-C5 gmn-C2"}
shift 2 || true
cd "$SILICO_EXPERIMENT_RELATIVE_DIR"
R="$SILICO_EXPERIMENT_ARTIFACTS_DIR/$SUB"
O="$SILICO_EXPERIMENT_ARTIFACTS_DIR/eval_$SUB"
mkdir -p "$O"
echo "[run_eval2] runs=$R outputs=$O names=$NAMES extra=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv
for n in $NAMES; do
  for i in $(seq 1 $(( ${WAIT_MIN:-40} * 2 ))); do [ -f "$R/$n/final.pt" ] && break; sleep 30; done
  [ -f "$R/$n/final.pt" ] || { echo "missing $R/$n/final.pt"; }
done
pids=()
for n in $NAMES; do
  [ -f "$R/$n/final.pt" ] || continue
  uv run python src/eval2.py --run_dir "$R/$n" --out "$O/$n" --name "$n" "$@" > "$O/$n.log" 2>&1 &
  pids+=($!)
  sleep 2
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
for n in $NAMES; do echo "== $n"; grep -E "^\[(basic|pairs|clone .*pass|forger|trainF|eval)" "$O/$n.log" | cut -c1-400; done
exit $rc
