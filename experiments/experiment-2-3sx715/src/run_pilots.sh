#!/bin/bash
# Stage 1 pilots: 2 seeds x STEPS steps, all configurations concurrently on one GPU.
# Usage: run_pilots.sh [OUTDIR_NAME] [STEPS] [CONFIGS...]   config = fmt:regime[:extra-args-with-commas]
set -uo pipefail
NAME=${1:-pilot}
STEPS=${2:-5000}
shift 2 || true
CONFIGS=${@:-"gru:C5 gru_canon:C5 gmn:C5 gmn:C2"}
cd "$SILICO_EXPERIMENT_RELATIVE_DIR"
O="$SILICO_EXPERIMENT_ARTIFACTS_DIR/$NAME"
mkdir -p "$O"
echo "[run_pilots] outputs -> $O ; steps=$STEPS configs=$CONFIGS"
nvidia-smi --query-gpu=name,memory.total --format=csv
pids=(); names=()
for c in $CONFIGS; do
  IFS=: read -r f r extra <<< "$c"
  n="$f-$r"
  extra_args=()
  if [ -n "${extra:-}" ]; then IFS=, read -ra extra_args <<< "$extra"; n="$n-$(echo "$extra" | tr ',=' '__' | tr -d '-')"; fi
  uv run python src/train2.py --fmt "$f" --regime "$r" --seeds "${SEEDS:-0,1}" --steps "$STEPS" --out "$O/$n" --tag="-$NAME" "${extra_args[@]}" ${TRAIN_EXTRA:-} >> "$O/$n.log" 2>&1 &
  pids+=($!); names+=("$n")
  sleep 2
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
for n in "${names[@]}"; do echo "== $n"; grep -E "^\[(wandb|done|pause|resume)" "$O/$n.log" | tail -4; grep -E "^\[step" "$O/$n.log" | tail -2; done
exit $rc
