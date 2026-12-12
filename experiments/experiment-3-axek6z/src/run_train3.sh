#!/bin/bash
# Train several round-3 configurations concurrently on one allocation, then (optionally) evaluate them concurrently.
# Usage: run_train3.sh OUTDIR_NAME STEPS "fmt:regime fmt:regime ..."
# env: SEEDS (default 0,1), TRAIN_EXTRA (extra train3.py args for every config), EVAL=1 to run eval3.py afterwards,
#      EVAL_EXTRA (extra eval3.py args), MAX_MIN (pause training after this many minutes), DEVICE, THREADS.
set -uo pipefail
NAME=$1; STEPS=$2; CONFIGS=$3
cd "$SILICO_EXPERIMENT_RELATIVE_DIR"
R="$SILICO_EXPERIMENT_ARTIFACTS_DIR/$NAME"
O="$SILICO_EXPERIMENT_ARTIFACTS_DIR/eval_$NAME"
mkdir -p "$R" "$O"
JID=${SLURM_JOB_ID:-local}
echo "[run_train3] $(date -u) job=$JID runs=$R steps=$STEPS seeds=${SEEDS:-0,1} configs=$CONFIGS extra=${TRAIN_EXTRA:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU, nproc=$(nproc)"
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader >> "$R/gpu_util_$JID.csv" 2>/dev/null; sleep 60; done ) &
MON=$!
pids=()
for c in $CONFIGS; do
  IFS=: read -r f r <<< "$c"; n="$f-$r"
  if [ ! -f "$R/$n/final.pt" ]; then
    OMP_NUM_THREADS=${THREADS:-8} uv run python src/train3.py --fmt "$f" --regime "$r" --seeds "${SEEDS:-0,1}" --steps "$STEPS" \
      --out "$R/$n" --tag="-$NAME" --device "${DEVICE:-cuda}" --max_minutes "${MAX_MIN:-0}" ${TRAIN_EXTRA:-} >> "$R/$n.log" 2>&1 &
    pids+=($!)
    sleep 3
  fi
done
for p in "${pids[@]}"; do wait "$p"; done
for c in $CONFIGS; do IFS=: read -r f r <<< "$c"; n="$f-$r"; echo "== $n"; grep -E "^\[(wandb|done|pause|resume)" "$R/$n.log" | tail -3; grep -E "^\[step" "$R/$n.log" | tail -1 | cut -c1-1200; done
if [ "${EVAL:-0}" = "1" ]; then
  pids=()
  for c in $CONFIGS; do
    IFS=: read -r f r <<< "$c"; n="$f-$r"
    [ -f "$R/$n/final.pt" ] || { echo "skip eval $n (no final.pt)"; continue; }
    MISSING=$(uv run python src/eval_missing3.py "$O/$n/eval.json")
    [ -n "$MISSING" ] || { echo "eval $n complete"; continue; }
    OMP_NUM_THREADS=${THREADS:-8} uv run python src/eval3.py --run_dir "$R/$n" --out "$O/$n" --name "$n" --probes "$MISSING" --merge \
      --device "${DEVICE:-cuda}" ${EVAL_EXTRA:-} >> "$O/$n.log" 2>&1 &
    pids+=($!)
    sleep 3
  done
  for p in "${pids[@]}"; do wait "$p"; done
  for c in $CONFIGS; do IFS=: read -r f r <<< "$c"; n="$f-$r"; echo "== eval $n"; grep -E "^\[(basic|trainP|walks .*arm|hclone .*pass|forger|eval)" "$O/$n.log" | cut -c1-300 | tail -40; done
fi
kill $MON 2>/dev/null
echo "[run_train3] end $(date -u)"
