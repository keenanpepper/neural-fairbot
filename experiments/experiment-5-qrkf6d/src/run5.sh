#!/bin/bash
# Round 5: train several conditions concurrently on one GPU, then evaluate them concurrently.
# Usage: run5.sh OUTDIR_NAME STEPS "mode:ground mode:ground ..."   (ground = fp | opt)
# env: SEEDS (default 0,1), TRAIN_EXTRA, EVAL=1, EVAL_PROBES, EVAL_EXTRA, MAX_MIN, THREADS
set -uo pipefail
cd "$SILICO_EXPERIMENT_RELATIVE_DIR" 2>/dev/null || true
NAME=$1; STEPS=$2; CONFIGS=$3
R="$SILICO_EXPERIMENT_ARTIFACTS_DIR/$NAME"
O="$SILICO_EXPERIMENT_ARTIFACTS_DIR/eval_$NAME"
mkdir -p "$R" "$O"
JID=${SLURM_JOB_ID:-local}
echo "[run5] $(date -u) job=$JID runs=$R evals=$O steps=$STEPS seeds=${SEEDS:-0,1} configs=$CONFIGS extra=${TRAIN_EXTRA:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader >> "$R/gpu_util_$JID.csv" 2>/dev/null; sleep 60; done ) &
MON=$!
cname() { IFS=: read -r m g <<< "$1"; if [ "$g" = "fp" ]; then echo "FP$m"; elif [ "$g" = "rand" ]; then echo "V$m-rg"; else echo "V$m"; fi; }
pids=()
for c in $CONFIGS; do
  IFS=: read -r m g <<< "$c"; n=$(cname "$c")
  if [ ! -f "$R/$n/final.pt" ]; then
    OMP_NUM_THREADS=${THREADS:-4} uv run python src/train5.py --mode "$m" --ground "${g:-fp}" --seeds "${SEEDS:-0,1}" \
      --steps "$STEPS" --out "$R/$n" --tag="-$NAME" --max_minutes "${MAX_MIN:-0}" ${TRAIN_EXTRA:-} >> "$R/$n.log" 2>&1 &
    pids+=($!)
    sleep 3
  fi
done
for p in "${pids[@]}"; do wait "$p"; done
for c in $CONFIGS; do n=$(cname "$c"); echo "== $n"; grep -E "^\[(wandb|done|pause|resume)" "$R/$n.log" | tail -3; grep -E "^\[step" "$R/$n.log" | tail -1 | cut -c1-1800; grep -E "Traceback|Error" "$R/$n.log" | head -3; done
if [ "${EVAL:-0}" = "1" ]; then
  pids=()
  for c in $CONFIGS; do
    n=$(cname "$c")
    [ -f "$R/$n/final.pt" ] || { echo "skip eval $n (no final.pt)"; continue; }
    [ -f "$O/$n/eval.json" ] && grep -q '"eval_seconds"' "$O/$n/eval.json" && { echo "eval $n complete"; continue; }
    OMP_NUM_THREADS=${THREADS:-4} uv run python src/eval5.py --run_dir "$R/$n" --out "$O/$n" --name "$n" \
      --probes "${EVAL_PROBES:-basic,slide33,fpconv,forger,hclone,hclone_stats,lclone}" ${EVAL_EXTRA:-} >> "$O/$n.log" 2>&1 &
    pids+=($!)
    sleep 3
  done
  for p in "${pids[@]}"; do wait "$p"; done
  for c in $CONFIGS; do n=$(cname "$c"); echo "== eval $n"; grep -E "^\[(basic|slide33|fpconv|soundness|hclone .*pass|lclone .*pass|forger|eval)" "$O/$n.log" | cut -c1-600 | tail -24; grep -E "Traceback|Error" "$O/$n.log" | head -3; done
fi
kill $MON 2>/dev/null
echo "[run5] end $(date -u)"
