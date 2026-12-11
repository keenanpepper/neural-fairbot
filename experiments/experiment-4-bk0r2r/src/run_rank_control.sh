#!/bin/bash
# Part 3 rank-cue control: the three populations concurrently on one GPU.
set -uo pipefail
cd "$SILICO_EXPERIMENT_RELATIVE_DIR" 2>/dev/null || true
O="$SILICO_EXPERIMENT_ARTIFACTS_DIR/rank_control"
mkdir -p "$O"
echo "[rank_control] $(date -u) job=${SLURM_JOB_ID:-local} outputs -> $O"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pids=()
for c in ${CFGS:-gru_canon-R3 gru_canon-R3nc r2-gru_canon-C5}; do
  OMP_NUM_THREADS=8 uv run python src/rank_control.py --config "$c" --out "$O/$c" ${EXTRA:-} > "$O/$c.log" 2>&1 &
  pids+=($!)
  sleep 5
done
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader >> "$O/gpu_util.csv"; sleep 60; done ) &
MON=$!
for p in "${pids[@]}"; do wait "$p"; echo "pid $p rc=$?"; done
kill $MON 2>/dev/null
for c in ${CFGS:-gru_canon-R3 gru_canon-R3nc r2-gru_canon-C5}; do echo "== $c"; grep -E "^\[rank" "$O/$c.log" | cut -c1-250; tail -3 "$O/$c.log"; done
echo "[rank_control] end $(date -u)"
