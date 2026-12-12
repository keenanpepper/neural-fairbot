#!/bin/bash
# Stage 2 training chunk: 5 seeds, resumable. Each config pauses cleanly after TRAIN_MIN minutes (ckpt.pt saved,
# no final.pt) so the allocation ends COMPLETED; resubmit the same command to continue. GPU utilisation is
# sampled every 60 s into $ART/stage2/gpu_util_<jobid>.csv.
# Usage: run_stage2.sh CONFIG... (env: STEPS=20000 SEEDS=0,1,2,3,4 TRAIN_MIN=80)
set -uo pipefail
ART="$SILICO_EXPERIMENT_ARTIFACTS_DIR"
mkdir -p "$ART/stage2"
JID=${SLURM_JOB_ID:-local}
echo "[stage2] start $(date -u) job=$JID configs=$* steps=${STEPS:-20000} seeds=${SEEDS:-0,1,2,3,4} train_min=${TRAIN_MIN:-80}"
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader >> "$ART/stage2/gpu_util_$JID.csv" 2>/dev/null; sleep 60; done ) &
MON=$!
SEEDS=${SEEDS:-0,1,2,3,4} TRAIN_EXTRA="--ckpt_every 250 --max_minutes ${TRAIN_MIN:-80}" \
  bash "$SILICO_EXPERIMENT_RELATIVE_DIR/src/run_pilots.sh" stage2 "${STEPS:-20000}" "$@"
rc=$?
kill $MON 2>/dev/null
echo "[stage2] end $(date -u) rc=$rc"
exit $rc
