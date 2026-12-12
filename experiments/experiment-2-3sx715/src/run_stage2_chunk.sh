#!/bin/bash
# One Stage 2 allocation for one configuration (5 seeds). If final.pt does not exist yet, resume training and pause
# cleanly after TRAIN_MIN minutes (ckpt.pt every 250 steps, kept snapshots ckpt_s<step>.pt every 2500 steps so the
# configurations can later be cut at a common step count). If final.pt exists, run whichever held-out probes are
# still missing from eval.json (merged in place). Chain allocations with after_any dependencies.
# Each probe saves eval.json on completion, so an allocation killed mid-eval loses at most the probe in progress.
# Usage: run_stage2_chunk.sh fmt:regime [SEEDS]  (env: STEPS=20000 TRAIN_MIN=50 PRE_SCRIPT=src/<side job>.sh run
#        in the background on the same GPU)
set -uo pipefail
CFG=$1
SEEDS=${2:-0,1,2,3,4}
IFS=: read -r f r <<< "$CFG"
n="$f-$r"
ART="$SILICO_EXPERIMENT_ARTIFACTS_DIR"
R="$ART/stage2"
O="$ART/eval_stage2"
mkdir -p "$R" "$O"
JID=${SLURM_JOB_ID:-local}
cd "$SILICO_EXPERIMENT_RELATIVE_DIR"
echo "[chunk] $n job=$JID start $(date -u) steps=${STEPS:-20000} seeds=$SEEDS train_min=${TRAIN_MIN:-50}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader >> "$R/gpu_util_${n}_$JID.csv" 2>/dev/null; sleep 60; done ) &
MON=$!
if [ -n "${PRE_SCRIPT:-}" ]; then bash "$PRE_SCRIPT" & PRE=$!; fi
if [ ! -f "$R/$n/final.pt" ]; then
  # training branch; if training finishes inside this allocation, fall through to the eval branch below
  uv run python src/train2.py --fmt "$f" --regime "$r" --seeds "$SEEDS" --steps "${STEPS:-20000}" \
    --out "$R/$n" --tag="-stage2" --ckpt_every 250 --keep_every 2500 --max_minutes "${TRAIN_MIN:-50}" >> "$R/$n.log" 2>&1
  echo "[chunk] train rc=$? $(date -u)"
  grep -E "^\[(wandb|resume|pause|done)" "$R/$n.log" | tail -4
  grep -E "^\[step" "$R/$n.log" | tail -1 | cut -c1-500
fi
if [ -f "$R/$n/final.pt" ]; then
  MISSING=$(uv run python src/eval_missing.py "$O/$n/eval.json" "$r")
  if [ -n "$MISSING" ]; then
    uv run python src/eval2.py --run_dir "$R/$n" --out "$O/$n" --name "$n" --probes "$MISSING" --merge >> "$O/$n.log" 2>&1
    echo "[chunk] eval rc=$? probes=$MISSING $(date -u)"
    grep -E "^\[(basic|pairs|clone .*pass|forger|trainF|eval)" "$O/$n.log" | cut -c1-300 | tail -24
  else
    echo "[chunk] training and eval already complete"
  fi
fi
[ -n "${PRE:-}" ] && wait "$PRE"
kill $MON 2>/dev/null
echo "[chunk] end $(date -u)"
