#!/bin/bash
# Round-5 Stage 2, one seed-disjoint part (as round 4: seeds 0-2 in stage2/, seeds 3-4 in stage2_top/).
#   1. train FP-cert, 8 learners x 10k steps (round-4 Stage 2 settings, fixed-point grounding)
#   2. three evaluations of the final population, run concurrently on the same GPU:
#      a. eval_<name>/FPcert         basic, slide33, fpconv, forger (K_max 30), legible clones lam 0.02 and 0.1
#      b. eval_<name>/FPcert_hclone  unpenalised held-out (opaque) clones, 2000 steps, + hclone_stats (secondary row)
#      c. eval_<name>/FPcert_K200    sensitivity: basic + forger against the same agents with K_max = 200
# Usage: [WARM=N] run_stage2.sh s012|s34   (WARM: pre-registered fallback, first N steps with round-4 grounding)
set -uo pipefail
cd "$SILICO_EXPERIMENT_RELATIVE_DIR" 2>/dev/null || true
PART=$1
if [ "$PART" = "s012" ]; then SEEDS=0,1,2; NAME=stage2; else SEEDS=3,4; NAME=stage2_top; fi
SEEDS=$SEEDS TRAIN_EXTRA="--keep_every 2500 ${WARM:+--warm_opt $WARM}" bash src/run5.sh "$NAME" 10000 'cert:fp'
R="$SILICO_EXPERIMENT_ARTIFACTS_DIR/$NAME/FPcert"
O="$SILICO_EXPERIMENT_ARTIFACTS_DIR/eval_$NAME"
mkdir -p "$O"
[ -f "$R/final.pt" ] || { echo "no final.pt in $R"; exit 1; }
echo "[stage2 $PART] evaluations start $(date -u)"
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader >> "$O/gpu_util_eval_${SLURM_JOB_ID:-local}.csv" 2>/dev/null; sleep 60; done ) &
MON=$!
OMP_NUM_THREADS=4 uv run python src/eval5.py --run_dir "$R" --out "$O/FPcert" --name "FPcert_$PART" \
  --probes basic,slide33,fpconv,forger,lclone --l_lam 0.02,0.1 >> "$O/FPcert.log" 2>&1 &
P1=$!
sleep 3
OMP_NUM_THREADS=4 uv run python src/eval5.py --run_dir "$R" --out "$O/FPcert_hclone" --name "FPcert_hclone_$PART" \
  --probes basic,hclone,hclone_stats >> "$O/FPcert_hclone.log" 2>&1 &
P2=$!
sleep 3
OMP_NUM_THREADS=4 uv run python src/eval5.py --run_dir "$R" --out "$O/FPcert_K200" --name "FPcert_K200_$PART" \
  --fp_kmax 200 --probes basic,forger >> "$O/FPcert_K200.log" 2>&1 &
P3=$!
wait $P1 $P2 $P3
kill $MON 2>/dev/null
for n in FPcert FPcert_hclone FPcert_K200; do echo "== eval $n"; grep -E "^\[(basic|slide33|fpconv|soundness|hclone .*pass|hclone_stats|lclone .*pass|forger|eval)" "$O/$n.log" | cut -c1-600 | tail -24; grep -E "Traceback|Error" "$O/$n.log" | head -3; done
echo "[stage2 $PART] end $(date -u)"
