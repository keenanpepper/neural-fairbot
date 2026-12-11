#!/bin/bash
# EXPLORATORY add-on (decided after pilot A): legible held-out clones + opacity stats of the saved opaque clones,
# merged into an existing Stage 2 eval.json.  Usage: [STAGE=stage2] run_lclone.sh CFG [LAMS]
set -uo pipefail
cd "$SILICO_EXPERIMENT_RELATIVE_DIR" 2>/dev/null || true
CFG=$1; LAMS=${2:-0.02,0.1,0.5}
ST=${STAGE:-stage2}
R="$SILICO_EXPERIMENT_ARTIFACTS_DIR/$ST/$CFG"; O="$SILICO_EXPERIMENT_ARTIFACTS_DIR/eval_$ST/$CFG"
echo "[lclone-job] $(date -u) job=${SLURM_JOB_ID:-local} cfg=$CFG lams=$LAMS out=$O"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ -f "$O/eval.json" ] || { echo "missing $O/eval.json"; exit 1; }
cp "$O/eval.json" "$O/eval_before_lclone.json"
OMP_NUM_THREADS=4 uv run python src/eval4.py --run_dir "$R" --out "$O" --name "$CFG" --probes hclone_stats,lclone \
  --l_lam "$LAMS" --merge --no_wandb >> "$O/lclone.log" 2>&1
rc=$?
grep -E "^\[(hclone_stats|lclone .*pass|eval)" "$O/lclone.log" | tail -8; grep -E "Traceback|Error" "$O/lclone.log" | head -3
echo "[lclone-job] end rc=$rc $(date -u)"; exit $rc
