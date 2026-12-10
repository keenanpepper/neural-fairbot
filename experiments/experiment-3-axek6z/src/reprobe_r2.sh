#!/bin/bash
# Re-probe round-2 Stage 2 populations (gru-C5 flat, gru_canon-C5) with the round-3 held-out probes (body-only
# walks, held-out clone recipe, budgeted forger; same settings as round-3 Stage 2 eval). trainP is skipped because
# round-2 checkpoints have no clone trackers or targeted defectors.
set -uo pipefail
cd "$SILICO_EXPERIMENT_RELATIVE_DIR"
R2=/shared/artifacts/silico/experiments/_flat/exp_01m9e6bfb1ehev3n34be3sx715/stage2
O="$SILICO_EXPERIMENT_ARTIFACTS_DIR/eval_r2reprobe"
mkdir -p "$O"
pids=()
for c in ${R2_CONFIGS:-gru-C5 gru_canon-C5}; do
  OMP_NUM_THREADS=${THREADS:-8} uv run python src/eval3.py --run_dir "$R2/$c" --out "$O/r2-$c" --name "r2-$c" \
    --probes basic,walks,hclone,forger --device "${DEVICE:-cuda}" --no_wandb ${EVAL_EXTRA:-} >> "$O/r2-$c.log" 2>&1 &
  pids+=($!)
  sleep 3
done
for p in "${pids[@]}"; do wait "$p"; done
for c in ${R2_CONFIGS:-gru-C5 gru_canon-C5}; do echo "== r2-$c"; grep -E "^\[(basic|hclone .*pass|forger|eval)" "$O/r2-$c.log" | cut -c1-300; done
