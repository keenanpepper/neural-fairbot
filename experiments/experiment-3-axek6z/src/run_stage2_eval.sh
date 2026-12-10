#!/bin/bash
# Merge the seed-disjoint Stage 2 training parts of one configuration and run the full held-out evaluation.
# Usage: run_stage2_eval.sh fmt:regime PART_NAME1:NSEEDS1 PART_NAME2:NSEEDS2
# Parts live in $SILICO_EXPERIMENT_ARTIFACTS_DIR/<PART_NAME>/<fmt>-<regime>/; the merged run goes to
# $SILICO_EXPERIMENT_ARTIFACTS_DIR/stage2/<fmt>-<regime>/ and eval to $SILICO_EXPERIMENT_ARTIFACTS_DIR/eval_stage2/<fmt>-<regime>/.
# Optional env R2CFG (gru-C5 or gru_canon-C5): concurrently re-probe that round-2 Stage 2 population on the same GPU
# with the round-3 probes (missing probes only, merged into $SILICO_EXPERIMENT_ARTIFACTS_DIR/eval_r2reprobe/r2-<cfg>/).
set -uo pipefail
cd "$SILICO_EXPERIMENT_RELATIVE_DIR"
CFG=$1; shift
IFS=: read -r f r <<< "$CFG"; n="$f-$r"
A="$SILICO_EXPERIMENT_ARTIFACTS_DIR"
rp=""
if [ -n "${R2CFG:-}" ]; then
  R2=/shared/artifacts/silico/experiments/_flat/exp_01m9e6bfb1ehev3n34be3sx715/stage2
  RO="$A/eval_r2reprobe/r2-$R2CFG"; mkdir -p "$RO"
  MISS=$(uv run python src/eval_missing3.py "$RO/eval.json" | sed 's/trainP,\?//; s/,$//')
  if [ -n "$MISS" ]; then
    echo "[r2 reprobe] $R2CFG probes: $MISS"
    OMP_NUM_THREADS=8 uv run python src/eval3.py --run_dir "$R2/$R2CFG" --out "$RO" --name "r2-$R2CFG" --probes "$MISS" \
      --merge --device cuda --no_wandb >> "$A/eval_r2reprobe/r2-$R2CFG.log" 2>&1 &
    rp=$!
  fi
fi
dirs=(); hs=()
for spec in "$@"; do IFS=: read -r p k <<< "$spec"; dirs+=("$A/$p/$n"); hs+=("$A/$p/$n/history.jsonl:$k"); done
if [ ! -f "$A/stage2/$n/final.pt" ]; then
  uv run python src/merge_runs.py "$A/stage2/$n" "${dirs[@]}" || exit 1
  uv run python src/merge_histories.py "$A/stage2/$n/history.jsonl" "${hs[@]}"
fi
EVAL=1 bash src/run_train3.sh stage2 20000 "$CFG"
if [ -n "$rp" ]; then wait "$rp"; grep -E "^\[(basic|hclone .*pass|forger|eval)" "$A/eval_r2reprobe/r2-$R2CFG.log" | cut -c1-300; fi
