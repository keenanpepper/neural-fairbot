#!/bin/bash
# Stage 0 capacity check: all three formats concurrently on one GPU.
set -uo pipefail
cd "$SILICO_EXPERIMENT_RELATIVE_DIR"
O="$SILICO_EXPERIMENT_ARTIFACTS_DIR/stage0"
mkdir -p "$O"
echo "[run_stage0] outputs -> $O"
pids=()
for f in ${1:-gru gru_canon gmn}; do
  uv run python src/stage0.py --fmt "$f" --out "$O/$f" > "$O/$f.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
for f in ${1:-gru gru_canon gmn}; do echo "== $f"; grep -E "^\[stage0" "$O/$f.log" | tail -12; done
exit $rc
