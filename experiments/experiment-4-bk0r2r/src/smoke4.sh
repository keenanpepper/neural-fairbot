#!/bin/bash
# Round-4 GPU smoke: numerical checks, then a short concurrent run of the three conditions (timing + early dynamics).
set -uo pipefail
cd "$SILICO_EXPERIMENT_RELATIVE_DIR" 2>/dev/null || true
O="$SILICO_EXPERIMENT_ARTIFACTS_DIR/smoke"
mkdir -p "$O"
echo "[smoke4] outputs -> $O"
STAGE=${1:-all}
if [ "$STAGE" = "verify" ] || [ "$STAGE" = "all" ]; then
  uv run python src/verify4.py --out "$O/verify4_gpu.json" --device cuda --n 256 2>&1 | grep -E "^(none|sim|cert|grad|PASS|    )"
fi
if [ "$STAGE" = "train" ] || [ "$STAGE" = "all" ]; then
  pids=()
  for m in ${MODES:-none sim cert}; do
    rm -rf "$O/V$m"
    OMP_NUM_THREADS=4 uv run python src/train4.py --mode $m --seeds 0,1 --steps ${STEPS:-300} --out "$O/V$m" --tag=-smoke \
      --wandb 0 --log_every 50 ${EXTRA:-} > "$O/V$m.log" 2>&1 &
    pids+=($!)
    sleep 2
  done
  for p in "${pids[@]}"; do wait $p; done
  for m in ${MODES:-none sim cert}; do echo "== V$m"; grep -E "^\[(schedule|refresh|done)" "$O/V$m.log" | cut -c1-400; grep -E "^\[step" "$O/V$m.log" | tail -2 | cut -c1-900; grep -iE "error|Traceback" "$O/V$m.log" | head -3; done
fi
