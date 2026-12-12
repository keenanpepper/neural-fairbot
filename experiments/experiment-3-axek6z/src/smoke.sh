#!/bin/bash
# Round-3 smoke test on one GPU: numerical checks, then GMN-R3 (2 seeds, 2000 steps; logit saturation check) and
# gru_canon-R3 (2 seeds, 600 steps; timing and clone match) concurrently, then a reduced eval of the GMN smoke run.
set -uo pipefail
cd "$SILICO_EXPERIMENT_RELATIVE_DIR"
O="$SILICO_EXPERIMENT_ARTIFACTS_DIR/smoke${SUFFIX:-}"
DEV=${DEVICE:-cuda}
mkdir -p "$O"
echo "[smoke] outputs -> $O"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "[smoke] no GPU; device=$DEV nproc=$(nproc)"
STAGE=${1:-all}
if [ "$STAGE" = "verify" ] || [ "$STAGE" = "all" ]; then
  uv run python src/verify3.py --out "$O/verify3${SUFFIX:-}.json" --n_thr ${N_THR:-512} 2>&1 | tail -4
fi
if [ "$STAGE" = "train" ] || [ "$STAGE" = "all" ]; then
  rm -rf "$O/gmn-R3" "$O/gru_canon-R3"
  OMP_NUM_THREADS=${GMN_THREADS:-8} uv run python src/train3.py --fmt gmn --regime R3 --seeds 0,1 --steps ${GMN_STEPS:-2000} --out "$O/gmn-R3" --tag=-smoke${SUFFIX:-} --device $DEV ${EXTRA:-} > "$O/gmn-R3.log" 2>&1 &
  P1=$!
  sleep 5
  OMP_NUM_THREADS=${GRU_THREADS:-8} uv run python src/train3.py --fmt gru_canon --regime R3 --seeds 0,1 --steps ${GRU_STEPS:-600} --out "$O/gru_canon-R3" --tag=-smoke${SUFFIX:-} --device $DEV ${EXTRA:-} > "$O/gru_canon-R3.log" 2>&1 &
  P2=$!
  ( while kill -0 $P1 2>/dev/null || kill -0 $P2 2>/dev/null; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader >> "$O/gpu.csv" 2>/dev/null; sleep 30; done ) &
  wait $P1; echo "[smoke] gmn rc=$?"
  wait $P2; echo "[smoke] gru rc=$?"
  for n in gmn-R3 gru_canon-R3; do echo "== $n"; grep -E "^\[(refresh clones|done|wandb)" "$O/$n.log" | cut -c1-400; grep -E "^\[step" "$O/$n.log" | tail -3 | cut -c1-900; done
  tail -3 "$O/gpu.csv" 2>/dev/null
fi
if [ "$STAGE" = "eval" ]; then
  uv run python src/eval3.py --run_dir "$O/gmn-R3" --out "$O/eval_gmn-R3" --name gmn-R3-smoke --device $DEV --v_steps ${V_STEPS:-150} --c_steps ${C_STEPS:-300} --f_steps 100 2>&1 | grep -E "^\[" | cut -c1-300
fi
