#!/bin/bash
# Exploratory follow-up to erosion_job.sh: bound tightness (eval6 probe_legib) on every erosion snapshot, no clamp.
# Writes $A/erosion/<run>/erosion_probe_legib.json next to the clamp results.
set -euo pipefail
cd "$SILICO_EXPERIMENT_RELATIVE_DIR"
A="$SILICO_EXPERIMENT_ARTIFACTS_DIR"
R="$A/erosion"
echo "[erosion_legib_job] out=$R host=$(hostname)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PROBE=(--init "$A/stage2/FBbank-ibp/final.pt" --refs "$A/bank/refs_H64.pt" --clamp 0 --legib 1 --tag _legib)
uv run python src/erosion_probe.py --run_dir "$R/fbi-lr1e-4" "${PROBE[@]}" --out "$R/fbi-lr1e-4" \
  > "$R/fbi-lr1e-4.legib.log" 2>&1 &
P1=$!
uv run python src/erosion_probe.py --run_dir "$R/fbi-lr1e-5" "${PROBE[@]}" --out "$R/fbi-lr1e-5" \
  > "$R/fbi-lr1e-5.legib.log" 2>&1 &
P2=$!
rc=0
wait $P1 || rc=1
wait $P2 || rc=1
echo "[erosion_legib_job] done rc=$rc"
exit $rc
