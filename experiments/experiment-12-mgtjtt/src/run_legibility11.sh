#!/bin/bash
# Runs src/legibility11.py on the R11 population snapshots, one process per run (CPU), results under the artifacts dir.
set -u
cd "$SILICO_EXPERIMENT_RELATIVE_DIR"
OUT="$SILICO_EXPERIMENT_ARTIFACTS_DIR/legibility11"
mkdir -p "$OUT"
echo "OUT=$OUT"
ROOT="$SILICO_EXPERIMENT_ARTIFACTS_DIR/market11"
GENS="${GENS:-90,100,110,120,250,80}"
RUNS="${RUNS:-C1-s0 C1-s1 C1-s2 C1sd-s0 C1sd-s1 C1sd-s2}"
NT="${NT:-5}"
for r in $RUNS; do
  OMP_NUM_THREADS=$NT MKL_NUM_THREADS=$NT uv run python src/legibility11.py --root "$ROOT" --runs "$r" --gens "$GENS" \
    --out "$OUT/$r.json" --n_side 6 --n_s 7 --pgd_steps 20 --chunk 128 --device cpu > "$OUT/$r.log" 2>&1 &
done
wait
tail -n 3 "$OUT"/*.log
