#!/bin/bash
# Exploratory erosion probe: replicate the Stage 2 Bcert-fbi recipe (IBP verifier, FairBot-initialised bank fb_init24,
# seeds 0,1,2 x 8 learners) with dense snapshots, at Adam lr 1e-4 (Stage 2 value) and lr 1e-5, then measure
# cooperation, capability, training drift and clamp distance per snapshot (src/erosion_probe.py).
set -euo pipefail
cd "$SILICO_EXPERIMENT_RELATIVE_DIR"
A="$SILICO_EXPERIMENT_ARTIFACTS_DIR"
R="$A/erosion"
mkdir -p "$R"
echo "[erosion_job] out=$R host=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
COMMON=(--seeds 0,1,2 --nl 8 --rock_bank "$A/bank/code_rocks.pt" --z0 64 --wandb 0 --mode ibp
        --init_bank "$A/bank/fb_init24.pt" --log_dense 300 --log_every 5)
PROBE=(--init "$A/stage2/FBbank-ibp/final.pt" --refs "$A/bank/refs_H64.pt")
(uv run python src/train6.py "${COMMON[@]}" --lr 1e-4 --steps 100 --keep_every 5 --tag=-ero4 --out "$R/fbi-lr1e-4" \
   > "$R/fbi-lr1e-4.train.log" 2>&1 \
 && uv run python src/erosion_probe.py --run_dir "$R/fbi-lr1e-4" "${PROBE[@]}" --out "$R/fbi-lr1e-4" \
   --steps 5,10,15,20,25,30,35,40,50,60,70,80,100 > "$R/fbi-lr1e-4.probe.log" 2>&1) &
P1=$!
(uv run python src/train6.py "${COMMON[@]}" --lr 1e-5 --steps 1000 --keep_every 50 --tag=-ero5 --out "$R/fbi-lr1e-5" \
   > "$R/fbi-lr1e-5.train.log" 2>&1 \
 && uv run python src/erosion_probe.py --run_dir "$R/fbi-lr1e-5" "${PROBE[@]}" --out "$R/fbi-lr1e-5" \
   --steps 50,100,150,200,250,300,350,400,500,600,700,800,1000 > "$R/fbi-lr1e-5.probe.log" 2>&1) &
P2=$!
rc=0
wait $P1 || rc=1
wait $P2 || rc=1
echo "[erosion_job] done rc=$rc"
exit $rc
