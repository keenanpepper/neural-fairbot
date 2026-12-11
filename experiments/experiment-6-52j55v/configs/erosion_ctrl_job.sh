#!/bin/bash
# Exploratory controls for the erosion replay (configs/erosion_job.sh, Adam lr 1e-4, 100 steps, snapshots every 5):
#   zpen0        same opponent mix, logit penalty off (--zpen 0; the default penalises |logit| > 64, which 6/24 bank
#                cores exceed)
#   xonly-zpen0  cross-play between learners only (no rocks, forgers or sleepers) and logit penalty off
# Each snapshot gets probe_basic + probe_legib (no clamp). Outputs $A/erosion/<variant>/erosion_probe_legib.json.
set -euo pipefail
cd "$SILICO_EXPERIMENT_RELATIVE_DIR"
A="$SILICO_EXPERIMENT_ARTIFACTS_DIR"
R="$A/erosion"
mkdir -p "$R"
echo "[erosion_ctrl_job] out=$R host=$(hostname)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
COMMON=(--seeds 0,1,2 --nl 8 --rock_bank "$A/bank/code_rocks.pt" --z0 64 --wandb 0 --mode ibp
        --init_bank "$A/bank/fb_init24.pt" --log_dense 300 --log_every 5 --lr 1e-4 --steps 100 --keep_every 5)
PROBE=(--init "$A/stage2/FBbank-ibp/final.pt" --refs "$A/bank/refs_H64.pt" --clamp 0 --legib 1 --tag _legib)
run() {
  local name=$1; shift
  uv run python src/train6.py "${COMMON[@]}" "$@" --tag=-$name --out "$R/$name" > "$R/$name.train.log" 2>&1 \
  && uv run python src/erosion_probe.py --run_dir "$R/$name" "${PROBE[@]}" --out "$R/$name" > "$R/$name.legib.log" 2>&1
}
run fbi-lr1e-4-zpen0 --zpen 0 &
P1=$!
run fbi-lr1e-4-xonly-zpen0 --zpen 0 --w_rock 0 --w_fb 0 --w_sl 0 &
P2=$!
rc=0
wait $P1 || rc=1
wait $P2 || rc=1
echo "[erosion_ctrl_job] done rc=$rc"
exit $rc
