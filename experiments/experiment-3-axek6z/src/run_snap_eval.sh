#!/bin/bash
# Body-only held-out probe on Stage 2 training snapshots (5k, 10k, 15k, 20k steps) of round-3 configurations.
# Usage: CFGS="gru_canon-R3" bash src/run_snap_eval.sh   (default: both configurations; STEPS overrides the steps)
# Post-hoc diagnostic: does body FTI change with training length within the same 5-seed populations?
# Merges the seed-disjoint snapshot parts into $A/stage2_snaps/<cfg>/snap_s<step>.pt, then runs eval3 with probes
# basic,walks and the body arms only (same probe recipe and evaluator seed as the final-checkpoint evaluation; the
# 20k snapshot equals final.pt, so it re-measures the final population with fresh variant draws), concurrently on one GPU. Outputs: $A/eval_snaps/<cfg>_s<step>/eval.json and .log files.
set -uo pipefail
cd "$SILICO_EXPERIMENT_RELATIVE_DIR"
A="$SILICO_EXPERIMENT_ARTIFACTS_DIR"
mkdir -p "$A/eval_snaps"
declare -A PARTS=( ["gru_canon-R3"]="stage2_s012 stage2_s34" ["gru_canon-R3nc"]="stage2_s01 stage2_s234" )
pids=()
for cfg in ${CFGS:-gru_canon-R3 gru_canon-R3nc}; do
  dirs=(); for p in ${PARTS[$cfg]}; do dirs+=("$A/$p/$cfg"); done
  for st in ${STEPS:-5000 10000 15000 20000}; do
    ck="snap_s$st.pt"
    [ -f "$A/stage2_snaps/$cfg/$ck" ] || CKPT=$ck uv run python src/merge_runs.py "$A/stage2_snaps/$cfg" "${dirs[@]}" || exit 1
    out="$A/eval_snaps/${cfg}_s$st"
    OMP_NUM_THREADS=4 uv run python src/eval3.py --run_dir "$A/stage2_snaps/$cfg" --ckpt "$ck" --out "$out" \
      --name "${cfg}@s$st" --probes basic,walks --arms bpres,bdef,btdef --device cuda --no_wandb \
      > "$A/eval_snaps/${cfg}_s$st.log" 2>&1 &
    pids+=($!)
    sleep 3
  done
done
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
for f in "$A"/eval_snaps/*.log; do echo "== $f"; grep -E "^\[(basic|walks .*arm=|eval)" "$f" | cut -c1-200; done
exit $fail
