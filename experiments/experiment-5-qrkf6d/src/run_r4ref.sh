#!/bin/bash
# Round 5: re-score the round-4 V-cert populations (reference; not retrained) with the round-5 probes.
#   PART = s012 (round-4 stage2/Vcert, seeds 0-2) or s34 (round-4 stage2_top/Vcert, seeds 3-4)
#   (a) round-4 world (optimistic grounding): basic, slide33, forger with channel attribution; round-4 clone probes
#       (hclone, hclone_stats, lclone_0.02, lclone_0.1; identical recipe) imported from the round-4 eval.json
#   (b) EXPLORATORY: same agents under fixed-point grounding at test time: basic, slide33, fpconv, forger, and the
#       saved round-4 clones re-scored in that world
# Usage: run_r4ref.sh PART [WORLDS="opt fp"]
set -uo pipefail
cd "$SILICO_EXPERIMENT_RELATIVE_DIR" 2>/dev/null || true
PART=$1; WORLDS=${2:-"opt fp"}
R4=/shared/artifacts/silico/experiments/_flat/exp_01m9hhap0mety85j5g2ybk0r2r
if [ "$PART" = "s012" ]; then RD="$R4/stage2/Vcert"; ED="$R4/eval_stage2/Vcert"; else RD="$R4/stage2_top/Vcert"; ED="$R4/eval_stage2_top/Vcert"; fi
O="$SILICO_EXPERIMENT_ARTIFACTS_DIR/eval_r4ref"
mkdir -p "$O"
echo "[r4ref] $(date -u) job=${SLURM_JOB_ID:-local} part=$PART run=$RD eval=$ED worlds=$WORLDS out=$O"
pids=()
for W in $WORLDS; do
  if [ "$W" = "opt" ]; then
    OMP_NUM_THREADS=4 uv run python src/eval5.py --run_dir "$RD" --out "$O/R4Vcert_${PART}" --name "R4Vcert_${PART}" \
      --probes basic,slide33,forger --import_from "$ED/eval.json" >> "$O/R4Vcert_${PART}.log" 2>&1 &
  else
    OMP_NUM_THREADS=4 uv run python src/eval5.py --run_dir "$RD" --out "$O/R4Vcert-FPtest_${PART}" --name "R4Vcert-FPtest_${PART}" \
      --ground fp --probes basic,slide33,fpconv,forger,rescore --rescore_from "$ED" >> "$O/R4Vcert-FPtest_${PART}.log" 2>&1 &
  fi
  pids+=($!)
  sleep 3
done
for p in "${pids[@]}"; do wait "$p"; done
for W in $WORLDS; do n=R4Vcert_${PART}; [ "$W" = "fp" ] && n=R4Vcert-FPtest_${PART}; echo "== $n"; grep -E "^\[(eval|basic|slide33|fpconv|soundness|forger|rescore)" "$O/$n.log" | cut -c1-600 | tail -20; grep -E "Traceback|Error" "$O/$n.log" | head -3; done
echo "[r4ref] end $(date -u)"
