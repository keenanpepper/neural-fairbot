#!/bin/bash
# Finish the penalised gmn-C2 pilot eval: clone + forger probes (basic/pairs kept from the first eval, which ran out
# of GPU memory during the clone probe when four evals shared one GPU).
cd "$SILICO_EXPERIMENT_RELATIVE_DIR"
A="$SILICO_EXPERIMENT_ARTIFACTS_DIR"
uv run python src/eval2.py --run_dir "$A/pilotz/gmn-C2" --out "$A/eval_pilotz/gmn-C2" --name gmn-C2 --probes clone,forger \
  --merge > "$A/eval_pilotz/gmn-C2.rerun.log" 2>&1
echo "[gmn-C2 rerun] rc=$? $(date -u)"
grep -E "^\[(clone .*pass|forger|eval)" "$A/eval_pilotz/gmn-C2.rerun.log" | cut -c1-300
